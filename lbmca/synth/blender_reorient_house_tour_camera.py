"""Bake smooth inward look-at rotation and export the final camera phases.

Preserve the accepted Infinigen location F-curves, including their subframe
goal keys, so reorientation cannot move an orbit/transit boundary.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

# Allow `python script.py` on Modal without installing the package.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _parse(argv=None):
    argv = argv if argv is not None else sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out-blend", required=True)
    ap.add_argument("--layout-json", required=True)
    ap.add_argument("--frames", type=int, nargs=2, default=(1, 720))
    ap.add_argument("--output-frames", type=int)
    ap.add_argument("--camera-speed-scale", type=float, default=1.0)
    ap.add_argument("--out-layout")
    ap.add_argument("--segments-out", required=True)
    ap.add_argument("--meta-out", default="")
    ap.add_argument("--blend-m", type=float, default=1.25)
    ap.add_argument("--max-turn-deg", type=float, default=4.0)
    return ap.parse_args(argv)


def _look_quat(cam_xyz, target_xyz):
    from mathutils import Vector

    eye = Vector((float(cam_xyz[0]), float(cam_xyz[1]), float(cam_xyz[2])))
    tgt = Vector((float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])))
    direction = tgt - eye
    if direction.length < 0.05:
        return None
    # Blender camera looks down local -Z; keep world +Z as up reference via Y.
    return direction.to_track_quat("-Z", "Y")


def _slerp_clamped(prev, target, *, max_turn_deg: float):
    """Rotate prev toward target by at most max_turn_deg."""
    if prev is None:
        return target
    a = prev.normalized()
    b = target.normalized()
    if a.dot(b) < 0.0:
        b = -b
    # Angle between quaternions: 2*acos(|dot|).
    dot = max(-1.0, min(1.0, float(a.dot(b))))
    ang = 2.0 * math.acos(abs(dot))
    max_rad = math.radians(max(0.1, float(max_turn_deg)))
    if ang <= max_rad + 1e-8 or ang < 1e-8:
        return b
    t = max_rad / ang
    return a.slerp(b, t)


def _retime_camera(scene, cam, baseline, output):
    """Stretch all final camera transform curves, not objects or render FPS."""
    from lbmca.synth.house_tour_timing import retimed_frame

    def pose_at(frame):
        i = math.floor(frame)
        scene.frame_set(i, subframe=frame - i)
        return cam.matrix_world.copy()

    # Compare corresponding fractional samples, including both endpoints.
    checks = [1 + (baseline - 1) * i / 32 for i in range(33)]
    original = [pose_at(f) for f in checks]
    for curve in cam.animation_data.action.fcurves:
        if curve.data_path not in {"location", "rotation_quaternion"}:
            raise ValueError(f"Unexpected animated camera channel {curve.data_path}")
        for key in curve.keyframe_points:
            key.co.x = retimed_frame(float(key.co.x), baseline, output)
        curve.update()
    scene.frame_end = output
    for f, old in zip(checks, original, strict=True):
        new = pose_at(retimed_frame(f, baseline, output))
        if ((new.translation - old.translation).length > 2e-4
                or any(abs(new[i][j] - old[i][j]) > 2e-4 for i in range(3) for j in range(3))):
            raise ValueError(f"Camera pose changed at corresponding frame {f}")


def main(argv=None):
    args = _parse(argv)
    import bpy

    from lbmca.synth.house_tour_camera_phases import (
        build_camera_phases, exact_look_progress, timed_trace, verify_baked_location,
    )
    from lbmca.synth.house_tour_layout import smoothed_look_targets
    from lbmca.synth.house_tour_timing import camera_timing

    blend = Path(args.blend)
    out_blend = Path(args.out_blend)
    layout_path = Path(args.layout_json)
    frame_start, frame_end = int(args.frames[0]), int(args.frames[1])
    if frame_start != 1 or frame_end <= frame_start:
        raise ValueError("Camera export requires a 1-based timeline with at least two frames")
    timing = camera_timing(frame_end, args.camera_speed_scale)
    output_frames = timing["output_frames"]
    if args.output_frames is not None and args.output_frames != output_frames:
        raise ValueError("Output frame count does not match the pinned camera pacing")
    if output_frames != frame_end and not args.out_layout:
        raise ValueError("--out-layout is required for a retimed camera")
    layout = json.loads(layout_path.read_text())
    trace = layout["accepted_camera_rrt"]
    goals = layout["camera_goals"]

    bpy.ops.wm.open_mainfile(filepath=str(blend))
    scene = bpy.context.scene
    cam = scene.objects.get("Camera")
    if cam is None or cam.type != "CAMERA":
        raise ValueError("Missing accepted house-tour camera")
    scene.camera = cam
    scene.frame_start = frame_start
    scene.frame_end = frame_end
    verify_baked_location(cam, trace, frame_end)
    fps = scene.render.fps / scene.render.fps_base
    look_edges, progress_m = exact_look_progress(trace, goals, frame_end)
    looks = smoothed_look_targets(look_edges, progress_m, blend_m=float(args.blend_m))

    scene.frame_set(frame_start)
    original_quat = cam.matrix_world.to_quaternion()
    action = cam.animation_data.action
    for fc in list(action.fcurves):
        if fc.data_path in {"rotation_euler", "rotation_quaternion"}:
            action.fcurves.remove(fc)

    cam.rotation_mode = "QUATERNION"
    max_delta_deg = 0.0
    prev_quat = None

    for f, look in zip(range(frame_start, frame_end + 1), looks, strict=True):
        scene.frame_set(f)
        desired = _look_quat(cam.matrix_world.translation, look)
        if desired is None:
            quat = prev_quat.copy() if prev_quat is not None else original_quat
        else:
            quat = _slerp_clamped(prev_quat, desired, max_turn_deg=float(args.max_turn_deg))
        cam.rotation_quaternion = quat
        cam.keyframe_insert(data_path="rotation_quaternion", frame=f)

        if prev_quat is not None:
            # Measure actual applied turn.
            dot = max(-1.0, min(1.0, abs(float(prev_quat.normalized().dot(quat.normalized())))))
            max_delta_deg = max(max_delta_deg, math.degrees(2.0 * math.acos(dot)))
        prev_quat = quat.copy()

    for fc in action.fcurves:
        if fc.data_path == "rotation_quaternion":
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"

    verify_baked_location(cam, trace, frame_end)
    if output_frames != frame_end:
        _retime_camera(scene, cam, frame_end, output_frames)
        trace = timed_trace(cam, trace, output_frames)
    phases = build_camera_phases(trace, goals, layout["orbits"], frame_count=output_frames, fps=fps)
    if args.out_layout:
        layout["accepted_camera_rrt"] = trace
        layout["camera_timing"] = phases["camera_timing"] = timing
        layout["duration_sec"] = output_frames / fps
        layout["matched_speed_mps"] = float(layout["path_length_m"]) * fps / (output_frames - 1)
        Path(args.out_layout).write_text(json.dumps(layout, indent=2) + "\n")
    scene.frame_set(frame_start)
    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    segments_path = Path(args.segments_out)
    segments_tmp = segments_path.with_suffix(".json.tmp")
    segments_tmp.write_text(json.dumps(phases, indent=2) + "\n")
    segments_tmp.replace(segments_path)

    segments = phases["segments"]
    n_orbit = sum(s["stop_frame"] - s["start_frame"] for s in segments if s["kind"] == "orbit")
    meta = {
        "ok": True,
        "blend_in": str(blend),
        "blend_out": str(out_blend),
        "n_frames": output_frames,
        "camera_timing": timing,
        "path_length_baked_m": round(float(progress_m[-1]), 4),
        "duration_sec": round(output_frames / fps, 4),
        "n_orbit_frames": n_orbit,
        "n_transit_frames": output_frames - n_orbit,
        "n_segments": len(segments),
        "look_blend_m": float(args.blend_m),
        "max_turn_deg": float(args.max_turn_deg),
        "max_look_delta_deg": round(max_delta_deg, 3),
    }
    if args.meta_out:
        Path(args.meta_out).write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
