"""Re-keyframe house-tour camera for smooth inward room orbits.

Keeps a lightly smoothed Inf2 RRT location path and rewrites rotation as
continuous quaternion look-ats (blended across orbit/transit boundaries).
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
    ap.add_argument("--meta-out", default="")
    ap.add_argument("--blend-m", type=float, default=1.25)
    ap.add_argument("--max-displace-m", type=float, default=0.08)
    ap.add_argument("--max-turn-deg", type=float, default=8.0)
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
    from mathutils import Quaternion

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


def main(argv=None):
    args = _parse(argv)
    import bpy

    from lbmca.synth.house_tour_layout import (
        chaikin_smooth_polyline,
        smoothed_look_targets,
    )

    blend = Path(args.blend)
    out_blend = Path(args.out_blend)
    layout_path = Path(args.layout_json)
    frame_start, frame_end = int(args.frames[0]), int(args.frames[1])
    layout = json.loads(layout_path.read_text())
    segments = list(layout.get("camera_segments") or [])
    path_length = float(layout.get("path_length_m") or 0.0)
    duration = max(1e-3, (frame_end - frame_start + 1) / 24.0)

    bpy.ops.wm.open_mainfile(filepath=str(blend))
    cams = [o for o in bpy.data.objects if o.type == "CAMERA"]
    if not cams:
        raise SystemExit("no camera in blend")
    cam = next((c for c in cams if c.name == "Camera"), cams[0])
    scene = bpy.context.scene
    scene.frame_start = frame_start
    scene.frame_end = frame_end

    # Sample existing locations.
    raw_locs = []
    for f in range(frame_start, frame_end + 1):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        loc = cam.matrix_world.translation
        raw_locs.append((float(loc.x), float(loc.y), float(loc.z)))

    locs = chaikin_smooth_polyline(
        raw_locs,
        iterations=1,
        max_displace_m=float(args.max_displace_m),
    )

    # Cumulative distance along the (smoothed) camera path.
    cum = [0.0]
    for i in range(1, len(locs)):
        ax, ay, az = locs[i - 1]
        bx, by, bz = locs[i]
        cum.append(cum[-1] + math.sqrt((bx - ax) ** 2 + (by - ay) ** 2 + (bz - az) ** 2))
    baked_len = cum[-1] if cum else 0.0

    progress_m = []
    for i in range(len(cum)):
        if baked_len > 1e-6 and path_length > 1e-6:
            progress_m.append((cum[i] / baked_len) * path_length)
        else:
            progress_m.append(cum[i])

    looks = smoothed_look_targets(segments, progress_m, blend_m=float(args.blend_m))
    if len(looks) != len(locs):
        # Fallback: ahead-along-path.
        looks = []
        for i in range(len(locs)):
            j = min(len(locs) - 1, i + max(1, len(locs) // 48))
            looks.append(tuple(locs[j]))

    # Clear location + rotation keys; rewrite both for continuous motion.
    if cam.animation_data and cam.animation_data.action:
        action = cam.animation_data.action
        for fc in list(action.fcurves):
            if fc.data_path in {
                "location",
                "rotation_euler",
                "rotation_quaternion",
            }:
                action.fcurves.remove(fc)

    cam.rotation_mode = "QUATERNION"
    n_orbit = 0
    n_transit = 0
    max_delta_deg = 0.0
    prev_look = None
    prev_eye = None
    prev_quat = None

    for i, f in enumerate(range(frame_start, frame_end + 1)):
        scene.frame_set(f)
        eye = locs[i]
        look = looks[i]
        kind = "transit"
        progress = progress_m[i]
        for seg in segments:
            lo = float(seg.get("path_start_m") or 0.0)
            hi = float(seg.get("path_end_m") or lo)
            if progress <= hi + 1e-6:
                kind = str(seg.get("kind") or "transit")
                break

        desired = _look_quat(eye, look)
        if desired is None:
            # Degenerate look; hold previous orientation.
            if prev_quat is None:
                continue
            quat = prev_quat.copy()
        else:
            quat = _slerp_clamped(prev_quat, desired, max_turn_deg=float(args.max_turn_deg))
        cam.location = eye
        cam.rotation_quaternion = quat
        cam.keyframe_insert(data_path="location", frame=f)
        cam.keyframe_insert(data_path="rotation_quaternion", frame=f)

        if prev_quat is not None:
            # Measure actual applied turn.
            dot = max(-1.0, min(1.0, abs(float(prev_quat.normalized().dot(quat.normalized())))))
            max_delta_deg = max(max_delta_deg, math.degrees(2.0 * math.acos(dot)))
        prev_quat = quat.copy()
        prev_eye, prev_look = eye, look

        if kind == "orbit":
            n_orbit += 1
        else:
            n_transit += 1

    # Force LINEAR interpolation on rewritten curves.
    if cam.animation_data and cam.animation_data.action:
        for fc in cam.animation_data.action.fcurves:
            if fc.data_path in {"location", "rotation_quaternion"}:
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"

    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    meta = {
        "ok": True,
        "blend_in": str(blend),
        "blend_out": str(out_blend),
        "n_frames": frame_end - frame_start + 1,
        "path_length_layout_m": path_length,
        "path_length_baked_m": round(baked_len, 4),
        "duration_sec_assumed": round(duration, 4),
        "n_orbit_frames": n_orbit,
        "n_transit_frames": n_transit,
        "n_segments": len(segments),
        "look_blend_m": float(args.blend_m),
        "max_displace_m": float(args.max_displace_m),
        "max_turn_deg": float(args.max_turn_deg),
        "max_look_delta_deg": round(max_delta_deg, 3),
    }
    if args.meta_out:
        Path(args.meta_out).write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
