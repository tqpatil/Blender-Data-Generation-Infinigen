"""Re-keyframe house-tour camera rotations for inward room orbits.

Keeps existing camera locations (Inf2 RRT path) and rewrites rotation so orbit
segments look at room centers while transit segments look ahead along the path.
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
    return ap.parse_args(argv)


def _look_rotation(cam_xyz, target_xyz):
    from mathutils import Matrix, Vector

    eye = Vector((float(cam_xyz[0]), float(cam_xyz[1]), float(cam_xyz[2])))
    tgt = Vector((float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])))
    direction = tgt - eye
    if direction.length < 1e-8:
        return None
    # Blender camera looks down local -Z.
    rot = direction.to_track_quat("-Z", "Y")
    return rot.to_euler("XYZ")


def main(argv=None):
    args = _parse(argv)
    import bpy
    from mathutils import Vector

    blend = Path(args.blend)
    out_blend = Path(args.out_blend)
    layout_path = Path(args.layout_json)
    frame_start, frame_end = int(args.frames[0]), int(args.frames[1])
    layout = json.loads(layout_path.read_text())
    segments = list(layout.get("camera_segments") or [])
    path_length = float(layout.get("path_length_m") or 0.0)
    duration = max(1e-3, (frame_end - frame_start + 1) / 24.0)
    # Prefer annotated length; fall back later from sampled path.

    bpy.ops.wm.open_mainfile(filepath=str(blend))
    cams = [o for o in bpy.data.objects if o.type == "CAMERA"]
    if not cams:
        raise SystemExit("no camera in blend")
    cam = next((c for c in cams if c.name == "Camera"), cams[0])
    scene = bpy.context.scene
    scene.frame_start = frame_start
    scene.frame_end = frame_end

    # Sample existing locations.
    locs = []
    for f in range(frame_start, frame_end + 1):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        loc = cam.matrix_world.translation
        locs.append((float(loc.x), float(loc.y), float(loc.z)))

    # Cumulative distance along the baked camera path.
    cum = [0.0]
    for i in range(1, len(locs)):
        ax, ay, az = locs[i - 1]
        bx, by, bz = locs[i]
        cum.append(cum[-1] + math.sqrt((bx - ax) ** 2 + (by - ay) ** 2 + (bz - az) ** 2))
    baked_len = cum[-1] if cum else 0.0
    use_len = path_length if path_length > 1e-3 else baked_len

    # Clear rotation keys only; keep locations.
    if cam.animation_data and cam.animation_data.action:
        action = cam.animation_data.action
        for fc in list(action.fcurves):
            if fc.data_path in {"rotation_euler", "rotation_quaternion"}:
                action.fcurves.remove(fc)

    cam.rotation_mode = "XYZ"
    n_orbit = 0
    n_transit = 0
    for i, f in enumerate(range(frame_start, frame_end + 1)):
        scene.frame_set(f)
        progress = cum[i]
        # If layout path length differs from baked, scale progress into layout meters.
        if baked_len > 1e-6 and path_length > 1e-6:
            progress = (cum[i] / baked_len) * path_length

        look = None
        kind = "transit"
        if segments:
            from lbmca.synth.house_tour_layout import look_target_for_progress

            look = look_target_for_progress(segments, progress)
            # Classify for stats.
            for seg in segments:
                lo = float(seg.get("path_start_m") or 0.0)
                hi = float(seg.get("path_end_m") or lo)
                if progress <= hi + 1e-6:
                    kind = str(seg.get("kind") or "transit")
                    break
        if look is None:
            # Look ahead along path.
            j = min(len(locs) - 1, i + max(1, len(locs) // 48))
            look = locs[j]
        euler = _look_rotation(locs[i], look)
        if euler is None:
            continue
        cam.rotation_euler = euler
        cam.keyframe_insert(data_path="rotation_euler", frame=f)
        if kind == "orbit":
            n_orbit += 1
        else:
            n_transit += 1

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
    }
    if args.meta_out:
        Path(args.meta_out).write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
