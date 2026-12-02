#!/usr/bin/env python3
"""Measure Mixamo locomotion root speed from hips XY travel.

Run inside Blender (local or Modal):

  blender -b -P tools/measure_mixamo_root_motion.py -- \\
    --fbx models/mixamo/realistic/Walking.fbx --clip-id walking --write-catalog

Without Blender, prints catalog priors only:

  python tools/measure_mixamo_root_motion.py --list-priors
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _list_priors() -> None:
    from lbmca.synth.mixamo_catalog import list_clips, speed_sources

    print(json.dumps({"speed_sources": speed_sources(), "clips": [c.as_dict() for c in list_clips()]}, indent=2))


def _measure_fbx(fbx: Path, fps: float = 30.0) -> dict:
    import bpy
    from mathutils import Vector

    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(
        filepath=str(fbx),
        use_anim=True,
        ignore_leaf_bones=True,
        automatic_bone_orientation=False,
        global_scale=1.0,
    )
    arms = [o for o in bpy.data.objects if o not in before and o.type == "ARMATURE"]
    if not arms:
        raise RuntimeError(f"No armature in {fbx}")
    arm = arms[0]
    hips = None
    for n in ("mixamorig:Hips", "mixamorig_Hips", "mixamo:Hips", "Hips", "hips"):
        if n in arm.pose.bones:
            hips = arm.pose.bones[n]
            break
    if hips is None:
        for pb in arm.pose.bones:
            if "hips" in pb.name.lower():
                hips = pb
                break
    if hips is None:
        raise RuntimeError("No hips bone")

    scene = bpy.context.scene
    action = arm.animation_data.action if arm.animation_data else None
    if action is None:
        raise RuntimeError("No action on armature")
    f0 = int(round(action.frame_range[0]))
    f1 = int(round(action.frame_range[1]))
    if f1 <= f0:
        f1 = f0 + 1

    pts = []
    for f in range(f0, f1 + 1):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        mw = arm.matrix_world @ hips.matrix
        pts.append(Vector((mw.translation.x, mw.translation.y, mw.translation.z)))

    travel = 0.0
    for i in range(1, len(pts)):
        travel += (pts[i] - pts[i - 1]).xy.length
    # Net displacement (root-motion loops often return near start)
    net = (pts[-1] - pts[0]).xy.length
    duration_s = max(1e-6, (f1 - f0) / float(fps))
    # Prefer cumulative path length / duration for gait speed when net≈0 (in-place)
    speed_path = travel / duration_s
    speed_net = net / duration_s
    # If mostly in-place, path length is noise; treat as ~0 and use priors upstream
    is_inplace = net < 0.15 and travel < 0.35
    return {
        "fbx": str(fbx),
        "frames": f1 - f0 + 1,
        "duration_s": duration_s,
        "travel_m": travel,
        "net_m": net,
        "speed_path_mps": speed_path,
        "speed_net_mps": speed_net,
        "is_inplace": is_inplace,
        "recommended_speed_mps": 0.0 if is_inplace else max(speed_net, speed_path * 0.85),
    }


def main(argv: list[str] | None = None) -> int:
    # Blender passes args after "--"
    argv = list(sys.argv if argv is None else argv)
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = argv[1:]

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list-priors", action="store_true")
    ap.add_argument("--fbx", type=Path, default=None)
    ap.add_argument("--clip-id", type=str, default=None)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--write-catalog", action="store_true")
    ap.add_argument("--catalog", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.list_priors or args.fbx is None:
        _list_priors()
        if args.fbx is None:
            return 0

    try:
        import bpy  # noqa: F401
    except ImportError:
        print("Blender bpy unavailable — cannot measure; use --list-priors", file=sys.stderr)
        return 2

    result = _measure_fbx(Path(args.fbx), fps=float(args.fps))
    print(json.dumps(result, indent=2))
    if args.write_catalog and args.clip_id and result["recommended_speed_mps"] > 0.05:
        from lbmca.synth.mixamo_catalog import update_measured_speed

        path = update_measured_speed(
            args.clip_id,
            float(result["recommended_speed_mps"]),
            catalog_path=args.catalog,
        )
        print(json.dumps({"wrote_catalog": str(path), "clip_id": args.clip_id}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
