"""Cheap Inf1 room + Mixamo actor with FULL Mixamo Walking motion.

  blender -b -P blender_mixamo_inf1.py -- \\
    --out /path --blend scene.blend --character Remy.fbx --anim Walking.fbx \\
    --frames 16 --res 640 --samples 64 --n-cams 1
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def _parse_args(argv=None):
    if argv is None:
        argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--blend", required=True)
    ap.add_argument("--character", required=True)
    ap.add_argument("--anim", required=True)
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--res", type=int, default=640)
    ap.add_argument("--samples", type=int, default=80)
    ap.add_argument("--n-cams", type=int, default=1)
    ap.add_argument("--cam-radius", type=float, default=3.6)
    ap.add_argument("--target-height", type=float, default=1.72)
    ap.add_argument("--engine", default="CYCLES")
    ap.add_argument("--denoise", action="store_true", default=True)
    ap.add_argument("--no-denoise", action="store_false", dest="denoise")
    return ap.parse_args(argv)


def _look_at_c2w(eye, look):
    import numpy as np

    eye = np.asarray(eye, dtype=np.float64)
    look = np.asarray(look, dtype=np.float64)
    fwd = look - eye
    n = float(np.linalg.norm(fwd))
    fwd = fwd / n if n > 1e-8 else np.array([0.0, 1.0, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up)
    rn = float(np.linalg.norm(right))
    right = right / rn if rn > 1e-6 else np.array([1.0, 0.0, 0.0])
    up = np.cross(right, fwd)
    c2w = np.eye(4)
    c2w[:3, 0] = right
    c2w[:3, 1] = up
    c2w[:3, 2] = -fwd
    c2w[:3, 3] = eye
    return c2w


def _room_from_scene():
    import numpy as np
    from mathutils import Vector
    import bpy

    pts = []
    for o in bpy.data.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        name = o.name.lower()
        if any(k in name for k in ("camera", "light", "mixamo", "human_")):
            continue
        try:
            for c in o.bound_box:
                v = o.matrix_world @ Vector(c)
                pts.append([v.x, v.y, v.z])
        except Exception:
            continue
    if len(pts) < 8:
        return {"W": 10.0, "D": 10.0, "H": 3.0, "cx": 5.0, "cy": 5.0, "z0": 0.0}
    arr = np.asarray(pts, dtype=np.float64)
    z_lo = float(np.percentile(arr[:, 2], 5))
    near = arr[arr[:, 2] < z_lo + 1.6]
    if len(near) < 8:
        near = arr
    x0, y0 = np.percentile(near[:, :2], 10, axis=0)
    x1, y1 = np.percentile(near[:, :2], 90, axis=0)
    z0 = float(np.percentile(near[:, 2], 5))
    return {
        "W": float(x1 - x0),
        "D": float(y1 - y0),
        "H": 3.0,
        "cx": float(0.5 * (x0 + x1)),
        "cy": float(0.5 * (y0 + y1)),
        "z0": z0,
        "mins": [float(x0), float(y0), z0],
        "maxs": [float(x1), float(y1), z0 + 3.0],
    }


def _inject_lights(room):
    import bpy

    world = bpy.context.scene.world or bpy.data.worlds.new("LBWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.55, 0.60, 0.68, 1.0)
    bg.inputs["Strength"].default_value = 1.2
    nt.links.new(bg.outputs[0], out.inputs["Surface"])
    for i, (dx, dy, e) in enumerate(
        ((0.0, 0.0, 180.0), (2.2, -1.5, 90.0), (-2.0, 1.8, 70.0))
    ):
        bpy.ops.object.light_add(
            type="AREA",
            location=(room["cx"] + dx, room["cy"] + dy, room["z0"] + 2.55),
        )
        lamp = bpy.context.active_object
        lamp.name = f"LB_fill_{i}"
        lamp.data.energy = float(e)
        lamp.data.size = 3.2 if i == 0 else 1.8
        lamp.data.color = (1.0, 0.97, 0.92)


def main():
    import bpy
    import numpy as np
    from mathutils import Matrix

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from lbmca.synth.mixamo_actor import import_mixamo_actor, seat_feet, find_hips, mesh_world_pts

    args = _parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=str(args.blend))
    for o in list(bpy.data.objects):
        if o.type == "CAMERA":
            bpy.data.objects.remove(o, do_unlink=True)

    room = _room_from_scene()
    _inject_lights(room)
    print(f"[blend] room={room}", flush=True)

    # Open floor placement (away from typical desk clusters).
    import numpy as np

    cx = float(room["cx"]) + 2.2
    cy = float(room["cy"]) + 2.5
    if "mins" in room:
        cx = float(np.clip(cx, room["mins"][0] + 2.0, room["maxs"][0] - 2.0))
        cy = float(np.clip(cy, room["mins"][1] + 2.0, room["maxs"][1] - 2.0))

    arm, meshes, scale, action = import_mixamo_actor(
        Path(args.character),
        Path(args.anim),
        float(args.target_height),
        place_xy=(cx, cy),
        floor_z=float(room["z0"]),
    )

    f0 = int(action.frame_range[0])
    f1 = int(action.frame_range[1])
    span = max(1, f1 - f0)

    scene = bpy.context.scene
    look = np.array([cx, cy, float(room["z0"]) + 1.15], dtype=np.float64)
    print(f"[mixamo] look_fixed -> ({look[0]:.2f},{look[1]:.2f},{look[2]:.2f})", flush=True)

    poses = {}
    for c in range(max(1, args.n_cams)):
        traj = []
        phase = 2.0 * math.pi * c / max(args.n_cams, 1)
        for t in range(args.frames):
            ang = phase + 0.55 * (t / max(args.frames - 1, 1))
            eye = np.array(
                [
                    look[0] + args.cam_radius * math.cos(ang),
                    look[1] + args.cam_radius * math.sin(ang),
                    room["z0"] + 1.55,
                ],
                dtype=np.float64,
            )
            if "mins" in room:
                eye[0] = float(np.clip(eye[0], room["mins"][0] + 0.8, room["maxs"][0] - 0.8))
                eye[1] = float(np.clip(eye[1], room["mins"][1] + 0.8, room["maxs"][1] - 0.8))
            traj.append(_look_at_c2w(eye, look))
        poses[f"cam{c+1:02d}"] = np.stack(traj, axis=0)

    (out / "poses_c2w.json").write_text(json.dumps({k: v.tolist() for k, v in poses.items()}))

    scene.render.engine = "CYCLES" if args.engine == "CYCLES" else "BLENDER_EEVEE"
    try:
        scene.view_settings.view_transform = "Filmic"
        scene.view_settings.look = "Medium High Contrast"
        scene.view_settings.exposure = 0.85
    except Exception:
        pass
    if args.engine == "CYCLES":
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            prefs.compute_device_type = "CUDA"
            prefs.get_devices()
            for d in prefs.devices:
                d.use = d.type in {"CUDA", "OPTIX"}
            scene.cycles.device = "GPU"
        except Exception as e:
            print(f"[warn] GPU: {e}", flush=True)
            scene.cycles.device = "CPU"
        scene.cycles.samples = int(args.samples)
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.02
        if args.denoise:
            scene.cycles.use_denoising = True
            try:
                scene.cycles.denoiser = "OPTIX"
            except Exception:
                try:
                    scene.cycles.denoiser = "OPENIMAGEDENOISE"
                except Exception:
                    pass
    scene.render.resolution_x = int(args.res)
    scene.render.resolution_y = int(args.res)
    scene.render.image_settings.file_format = "PNG"

    cam_objs = {}
    for cam_id in sorted(poses.keys()):
        bpy.ops.object.camera_add()
        c = bpy.context.active_object
        c.name = cam_id
        c.data.lens = 35
        cam_objs[cam_id] = c
        (out / "frames" / cam_id).mkdir(parents=True, exist_ok=True)

    n_render = 0
    for t in range(args.frames):
        fr = f0 + int(round((t / max(args.frames - 1, 1)) * min(span, 60)))
        scene.frame_set(fr)
        for pb in arm.pose.bones:
            pb.location = (0.0, 0.0, 0.0)
            pb.scale = (1.0, 1.0, 1.0)
        # Re-seat feet every frame (walk bob / contact).
        seat_feet(arm, meshes, float(room["z0"]))
        for cam_id, cam_obj in cam_objs.items():
            cam_obj.matrix_world = Matrix(poses[cam_id][t].tolist())
            scene.camera = cam_obj
            rgb = out / "frames" / cam_id / f"{t:04d}.png"
            scene.render.filepath = str(rgb)
            bpy.ops.render.render(write_still=True)
            n_render += 1
            print(f"[render] {cam_id} frame {t}/{args.frames-1} anim={fr}", flush=True)

    meta = {
        "generator": "blender_mixamo_inf1",
        "character": str(args.character),
        "anim": str(args.anim),
        "blend": str(args.blend),
        "frames": args.frames,
        "res": args.res,
        "samples": args.samples,
        "n_cams": args.n_cams,
        "room": room,
        "action": action.name if action else None,
        "fbx_scale": scale,
        "anim_span": [f0, f1],
        "note": "full Mixamo motion (hips root muted only); per-frame foot seat",
    }
    (out / "render_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[done] rendered={n_render}", flush=True)


if __name__ == "__main__":
    main()
