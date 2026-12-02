"""Inf1 multi-room chain flythrough: append 2–3 Inf1 indoor blends + upright walk.

Run inside Blender:
  blender -b -P blender_inf1_chain.py -- \\
    --out /path --blends a.blend,b.blend,c.blend --humans /frames \\
    --frames 24 --res 640 --samples 80 --n-cams 1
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
    ap.add_argument("--blends", required=True, help="Comma-separated Inf1 scene.blend paths")
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--res", type=int, default=640)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--samples", type=int, default=80)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--n-cams", type=int, default=1)
    ap.add_argument("--humans", default="")
    ap.add_argument("--texture", default="")
    ap.add_argument("--human-color", default="0.85,0.55,0.40")
    ap.add_argument("--cam-radius", type=float, default=2.0)
    ap.add_argument("--gap", type=float, default=2.2, help="Corridor gap between rooms (m)")
    ap.add_argument("--engine", default="CYCLES", choices=["CYCLES", "EEVEE"])
    ap.add_argument("--gt", action="store_true", default=False)
    ap.add_argument("--denoise", action="store_true", default=True)
    ap.add_argument("--no-denoise", action="store_false", dest="denoise")
    return ap.parse_args(argv)


def _parse_rgb(s: str):
    parts = [float(x) for x in str(s).split(",")]
    if len(parts) != 3:
        return (0.85, 0.55, 0.40)
    return tuple(max(0.0, min(1.0, c)) for c in parts)


def _look_at_c2w(eye, look):
    import numpy as np

    eye = np.asarray(eye, dtype=np.float64)
    look = np.asarray(look, dtype=np.float64)
    forward = look - eye
    n = float(np.linalg.norm(forward))
    if n < 1e-8:
        forward = np.array([0.0, 1.0, 0.0])
    else:
        forward = forward / n
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, up)
    rn = float(np.linalg.norm(right))
    if rn < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right = right / rn
    up = np.cross(right, forward)
    c2w = np.eye(4)
    c2w[:3, 0] = right
    c2w[:3, 1] = up
    c2w[:3, 2] = -forward
    c2w[:3, 3] = eye
    return c2w


def _room_aabb_from_objects(objs):
    import numpy as np
    from mathutils import Vector

    pts = []
    for o in objs:
        if o.type != "MESH" or o.hide_render:
            continue
        name = o.name.lower()
        if any(k in name for k in ("camera", "light", "human_", "lb_")):
            continue
        try:
            for c in o.bound_box:
                v = o.matrix_world @ Vector(c)
                pts.append([v.x, v.y, v.z])
        except Exception:
            continue
    if len(pts) < 4:
        return {
            "W": 8.0,
            "D": 8.0,
            "H": 3.0,
            "cx": 4.0,
            "cy": 4.0,
            "z0": 0.0,
            "mins": [0.0, 0.0, 0.0],
            "maxs": [8.0, 8.0, 3.0],
        }
    arr = np.asarray(pts, dtype=np.float64)
    # Robust indoor percentiles near floor
    z_lo = float(np.percentile(arr[:, 2], 5))
    near = arr[arr[:, 2] < z_lo + 1.5]
    if len(near) < 8:
        near = arr
    x0, y0 = np.percentile(near[:, :2], 8, axis=0)
    x1, y1 = np.percentile(near[:, :2], 92, axis=0)
    z0 = float(np.percentile(near[:, 2], 5))
    z1 = float(np.percentile(arr[:, 2], 95))
    return {
        "W": float(x1 - x0),
        "D": float(y1 - y0),
        "H": float(max(2.5, z1 - z0)),
        "cx": float(0.5 * (x0 + x1)),
        "cy": float(0.5 * (y0 + y1)),
        "z0": z0,
        "mins": [float(x0), float(y0), z0],
        "maxs": [float(x1), float(y1), float(z1)],
    }


def _strip_cameras_and_rename(prefix: str):
    import bpy

    kept = []
    for o in list(bpy.data.objects):
        if o.type == "CAMERA":
            bpy.data.objects.remove(o, do_unlink=True)
            continue
        # Avoid name collisions across appends
        if not o.name.startswith(prefix):
            o.name = f"{prefix}{o.name}"
        kept.append(o)
    return kept


def _append_blend(path: Path, prefix: str, x_offset: float):
    import bpy

    before = set(bpy.data.objects)
    with bpy.data.libraries.load(str(path), link=False) as (data_from, data_to):
        data_to.objects = list(data_from.objects)
    linked = []
    for obj in data_to.objects:
        if obj is None or obj.type == "CAMERA":
            continue
        try:
            bpy.context.scene.collection.objects.link(obj)
        except RuntimeError:
            pass  # already linked
        if not obj.name.startswith(prefix):
            obj.name = f"{prefix}{obj.name}"
        # World-space shift (Inf1 objects often have parents / non-identity bases).
        mw = obj.matrix_world.copy()
        mw.translation.x += float(x_offset)
        obj.matrix_world = mw
        linked.append(obj)
    for o in list(bpy.data.objects):
        if o in before or o in linked or o.type == "CAMERA":
            continue
        if not o.name.startswith(prefix):
            o.name = f"{prefix}{o.name}"
        mw = o.matrix_world.copy()
        mw.translation.x += float(x_offset)
        o.matrix_world = mw
        linked.append(o)
    bpy.context.view_layer.update()
    return linked


def _add_corridor(room_a: dict, room_b: dict, gap: float):
    """Floor strip + side walls between adjacent room AABBs."""
    import bpy

    x0 = float(room_a["maxs"][0])
    x1 = float(room_b["mins"][0])
    if x1 <= x0 + 0.05:
        return
    y0 = max(float(room_a["mins"][1]), float(room_b["mins"][1])) + 0.4
    y1 = min(float(room_a["maxs"][1]), float(room_b["maxs"][1])) - 0.4
    if y1 - y0 < 1.2:
        cy = 0.5 * (float(room_a["cy"]) + float(room_b["cy"]))
        y0, y1 = cy - 0.9, cy + 0.9
    z0 = 0.5 * (float(room_a["z0"]) + float(room_b["z0"]))
    W = x1 - x0
    D = y1 - y0
    # Floor
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.5 * (x0 + x1), 0.5 * (y0 + y1), z0 - 0.05))
    floor = bpy.context.active_object
    floor.name = "LB_corridor_floor"
    floor.scale = (W, D, 0.1)
    # Side walls
    for yi, name in ((y0 - 0.08, "LB_corridor_wall_s"), (y1 + 0.08, "LB_corridor_wall_n")):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.5 * (x0 + x1), yi, z0 + 1.2))
        w = bpy.context.active_object
        w.name = name
        w.scale = (W, 0.16, 2.4)
    print(f"[corridor] x=[{x0:.2f},{x1:.2f}] y=[{y0:.2f},{y1:.2f}] gap={gap}", flush=True)


def _inject_fill(rooms: list):
    import bpy

    # Soft world
    world = bpy.context.scene.world
    if world is None:
        world = bpy.data.worlds.new("LBChainWorld")
        bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.08, 0.09, 0.11, 1.0)
    bg.inputs["Strength"].default_value = 0.35
    nt.links.new(bg.outputs[0], out.inputs["Surface"])

    for i, r in enumerate(rooms):
        cx, cy, z0 = float(r["cx"]), float(r["cy"]), float(r["z0"])
        H = float(r["H"])
        bpy.ops.object.light_add(type="AREA", location=(cx, cy, z0 + min(H - 0.2, 2.7)))
        lamp = bpy.context.active_object
        lamp.name = f"LB_ceil_{i}"
        lamp.data.energy = 45.0
        lamp.data.size = 2.5
        lamp.data.color = (1.0, 0.97, 0.92)


def _import_upright_humans(humans_dir: str, num_frames: int, path_xy, z0: float, color, texture: str):
    """Import Z-up OBJs with FIXED frame-0 offset; never AABB-rotate."""
    import bpy
    import numpy as np
    from mathutils import Vector

    # Reuse textured BSDF helper from lb_render if available
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    try:
        from lbmca.synth.blender_lb_render import _human_textured_bsdf
    except Exception:
        _human_textured_bsdf = None

    hdir = Path(humans_dir)
    if _human_textured_bsdf is not None:
        mat = _human_textured_bsdf("human_mat", Path(texture) if texture else None, color)
    else:
        mat = bpy.data.materials.new("human_mat")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (*color, 1.0)

    fixed_scale = None
    n_ok = 0
    for t in range(num_frames):
        p = hdir / f"frame_{t:04d}.obj"
        if not p.exists():
            continue
        before = set(bpy.data.objects)
        try:
            bpy.ops.wm.obj_import(filepath=str(p), forward_axis="Y", up_axis="Z")
        except TypeError:
            bpy.ops.wm.obj_import(filepath=str(p))
        new_objs = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
        if not new_objs:
            continue
        imported = new_objs[0]
        for extra in new_objs[1:]:
            bpy.data.objects.remove(extra, do_unlink=True)
        imported.name = f"human_{t:04d}"
        bpy.context.view_layer.objects.active = imported
        imported.select_set(True)
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        coords = np.array([[v.co.x, v.co.y, v.co.z] for v in imported.data.vertices], dtype=np.float64)
        mins, maxs = coords.min(0), coords.max(0)
        size = np.maximum(maxs - mins, 1e-6)
        # CRITICAL: never AABB-rotate — that caused mid-clip 90° flips.
        if fixed_scale is None:
            fixed_scale = 1.70 / max(float(size[2]), 1e-6)
        imported.scale = (fixed_scale, fixed_scale, fixed_scale)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        coords = np.array([[v.co.x, v.co.y, v.co.z] for v in imported.data.vertices], dtype=np.float64)
        mins, maxs = coords.min(0), coords.max(0)
        cur_xy = 0.5 * (mins[:2] + maxs[:2])
        tx, ty = path_xy[min(t, len(path_xy) - 1)]
        shift = Vector(
            (
                float(tx) - float(cur_xy[0]),
                float(ty) - float(cur_xy[1]),
                float(z0) - float(mins[2]),
            )
        )
        for v in imported.data.vertices:
            v.co += shift
        imported.data.update()
        if imported.data.materials:
            imported.data.materials[0] = mat
        else:
            imported.data.materials.append(mat)
        imported.pass_index = 1
        imported.hide_render = True
        imported.hide_viewport = True
        n_ok += 1
        if t == 0 or t == num_frames - 1:
            print(
                f"[human] {imported.name} at ({tx:.2f},{ty:.2f}) z0={z0:.2f} "
                f"h={float(maxs[2]-mins[2])*fixed_scale:.2f}",
                flush=True,
            )
    print(f"[human] imported {n_ok}/{num_frames} upright walk along path", flush=True)
    return n_ok


def _human_centroid(t: int):
    import bpy
    import numpy as np

    obj = bpy.data.objects.get(f"human_{t:04d}")
    if obj is None:
        return None
    pts = [obj.matrix_world @ v.co for v in obj.data.vertices]
    if not pts:
        return None
    return np.mean([[p.x, p.y, p.z] for p in pts], axis=0)


def _set_human_frame(t: int):
    import bpy

    target = f"human_{t:04d}"
    for o in bpy.data.objects:
        if not o.name.startswith("human_"):
            continue
        show = o.name == target
        o.hide_render = not show
        o.hide_viewport = not show
        o.hide_set(not show)


def _build_path(rooms: list, num_frames: int):
    import numpy as np

    # Waypoints: enter r0 → centers → exit last
    wps = []
    for i, r in enumerate(rooms):
        cx, cy, z0 = float(r["cx"]), float(r["cy"]), float(r["z0"])
        if i == 0:
            wps.append([cx - 0.3 * float(r["W"]), cy, z0 + 1.0])
        wps.append([cx, cy, z0 + 1.0])
        if i == len(rooms) - 1:
            wps.append([cx + 0.25 * float(r["W"]), cy, z0 + 1.0])
    wps = np.asarray(wps, dtype=np.float64)
    # Densify linearly
    segs = []
    for i in range(len(wps) - 1):
        segs.append((wps[i], wps[i + 1]))
    total = float(sum(np.linalg.norm(b - a) for a, b in segs))
    path = []
    for t in range(num_frames):
        u = t / max(num_frames - 1, 1)
        dist = u * total
        acc = 0.0
        pt = wps[-1]
        for a, b in segs:
            L = float(np.linalg.norm(b - a))
            if acc + L >= dist or (a is segs[-1][0] and b is segs[-1][1]):
                f = 0.0 if L < 1e-6 else (dist - acc) / L
                f = min(1.0, max(0.0, f))
                pt = (1 - f) * a + f * b
                break
            acc += L
        path.append(pt)
    return path


def _build_poses(num_frames, path, n_cams, cam_radius):
    import numpy as np

    poses = {}
    path = [np.asarray(p, dtype=np.float64) for p in path]
    for c in range(max(1, n_cams)):
        traj = []
        phase = (2.0 * math.pi * c) / max(n_cams, 1)
        side = 1.0 if c % 2 == 0 else -1.0
        for t in range(num_frames):
            tgt = path[t].copy()
            # Camera slightly behind along path tangent
            if t < num_frames - 1:
                tang = path[t + 1] - path[t]
            else:
                tang = path[t] - path[t - 1]
            tn = float(np.linalg.norm(tang[:2]))
            if tn < 1e-6:
                tang = np.array([1.0, 0.0, 0.0])
            else:
                tang = tang / max(tn, 1e-6)
            right = np.array([-tang[1], tang[0], 0.0]) * side
            eye = tgt.copy()
            eye[:2] -= tang[:2] * cam_radius
            eye[:2] += right[:2] * (0.35 * cam_radius)
            eye[2] = tgt[2] + 0.35 + 0.08 * math.sin(phase + t * 0.2)
            traj.append(_look_at_c2w(eye, tgt))
        poses[f"cam{c+1:02d}"] = np.stack(traj, axis=0)
    return poses


def main():
    import bpy
    import numpy as np

    args = _parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    blend_paths = [Path(p.strip()) for p in args.blends.split(",") if p.strip()]
    if len(blend_paths) < 2:
        raise SystemExit("Need at least 2 Inf1 blends for a multi-room chain")

    # 1) Open first blend
    bpy.ops.wm.open_mainfile(filepath=str(blend_paths[0]))
    objs0 = _strip_cameras_and_rename("r0_")
    rooms = [_room_aabb_from_objects(objs0)]
    rooms[0]["blend"] = str(blend_paths[0])
    print(f"[chain] room0 {rooms[0]}", flush=True)

    # 2) Append subsequent rooms to the +X side with a corridor gap
    cursor_x = float(rooms[0]["maxs"][0]) + float(args.gap)
    for i, bp in enumerate(blend_paths[1:], start=1):
        # Probe native width by loading into temp? Approximate from prior room width.
        # Append then measure.
        # Append at x=0, measure native AABB, then world-shift so mins[0]==cursor_x
        # and floors / Y-centers align with room0.
        linked = _append_blend(bp, f"r{i}_", 0.0)
        aabb0 = _room_aabb_from_objects(linked)
        shift_x = cursor_x - float(aabb0["mins"][0])
        shift_y = float(rooms[0]["cy"]) - float(aabb0["cy"])
        shift_z = float(rooms[0]["z0"]) - float(aabb0["z0"])
        for o in linked:
            mw = o.matrix_world.copy()
            mw.translation.x += float(shift_x)
            mw.translation.y += float(shift_y)
            mw.translation.z += float(shift_z)
            o.matrix_world = mw
        bpy.context.view_layer.update()
        aabb = _room_aabb_from_objects(linked)
        aabb["blend"] = str(bp)
        rooms.append(aabb)
        if float(aabb["mins"][0]) < float(rooms[i - 1]["maxs"][0]) - 0.5:
            print(
                f"[chain] WARN room{i} still overlapping prev after shift_x={shift_x:.2f}",
                flush=True,
            )
        _add_corridor(rooms[i - 1], rooms[i], args.gap)
        cursor_x = float(aabb["maxs"][0]) + float(args.gap)
        print(
            f"[chain] room{i} dxyz=({shift_x:.2f},{shift_y:.2f},{shift_z:.2f}) {aabb}",
            flush=True,
        )

    _inject_fill(rooms)
    path = _build_path(rooms, args.frames)
    z0 = float(np.mean([r["z0"] for r in rooms]))

    n_humans = 0
    if args.humans:
        n_humans = _import_upright_humans(
            args.humans,
            args.frames,
            [(p[0], p[1]) for p in path],
            z0,
            _parse_rgb(args.human_color),
            args.texture,
        )

    # Look targets = human centroids if present else path
    look = []
    for t in range(args.frames):
        c = _human_centroid(t) if n_humans else None
        if c is None:
            look.append(path[t])
        else:
            c = c.copy()
            c[2] = max(c[2], z0 + 0.95)
            look.append(c)

    poses = _build_poses(args.frames, look, args.n_cams, args.cam_radius)
    (out / "poses_c2w.json").write_text(json.dumps({k: v.tolist() for k, v in poses.items()}))
    (out / "rooms.json").write_text(json.dumps(rooms, indent=2))
    (out / "path.json").write_text(json.dumps([p.tolist() for p in path], indent=2))

    scene = bpy.context.scene
    scene.render.engine = "CYCLES" if args.engine == "CYCLES" else "BLENDER_EEVEE"
    try:
        scene.view_settings.view_transform = "Filmic"
        scene.view_settings.look = "Medium High Contrast"
        scene.view_settings.exposure = 0.2
    except Exception:
        pass
    if args.engine == "CYCLES":
        try:
            from lbmca.synth.blender_lb_render import _ensure_cycles_gpu

            _ensure_cycles_gpu()
        except Exception as e:
            print(f"[warn] GPU setup: {e}", flush=True)
            scene.cycles.device = "CPU"
        scene.cycles.samples = int(args.samples)
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.02
        scene.cycles.adaptive_min_samples = max(16, int(args.samples) // 8)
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
    scene.render.fps = int(args.fps)
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False

    cam_objs = {}
    for cam_id in sorted(poses.keys()):
        bpy.ops.object.camera_add()
        c = bpy.context.active_object
        c.name = cam_id
        c.data.lens = 35
        c.data.sensor_width = 36.0
        cam_objs[cam_id] = c
        (out / "frames" / cam_id).mkdir(parents=True, exist_ok=True)

    n_render = 0
    for t in range(args.frames):
        scene.frame_set(t + 1)
        if n_humans:
            _set_human_frame(t)
        for cam_id, cam_obj in cam_objs.items():
            rgb = out / "frames" / cam_id / f"{t:04d}.png"
            # set camera
            c2w = poses[cam_id][t]
            import numpy as np
            from mathutils import Matrix

            cam_obj.matrix_world = Matrix(c2w.tolist())
            scene.camera = cam_obj
            scene.render.filepath = str(rgb)
            bpy.ops.render.render(write_still=True)
            n_render += 1
            print(f"[render] {cam_id} frame {t}/{args.frames-1}", flush=True)

    meta = {
        "generator": "blender_inf1_chain",
        "frames": args.frames,
        "res": args.res,
        "samples": args.samples,
        "n_cams": args.n_cams,
        "n_rooms": len(rooms),
        "n_humans": n_humans,
        "blends": [str(p) for p in blend_paths],
        "rooms": rooms,
    }
    (out / "render_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[done] rendered={n_render} rooms={len(rooms)}", flush=True)


if __name__ == "__main__":
    main()
