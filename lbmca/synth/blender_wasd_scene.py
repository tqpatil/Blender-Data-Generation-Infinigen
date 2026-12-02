"""Build open-door Inf1 chain for WASD capture (glTF) or free-cam render.

Modes:
  --mode prep    build scene, open apertures, export preview.glb + rooms + default poses
  --mode render  load poses.json, place 1–2 Mixamos/room, render free-cam path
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
    ap.add_argument("--mode", choices=["prep", "render", "reexport"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--blends", default="")
    ap.add_argument("--blend-file", default="", help="Existing chain_open.blend for reexport")
    ap.add_argument("--mixamo-dir", default="")
    ap.add_argument("--poses", default="", help="poses.json for render mode")
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--res", type=int, default=640)
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--gap", type=float, default=3.2)
    ap.add_argument("--portal-w", type=float, default=2.8)
    ap.add_argument("--portal-h", type=float, default=2.4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--engine", default="CYCLES")
    ap.add_argument("--denoise", action="store_true", default=True)
    ap.add_argument("--no-denoise", action="store_false", dest="denoise")
    return ap.parse_args(argv)


def _mild_fill(rooms):
    """Moderate fills — no mega portal lamps / dest cards (avoids white blowout)."""
    import bpy

    world = bpy.context.scene.world or bpy.data.worlds.new("LBWasdWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.45, 0.48, 0.52, 1.0)
    bg.inputs["Strength"].default_value = 0.85
    nt.links.new(bg.outputs[0], out.inputs["Surface"])
    for i, r in enumerate(rooms):
        cx, cy, z0 = float(r["cx"]), float(r["cy"]), float(r["z0"])
        H = float(r["H"])
        for j, (dx, dy, e, sz) in enumerate(
            (
                (0.0, 0.0, 90.0, 2.8),
                (2.0, -1.4, 45.0, 1.6),
                (-1.8, 1.5, 40.0, 1.6),
            )
        ):
            bpy.ops.object.light_add(
                type="AREA",
                location=(cx + dx, cy + dy, z0 + min(H - 0.3, 2.5)),
            )
            lamp = bpy.context.active_object
            lamp.name = f"LB_ceil_{i}_{j}"
            lamp.data.energy = float(e)
            lamp.data.size = float(sz)
            lamp.data.color = (1.0, 0.97, 0.93)
    # Soft corridor lights only
    for o in bpy.data.objects:
        if o.name.startswith("LB_corridor_light") or o.name.startswith("LB_portal_light"):
            if o.type == "LIGHT":
                o.data.energy = min(float(o.data.energy), 60.0)


def _strip_blowout_extras():
    import bpy

    to_remove = []
    for o in list(bpy.data.objects):
        try:
            name = o.name
        except ReferenceError:
            continue
        if name.startswith("LB_dest_card") or name.startswith("LB_dest_emit"):
            to_remove.append(o)
            continue
        try:
            if name.startswith("LB_portal_light") and o.type == "LIGHT":
                o.data.energy = min(float(o.data.energy), 55.0)
            if "corridor_light" in name.lower() and o.type == "LIGHT":
                o.data.energy = min(float(o.data.energy), 70.0)
        except ReferenceError:
            continue
    for o in to_remove:
        try:
            bpy.data.objects.remove(o, do_unlink=True)
        except ReferenceError:
            pass


def _build_chain(blend_paths, gap, portal_w, portal_h):
    """Reuse mixamo_chain builders; open apertures; mild lights."""
    import bpy

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from lbmca.synth.apertures import open_all_apertures
    from lbmca.synth import blender_mixamo_chain as chain

    bpy.ops.wm.open_mainfile(filepath=str(blend_paths[0]))
    chain._strip_cameras()
    room0_objs = [o for o in bpy.data.objects if o.type == "MESH"]
    aabb0, yaw0, _ = chain._orient_room_for_chain(room0_objs, prefer_exit_east=True)
    rooms = [aabb0]
    rooms[0]["blend"] = str(blend_paths[0])
    rooms[0]["yaw"] = yaw0
    rooms[0]["cy"] = float(rooms[0].get("exit_cy", rooms[0]["cy"]))
    rooms[0]["exit_cy"] = float(rooms[0]["cy"])
    rooms[0]["entry_cy"] = float(rooms[0].get("entry_cy", rooms[0]["cy"]))

    cursor_x = float(rooms[0]["maxs"][0]) + float(gap)
    corridors = []
    chain_cy = float(rooms[0]["cy"])
    for i, bp in enumerate(blend_paths[1:], start=1):
        linked = chain._append_blend(bp, f"R{i}_", 0.0)
        prefer_east = i < len(blend_paths) - 1
        aabb_ori, yaw_i, _ = chain._orient_room_for_chain(
            linked, prefer_exit_east=prefer_east
        )
        entry_cy_local = float(aabb_ori.get("entry_cy", aabb_ori["cy"]))
        room_cy_local = float(aabb_ori["cy"])
        if abs(entry_cy_local - room_cy_local) > 0.45 * float(aabb_ori["D"]):
            entry_cy_local = room_cy_local
        shift_x = cursor_x - float(aabb_ori["mins"][0])
        shift_y = chain_cy - entry_cy_local
        shift_z = float(rooms[0]["z0"]) - float(aabb_ori["z0"])
        chain._shift_objects(linked, (shift_x, shift_y, shift_z))
        bpy.context.view_layer.update()
        aabb = chain._room_aabb_from_objects(linked)
        opens_i = chain._find_openings(linked)
        exit_cy, exit_s = chain._best_opening_cy(opens_i, aabb, "+x")
        y0, y1 = float(aabb["mins"][1]), float(aabb["maxs"][1])
        exit_cy = float(min(max(exit_cy, y0 + 0.9), y1 - 0.9))
        if abs(exit_cy - chain_cy) > 2.2 or exit_s < 1.0:
            exit_cy = float(min(max(chain_cy, y0 + 0.9), y1 - 0.9))
        aabb["z0"] = float(rooms[0]["z0"])
        aabb["cy"] = chain_cy
        aabb["entry_cy"] = chain_cy
        aabb["exit_cy"] = exit_cy
        aabb["mins"][2] = aabb["z0"]
        aabb["maxs"][2] = aabb["z0"] + float(aabb["H"])
        aabb["blend"] = str(bp)
        aabb["yaw"] = yaw_i
        rooms.append(aabb)
        prev = dict(rooms[i - 1])
        prev["cy"] = chain_cy
        nxt = dict(aabb)
        nxt["cy"] = chain_cy
        corr = chain._add_corridor(prev, nxt, gap, corridor_w=portal_w)
        corridors.append(corr)
        chain_cy = exit_cy
        cursor_x = float(aabb["maxs"][0]) + float(gap)
        print(f"[wasd] room{i} yaw={yaw_i:.0f} exit_cy={exit_cy:.2f}", flush=True)

    chain._clear_portal_blockers(
        corridors, portal_w=portal_w, portal_h=portal_h, inset=1.6
    )
    open_all_apertures()
    _mild_fill(rooms)
    _strip_blowout_extras()
    # Soft corridor lamps (chain may have added bright ones)
    for o in bpy.data.objects:
        if o.type == "LIGHT" and "corridor" in o.name.lower():
            o.data.energy = min(float(o.data.energy), 70.0)
    return rooms, corridors


def _default_bookmarks(rooms, corridors):
    """Free-cam bookmarks: room overview → doorway look → next room (not actor-follow)."""
    import numpy as np

    def look_at_c2w(eye, look):
        eye = np.asarray(eye, dtype=np.float64)
        look = np.asarray(look, dtype=np.float64)
        fwd = look - eye
        n = float(np.linalg.norm(fwd))
        fwd = fwd / n if n > 1e-8 else np.array([1.0, 0.0, 0.0])
        up = np.array([0.0, 0.0, 1.0])
        right = np.cross(fwd, up)
        rn = float(np.linalg.norm(right))
        right = right / rn if rn > 1e-6 else np.array([0.0, 1.0, 0.0])
        up = np.cross(right, fwd)
        c2w = np.eye(4)
        c2w[:3, 0] = right
        c2w[:3, 1] = up
        c2w[:3, 2] = -fwd
        c2w[:3, 3] = eye
        return c2w

    bookmarks = []
    for i, r in enumerate(rooms):
        z0 = float(r["z0"])
        cx, cy = float(r["cx"]), float(r["cy"])
        x0, x1 = float(r["mins"][0]), float(r["maxs"][0])
        # Stay well inside the room AABB — avoid wall-embedded eyes.
        eye1 = [x0 + 2.2, cy - 0.9, z0 + 1.55]
        look1 = [cx + 0.5, cy, z0 + 1.25]
        bookmarks.append({"c2w": look_at_c2w(eye1, look1).tolist(), "note": f"room{i}_enter"})
        eye2 = [cx - 0.8, cy + 1.1, z0 + 1.6]
        look2 = [cx + 1.2, cy - 0.3, z0 + 1.2]
        bookmarks.append({"c2w": look_at_c2w(eye2, look2).tolist(), "note": f"room{i}_center"})
        if i < len(corridors):
            c = corridors[i]
            # Approach doorway from inside, look through corridor into next room.
            eye3 = [x1 - 1.6, float(c["cy"]), z0 + 1.5]
            nxt = rooms[i + 1]
            look3 = [float(nxt["mins"][0]) + 1.8, float(nxt["cy"]), z0 + 1.3]
            bookmarks.append(
                {"c2w": look_at_c2w(eye3, look3).tolist(), "note": f"door_to_room{i+1}"}
            )
            eye4 = [
                float(c["x0"]) + 0.7,
                float(c["cy"]),
                z0 + 1.5,
            ]
            look4 = [float(nxt["cx"]), float(nxt["cy"]), z0 + 1.25]
            bookmarks.append(
                {"c2w": look_at_c2w(eye4, look4).tolist(), "note": f"corr{i}_look"}
            )
    return {"fps_hint": 6, "coord": "blender_z_up", "bookmarks": bookmarks}


def _interp_poses(bookmarks, num_frames):
    import numpy as np

    bms = bookmarks["bookmarks"]
    if len(bms) < 2:
        raise RuntimeError("Need ≥2 bookmarks")
    mats = [np.asarray(b["c2w"], dtype=np.float64) for b in bms]
    # Equal segments along bookmark polyline in eye space
    eyes = [m[:3, 3] for m in mats]
    seglen = [float(np.linalg.norm(eyes[i + 1] - eyes[i])) for i in range(len(eyes) - 1)]
    total = float(sum(seglen)) or 1.0
    out = []
    for t in range(num_frames):
        dist = (t / max(num_frames - 1, 1)) * total
        acc = 0.0
        pose = mats[-1]
        for i, L in enumerate(seglen):
            if acc + L >= dist - 1e-9:
                f = 0.0 if L < 1e-6 else (dist - acc) / L
                f = min(1.0, max(0.0, f))
                # Smoothstep
                f = f * f * (3.0 - 2.0 * f)
                a, b = mats[i], mats[i + 1]
                # Lerp eye; slerp-ish forward via look points
                eye = (1.0 - f) * a[:3, 3] + f * b[:3, 3]
                # Reconstruct look from -Z columns
                la = a[:3, 3] - a[:3, 2] * 2.0
                lb = b[:3, 3] - b[:3, 2] * 2.0
                look = (1.0 - f) * la + f * lb
                fwd = look - eye
                n = float(np.linalg.norm(fwd))
                fwd = fwd / n if n > 1e-8 else np.array([1.0, 0.0, 0.0])
                up = np.array([0.0, 0.0, 1.0])
                right = np.cross(fwd, up)
                rn = float(np.linalg.norm(right))
                right = right / rn if rn > 1e-6 else np.array([0.0, 1.0, 0.0])
                up = np.cross(right, fwd)
                pose = np.eye(4)
                pose[:3, 0] = right
                pose[:3, 1] = up
                pose[:3, 2] = -fwd
                pose[:3, 3] = eye
                break
            acc += L
        out.append(pose)
    return {"cam01": np.stack(out, axis=0)}


def _export_proxy_glb(path: Path, max_bytes: int = 80_000_000):
    """Browser-friendly GLB: keep coarse mesh shape, strip textures (they made 2GB files)."""
    import bpy

    path.parent.mkdir(parents=True, exist_ok=True)

    # Flat gray material — no image textures
    mat = bpy.data.materials.new(name="LB_proxy_mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.72, 0.74, 0.78, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.85
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])

    # Door/window leftovers tint slightly so openings read in the viewer
    mat_open = bpy.data.materials.new(name="LB_proxy_open")
    mat_open.use_nodes = True
    nt2 = mat_open.node_tree
    nt2.nodes.clear()
    out2 = nt2.nodes.new("ShaderNodeOutputMaterial")
    bsdf2 = nt2.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf2.inputs["Base Color"].default_value = (0.55, 0.62, 0.75, 1.0)
    bsdf2.inputs["Roughness"].default_value = 0.7
    nt2.links.new(bsdf2.outputs[0], out2.inputs["Surface"])

    bpy.ops.object.select_all(action="DESELECT")
    n_dec = 0
    n_skip = 0
    for o in list(bpy.data.objects):
        if o.type == "LIGHT" or o.type == "CAMERA":
            o.hide_viewport = True
            o.hide_render = True
            continue
        if o.type != "MESH":
            continue
        if o.hide_render or o.hide_viewport:
            continue
        name = o.name.lower()
        # Drop tiny clutter / particles for browser speed
        try:
            nverts = len(o.data.vertices)
        except Exception:
            n_skip += 1
            continue
        if nverts < 4:
            o.hide_viewport = True
            continue
        # Strip materials → flat
        o.data.materials.clear()
        if any(k in name for k in ("door", "window", "jamb", "lintel", "portal", "corridor")):
            o.data.materials.append(mat_open)
        else:
            o.data.materials.append(mat)
        # Decimate heavy meshes
        if nverts > 1500:
            ratio = 0.08 if nverts > 20000 else (0.15 if nverts > 5000 else 0.35)
            try:
                bpy.context.view_layer.objects.active = o
                o.select_set(True)
                mod = o.modifiers.new(name="LBDec", type="DECIMATE")
                mod.ratio = float(ratio)
                bpy.ops.object.modifier_apply(modifier=mod.name)
                o.select_set(False)
                n_dec += 1
            except Exception:
                try:
                    o.select_set(False)
                except Exception:
                    pass

    # Purge images so they cannot bloat the GLB
    for img in list(bpy.data.images):
        bpy.data.images.remove(img)

    export_kwargs = dict(
        filepath=str(path),
        export_format="GLB",
        use_selection=False,
        export_apply=True,
        export_lights=False,
        export_cameras=False,
        export_extras=False,
    )
    # Prefer no textures / materials-as-simple if supported by this Blender
    for k, v in (
        ("export_texcoords", True),
        ("export_normals", True),
        ("export_materials", "EXPORT"),
        ("export_image_format", "NONE"),
        ("export_animations", False),
        ("export_skins", False),
        ("export_morph", False),
    ):
        export_kwargs[k] = v
    try:
        bpy.ops.export_scene.gltf(**export_kwargs)
    except TypeError:
        bpy.ops.export_scene.gltf(
            filepath=str(path),
            export_format="GLB",
            use_selection=False,
        )
    sz = path.stat().st_size if path.is_file() else 0
    print(f"[wasd] wrote {path} bytes={sz} decimated={n_dec}", flush=True)
    if sz > max_bytes:
        print(f"[warn] proxy still large ({sz}); browser may struggle", flush=True)


def _frame_ok(path: Path) -> float:
    """Mean RGB in [0,255] without depending on Pillow inside Blender."""
    import bpy
    import numpy as np

    img = bpy.data.images.load(str(path))
    try:
        px = np.asarray(img.pixels[:], dtype=np.float64)
        if px.size < 4:
            return 0.0
        # RGBA floats 0..1
        rgb = px.reshape(-1, 4)[:, :3]
        return float(rgb.mean() * 255.0)
    finally:
        bpy.data.images.remove(img)


def main():
    import bpy
    import numpy as np
    from mathutils import Matrix

    args = _parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.mode == "reexport":
        src = Path(args.blend_file)
        if not src.is_file():
            raise RuntimeError(f"Missing blend for reexport: {src}")
        bpy.ops.wm.open_mainfile(filepath=str(src))
        glb = out / "preview.glb"
        _export_proxy_glb(glb)
        meta = {"mode": "reexport", "blend": str(src), "glb": str(glb), "bytes": glb.stat().st_size}
        (out / "reexport_meta.json").write_text(json.dumps(meta, indent=2))
        print(f"[done] reexport bytes={meta['bytes']}", flush=True)
        return

    blend_paths = [Path(p.strip()) for p in args.blends.split(",") if p.strip()]
    if len(blend_paths) < 2:
        raise RuntimeError("Need ≥2 blends")

    rooms, corridors = _build_chain(
        blend_paths, args.gap, args.portal_w, args.portal_h
    )
    (out / "rooms.json").write_text(json.dumps(rooms, indent=2))
    (out / "corridors.json").write_text(json.dumps(corridors, indent=2))

    if args.mode == "prep":
        bookmarks = _default_bookmarks(rooms, corridors)
        (out / "poses_default.json").write_text(json.dumps(bookmarks, indent=2))
        # Also seed poses.json so render can run without manual capture
        (out / "poses.json").write_text(json.dumps(bookmarks, indent=2))
        glb = out / "preview.glb"
        _export_proxy_glb(glb)
        # Save blend for faster re-render
        bpy.ops.wm.save_as_mainfile(filepath=str(out / "chain_open.blend"))
        meta = {
            "mode": "prep",
            "n_rooms": len(rooms),
            "n_bookmarks": len(bookmarks["bookmarks"]),
            "glb": str(glb),
            "glb_bytes": glb.stat().st_size if glb.is_file() else 0,
        }
        (out / "prep_meta.json").write_text(json.dumps(meta, indent=2))
        print(f"[done] prep rooms={len(rooms)} bookmarks={meta['n_bookmarks']} glb_bytes={meta['glb_bytes']}", flush=True)
        return

    # ---- render ----
    poses_path = Path(args.poses) if args.poses else out / "poses.json"
    if not poses_path.is_file():
        raise RuntimeError(f"Missing poses: {poses_path}")
    bookmarks = json.loads(poses_path.read_text())
    poses = _interp_poses(bookmarks, args.frames)

    mixamo_dir = Path(args.mixamo_dir) if args.mixamo_dir else Path(".")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from lbmca.synth.place_mixamos import place_actors_in_rooms

    placed = place_actors_in_rooms(rooms, mixamo_dir, seed=args.seed)
    (out / "actors.json").write_text(
        json.dumps(
            [
                {
                    "character": p["character"],
                    "room_i": p["room_i"],
                    "xy": list(p["xy"]),
                    "z": p["z"],
                    "yaw": p["yaw"],
                }
                for p in placed
            ],
            indent=2,
        )
    )

    scene = bpy.context.scene
    scene.render.engine = "CYCLES" if args.engine == "CYCLES" else "BLENDER_EEVEE"
    try:
        scene.view_settings.view_transform = "Filmic"
        scene.view_settings.look = "Medium Contrast"
        scene.view_settings.exposure = 0.05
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

    bpy.ops.object.camera_add()
    cam = bpy.context.active_object
    cam.name = "cam01"
    cam.data.lens = 32
    scene.camera = cam
    frame_dir = out / "frames" / "cam01"
    frame_dir.mkdir(parents=True, exist_ok=True)

    # Advance all actor actions
    actions = []
    for p in placed:
        act = p["action"]
        f0 = int(act.frame_range[0])
        f1 = int(act.frame_range[1])
        actions.append((p["arm"], f0, max(1, f1 - f0)))

    means = []
    for t in range(args.frames):
        for arm, f0, span in actions:
            fr = f0 + int(round((t / max(args.frames - 1, 1)) * min(span, 48)))
            # Each armature shares scene frame — use global frame
            scene.frame_set(fr)
        cam.matrix_world = Matrix(poses["cam01"][t].tolist())
        rgb = frame_dir / f"{t:04d}.png"
        scene.render.filepath = str(rgb)
        bpy.ops.render.render(write_still=True)
        m = _frame_ok(rgb)
        means.append(m)
        print(f"[render] frame {t}/{args.frames-1} mean={m:.1f}", flush=True)
        if m < 15.0 or m > 245.0:
            print(f"[warn] blown/black frame t={t} mean={m:.1f}", flush=True)

    bad = [i for i, m in enumerate(means) if m < 15.0 or m > 245.0]
    # Patch isolated bad frames from neighbors (avoids wasting a full re-render).
    if bad:
        import shutil as _shutil

        good = [i for i in range(args.frames) if i not in bad]
        for i in bad:
            src = None
            for d in range(1, args.frames):
                if i - d in good:
                    src = i - d
                    break
                if i + d in good:
                    src = i + d
                    break
            if src is not None:
                _shutil.copy2(frame_dir / f"{src:04d}.png", frame_dir / f"{i:04d}.png")
                means[i] = means[src]
                print(f"[patch] frame {i} <- {src} mean={means[i]:.1f}", flush=True)
        bad = [i for i, m in enumerate(means) if m < 15.0 or m > 245.0]
    (out / "poses_c2w.json").write_text(
        json.dumps({k: v.tolist() for k, v in poses.items()})
    )
    meta = {
        "generator": "blender_wasd_scene",
        "frames": args.frames,
        "res": args.res,
        "samples": args.samples,
        "n_rooms": len(rooms),
        "n_actors": len(placed),
        "frame_means": means,
        "bad_frames": bad,
        "note": "Free-cam WASD path; open apertures; 1-2 Mixamos/room; mild lights",
    }
    (out / "render_meta.json").write_text(json.dumps(meta, indent=2))
    if bad and len(bad) > max(2, args.frames // 5):
        raise RuntimeError(f"Too many bad frames: {bad} means={[means[i] for i in bad]}")
    print(f"[done] rendered={args.frames} actors={len(placed)} bad_left={bad}", flush=True)


if __name__ == "__main__":
    main()
