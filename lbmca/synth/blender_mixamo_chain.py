"""Inf1 multi-room chain + Mixamo Walking along aligned corridors.

Rooms are rotated so doors/windows face the chain axis, floors/Y centers match,
and portal cuts open the east/west walls into a lit corridor. Camera stays in the
walkable volume and looks ahead through those openings.

  blender -b -P blender_mixamo_chain.py -- \\
    --out /path --blends a.blend,b.blend,c.blend \\
    --character YBot_Walking.fbx --anim YBot_Walking.fbx \\
    --frames 24 --res 640 --samples 64 --n-cams 1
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
    ap.add_argument("--blends", required=True)
    ap.add_argument("--character", required=True)
    ap.add_argument("--anim", required=True)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--res", type=int, default=640)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--n-cams", type=int, default=1)
    ap.add_argument("--cam-radius", type=float, default=1.55)
    ap.add_argument("--gap", type=float, default=3.6, help="Corridor length between rooms (m)")
    ap.add_argument("--portal-w", type=float, default=3.0, help="Portal / corridor clear width")
    ap.add_argument("--portal-h", type=float, default=2.45, help="Portal clear height")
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


def _room_aabb_from_objects(objs):
    """Indoor-ish AABB: prefer near-floor verts, drop outdoor/sky outliers."""
    import numpy as np
    from mathutils import Vector

    pts = []
    skip = (
        "camera",
        "light",
        "mixamo",
        "human_",
        "lb_",
        "sky",
        "ocean",
        "terrain",
        "landscape",
        "tree",
        "cloud",
    )
    for o in objs:
        if o.type != "MESH" or o.hide_render:
            continue
        name = o.name.lower()
        if any(k in name for k in skip):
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
    # Clip extreme outliers (Inf1 often appends outdoor scraps).
    lo = np.percentile(arr, 5, axis=0)
    hi = np.percentile(arr, 95, axis=0)
    mask = np.all((arr >= lo) & (arr <= hi), axis=1)
    arr = arr[mask] if mask.sum() >= 16 else arr
    z_lo = float(np.percentile(arr[:, 2], 8))
    near = arr[arr[:, 2] < z_lo + 2.2]
    if len(near) < 12:
        near = arr
    x0, y0 = np.percentile(near[:, :2], 12, axis=0)
    x1, y1 = np.percentile(near[:, :2], 88, axis=0)
    z0 = float(np.percentile(near[:, 2], 8))
    # Cap absurd depths from leftover outdoor geo.
    W = float(min(max(x1 - x0, 3.0), 18.0))
    D = float(min(max(y1 - y0, 3.0), 18.0))
    cx = float(0.5 * (x0 + x1))
    cy = float(0.5 * (y0 + y1))
    return {
        "W": W,
        "D": D,
        "H": 3.2,
        "cx": cx,
        "cy": cy,
        "z0": z0,
        "mins": [cx - 0.5 * W, cy - 0.5 * D, z0],
        "maxs": [cx + 0.5 * W, cy + 0.5 * D, z0 + 3.2],
    }


def _strip_cameras():
    import bpy

    for o in list(bpy.data.objects):
        if o.type == "CAMERA":
            bpy.data.objects.remove(o, do_unlink=True)


def _append_blend(path: Path, prefix: str, x_offset: float = 0.0):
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
            pass
        if not obj.name.startswith(prefix):
            obj.name = f"{prefix}{obj.name}"
        if abs(x_offset) > 1e-9:
            mw = obj.matrix_world.copy()
            mw.translation.x += float(x_offset)
            obj.matrix_world = mw
        linked.append(obj)
    for o in list(bpy.data.objects):
        if o in before or o in linked or o.type == "CAMERA":
            continue
        if not o.name.startswith(prefix):
            o.name = f"{prefix}{o.name}"
        if abs(x_offset) > 1e-9:
            mw = o.matrix_world.copy()
            mw.translation.x += float(x_offset)
            o.matrix_world = mw
        linked.append(o)
    bpy.context.view_layer.update()
    return linked


def _shift_objects(objs, dxyz):
    dx, dy, dz = float(dxyz[0]), float(dxyz[1]), float(dxyz[2])
    for o in objs:
        mw = o.matrix_world.copy()
        mw.translation.x += dx
        mw.translation.y += dy
        mw.translation.z += dz
        o.matrix_world = mw


def _rotate_objects_z(objs, angle_deg: float, pivot_xy):
    """Rotate objects about world +Z through pivot (keeps floor upright)."""
    from mathutils import Matrix, Vector

    if abs(float(angle_deg)) < 1e-6:
        return
    pivot = Vector((float(pivot_xy[0]), float(pivot_xy[1]), 0.0))
    R = Matrix.Rotation(math.radians(float(angle_deg)), 4, "Z")
    T = Matrix.Translation(pivot)
    M = T @ R @ T.inverted()
    for o in objs:
        o.matrix_world = M @ o.matrix_world


def _mesh_world_aabb(o):
    from mathutils import Vector

    try:
        corners = [o.matrix_world @ Vector(c) for c in o.bound_box]
    except Exception:
        return None
    xs = [v.x for v in corners]
    ys = [v.y for v in corners]
    zs = [v.z for v in corners]
    return (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))


_OPEN_KEYS = (
    "door",
    "window",
    "portal",
    "opening",
    "archway",
    "arch",
    "stair",
    "staircase",
    "glass",
    "french",
)


def _find_openings(objs):
    """Centers of door/window/stair-like meshes for orientation scoring."""
    opens = []
    for o in objs:
        if o.type != "MESH" or o.hide_render:
            continue
        name = o.name.lower()
        if not any(k in name for k in _OPEN_KEYS):
            continue
        if any(k in name for k in ("lb_", "mixamo", "camera", "light")):
            continue
        bb = _mesh_world_aabb(o)
        if bb is None:
            continue
        x0, x1, y0, y1, z0, z1 = bb
        opens.append(
            {
                "name": o.name,
                "cx": 0.5 * (x0 + x1),
                "cy": 0.5 * (y0 + y1),
                "cz": 0.5 * (z0 + z1),
                "W": x1 - x0,
                "D": y1 - y0,
                "H": z1 - z0,
            }
        )
    return opens


def _face_openness(opens, aabb, face: str) -> float:
    """How much opening mass sits on an AABB face (higher = better portal)."""
    if not opens:
        return 0.0
    cx, cy = float(aabb["cx"]), float(aabb["cy"])
    x0, x1 = float(aabb["mins"][0]), float(aabb["maxs"][0])
    y0, y1 = float(aabb["mins"][1]), float(aabb["maxs"][1])
    score = 0.0
    for op in opens:
        area = max(op["W"], 0.2) * max(op["H"], 0.2)
        if face == "+x":
            dist = abs(op["cx"] - x1)
            lateral = abs(op["cy"] - cy)
        elif face == "-x":
            dist = abs(op["cx"] - x0)
            lateral = abs(op["cy"] - cy)
        elif face == "+y":
            dist = abs(op["cy"] - y1)
            lateral = abs(op["cx"] - cx)
        else:
            dist = abs(op["cy"] - y0)
            lateral = abs(op["cx"] - cx)
        # Near the face and not buried in a corner.
        if dist < 1.6 and lateral < 0.45 * max(aabb["W"], aabb["D"]):
            score += area * (1.6 - dist)
    return score


def _best_opening_cy(opens, aabb, face: str):
    """Y of the strongest door/window on an AABB face (for corridor alignment)."""
    if not opens:
        return float(aabb["cy"]), 0.0
    x0, x1 = float(aabb["mins"][0]), float(aabb["maxs"][0])
    y0, y1 = float(aabb["mins"][1]), float(aabb["maxs"][1])
    cx, cy = float(aabb["cx"]), float(aabb["cy"])
    best_cy, best_s = cy, -1.0
    for op in opens:
        # Reject outdoor / scrap openings outside the indoor AABB.
        if not (x0 - 0.4 <= op["cx"] <= x1 + 0.4 and y0 - 0.4 <= op["cy"] <= y1 + 0.4):
            continue
        if op["H"] < 0.7:
            continue
        area = max(op["W"], 0.2) * max(op["H"], 0.2)
        if face == "+x":
            dist = abs(op["cx"] - x1)
            lat = abs(op["cy"] - cy)
            cand = float(op["cy"])
        elif face == "-x":
            dist = abs(op["cx"] - x0)
            lat = abs(op["cy"] - cy)
            cand = float(op["cy"])
        elif face == "+y":
            dist = abs(op["cy"] - y1)
            lat = abs(op["cx"] - cx)
            cand = float(op["cx"])
        else:
            dist = abs(op["cy"] - y0)
            lat = abs(op["cx"] - cx)
            cand = float(op["cx"])
        if dist > 1.8:
            continue
        # Prefer openings near the room mid-line (clear sight through center).
        s = area * (1.8 - dist) * (1.0 / (1.0 + 0.25 * lat))
        if s > best_s:
            best_s = s
            best_cy = cand
    # Always keep corridor Y inside the room footprint.
    best_cy = float(min(max(best_cy, y0 + 0.9), y1 - 0.9)) if y1 - y0 > 2.0 else cy
    return best_cy, max(best_s, 0.0)


def _orient_room_for_chain(objs, prefer_exit_east: bool = True):
    """Only 0/180° flips — never 90° (that collapses Inf1 rooms into thin strips).

    Maximal transition vision comes from aligning door/window Y later, not spinning.
    """
    import bpy

    mats = [o.matrix_world.copy() for o in objs]
    scored = []
    for yaw in (0.0, 180.0):
        for o, m in zip(objs, mats):
            o.matrix_world = m.copy()
        aabb = _room_aabb_from_objects(objs)
        if yaw:
            _rotate_objects_z(objs, yaw, (aabb["cx"], aabb["cy"]))
            bpy.context.view_layer.update()
            aabb = _room_aabb_from_objects(objs)
        opens = _find_openings(objs)
        east = _face_openness(opens, aabb, "+x")
        west = _face_openness(opens, aabb, "-x")
        score = east + west + 0.5 * (east if prefer_exit_east else west)
        scored.append((score, yaw, east, west, len(opens)))
    scored.sort(key=lambda t: t[0], reverse=True)
    base = next(s for s in scored if s[1] == 0.0)
    best = scored[0]
    # Flip only if it clearly improves east/west opening exposure.
    if best[1] != 0.0 and best[0] < base[0] + 4.0:
        best = base
    best_yaw, best_score = best[1], best[0]
    for o, m in zip(objs, mats):
        o.matrix_world = m.copy()
    aabb = _room_aabb_from_objects(objs)
    if best_yaw:
        _rotate_objects_z(objs, best_yaw, (aabb["cx"], aabb["cy"]))
        bpy.context.view_layer.update()
        aabb = _room_aabb_from_objects(objs)
    opens = _find_openings(objs)
    exit_cy, exit_s = _best_opening_cy(opens, aabb, "+x")
    entry_cy, entry_s = _best_opening_cy(opens, aabb, "-x")
    print(
        f"[orient] yaw={best_yaw:.0f} score={best_score:.2f} openings={len(opens)} "
        f"W={aabb['W']:.2f} D={aabb['D']:.2f} east={best[2]:.2f} west={best[3]:.2f} "
        f"exit_cy={exit_cy:.2f}({exit_s:.1f}) entry_cy={entry_cy:.2f}({entry_s:.1f})",
        flush=True,
    )
    aabb["exit_cy"] = exit_cy
    aabb["entry_cy"] = entry_cy
    return aabb, best_yaw, opens


def _portal_volume(corr, inset: float, half_w: float, height: float):
    x0 = float(corr["x0"]) - inset
    x1 = float(corr["x1"]) + inset
    cy = float(corr["cy"])
    z0 = float(corr["z0"])
    return {
        "x0": x0,
        "x1": x1,
        "y0": cy - half_w,
        "y1": cy + half_w,
        "z0": z0 + 0.03,
        "z1": z0 + height,
        "cy": cy,
        "floor_z": z0,
    }


def _aabb_overlaps_portal(bb, portal, min_overlap: float = 0.08) -> bool:
    if bb is None:
        return False
    x0, x1, y0, y1, z0, z1 = bb
    ox = max(0.0, min(x1, portal["x1"]) - max(x0, portal["x0"]))
    oy = max(0.0, min(y1, portal["y1"]) - max(y0, portal["y0"]))
    oz = max(0.0, min(z1, portal["z1"]) - max(z0, portal["z0"]))
    return ox > min_overlap and oy > min_overlap and oz > min_overlap


def _is_floorish(bb, floor_z: float) -> bool:
    if bb is None:
        return False
    x0, x1, y0, y1, z0, z1 = bb
    h = z1 - z0
    zc = 0.5 * (z0 + z1)
    return h < 0.45 and abs(zc - floor_z) < 0.55


def _is_ceilingish(bb, floor_z: float) -> bool:
    if bb is None:
        return False
    x0, x1, y0, y1, z0, z1 = bb
    h = z1 - z0
    zc = 0.5 * (z0 + z1)
    return h < 0.55 and zc > floor_z + 2.0


def _clear_portal_blockers(corridors, portal_w: float, portal_h: float, inset: float = 1.7):
    """Open a clear tunnel through Inf1 walls at each corridor junction.

    Hide any non-floor mesh that meaningfully overlaps the portal volume —
    Inf1 exterior walls are large slabs whose centers sit outside a narrow core,
    so center-only tests leave black knife-edges in the doorway.
    """
    import bpy

    half_w = 0.5 * float(portal_w)
    total_hide = 0
    for i, corr in enumerate(corridors):
        portal = _portal_volume(corr, inset=inset, half_w=half_w, height=portal_h)
        n_hide = 0
        for o in list(bpy.data.objects):
            if o.type != "MESH" or o.name.startswith("LB_"):
                continue
            if "mixamo" in o.name.lower():
                continue
            bb = _mesh_world_aabb(o)
            if not _aabb_overlaps_portal(bb, portal, min_overlap=0.04):
                continue
            if _is_floorish(bb, portal["floor_z"]) or _is_ceilingish(bb, portal["floor_z"]):
                continue
            x0, x1, y0, y1, z0, z1 = bb
            ox = max(0.0, min(x1, portal["x1"]) - max(x0, portal["x0"]))
            oy = max(0.0, min(y1, portal["y1"]) - max(y0, portal["y0"]))
            # Skip huge room-filling meshes that only graze the portal corner.
            if ox * oy < 0.35 and min(x1 - x0, y1 - y0) > 2.5:
                continue
            o.hide_render = True
            o.hide_viewport = True
            n_hide += 1
        total_hide += n_hide

        # Also hide closed Inf1 doors/windows sitting on the portal Y even if
        # their AABB only grazes the strip — they paint solid black rectangles.
        for o in list(bpy.data.objects):
            if o.type != "MESH" or o.name.startswith("LB_") or o.hide_render:
                continue
            name = o.name.lower()
            if not any(k in name for k in ("door", "window", "curtain", "blind")):
                continue
            bb = _mesh_world_aabb(o)
            if bb is None:
                continue
            x0, x1, y0, y1, z0, z1 = bb
            cy = 0.5 * (y0 + y1)
            if abs(cy - float(corr["cy"])) > 0.55 * float(portal_w):
                continue
            near_mouth = (
                abs(0.5 * (x0 + x1) - float(corr["x0"])) < 1.8
                or abs(0.5 * (x0 + x1) - float(corr["x1"])) < 1.8
            )
            if near_mouth or _aabb_overlaps_portal(bb, portal, min_overlap=0.02):
                o.hide_render = True
                o.hide_viewport = True
                n_hide += 1
                total_hide += 1

        # Visible door-frame shells so the opening reads as intentional.
        z0 = float(corr["z0"])
        cy = float(corr["cy"])
        y0, y1 = float(corr["y0"]), float(corr["y1"])
        for x, tag in ((float(corr["x0"]), "w"), (float(corr["x1"]), "e")):
            for yi, side in ((y0 - 0.08, "s"), (y1 + 0.08, "n")):
                bpy.ops.mesh.primitive_cube_add(
                    size=1.0, location=(x, yi, z0 + 0.5 * portal_h)
                )
                jamb = bpy.context.active_object
                jamb.name = f"LB_jamb_{i}_{tag}_{side}"
                jamb.scale = (0.18, 0.16, portal_h)
            bpy.ops.mesh.primitive_cube_add(
                size=1.0, location=(x, cy, z0 + portal_h + 0.08)
            )
            lintel = bpy.context.active_object
            lintel.name = f"LB_lintel_{i}_{tag}"
            lintel.scale = (0.18, (y1 - y0) + 0.3, 0.16)

        for x in (
            float(corr["x0"]) - 0.25,
            0.5 * (float(corr["x0"]) + float(corr["x1"])),
            float(corr["x1"]) + 0.25,
            float(corr["x1"]) + 1.2,
        ):
            bpy.ops.object.light_add(
                type="AREA",
                location=(x, cy, z0 + 2.15),
            )
            lamp = bpy.context.active_object
            lamp.name = f"LB_portal_light_{i}"
            lamp.data.energy = 280.0
            lamp.data.size = 2.4
            lamp.data.color = (1.0, 0.97, 0.93)

        # Emissive destination card just inside the next room — guarantees a lit
        # sightline through the doorway even if Inf1 interiors are dark.
        bpy.ops.mesh.primitive_plane_add(
            size=1.0,
            location=(float(corr["x1"]) + 1.4, cy, z0 + 1.35),
            rotation=(0.0, 1.5708, 0.0),
        )
        card = bpy.context.active_object
        card.name = f"LB_dest_card_{i}"
        card.scale = (2.4, 2.6, 1.0)
        mat = bpy.data.materials.new(name=f"LB_dest_emit_{i}")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (0.95, 0.93, 0.88, 1.0)
        em.inputs["Strength"].default_value = 12.0
        nt.links.new(em.outputs[0], out.inputs["Surface"])
        card.data.materials.append(mat)

        print(
            f"[portal] i={i} x=[{portal['x0']:.2f},{portal['x1']:.2f}] "
            f"y=[{portal['y0']:.2f},{portal['y1']:.2f}] hide={n_hide}",
            flush=True,
        )
    return total_hide


def _add_corridor(room_a, room_b, gap, corridor_w: float = 2.4):
    """Wide lit corridor between aligned rooms (same cy / z0)."""
    import bpy

    x0 = float(room_a["maxs"][0])
    x1 = float(room_b["mins"][0])
    if x1 <= x0 + 0.05:
        x1 = x0 + max(gap, 1.5)
    cy = 0.5 * (float(room_a["cy"]) + float(room_b["cy"]))
    z0 = 0.5 * (float(room_a["z0"]) + float(room_b["z0"]))
    y0, y1 = cy - 0.5 * corridor_w, cy + 0.5 * corridor_w
    W, D = x1 - x0, y1 - y0
    # Floor — extend slightly into rooms so portal feet land on it
    ext = 0.35
    bpy.ops.mesh.primitive_cube_add(
        size=1.0, location=(0.5 * (x0 + x1), cy, z0 - 0.04)
    )
    floor = bpy.context.active_object
    floor.name = "LB_corridor_floor"
    floor.scale = (W + 2.0 * ext, D, 0.08)
    # Ceiling
    bpy.ops.mesh.primitive_cube_add(
        size=1.0, location=(0.5 * (x0 + x1), cy, z0 + 2.55)
    )
    ceil = bpy.context.active_object
    ceil.name = "LB_corridor_ceil"
    ceil.scale = (W + 2.0 * ext, D, 0.08)
    # Side walls (leave ends open = doorways into rooms)
    for yi, name in ((y0 - 0.06, "LB_corridor_wall_s"), (y1 + 0.06, "LB_corridor_wall_n")):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.5 * (x0 + x1), yi, z0 + 1.25))
        w = bpy.context.active_object
        w.name = name
        w.scale = (W + 2.0 * ext, 0.12, 2.5)
    # Bright corridor light so transitions aren't black
    bpy.ops.object.light_add(
        type="AREA", location=(0.5 * (x0 + x1), cy, z0 + 2.35)
    )
    lamp = bpy.context.active_object
    lamp.name = "LB_corridor_light"
    lamp.data.energy = 220.0
    lamp.data.size = min(W * 0.9, 3.5)
    lamp.data.color = (1.0, 0.97, 0.92)
    print(
        f"[corridor] x=[{x0:.2f},{x1:.2f}] cy={cy:.2f} z0={z0:.2f} w={corridor_w:.2f}",
        flush=True,
    )
    return {
        "x0": x0,
        "x1": x1,
        "cy": cy,
        "z0": z0,
        "y0": y0,
        "y1": y1,
    }


def _inject_fill(rooms):
    import bpy

    world = bpy.context.scene.world or bpy.data.worlds.new("LBChainWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.62, 0.66, 0.72, 1.0)
    bg.inputs["Strength"].default_value = 1.6
    nt.links.new(bg.outputs[0], out.inputs["Surface"])
    for i, r in enumerate(rooms):
        cx, cy, z0 = float(r["cx"]), float(r["cy"]), float(r["z0"])
        H = float(r["H"])
        for j, (dx, dy, e) in enumerate(
            ((0.0, 0.0, 220.0), (2.4, -1.8, 110.0), (-2.2, 1.8, 95.0), (0.0, 0.0, 70.0))
        ):
            bpy.ops.object.light_add(
                type="AREA",
                location=(cx + dx, cy + dy, z0 + min(H - 0.25, 2.55 if j < 3 else 1.6)),
            )
            lamp = bpy.context.active_object
            lamp.name = f"LB_ceil_{i}_{j}"
            lamp.data.energy = float(e)
            lamp.data.size = 3.6 if j == 0 else 2.0
            lamp.data.color = (1.0, 0.97, 0.92)


def _build_path(rooms, corridors, num_frames):
    """Waypoints through opening-aligned portal centers for clear transition vision."""
    import numpy as np

    wps = []
    for i, r in enumerate(rooms):
        cx = float(r["cx"])
        cy = float(r["cy"])
        z0 = float(r["z0"])
        x0, x1 = float(r["mins"][0]), float(r["maxs"][0])
        entry_cy = float(r.get("entry_cy", cy))
        exit_cy = float(r.get("exit_cy", cy))
        if i == 0:
            wps.append([x0 + 2.4, cy, z0])
        else:
            wps.append([x0 + 1.1, entry_cy, z0])
        wps.append([cx, cy, z0])
        # Last room: stop at center (kitchens are dark/cluttered at the far wall).
        if i < len(rooms) - 1:
            # Stay clear of the east wall so the cam isn't buried for a frame.
            wps.append([x1 - 1.85, exit_cy, z0])
        if i < len(corridors):
            c = corridors[i]
            ccy = float(c["cy"])
            wps.append([float(c["x0"]) + 0.55, ccy, float(c["z0"])])
            wps.append(
                [0.5 * (float(c["x0"]) + float(c["x1"])), ccy, float(c["z0"])]
            )
            wps.append([float(c["x1"]) - 0.55, ccy, float(c["z0"])])
    wps = np.asarray(wps, dtype=np.float64)
    segs = [(wps[i], wps[i + 1]) for i in range(len(wps) - 1)]
    total = float(sum(np.linalg.norm(b - a) for a, b in segs)) or 1.0
    path = []
    for t in range(num_frames):
        dist = (t / max(num_frames - 1, 1)) * total
        acc = 0.0
        pt = wps[-1]
        for a, b in segs:
            L = float(np.linalg.norm(b - a))
            if acc + L >= dist - 1e-9:
                f = 0.0 if L < 1e-6 else (dist - acc) / L
                f = min(1.0, max(0.0, f))
                pt = (1.0 - f) * a + f * b
                break
            acc += L
        path.append(pt)
    return path


def _floor_at(rooms, corridors, xy):
    x, y = float(xy[0]), float(xy[1])
    best_z = float(rooms[0]["z0"])
    best_d = 1e18
    for r in rooms:
        dx = x - float(r["cx"])
        dy = y - float(r["cy"])
        d = dx * dx + dy * dy
        if d < best_d:
            best_d = d
            best_z = float(r["z0"])
    for c in corridors:
        if c["x0"] - 0.35 <= x <= c["x1"] + 0.35 and c["y0"] - 0.2 <= y <= c["y1"] + 0.2:
            best_z = float(c["z0"])
            break
    return best_z


def _clamp_to_walkable(x, y, rooms, corridors, margin: float = 0.4):
    """Keep camera XY inside room interiors or corridor — never outside walls."""
    import numpy as np

    x, y = float(x), float(y)
    for c in corridors:
        if (
            c["x0"] - 0.2 <= x <= c["x1"] + 0.2
            and c["y0"] + 0.15 <= y <= c["y1"] - 0.15
        ):
            return x, float(np.clip(y, c["y0"] + 0.2, c["y1"] - 0.2))
    for r in rooms:
        x0 = float(r["mins"][0]) + margin
        x1 = float(r["maxs"][0]) - margin
        y0 = float(r["mins"][1]) + margin
        y1 = float(r["maxs"][1]) - margin
        if x0 <= x <= x1 and y0 <= y <= y1:
            return x, y
    # Project onto shared centerline path through rooms/corridors.
    cy = float(rooms[0]["cy"])
    xs = []
    for r in rooms:
        xs.extend([float(r["mins"][0]) + margin, float(r["maxs"][0]) - margin])
    for c in corridors:
        xs.extend([float(c["x0"]), float(c["x1"])])
    x_clamped = float(np.clip(x, min(xs), max(xs)))
    return x_clamped, cy


def _look_target_through_portals(actor_xy, rooms, corridors, path, t, look_ahead):
    """Prefer looking through the next doorway into the following room."""
    import numpy as np

    ax = float(actor_xy[0])
    last = rooms[-1]
    # In the final room: look back toward the lit entry corridor / dest card,
    # not into dark kitchen cabinets past the path end.
    if ax >= float(last["mins"][0]) - 0.2:
        if corridors:
            c = corridors[-1]
            lx = float(c["x1"]) + 1.3
            return np.array(
                [lx, float(c["cy"]), float(c["z0"]) + 1.4],
                dtype=np.float64,
            )
        return np.array(
            [float(last["mins"][0]) + 1.5, float(last["cy"]), float(last["z0"]) + 1.4],
            dtype=np.float64,
        )
    # Near an exit doorway or in corridor → aim through portal into next room.
    for i, c in enumerate(corridors):
        if float(c["x0"]) - 3.0 <= ax <= float(c["x1"]) + 1.2:
            nxt = rooms[min(i + 1, len(rooms) - 1)]
            lx = max(float(c["x1"]) + 1.5, float(nxt["mins"][0]) + 1.8)
            lx = min(lx, float(nxt["cx"]))
            return np.array(
                [lx, float(nxt["cy"]), float(nxt["z0"]) + 1.4],
                dtype=np.float64,
            )
    li = min(t + look_ahead, len(path) - 1)
    look = np.asarray(path[li], dtype=np.float64).copy()
    look[2] = _floor_at(rooms, corridors, look) + 1.35
    cur = None
    for r in rooms:
        if float(r["mins"][0]) - 0.5 <= ax <= float(r["maxs"][0]) + 0.5:
            cur = r
            break
    if cur is not None and look[0] < float(cur["maxs"][0]):
        look[0] = min(float(look[0]), float(cur["maxs"][0]) - 0.8)
        look[1] = float(cur["cy"])
    if float(np.linalg.norm(look[:2] - np.asarray(actor_xy[:2], dtype=np.float64))) < 0.5:
        cands = [r for r in rooms if float(r["cx"]) >= ax - 0.3]
        if cands:
            r = min(cands, key=lambda rr: abs(float(rr["cx"]) - ax))
            look = np.array(
                [float(r["cx"]), float(r["cy"]), float(r["z0"]) + 1.35],
                dtype=np.float64,
            )
    return look


def _build_poses(num_frames, path, rooms, corridors, n_cams, cam_radius):
    """Camera behind actor inside walkable volume; looks through portals."""
    import numpy as np

    path = [np.asarray(p, dtype=np.float64) for p in path]
    look_ahead = max(4, num_frames // 5)
    poses = {}
    for c in range(max(1, n_cams)):
        traj = []
        side = 1.0 if c % 2 == 0 else -1.0
        for t in range(num_frames):
            z0 = _floor_at(rooms, corridors, path[t])
            actor = path[t].copy()
            actor[2] = z0 + 1.15
            look = _look_target_through_portals(
                actor, rooms, corridors, path, t, look_ahead
            )
            tang = look[:2] - actor[:2]
            tn = float(np.linalg.norm(tang))
            tang2 = tang / tn if tn > 1e-6 else np.array([1.0, 0.0])
            right = np.array([-tang2[1], tang2[0]]) * side
            # Pull cam in near portals; bias sideways so actor doesn't fill the door.
            rad = float(cam_radius)
            side_bias = 0.35 * rad
            eye = actor.copy()
            snapped = False
            for corr in corridors:
                # Approaching an east door mouth: park the cam inside the lit
                # corridor so we don't render one black frame inside Inf1 walls.
                if float(corr["x0"]) - 2.2 <= actor[0] <= float(corr["x0"]) + 0.6:
                    eye[0] = float(corr["x0"]) + 0.9
                    eye[1] = float(corr["cy"])
                    eye[2] = z0 + 1.52
                    look = np.array(
                        [
                            float(corr["x1"]) + 1.4,
                            float(corr["cy"]),
                            z0 + 1.4,
                        ],
                        dtype=np.float64,
                    )
                    snapped = True
                    break
                if corr["x0"] - 1.5 <= actor[0] <= corr["x1"] + 1.5:
                    rad = min(rad, 1.15)
                    side_bias = 0.55 * rad
            if not snapped:
                eye[:2] -= tang2 * rad
                eye[:2] += right * side_bias
                ex, ey = _clamp_to_walkable(
                    eye[0], eye[1], rooms, corridors, margin=0.45
                )
                eye[0], eye[1] = ex, ey
                eye[2] = z0 + 1.52
            traj.append(_look_at_c2w(eye, look))
        poses[f"cam{c+1:02d}"] = np.stack(traj, axis=0)
    return poses


def main():
    import bpy
    import numpy as np
    from mathutils import Matrix

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from lbmca.synth.mixamo_actor import (
        import_mixamo_actor,
        set_actor_on_path,
        face_yaw_from_tangent,
    )

    args = _parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    blend_paths = [Path(p.strip()) for p in args.blends.split(",") if p.strip()]
    if len(blend_paths) < 2:
        raise RuntimeError("Need ≥2 blends")

    bpy.ops.wm.open_mainfile(filepath=str(blend_paths[0]))
    _strip_cameras()
    room0_objs = [o for o in bpy.data.objects if o.type == "MESH"]
    aabb0, yaw0, _ = _orient_room_for_chain(room0_objs, prefer_exit_east=True)
    rooms = [aabb0]
    rooms[0]["blend"] = str(blend_paths[0])
    rooms[0]["yaw"] = yaw0
    # Path / corridor Y follows the best east-face opening for maximal exit vision.
    rooms[0]["cy"] = float(rooms[0].get("exit_cy", rooms[0]["cy"]))
    rooms[0]["exit_cy"] = float(rooms[0]["cy"])
    rooms[0]["entry_cy"] = float(rooms[0].get("entry_cy", rooms[0]["cy"]))
    print(f"[chain] room0 {rooms[0]}", flush=True)

    # Append rooms, flip 0/180 for ±X openings, align opening Y into shared corridor.
    cursor_x = float(rooms[0]["maxs"][0]) + float(args.gap)
    corridors = []
    portal_w = float(args.portal_w)
    # Corridor / path Y tracks the previous room's best east opening.
    chain_cy = float(rooms[0].get("exit_cy", rooms[0]["cy"]))
    rooms[0]["cy"] = chain_cy
    for i, bp in enumerate(blend_paths[1:], start=1):
        linked = _append_blend(bp, f"R{i}_", 0.0)
        prefer_east = i < len(blend_paths) - 1
        aabb_ori, yaw_i, opens_i = _orient_room_for_chain(
            linked, prefer_exit_east=prefer_east
        )
        # Align this room's west opening (entry) onto the chain corridor Y.
        entry_cy_local = float(aabb_ori.get("entry_cy", aabb_ori["cy"]))
        # Keep entry near room center if the detector is weak.
        room_cy_local = float(aabb_ori["cy"])
        if abs(entry_cy_local - room_cy_local) > 0.45 * float(aabb_ori["D"]):
            entry_cy_local = room_cy_local
        shift_x = cursor_x - float(aabb_ori["mins"][0])
        shift_y = chain_cy - entry_cy_local
        shift_z = float(rooms[0]["z0"]) - float(aabb_ori["z0"])
        _shift_objects(linked, (shift_x, shift_y, shift_z))
        bpy.context.view_layer.update()
        aabb = _room_aabb_from_objects(linked)
        opens_i = _find_openings(linked)
        exit_cy, exit_s = _best_opening_cy(opens_i, aabb, "+x")
        entry_cy, _ = _best_opening_cy(opens_i, aabb, "-x")
        y0, y1 = float(aabb["mins"][1]), float(aabb["maxs"][1])
        # Exit must stay inside this room and not jump the corridor sideways.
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
        corr = _add_corridor(prev, nxt, args.gap, corridor_w=portal_w)
        corridors.append(corr)
        chain_cy = exit_cy
        cursor_x = float(aabb["maxs"][0]) + float(args.gap)
        print(
            f"[chain] room{i} dxyz=({shift_x:.2f},{shift_y:.2f},{shift_z:.2f}) "
            f"yaw={yaw_i:.0f} entry_cy={entry_cy:.2f} exit_cy={exit_cy:.2f} "
            f"y=[{y0:.2f},{y1:.2f}] {aabb}",
            flush=True,
        )

    n_clear = _clear_portal_blockers(
        corridors, portal_w=portal_w, portal_h=float(args.portal_h), inset=2.0
    )
    print(f"[portal] cleared_ops={n_clear}", flush=True)
    _inject_fill(rooms)
    path = _build_path(rooms, corridors, args.frames)
    (out / "path.json").write_text(json.dumps([p.tolist() for p in path], indent=2))
    (out / "rooms.json").write_text(json.dumps(rooms, indent=2))
    (out / "corridors.json").write_text(json.dumps(corridors, indent=2))

    p0 = path[0]
    arm, meshes, scale, action = import_mixamo_actor(
        Path(args.character),
        Path(args.anim),
        float(args.target_height),
        place_xy=(p0[0], p0[1]),
        floor_z=_floor_at(rooms, corridors, p0),
    )

    f0 = int(action.frame_range[0])
    f1 = int(action.frame_range[1])
    span = max(1, f1 - f0)

    poses = _build_poses(
        args.frames, path, rooms, corridors, args.n_cams, args.cam_radius
    )
    (out / "poses_c2w.json").write_text(
        json.dumps({k: v.tolist() for k, v in poses.items()})
    )

    scene = bpy.context.scene
    scene.render.engine = "CYCLES" if args.engine == "CYCLES" else "BLENDER_EEVEE"
    try:
        scene.view_settings.view_transform = "Filmic"
        scene.view_settings.look = "Medium High Contrast"
        scene.view_settings.exposure = 0.35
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
        c.data.lens = 24  # wider FOV for doorway / corridor vision
        cam_objs[cam_id] = c
        (out / "frames" / cam_id).mkdir(parents=True, exist_ok=True)

    n_render = 0
    for t in range(args.frames):
        fr = f0 + int(round((t / max(args.frames - 1, 1)) * min(span, 48)))
        scene.frame_set(fr)
        if t < args.frames - 1:
            tang = path[t + 1][:2] - path[t][:2]
        else:
            tang = path[t][:2] - path[max(t - 1, 0)][:2]
        yaw = face_yaw_from_tangent(tang)
        z0 = _floor_at(rooms, corridors, path[t])
        set_actor_on_path(arm, meshes, path[t][:2], z0, yaw=yaw)
        for cam_id, cam_obj in cam_objs.items():
            cam_obj.matrix_world = Matrix(poses[cam_id][t].tolist())
            scene.camera = cam_obj
            rgb = out / "frames" / cam_id / f"{t:04d}.png"
            scene.render.filepath = str(rgb)
            bpy.ops.render.render(write_still=True)
            n_render += 1
            print(f"[render] {cam_id} frame {t}/{args.frames-1} anim={fr}", flush=True)

    meta = {
        "generator": "blender_mixamo_chain",
        "character": str(args.character),
        "anim": str(args.anim),
        "frames": args.frames,
        "res": args.res,
        "samples": args.samples,
        "n_cams": args.n_cams,
        "n_rooms": len(rooms),
        "fbx_scale": scale,
        "blends": [str(p) for p in blend_paths],
        "note": (
            "Rooms oriented for door/window vision on ±X; portal cuts through "
            "Inf1 walls into lit corridors; camera clamped to walkable volume"
        ),
    }
    (out / "render_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[done] rendered={n_render}", flush=True)


if __name__ == "__main__":
    main()
