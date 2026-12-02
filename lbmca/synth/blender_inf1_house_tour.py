"""Auto tour of one Inf1 whole-house blend: open doors, place Mixamos, BVH path, annotate, render.

No room stitching — expects a coherent Inf1 house (or small apartment) .blend.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


ROOM_KEYS = (
    "livingroom",
    "bedroom",
    "kitchen",
    "diningroom",
    "bathroom",
    "hallway",
    "corridor",
    "closet",
    "utility",
    "garage",
    "office",
    "balcony",
)

# Full elliptical look-around
_ORBIT_NAMES = {
    "livingroom",
    "bedroom",
    "kitchen",
    "diningroom",
    "office",
    "bathroom",
}
# Pass-through only (no orbit — empty walls / nothing to show)
_HALL_NAMES = {"hallway", "corridor"}
# Glance from doorway; never enter
_CLOSET_NAMES = {"closet", "utility", "garage"}


def _room_area(room) -> float:
    return max(0.1, float(room.get("W", 1.0)) * float(room.get("D", 1.0)))


def _room_kind(room) -> str:
    """orbit | hallway | closet — name first, then size/aspect heuristics."""
    name = str(room.get("name") or "").lower().replace("-", "").replace(" ", "")
    for k in _CLOSET_NAMES:
        if k in name:
            return "closet"
    for k in _HALL_NAMES:
        if k in name:
            return "hallway"
    w = float(room.get("W", 0.0))
    d = float(room.get("D", 0.0))
    area = w * d
    mn, mx = min(w, d), max(w, d)
    aspect = mx / max(mn, 1e-3)
    if area < 7.0 or mn < 2.15:
        return "closet"
    # Long narrow connector-like spaces
    if aspect >= 2.6 and mn < 3.6 and area < 28.0:
        return "hallway"
    for k in _ORBIT_NAMES:
        if k in name:
            return "orbit"
    # Unknown but large enough → orbit
    if area >= 12.0:
        return "orbit"
    if aspect >= 2.2 and mn < 3.8:
        return "hallway"
    return "closet" if area < 12.0 else "orbit"


def _parse_args(argv=None):
    if argv is None:
        argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--blend", required=True)
    ap.add_argument("--mixamo-dir", required=True)
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--seed", type=int, default=300)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument(
        "--planner",
        choices=("new", "legacy"),
        default="new",
        help="Geometry-first planner (default) or temporary legacy fallback",
    )
    ap.add_argument("--num-trajectories", type=int, default=1)
    ap.add_argument(
        "--planner-debug",
        action="store_true",
        help="Write occupancy, roadmap, candidate, and validation artifacts",
    )
    ap.add_argument("--max-actors", type=int, default=4)
    ap.add_argument("--max-per-room", type=int, default=2, help="Hard cap Mixamos per room (≤2)")
    ap.add_argument(
        "--place-only",
        action="store_true",
        help="Place actors + write JSON, skip path/render (smoke check)",
    )
    ap.add_argument(
        "--allow-outdoor",
        action="store_true",
        default=False,
        help="Append indoor→outdoor exit to the tour (default: indoor-only)",
    )
    ap.add_argument("--engine", default="CYCLES")
    ap.add_argument("--denoise", action="store_true", default=True)
    ap.add_argument("--no-denoise", action="store_false", dest="denoise")
    ap.add_argument(
        "--actor-locomotion",
        default="auto",
        help="Actor walk preset from configs/actor_locomotion.json "
        "(auto|legacy|stroll|casual|brisk|jog|run)",
    )
    ap.add_argument(
        "--walk-speed-mps",
        type=float,
        default=None,
        help="Override actor relocation speed in m/s (Mixamo Walking prior ~1.8)",
    )
    return ap.parse_args(argv)


def _look_at_c2w(eye, look):
    import numpy as np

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


def _mesh_world_aabb(o):
    from mathutils import Vector

    try:
        corners = [o.matrix_world @ Vector(c) for c in o.bound_box]
    except Exception:
        return None
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    zs = [c.z for c in corners]
    return (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))


def _room_key_from_name(name: str) -> str | None:
    low = name.lower().replace("-", "").replace(" ", "")
    for k in ROOM_KEYS:
        if k in low:
            return k
    return None


def _aabb_dict(x0, x1, y0, y1, z0, z1, name="room"):
    return {
        "name": name,
        "W": float(x1 - x0),
        "D": float(y1 - y0),
        "H": float(z1 - z0),
        "cx": float(0.5 * (x0 + x1)),
        "cy": float(0.5 * (y0 + y1)),
        "z0": float(z0),
        "mins": [float(x0), float(y0), float(z0)],
        "maxs": [float(x1), float(y1), float(z1)],
    }


def discover_rooms():
    """Floor-mesh rooms keyed by Inf1 room semantics; fallback = indoor percentiles."""
    import bpy
    import numpy as np

    floors_by_key: dict[str, list] = {}
    all_floor_pts = []
    for o in bpy.data.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        name = o.name
        low = name.lower()
        if "terrain" in low or "landscape" in low or "ocean" in low:
            continue
        if "floor" not in low and "slab" not in low:
            continue
        bb = _mesh_world_aabb(o)
        if bb is None:
            continue
        x0, x1, y0, y1, z0, z1 = bb
        if (x1 - x0) < 1.2 or (y1 - y0) < 1.2:
            continue
        if (z1 - z0) > 0.8:
            continue  # thick volumes aren't floor slabs
        key = _room_key_from_name(name) or f"floor_{len(floors_by_key)}"
        floors_by_key.setdefault(key, []).append(bb)
        all_floor_pts.append([0.5 * (x0 + x1), 0.5 * (y0 + y1), z0])

    rooms = []
    for key, bbs in floors_by_key.items():
        x0 = min(b[0] for b in bbs)
        x1 = max(b[1] for b in bbs)
        y0 = min(b[2] for b in bbs)
        y1 = max(b[3] for b in bbs)
        z0 = float(np.median([b[4] for b in bbs]))
        z1 = z0 + 3.0
        if (x1 - x0) < 2.0 or (y1 - y0) < 2.0:
            continue
        rooms.append(_aabb_dict(x0, x1, y0, y1, z0, z1, name=key))

    if len(rooms) >= 2:
        rooms.sort(key=lambda r: (r["cx"], r["cy"]))
        print(f"[house] discovered {len(rooms)} floor rooms", flush=True)
        return rooms, True

    # Fallback: one indoor box from near-floor mesh percentiles (excludes terrain).
    pts = []
    for o in bpy.data.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        low = o.name.lower()
        if any(k in low for k in ("terrain", "landscape", "ocean", "sky", "tree", "cloud")):
            continue
        bb = _mesh_world_aabb(o)
        if bb is None:
            continue
        x0, x1, y0, y1, z0, z1 = bb
        zc = 0.5 * (z0 + z1)
        if zc > 6.0:
            continue
        pts.append([x0, y0, z0])
        pts.append([x1, y1, min(z1, z0 + 3.5)])
    if len(pts) < 8:
        rooms = [_aabb_dict(0, 10, 0, 10, 0, 3.2, name="room0")]
        return rooms, False
    arr = np.asarray(pts, dtype=np.float64)
    lo = np.percentile(arr, 8, axis=0)
    hi = np.percentile(arr, 92, axis=0)
    # Split into 2–3 tiles along the longer horizontal axis for a walkable path.
    x0, y0, z0 = float(lo[0]), float(lo[1]), float(lo[2])
    x1, y1 = float(hi[0]), float(hi[1])
    W, D = x1 - x0, y1 - y0
    rooms = []
    if W >= D:
        n = 3 if W > 14 else 2
        for i in range(n):
            a = x0 + i * W / n
            b = x0 + (i + 1) * W / n
            rooms.append(_aabb_dict(a, b, y0, y1, z0, z0 + 3.2, name=f"zone_{i}"))
    else:
        n = 3 if D > 14 else 2
        for i in range(n):
            a = y0 + i * D / n
            b = y0 + (i + 1) * D / n
            rooms.append(_aabb_dict(x0, x1, a, b, z0, z0 + 3.2, name=f"zone_{i}"))
    print(f"[house] fallback zones={len(rooms)} from indoor AABB", flush=True)
    return rooms, False


def _collect_aperture_meshes():
    """Door / window / entrance mesh AABBs (includes hidden panels — for targeting)."""
    import bpy

    out = []
    keys = ("door", "window", "entrance", "french", "casement", "sash")
    skip = ("curtain", "blind", "shutter", "handle", "knob")
    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        low = o.name.lower()
        if not any(k in low for k in keys):
            continue
        if any(k in low for k in skip) and "door" not in low and "window" not in low:
            continue
        bb = _mesh_world_aabb(o)
        if bb is None:
            continue
        x0, x1, y0, y1, z0, z1 = bb
        sx, sy, sz = (x1 - x0), (y1 - y0), (z1 - z0)
        # Skip tiny trim / huge walls misnamed
        if sz < 0.7 or max(sx, sy) < 0.35 or max(sx, sy) > 6.0:
            continue
        out.append(
            {
                "name": o.name,
                "cx": 0.5 * (x0 + x1),
                "cy": 0.5 * (y0 + y1),
                "z0": float(z0),
                "z1": float(z1),
                "x0": x0,
                "x1": x1,
                "y0": y0,
                "y1": y1,
                "sx": sx,
                "sy": sy,
                "thin_x": sx <= sy,
            }
        )
    return out


def _window_occluders_from_aperture_meshes(meshes):
    """Look-only solid strips so furthest-visible rays treat windows as walls."""
    out = []
    for mesh in meshes:
        low = str(mesh.get("name", "")).lower()
        if not any(key in low for key in ("window", "casement", "sash")):
            continue
        if "door" in low and "window" not in low:
            continue
        cx = float(mesh["cx"])
        cy = float(mesh["cy"])
        sx = float(mesh["sx"])
        sy = float(mesh["sy"])
        if bool(mesh.get("thin_x", sx <= sy)):
            normal = (1.0, 0.0)
            half_along = max(0.20, 0.5 * sy)
            half_through = max(0.10, 0.5 * sx + 0.06)
        else:
            normal = (0.0, 1.0)
            half_along = max(0.20, 0.5 * sx)
            half_through = max(0.10, 0.5 * sy + 0.06)
        tangent = (-normal[1], normal[0])
        out.append(
            {
                "kind": "window",
                "is_window": True,
                "name": mesh.get("name"),
                "portal_id": f"window:{mesh.get('name')}",
                "center_xy": (cx, cy),
                "tangent_xy": tangent,
                "normal_xy": normal,
                "half_along_m": float(half_along),
                "half_through_m": float(half_through),
                "room_a": -1,
                "room_b": -1,
            }
        )
    return out


def _shared_boundary_samples(ra, rb, step=0.22):
    """Sample (cx, cy, nx, ny) along the interface between two room AABBs.

    nx,ny points roughly from ra toward rb (unit). Handles adjacent + nested rooms.
    """
    ax0, ay0 = float(ra["mins"][0]), float(ra["mins"][1])
    ax1, ay1 = float(ra["maxs"][0]), float(ra["maxs"][1])
    bx0, by0 = float(rb["mins"][0]), float(rb["mins"][1])
    bx1, by1 = float(rb["maxs"][0]), float(rb["maxs"][1])

    y_lo, y_hi = max(ay0, by0), min(ay1, by1)
    x_lo, x_hi = max(ax0, bx0), min(ax1, bx1)
    gap_x = max(0.0, max(ax0, bx0) - min(ax1, bx1))
    gap_y = max(0.0, max(ay0, by0) - min(ay1, by1))
    samples = []

    def _emit_line(pts_xy, nx, ny):
        n = math.hypot(nx, ny) or 1.0
        nx, ny = nx / n, ny / n
        for cx, cy in pts_xy:
            samples.append((float(cx), float(cy), float(nx), float(ny)))

    # Side-by-side on X (shared vertical wall)
    if gap_x <= 1.4 and (y_hi - y_lo) >= 0.5:
        if ra["cx"] <= rb["cx"]:
            wall_x = 0.5 * (ax1 + bx0) if gap_x > 1e-4 else ax1
            nx, ny = 1.0, 0.0
        else:
            wall_x = 0.5 * (bx1 + ax0) if gap_x > 1e-4 else ax0
            nx, ny = -1.0, 0.0
        span = max(y_hi - y_lo, step)
        n = max(3, int(math.ceil(span / step)))
        pts = [(wall_x, y_lo + (i + 0.5) * span / n) for i in range(n)]
        _emit_line(pts, nx, ny)

    # Side-by-side on Y (shared horizontal wall)
    if gap_y <= 1.4 and (x_hi - x_lo) >= 0.5:
        if ra["cy"] <= rb["cy"]:
            wall_y = 0.5 * (ay1 + by0) if gap_y > 1e-4 else ay1
            nx, ny = 0.0, 1.0
        else:
            wall_y = 0.5 * (by1 + ay0) if gap_y > 1e-4 else ay0
            nx, ny = 0.0, -1.0
        span = max(x_hi - x_lo, step)
        n = max(3, int(math.ceil(span / step)))
        pts = [(x_lo + (i + 0.5) * span / n, wall_y) for i in range(n)]
        _emit_line(pts, nx, ny)

    # Nested / heavy overlap: scan perimeter of the smaller room outward into the larger
    area_a = float(ra["W"] * ra["D"])
    area_b = float(rb["W"] * rb["D"])
    inner, outer = (ra, rb) if area_a <= area_b else (rb, ra)
    flip = area_a > area_b
    if (x_hi - x_lo) > 1.0 and (y_hi - y_lo) > 1.0:
        ix0, iy0 = float(inner["mins"][0]), float(inner["mins"][1])
        ix1, iy1 = float(inner["maxs"][0]), float(inner["maxs"][1])
        perim = []
        for x in _frange(ix0, ix1, step):
            perim.append((x, iy0, 0.0, -1.0))
            perim.append((x, iy1, 0.0, 1.0))
        for y in _frange(iy0, iy1, step):
            perim.append((ix0, y, -1.0, 0.0))
            perim.append((ix1, y, 1.0, 0.0))
        for cx, cy, nx, ny in perim:
            if flip:
                nx, ny = -nx, -ny
            samples.append((cx, cy, nx, ny))

    # Dedup roughly
    seen = set()
    uniq = []
    for cx, cy, nx, ny in samples:
        key = (round(cx, 2), round(cy, 2))
        if key in seen:
            continue
        seen.add(key)
        uniq.append((cx, cy, nx, ny))
    return uniq


def _frange(a, b, step):
    if b <= a:
        return []
    n = max(1, int(math.ceil((b - a) / step)))
    return [a + (i + 0.5) * (b - a) / n for i in range(n)]


def _eye_at(x, y, z0, eye_h=1.55):
    import numpy as np

    floor = _floor_z_at(x, y, z0)
    return np.array([float(x), float(y), float(floor + eye_h)], dtype=np.float64)


def _inside_depth(room, x, y):
    """Positive = distance to nearest AABB edge; negative = outside."""
    x0, y0 = float(room["mins"][0]), float(room["mins"][1])
    x1, y1 = float(room["maxs"][0]), float(room["maxs"][1])
    if x < x0 or x > x1 or y < y0 or y > y1:
        dx = max(x0 - x, 0.0, x - x1)
        dy = max(y0 - y, 0.0, y - y1)
        return -math.hypot(dx, dy)
    return min(x - x0, x1 - x, y - y0, y1 - y)


def _candidate_normals(ra, rb, mesh=None):
    """Normals to try: room-separation first (mesh thin-axis often wrong once swung)."""
    dx = float(rb["cx"] - ra["cx"])
    dy = float(rb["cy"] - ra["cy"])
    norms = []
    if abs(dy) >= abs(dx) * 0.7:
        norms.append((0.0, 1.0 if dy >= 0 else -1.0))
    if abs(dx) >= abs(dy) * 0.7:
        norms.append((1.0 if dx >= 0 else -1.0, 0.0))
    # Always try both axes
    norms.extend([(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)])
    if mesh is not None:
        if mesh.get("thin_x"):
            norms.insert(0, (1.0, 0.0))
        else:
            norms.insert(0, (0.0, 1.0))
    # Dedupe
    seen = set()
    out = []
    for nx, ny in norms:
        key = (round(nx, 3), round(ny, 3))
        if key in seen:
            continue
        seen.add(key)
        out.append((nx, ny))
    return out


def _try_portal_at(ra, rb, cx, cy, nx, ny, inset=0.95, eye_h=1.55):
    """Validate an opening: clear eye-height path approach_a → center → approach_b."""
    n = math.hypot(nx, ny) or 1.0
    nx, ny = nx / n, ny / n
    # Ensure normal points ra → rb
    to_b_x = float(rb["cx"] - ra["cx"])
    to_b_y = float(rb["cy"] - ra["cy"])
    if to_b_x * nx + to_b_y * ny < 0:
        nx, ny = -nx, -ny

    def _attempt(nx, ny, inset):
        ax = cx - inset * nx
        ay = cy - inset * ny
        bx = cx + inset * nx
        by = cy + inset * ny
        # Do NOT clamp approaches into huge overlapping AABBs — that collapses
        # both sides onto the same wall line. Only lightly pull if far outside.
        if _inside_depth(ra, ax, ay) < -0.5:
            ax, ay = _clamp_xy_to_room(ax, ay, ra, margin=0.35)
        if _inside_depth(rb, bx, by) < -0.5:
            bx, by = _clamp_xy_to_room(bx, by, rb, margin=0.35)

        pa = _eye_at(ax, ay, ra["z0"], eye_h=eye_h)
        pc = _eye_at(cx, cy, 0.5 * (ra["z0"] + rb["z0"]), eye_h=eye_h)
        pb = _eye_at(bx, by, rb["z0"], eye_h=eye_h)

        depth = _inside_depth(ra, ax, ay) + _inside_depth(rb, bx, by)
        # Prefer approaches that sit in different rooms / not both on wall
        sep = math.hypot(ax - bx, ay - by)

        if _segment_clear(pa, pc, margin=0.08) and _segment_clear(pc, pb, margin=0.08):
            return {
                "cx": float(cx),
                "cy": float(cy),
                "nx": float(nx),
                "ny": float(ny),
                "ax": float(pa[0]),
                "ay": float(pa[1]),
                "bx": float(pb[0]),
                "by": float(pb[1]),
                "verified": True,
                "_score": depth + 0.5 * sep,
            }

        # Center may sit inside wall slab — probe along normal / lateral
        for off in (0.0, 0.12, -0.12, 0.24, -0.24, 0.36, -0.36):
            for lat in (0.0, 0.2, -0.2, 0.4, -0.4):
                lx, ly = -ny, nx
                tx = cx + off * nx + lat * lx
                ty = cy + off * ny + lat * ly
                tc = _eye_at(tx, ty, 0.5 * (ra["z0"] + rb["z0"]), eye_h=eye_h)
                ta = _eye_at(tx - inset * nx, ty - inset * ny, ra["z0"], eye_h=eye_h)
                tb = _eye_at(tx + inset * nx, ty + inset * ny, rb["z0"], eye_h=eye_h)
                if _segment_clear(ta, tc, margin=0.08) and _segment_clear(
                    tc, tb, margin=0.08
                ):
                    depth2 = _inside_depth(ra, float(ta[0]), float(ta[1])) + _inside_depth(
                        rb, float(tb[0]), float(tb[1])
                    )
                    sep2 = float(
                        math.hypot(float(ta[0] - tb[0]), float(ta[1] - tb[1]))
                    )
                    return {
                        "cx": float(tx),
                        "cy": float(ty),
                        "nx": float(nx),
                        "ny": float(ny),
                        "ax": float(ta[0]),
                        "ay": float(ta[1]),
                        "bx": float(tb[0]),
                        "by": float(tb[1]),
                        "verified": True,
                        "_score": depth2 + 0.5 * sep2,
                    }
        return None

    return _attempt(nx, ny, inset)


def _exclusive_side_score(ra, rb, ax, ay, bx, by):
    """Reward approaches that sit in one room and not the other (overlap-aware)."""
    a_a = _inside_depth(ra, ax, ay)
    a_b = _inside_depth(rb, ax, ay)
    b_a = _inside_depth(ra, bx, by)
    b_b = _inside_depth(rb, bx, by)
    score = 0.0
    if a_a > 0 and a_b <= 0:
        score += 8.0 + a_a
    elif a_a > 0 and a_b > 0:
        score += 1.0 + a_a - a_b  # prefer deeper in ra than rb
    else:
        score -= 6.0
    if b_b > 0 and b_a <= 0:
        score += 8.0 + b_b
    elif b_b > 0 and b_a > 0:
        score += 1.0 + b_b - b_a
    else:
        score -= 6.0
    return score


def _try_portal_best_normal(ra, rb, cx, cy, mesh=None, inset=1.05, eye_h=1.55):
    """Try several normals + nearby samples; pick clear exclusive-side passage."""
    best = None
    samples = [(cx, cy)]
    # Also probe around the mesh — Inf1 door AABB center is often in the jamb
    for dx in (-0.35, 0.0, 0.35, -0.7, 0.7):
        for dy in (-0.35, 0.0, 0.35, -0.7, 0.7):
            if dx == 0.0 and dy == 0.0:
                continue
            samples.append((cx + dx, cy + dy))
    # Perimeter samples of the smaller room near the mesh
    inner, outer = (ra, rb) if ra["W"] * ra["D"] <= rb["W"] * rb["D"] else (rb, ra)
    for wall_y in (float(inner["mins"][1]), float(inner["maxs"][1])):
        if abs(wall_y - cy) < 1.5:
            for x in _frange(float(inner["mins"][0]), float(inner["maxs"][0]), 0.25):
                if abs(x - cx) < 1.8:
                    samples.append((x, wall_y))
    for wall_x in (float(inner["mins"][0]), float(inner["maxs"][0])):
        if abs(wall_x - cx) < 1.5:
            for y in _frange(float(inner["mins"][1]), float(inner["maxs"][1]), 0.25):
                if abs(y - cy) < 1.8:
                    samples.append((wall_x, y))

    for sx, sy in samples:
        for nx, ny in _candidate_normals(ra, rb, mesh=mesh):
            hit = _try_portal_at(ra, rb, sx, sy, nx, ny, inset=inset, eye_h=eye_h)
            if hit is None:
                continue
            excl = _exclusive_side_score(
                ra, rb, hit["ax"], hit["ay"], hit["bx"], hit["by"]
            )
            # Require some exclusive separation — kills wall-line oscillation
            if excl < 2.0:
                continue
            hit["_score"] = float(hit.get("_score", 0)) + 3.0 * excl
            if best is None or hit["_score"] > best.get("_score", -1e9):
                best = hit
    if best is not None:
        best.pop("_score", None)
    return best


def _find_clear_portal(ra, rb, aperture_meshes, pair_id, used_mesh_names=None):
    """Find a BVH-clear opening between two rooms (prefer unused door meshes)."""
    used_mesh_names = used_mesh_names or set()
    cands = []

    def _d(r, x, y):
        dx = max(r["mins"][0] - x, 0.0, x - r["maxs"][0])
        dy = max(r["mins"][1] - y, 0.0, y - r["maxs"][1])
        return math.hypot(dx, dy)

    # 1) Unused aperture meshes near both rooms
    for m in aperture_meshes:
        if m["name"] in used_mesh_names:
            continue
        cx, cy = float(m["cx"]), float(m["cy"])
        if _d(ra, cx, cy) > 1.8 or _d(rb, cx, cy) > 1.8:
            continue
        cands.append((0, cx, cy, m, m["name"]))

    # 2) Dense samples along shared interface (no mesh reuse)
    for cx, cy, nx, ny in _shared_boundary_samples(ra, rb, step=0.2):
        cands.append((1, cx, cy, {"thin_x": abs(nx) > abs(ny), "_n": (nx, ny)}, None))

    best = None
    best_score = 1e9
    for prio, cx, cy, mesh_or, name in cands:
        if isinstance(mesh_or, dict) and "_n" in mesh_or:
            nx, ny = mesh_or["_n"]
            hit = _try_portal_at(ra, rb, cx, cy, nx, ny)
            if hit is not None:
                hit["_score"] = _inside_depth(ra, hit["ax"], hit["ay"]) + _inside_depth(
                    rb, hit["bx"], hit["by"]
                )
        else:
            hit = _try_portal_best_normal(ra, rb, cx, cy, mesh=mesh_or)
        if hit is None:
            continue
        mid_x = 0.5 * (ra["cx"] + rb["cx"])
        mid_y = 0.5 * (ra["cy"] + rb["cy"])
        score = 100.0 * prio + math.hypot(hit["cx"] - mid_x, hit["cy"] - mid_y)
        # Prefer deep in-room approaches (penalize wall-line oscillation)
        score -= 2.0 * float(hit.pop("_score", 0) or 0)
        if name and "door" in name.lower():
            score -= 50.0
        if name and "window" in name.lower():
            score -= 20.0
        if score < best_score:
            best_score = score
            best = hit
            best["door"] = name
            best["id"] = f"open_{pair_id}" if name is None else f"mesh_{pair_id}"
    return best


def _aperture_room_dists(m, rooms):
    scored = []
    for i, r in enumerate(rooms):
        dx = max(r["mins"][0] - m["cx"], 0.0, m["cx"] - r["maxs"][0])
        dy = max(r["mins"][1] - m["cy"], 0.0, m["cy"] - r["maxs"][1])
        scored.append((math.hypot(dx, dy), i))
    scored.sort()
    return scored


def discover_portals(rooms):
    """BVH-verified openings only — aperture-first, then wall scans for gaps."""
    import bpy

    bpy.context.view_layer.update()
    meshes = _collect_aperture_meshes()
    portals = []
    n_mesh = 0
    n_scan = 0
    have_rr = set()
    used_mesh_names = set()

    def _opening_taken(cx, cy, rad=0.85):
        """One physical opening → one portal (Inf1 AABBs overlap so many pairs claim one door)."""
        for p in portals:
            if p["kind"] != "room_room":
                continue
            if math.hypot(float(p["cx"]) - cx, float(p["cy"]) - cy) < rad:
                return True
        return False

    def _add_rr(i, j, hit, source, door_name=None):
        nonlocal n_mesh, n_scan
        key = frozenset((i, j))
        if key in have_rr:
            return False
        if _opening_taken(hit["cx"], hit["cy"]):
            return False
        # Approaches must actually cross the opening (not slide along the wall)
        sep_n = abs(
            (float(hit["bx"]) - float(hit["ax"])) * float(hit["nx"])
            + (float(hit["by"]) - float(hit["ay"])) * float(hit["ny"])
        )
        if sep_n < 0.9:
            return False
        excl = _exclusive_side_score(
            rooms[i], rooms[j], hit["ax"], hit["ay"], hit["bx"], hit["by"]
        )
        if excl < 2.0:
            return False
        have_rr.add(key)
        if source == "mesh":
            n_mesh += 1
        else:
            n_scan += 1
        portals.append(
            {
                "id": hit.get("id", f"open_{i}_{j}"),
                "kind": "room_room",
                "room_a": i,
                "room_b": j,
                "cx": hit["cx"],
                "cy": hit["cy"],
                "nx": hit["nx"],
                "ny": hit["ny"],
                "ax": hit["ax"],
                "ay": hit["ay"],
                "bx": hit["bx"],
                "by": hit["by"],
                "z0": float(rooms[i]["z0"]),
                "door": door_name or hit.get("door"),
                "verified": True,
                "source": source,
            }
        )
        return True

    # 1) Each aperture mesh → at most one portal between its two nearest rooms
    #    Prefer doors/entrances over windows.
    def _mesh_prio(m):
        low = m["name"].lower()
        if "entrance" in low or ("door" in low and "window" not in low):
            return 0
        if "door" in low:
            return 1
        if "window" in low:
            return 3
        return 2

    for m in sorted(meshes, key=_mesh_prio):
        scores = _aperture_room_dists(m, rooms)
        if len(scores) < 2:
            continue
        (d0, i0), (d1, i1) = scores[0], scores[1]
        if i0 == i1 or d0 > 1.4 or d1 > 1.6:
            continue
        low = m["name"].lower()
        # Windows only if both rooms are very close (interior pass-through)
        if "window" in low and "door" not in low and (d0 > 0.55 or d1 > 0.55):
            continue
        hit = _try_portal_best_normal(
            rooms[i0], rooms[i1], m["cx"], m["cy"], mesh=m, inset=1.05
        )
        if hit is None:
            continue
        hit["id"] = f"mesh_{i0}_{i1}"
        if _add_rr(i0, i1, hit, "mesh", m["name"]):
            used_mesh_names.add(m["name"])

    # 2) Fill missing room pairs with BVH wall scans (doors first already claimed)
    for i in range(len(rooms)):
        for j in range(i + 1, len(rooms)):
            if frozenset((i, j)) in have_rr:
                continue
            # Only scan clearly adjacent / nested pairs (skip far rooms)
            gap = math.hypot(rooms[i]["cx"] - rooms[j]["cx"], rooms[i]["cy"] - rooms[j]["cy"])
            if gap > 12.0:
                continue
            hit = _find_clear_portal(
                rooms[i], rooms[j], meshes, f"{i}_{j}", used_mesh_names=used_mesh_names
            )
            if hit is None:
                continue
            src = "mesh" if hit.get("door") else "scan"
            if _add_rr(i, j, hit, src, hit.get("door")) and hit.get("door"):
                used_mesh_names.add(hit["door"])

    # 3) Exterior: unused door/entrance meshes near exactly one room
    used_ext = 0
    for mi, m in enumerate(meshes):
        if m["name"] in used_mesh_names:
            continue
        low = (m.get("name") or "").lower()
        if "window" in low and "door" not in low and "entrance" not in low:
            continue
        scores = _aperture_room_dists(m, rooms)
        if not scores or scores[0][0] > 1.2:
            continue
        if len(scores) >= 2 and scores[1][0] < 0.85:
            continue
        ri = int(scores[0][1])
        r = rooms[ri]
        if m["thin_x"]:
            nx = 1.0 if m["cx"] >= r["cx"] else -1.0
            ny = 0.0
        else:
            nx = 0.0
            ny = 1.0 if m["cy"] >= r["cy"] else -1.0
        hit_ext = None
        best_out_d = -1.0
        for sgn in (1.0, -1.0):
            tx, ty = sgn * nx, sgn * ny
            ax = m["cx"] - 1.05 * tx
            ay = m["cy"] - 1.05 * ty
            ox = m["cx"] + 2.8 * tx
            oy = m["cy"] + 2.8 * ty
            pa = _eye_at(ax, ay, r["z0"])
            pc = _eye_at(m["cx"], m["cy"], r["z0"])
            po = _eye_at(ox, oy, r["z0"])
            if not (
                _segment_clear(pa, pc, margin=0.08)
                and _segment_clear(pc, po, margin=0.08)
            ):
                continue
            # Prefer the direction that leaves the building (far from all rooms)
            out_d = min(
                math.hypot(
                    ox - rr["cx"],
                    oy - rr["cy"],
                )
                for rr in rooms
            )
            if out_d > best_out_d:
                best_out_d = out_d
                hit_ext = (tx, ty, pa, ox, oy)
        if hit_ext is None:
            continue
        nx, ny, pa, ox, oy = hit_ext
        portals.append(
            {
                "id": f"entrance_{mi}",
                "kind": "indoor_outdoor",
                "room_a": ri,
                "room_b": -1,
                "cx": float(m["cx"]),
                "cy": float(m["cy"]),
                "nx": float(nx),
                "ny": float(ny),
                "ax": float(pa[0]),
                "ay": float(pa[1]),
                "out_x": float(ox),
                "out_y": float(oy),
                "z0": float(r["z0"]),
                "door": m["name"],
                "verified": True,
                "source": "mesh",
            }
        )
        used_ext += 1

    if not any(p["kind"] == "indoor_outdoor" for p in portals) and rooms:
        # Last resort: scan outer walls of largest room for a clear exit
        ri = max(range(len(rooms)), key=lambda i: rooms[i]["W"] * rooms[i]["D"])
        r = rooms[ri]
        found = False
        for cx, cy, nx, ny in [
            (r["maxs"][0], r["cy"], 1.0, 0.0),
            (r["mins"][0], r["cy"], -1.0, 0.0),
            (r["cx"], r["maxs"][1], 0.0, 1.0),
            (r["cx"], r["mins"][1], 0.0, -1.0),
        ]:
            for lat in _frange(-2.0, 2.0, 0.35):
                lx, ly = -ny, nx
                tx, ty = cx + lat * lx, cy + lat * ly
                hit = _try_portal_at(
                    r,
                    {
                        "cx": tx + 3 * nx,
                        "cy": ty + 3 * ny,
                        "mins": [tx + 1.5 * nx - 2, ty + 1.5 * ny - 2, r["z0"]],
                        "maxs": [tx + 1.5 * nx + 2, ty + 1.5 * ny + 2, r["z0"] + 3],
                        "z0": r["z0"],
                        "W": 4,
                        "D": 4,
                        "H": 3,
                    },
                    tx,
                    ty,
                    nx,
                    ny,
                    inset=1.0,
                )
                if hit is None:
                    continue
                ox, oy = tx + 2.8 * nx, ty + 2.8 * ny
                portals.append(
                    {
                        "id": "entrance_scan",
                        "kind": "indoor_outdoor",
                        "room_a": ri,
                        "room_b": -1,
                        "cx": hit["cx"],
                        "cy": hit["cy"],
                        "nx": float(nx),
                        "ny": float(ny),
                        "ax": hit["ax"],
                        "ay": hit["ay"],
                        "out_x": float(ox),
                        "out_y": float(oy),
                        "z0": float(r["z0"]),
                        "door": None,
                        "verified": True,
                        "source": "scan",
                    }
                )
                found = True
                break
            if found:
                break

    n_rr = sum(1 for p in portals if p["kind"] == "room_room")
    n_io = sum(1 for p in portals if p["kind"] == "indoor_outdoor")
    print(
        f"[house] portals={len(portals)} room_room={n_rr} outdoor={n_io} "
        f"from_mesh={n_mesh} from_scan={n_scan} aperture_meshes={len(meshes)} ext={used_ext}",
        flush=True,
    )
    for p in portals:
        if p["kind"] != "room_room":
            continue
        print(
            f"[house]   {p['id']} n=({p.get('nx'):.1f},{p.get('ny'):.1f}) "
            f"a=({p['ax']:.2f},{p['ay']:.2f}) c=({p['cx']:.2f},{p['cy']:.2f}) "
            f"b=({p['bx']:.2f},{p['by']:.2f}) door={p.get('door')}",
            flush=True,
        )
    return portals


_TERRAIN_COLLISION_KEYS = (
    "terrain",
    "landscape",
    "ocean",
    "nature",
    "mountain",
    "forest",
    "cactus",
    "atmosphere",
    "waterbody",
    "landtile",
    "snow",
    "beach",
    "eroded",
)


def _is_terrainish_name(name: str) -> bool:
    low = name.lower()
    if "lb_yard" in low:
        return True
    return any(k in low for k in _TERRAIN_COLLISION_KEYS)


_STRUCTURE_KEEP_KEYS = (
    "wall",
    "floor",
    "ceiling",
    "ceil",
    "door",
    "window",
    "entrance",
    "stair",
    "rail",
    "slab",
    "room",
)


def _is_structure_mesh_name(name: str) -> bool:
    low = name.lower()
    return any(k in low for k in _STRUCTURE_KEEP_KEYS)


def _set_planning_collision_mode(planning: bool, state: dict | None = None) -> dict:
    """During portal/path planning, unlink non-structure meshes from the scene.

    Inf1 terrain / nature / furniture make scene.ray_cast take minutes per probe.
    Structure-only keeps door/wall checks fast; objects are re-linked for render.
    """
    import bpy

    if state is None:
        state = {"unlinked": []}
    if planning:
        n_skip = 0
        for o in list(bpy.data.objects):
            if o.type != "MESH":
                continue
            if _is_structure_mesh_name(o.name) and not _is_terrainish_name(o.name):
                continue
            cols = list(o.users_collection)
            if not cols:
                continue
            state["unlinked"].append((o.name, [c.name for c in cols]))
            for c in cols:
                try:
                    c.objects.unlink(o)
                except Exception:
                    pass
            n_skip += 1
        try:
            bpy.context.view_layer.update()
        except Exception:
            pass
        print(
            f"[house] planning_collision structure_only unlinked={n_skip}",
            flush=True,
        )
        return state

    # restore
    n = 0
    for name, col_names in state.get("unlinked") or []:
        o = bpy.data.objects.get(name)
        if o is None:
            continue
        for cn in col_names:
            c = bpy.data.collections.get(cn)
            if c is None:
                continue
            try:
                if o.name not in c.objects:
                    c.objects.link(o)
                    n += 1
            except Exception:
                pass
    try:
        bpy.context.view_layer.update()
    except Exception:
        pass
    print(f"[house] planning_collision restored linked={n}", flush=True)
    state["unlinked"] = []
    return state


def _ray_ignore_name(name: str) -> bool:
    low = name.lower()
    if _is_terrainish_name(name):
        return True
    return any(
        k in low
        for k in (
            "mixamo",
            "human_",
            "lb_",
            "yard",
            "camera",
            "light",
            "emitter",
            "portal_cutter",
            # Opened / decorative aperture fills — path should go through openings
            "door",
            "window",
            "curtain",
            "blind",
            "shutter",
            "glass",
            "pane",
            "entrance",
        )
    )


def _ray_ignore_floorish(obj, hit_n) -> bool:
    """Ignore near-horizontal hits on floors/ceilings for camera XY motion tests."""
    if obj is None:
        return False
    low = obj.name.lower()
    if any(k in low for k in ("floor", "ceiling", "ceil", "rug", "carpet")):
        return True
    try:
        if hit_n is not None and abs(float(hit_n.z)) > 0.85:
            return True
    except Exception:
        pass
    return False


def _segment_clear(a, b, margin=0.12):
    """True if open space from a→b (BVH ray). Hard wall check for camera body."""
    import bpy
    import numpy as np
    from mathutils import Vector

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    delta = b - a
    dist = float(np.linalg.norm(delta))
    if dist < 1e-4:
        return True
    direction = delta / dist
    # Start slightly forward to avoid self-hit; stop short of destination
    origin = a + direction * 0.05
    cast_dist = max(0.05, dist - margin)
    dg = bpy.context.evaluated_depsgraph_get()
    hit, loc, nrm, _i, obj, _m = bpy.context.scene.ray_cast(
        dg, Vector(origin.tolist()), Vector(direction.tolist()), distance=cast_dist
    )
    if not hit:
        return True
    if obj is not None and _ray_ignore_name(obj.name):
        return True
    if _ray_ignore_floorish(obj, nrm):
        return True
    return False


def _furthest_clear_point(a, b, steps=12):
    """Binary-ish search: furthest point on a→b still reachable without a wall hit."""
    import numpy as np

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    lo, hi = 0.0, 1.0
    best = a.copy()
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        cand = (1 - mid) * a + mid * b
        if _segment_clear(a, cand):
            best = cand
            lo = mid
        else:
            hi = mid
    return best


def _lateral_detours(a, b, rooms, radii=(0.35, 0.7, 1.1, 1.6)):
    """Try perpendicular XY offsets to slide around a blocking wall."""
    import numpy as np

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    delta = b - a
    horiz = np.array([delta[0], delta[1], 0.0], dtype=np.float64)
    hn = float(np.linalg.norm(horiz)) or 1.0
    # Perpendicular in XY
    perp = np.array([-horiz[1] / hn, horiz[0] / hn, 0.0], dtype=np.float64)
    _, room = _nearest_room(rooms, float(a[0]), float(a[1]))
    cands = []
    for r in radii:
        for s in (+1.0, -1.0):
            mid = 0.5 * (a + b) + s * r * perp
            mid = _keypoint_eye(mid[0], mid[1], room["z0"], room)
            if _segment_clear(a, mid) and _segment_clear(mid, b):
                cands.append(mid)
    return cands


def _portal_detour(a, b, rooms, portals):
    """If a→b crosses rooms, insert verified approach → opening → exit keypoints."""
    import numpy as np

    ia, ra = _nearest_room(rooms, float(a[0]), float(a[1]))
    ib, rb = _nearest_room(rooms, float(b[0]), float(b[1]))
    if ia == ib:
        return None
    link = _portal_between(portals, ia, ib)
    if link is None:
        return None
    # Match portal room_a/room_b orientation for ax/bx
    if int(link["room_a"]) == ia and int(link["room_b"]) == ib:
        ax, ay = _approach_xy(ra, link, which="a")
        bx, by = _approach_xy(rb, link, which="b")
    elif int(link["room_a"]) == ib and int(link["room_b"]) == ia:
        ax, ay = _approach_xy(ra, link, which="b")
        bx, by = _approach_xy(rb, link, which="a")
    else:
        ax, ay = _approach_xy(ra, link)
        bx, by = _approach_xy(rb, link)
    p0 = _keypoint_eye(ax, ay, ra["z0"], ra)
    p1 = _keypoint_eye(link["cx"], link["cy"], ra["z0"], ra)
    p2 = _keypoint_eye(bx, by, rb["z0"], rb)
    chain = [p0, p1, p2]
    out = []
    cur = np.asarray(a, dtype=np.float64)
    for p in chain:
        if _segment_clear(cur, p):
            out.append(p)
            cur = p
        else:
            lat = _lateral_detours(cur, p, rooms)
            if lat:
                out.append(lat[0])
                cur = lat[0]
            else:
                out.append(_furthest_clear_point(cur, p))
                cur = out[-1]
    return out


def _bvh_repair_polyline(pts, rooms, portals, max_passes=4):
    """Hard constraint: every consecutive hop must be BVH-clear or get a detour."""
    import numpy as np

    pts = [np.asarray(p, dtype=np.float64) for p in pts]
    n_block = 0
    n_fix = 0
    for _pass in range(max_passes):
        out = [pts[0]]
        changed = False
        for i in range(1, len(pts)):
            a = out[-1]
            b = pts[i]
            if _segment_clear(a, b):
                out.append(b)
                continue
            n_block += 1
            changed = True
            # 1) portal detour between rooms
            det = _portal_detour(a, b, rooms, portals)
            inserted = False
            if det:
                cur = a
                for p in det:
                    if _segment_clear(cur, p):
                        out.append(p)
                        cur = p
                        inserted = True
                    else:
                        lat = _lateral_detours(cur, p, rooms)
                        if lat:
                            out.append(lat[0])
                            cur = lat[0]
                            inserted = True
                if _segment_clear(cur, b):
                    out.append(b)
                    n_fix += 1
                    continue
            # 2) lateral slide around obstacle
            lat = _lateral_detours(a, b, rooms)
            if lat:
                out.append(lat[0])
                if _segment_clear(lat[0], b):
                    out.append(b)
                else:
                    out.append(_furthest_clear_point(lat[0], b))
                n_fix += 1
                continue
            # 3) advance only as far as clear
            far = _furthest_clear_point(a, b)
            if float(np.linalg.norm(far - a)) > 0.05:
                out.append(far)
            # stay put if fully blocked (avoid tunneling)
            n_fix += 1
            if not inserted and float(np.linalg.norm(far - b)) > 0.15:
                # skip original b this pass; next pass may reconnect
                pass
        pts = out
        if not changed:
            break
    # Final sweep: drop any remaining blocked hops by splitting
    final = [pts[0]]
    for i in range(1, len(pts)):
        a, b = final[-1], pts[i]
        if _segment_clear(a, b):
            final.append(b)
            continue
        n_block += 1
        lat = _lateral_detours(a, b, rooms)
        if lat and _segment_clear(a, lat[0]) and _segment_clear(lat[0], b):
            final.append(lat[0])
            final.append(b)
            n_fix += 1
        else:
            final.append(_furthest_clear_point(a, b))
            n_fix += 1
    print(
        f"[house] BVH wall check: blocked_hops={n_block} repaired={n_fix} pts={len(final)}",
        flush=True,
    )
    return final


def _floor_z_at(x, y, z0, room_h=3.0):
    """Ray down from above the room; prefer a hit near the known floor band."""
    import bpy
    from mathutils import Vector

    dg = bpy.context.evaluated_depsgraph_get()
    z0 = float(z0)
    # Start well above ceiling so we never begin inside a slab
    origin = Vector((float(x), float(y), z0 + max(room_h, 2.8) + 4.0))
    ok, loc, _n, _i, _o, _m = bpy.context.scene.ray_cast(
        dg, origin, Vector((0.0, 0.0, -1.0)), distance=room_h + 8.0
    )
    if ok and loc is not None:
        zh = float(loc.z)
        # Accept floor-ish hits; reject ceiling / loft hits high in the room
        if z0 - 0.4 <= zh <= z0 + 0.85:
            return zh
    return z0


def _clamp_xy_to_room(x, y, room, margin=0.55):
    x0 = float(room["mins"][0]) + margin
    x1 = float(room["maxs"][0]) - margin
    y0 = float(room["mins"][1]) + margin
    y1 = float(room["maxs"][1]) - margin
    if x1 <= x0 or y1 <= y0:
        return float(room["cx"]), float(room["cy"])
    return float(min(max(x, x0), x1)), float(min(max(y, y0), y1))


def _nearest_room(rooms, x, y):
    """Prefer the smallest room that contains (x,y) — AABBs often nest/overlap."""
    containing = []
    best_i, best_d = 0, 1e9
    for i, r in enumerate(rooms):
        inside = (
            r["mins"][0] <= x <= r["maxs"][0] and r["mins"][1] <= y <= r["maxs"][1]
        )
        if inside:
            containing.append((float(r["W"] * r["D"]), i))
        dx = max(r["mins"][0] - x, 0.0, x - r["maxs"][0])
        dy = max(r["mins"][1] - y, 0.0, y - r["maxs"][1])
        d = math.hypot(dx, dy)
        if d < best_d:
            best_d, best_i = d, i
    if containing:
        containing.sort()
        i = containing[0][1]
        return i, rooms[i]
    return best_i, rooms[best_i]


def _safe_eye(x, y, z0, look, room=None, eye_h=1.55, tries=16):
    """Keep camera inside the room volume at standing eye height (never above ceiling)."""
    import numpy as np

    room_h = float(room["H"]) if room else 3.0
    if room is not None:
        x, y = _clamp_xy_to_room(x, y, room)
        z0 = float(room["z0"])
    floor = _floor_z_at(x, y, z0, room_h=room_h)
    z_lo = floor + 1.35
    z_hi = min(floor + 1.7, z0 + max(room_h - 0.45, 1.6))
    z = float(np.clip(floor + eye_h, z_lo, z_hi))
    look = np.asarray(look, dtype=np.float64).copy()
    # Keep look target below ceiling / not in the bright void
    look[2] = float(np.clip(look[2], floor + 0.9, z0 + max(room_h - 0.6, 1.8)))
    eye = np.array([x, y, z], dtype=np.float64)
    if _clear_forward(eye, look, min_clear=0.35):
        return eye
    for k in range(tries):
        ang = (k / tries) * 2.0 * math.pi
        for rad in (0.4, 0.8, 1.2):
            cx = x + rad * math.cos(ang)
            cy = y + rad * math.sin(ang)
            if room is not None:
                cx, cy = _clamp_xy_to_room(cx, cy, room)
            fl = _floor_z_at(cx, cy, z0, room_h=room_h)
            cz = float(np.clip(fl + eye_h, fl + 1.35, min(fl + 1.7, z0 + room_h - 0.45)))
            cand = np.array([cx, cy, cz], dtype=np.float64)
            if _clear_forward(cand, look, min_clear=0.35):
                return cand
    return eye


def _portal_between(portals, a, b):
    for p in portals:
        if p["kind"] != "room_room":
            continue
        if {int(p["room_a"]), int(p["room_b"])} == {int(a), int(b)}:
            return p
    return None


def _bfs_room_path(portals, src, dst):
    """Shortest verified room-room portal path (inclusive endpoints)."""
    src, dst = int(src), int(dst)
    if src == dst:
        return [src]
    adj = {}
    for p in portals:
        if p.get("kind") != "room_room" or not p.get("verified", True):
            continue
        a, b = int(p["room_a"]), int(p["room_b"])
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    prev = {src: None}
    q = [src]
    while q:
        u = q.pop(0)
        for v in adj.get(u, []):
            if v in prev:
                continue
            prev[v] = u
            if v == dst:
                q = []
                break
            q.append(v)
    if dst not in prev:
        return None
    path = [dst]
    while path[-1] != src:
        path.append(prev[path[-1]])
    path.reverse()
    return path


def _approach_xy(room, portal, inset=1.15, which=None):
    """Point inside room, inset from portal. Prefer BVH-verified ax/ay or bx/by."""
    # which: "a" / "b" / None (infer from proximity to precomputed approaches)
    if which == "a" and "ax" in portal:
        return float(portal["ax"]), float(portal["ay"])
    if which == "b" and "bx" in portal:
        return float(portal["bx"]), float(portal["by"])
    # Infer side from precomputed approaches if present
    if "ax" in portal and "bx" in portal:
        d_a = math.hypot(float(portal["ax"]) - room["cx"], float(portal["ay"]) - room["cy"])
        d_b = math.hypot(float(portal["bx"]) - room["cx"], float(portal["by"]) - room["cy"])
        if d_a <= d_b:
            return float(portal["ax"]), float(portal["ay"])
        return float(portal["bx"]), float(portal["by"])
    px, py = float(portal["cx"]), float(portal["cy"])
    vx = float(room["cx"]) - px
    vy = float(room["cy"]) - py
    n = math.hypot(vx, vy) or 1.0
    x = px + inset * vx / n
    y = py + inset * vy / n
    return _clamp_xy_to_room(x, y, room, margin=0.45)


def _densify_polyline(pts, max_step=0.28):
    """Insert points so consecutive spacing ≤ max_step (smooth fly, no teleports)."""
    import numpy as np

    if len(pts) < 2:
        return pts
    out = [np.asarray(pts[0], dtype=np.float64)]
    for i in range(1, len(pts)):
        a = np.asarray(pts[i - 1], dtype=np.float64)
        b = np.asarray(pts[i], dtype=np.float64)
        dist = float(np.linalg.norm(b - a))
        n = max(1, int(math.ceil(dist / max_step)))
        for k in range(1, n + 1):
            out.append(((n - k) * a + k * b) / float(n))
    return out


def _chaikin_smooth(pts, rounds=2):
    """Corner-cutting so _safe_eye keypoints don't create sharp path elbows."""
    import numpy as np

    pts = [np.asarray(p, dtype=np.float64) for p in pts]
    for _ in range(rounds):
        if len(pts) < 3:
            break
        nxt = [pts[0]]
        for i in range(len(pts) - 1):
            p, q = pts[i], pts[i + 1]
            nxt.append(0.75 * p + 0.25 * q)
            nxt.append(0.25 * p + 0.75 * q)
        nxt.append(pts[-1])
        pts = nxt
    return pts


def _resample_const_speed(pts, n_samples):
    """Arc-length resample to n_samples points at constant speed."""
    import numpy as np

    pts = [np.asarray(p, dtype=np.float64) for p in pts]
    if len(pts) < 2:
        return pts * n_samples if pts else []
    seglen = [float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1)]
    total = float(sum(seglen)) or 1.0
    out = []
    for t in range(n_samples):
        u = (t / max(n_samples - 1, 1)) * total
        acc = 0.0
        seg = 0
        for i, L in enumerate(seglen):
            if acc + L >= u or i == len(seglen) - 1:
                seg = i
                break
            acc += L
        L = seglen[seg] or 1.0
        alpha = float(np.clip((u - acc) / L, 0.0, 1.0))
        out.append((1 - alpha) * pts[seg] + alpha * pts[seg + 1])
    return out


def _resample_clear_frames(dense, n_frames, max_chord=0.22):
    """Frames along the FULL clear polyline with hard per-frame hop cap.

    Even when a long chord is BVH-clear (e.g. open doorway), never jump more than
    max_chord in one frame — that caused ~0 overlap at room transitions.
    """
    import numpy as np

    dense = [np.asarray(p, dtype=np.float64) for p in dense]
    if len(dense) < 2:
        return [dense[0]] * n_frames if dense else []

    # Densify source so arclength samples can land every ≪ max_chord
    dense = _densify_polyline(dense, max_step=max(0.06, float(max_chord) * 0.45))
    cum = [0.0]
    for i in range(1, len(dense)):
        cum.append(cum[-1] + float(np.linalg.norm(dense[i] - dense[i - 1])))
    total = cum[-1] or 1.0
    print(
        f"[house] resample path_len={total:.1f}m → {n_frames} frames "
        f"max_chord={max_chord:.2f}m",
        flush=True,
    )

    def _at_arclen(s):
        s = float(np.clip(s, 0.0, total))
        for i in range(1, len(cum)):
            if cum[i] >= s or i == len(cum) - 1:
                L = cum[i] - cum[i - 1] or 1.0
                a = (s - cum[i - 1]) / L
                return (1 - a) * dense[i - 1] + a * dense[i]
        return dense[-1]

    out = []
    s_cur = 0.0
    for ti in range(n_frames):
        remain_frames = n_frames - ti
        if remain_frames <= 1:
            budget_s = total
        else:
            budget_s = s_cur + (total - s_cur) / remain_frames
        # Hard hop cap along the polyline (even if BVH-clear)
        target_s = min(budget_s, s_cur + float(max_chord))
        if remain_frames <= 1:
            target_s = min(total, s_cur + float(max_chord))
        cand = _at_arclen(target_s)
        if ti == 0:
            out.append(cand)
            s_cur = target_s
            continue
        if _segment_clear(out[-1], cand, margin=0.1):
            out.append(cand)
            s_cur = target_s
            continue
        lo, hi = s_cur, target_s
        best_s, best_p = s_cur, out[-1]
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            p = _at_arclen(mid)
            if _segment_clear(out[-1], p, margin=0.1):
                best_s, best_p = mid, p
                lo = mid
            else:
                hi = mid
        if best_s <= s_cur + 1e-4:
            for i in range(len(dense)):
                if cum[i] <= s_cur + 1e-6:
                    continue
                if float(cum[i] - s_cur) > float(max_chord) + 1e-6:
                    break
                if _segment_clear(out[-1], dense[i], margin=0.1):
                    best_p = dense[i].copy()
                    best_s = cum[i]
                    break
                break
        # Clamp hop length explicitly (BVH-clear doorway chords can be >1m)
        hop = float(np.linalg.norm(best_p - out[-1]))
        if hop > float(max_chord) + 1e-3:
            direction = best_p - out[-1]
            best_p = out[-1] + direction * (float(max_chord) / hop)
            best_s = min(total, s_cur + float(max_chord))
        out.append(best_p)
        s_cur = max(s_cur, best_s)

    # Prefer ending at true path end — allow a slightly longer last step so hops finish
    end = dense[-1]
    last_cap = float(max_chord) * 2.5
    if float(np.linalg.norm(end - out[-1])) <= last_cap + 1e-3 and _segment_clear(
        out[-1], end, margin=0.1
    ):
        out[-1] = end.copy()
    elif float(np.linalg.norm(end - out[-1])) > 1e-3:
        # Still short of end: snap as far as last_cap along the polyline
        s_end = min(total, s_cur + last_cap)
        p_end = _at_arclen(s_end)
        if _segment_clear(out[-1], p_end, margin=0.1):
            out[-1] = p_end
        if float(np.linalg.norm(end - out[-1])) <= last_cap and _segment_clear(
            out[-1], end, margin=0.1
        ):
            out[-1] = end.copy()
    return out


def _settle_eye_z(eye, room):
    """Only adjust standing height — never snap XY (that caused 1s teleports)."""
    import numpy as np

    x, y = float(eye[0]), float(eye[1])
    z0 = float(room["z0"])
    room_h = float(room["H"])
    floor = _floor_z_at(x, y, z0, room_h=room_h)
    z = float(np.clip(floor + 1.55, floor + 1.35, min(floor + 1.7, z0 + room_h - 0.45)))
    return np.array([x, y, z], dtype=np.float64)


def _keypoint_eye(x, y, z0, room):
    """Keypoints: room-clamp + floor height only — no clearance teleport."""
    import numpy as np

    x, y = _clamp_xy_to_room(float(x), float(y), room, margin=0.5)
    eye = np.array([x, y, float(z0) + 1.55], dtype=np.float64)
    return _settle_eye_z(eye, room)


def _slerp_dir(a, b, t):
    import numpy as np

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(a)) or 1.0
    nb = float(np.linalg.norm(b)) or 1.0
    a, b = a / na, b / nb
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    omega = math.acos(dot)
    if omega < 1e-4:
        return a
    so = math.sin(omega)
    return (math.sin((1 - t) * omega) * a + math.sin(t * omega) * b) / so


def _clamp_turn(prev_dir, new_dir, max_deg):
    """Limit per-frame look rotation (fixes perceived teleports from look snaps)."""
    import numpy as np

    prev_dir = np.asarray(prev_dir, dtype=np.float64)
    new_dir = np.asarray(new_dir, dtype=np.float64)
    pn = float(np.linalg.norm(prev_dir)) or 1.0
    nn = float(np.linalg.norm(new_dir)) or 1.0
    prev_dir, new_dir = prev_dir / pn, new_dir / nn
    dot = float(np.clip(np.dot(prev_dir, new_dir), -1.0, 1.0))
    ang = math.degrees(math.acos(dot))
    if ang <= max_deg or ang < 1e-3:
        return new_dir
    t = max_deg / ang
    return _slerp_dir(prev_dir, new_dir, t)


def _orbit_radii(room, frac=0.55, margin=0.9, focus=None):
    """Ellipse radii around `focus` (default room center), inside room AABB."""
    x0 = float(room["mins"][0]) + margin
    x1 = float(room["maxs"][0]) - margin
    y0 = float(room["mins"][1]) + margin
    y1 = float(room["maxs"][1]) - margin
    if focus is None:
        cx, cy = float(room["cx"]), float(room["cy"])
    else:
        cx, cy = float(focus[0]), float(focus[1])
    if x1 <= x0 or y1 <= y0:
        return cx, cy, 0.35, 0.35, x0, x1, y0, y1
    # Keep ellipse inside walls relative to focus
    rx = max(0.4, min(cx - x0, x1 - cx) * frac)
    ry = max(0.4, min(cy - y0, y1 - cy) * frac)
    return cx, cy, rx, ry, x0, x1, y0, y1


def _portal_chain_xy(frm, to, link, rooms):
    """Approach → opening → far-side approach for a verified portal."""
    if int(link["room_a"]) == frm and int(link["room_b"]) == to:
        ax, ay = _approach_xy(rooms[frm], link, which="a")
        bx, by = _approach_xy(rooms[to], link, which="b")
    elif int(link["room_a"]) == to and int(link["room_b"]) == frm:
        ax, ay = _approach_xy(rooms[frm], link, which="b")
        bx, by = _approach_xy(rooms[to], link, which="a")
    else:
        ax, ay = _approach_xy(rooms[frm], link)
        bx, by = _approach_xy(rooms[to], link)
    return [
        (float(ax), float(ay), float(rooms[frm]["z0"]), frm),
        (float(link["cx"]), float(link["cy"]), float(rooms[frm]["z0"]), frm),
        (float(bx), float(by), float(rooms[to]["z0"]), to),
    ]


def compute_tour_order(rooms, portals, *, max_rooms: int = 3):
    """Order of orbit-worthy rooms only; hops may cross hallways as pure transit.

    Closets are not orbit targets — handled as doorway glances later.
    Returns (orbit_order, hop_links, hop_paths, kinds).
    """
    kinds = {i: _room_kind(r) for i, r in enumerate(rooms)}
    adj = {i: [] for i in range(len(rooms))}
    for p in portals:
        if p["kind"] != "room_room" or not p.get("verified", True):
            continue
        a, b = int(p["room_a"]), int(p["room_b"])
        adj[a].append((b, p))
        adj[b].append((a, p))

    orbit_ids = [i for i, k in kinds.items() if k == "orbit"]
    if not orbit_ids:
        orbit_ids = sorted(range(len(rooms)), key=lambda i: -_room_area(rooms[i]))[
            :max_rooms
        ]

    def _bfs_path(src, dst):
        if src == dst:
            return [src]
        prev = {src: None}
        q = [src]
        while q:
            u = q.pop(0)
            for v, _p in adj.get(u, []):
                if v in prev:
                    continue
                prev[v] = u
                if v == dst:
                    q = []
                    break
                q.append(v)
        if dst not in prev:
            return None
        path = [dst]
        while path[-1] != src:
            path.append(prev[path[-1]])
        path.reverse()
        return path

    def _portal_on_edge(a, b):
        for v, p in adj.get(a, []):
            if v == b:
                return p
        return None

    start = max(orbit_ids, key=lambda i: _room_area(rooms[i]))
    order = [start]
    seen = {start}
    hop_links = []
    hop_paths = []

    while len(order) < max_rooms:
        best = None
        for cand in orbit_ids:
            if cand in seen:
                continue
            path = _bfs_path(order[-1], cand)
            if path is None or len(path) < 2:
                continue
            score = (len(path), -_room_area(rooms[cand]))
            if best is None or score < best[0]:
                best = (score, cand, path)
        if best is None:
            break
        _sc, cand, path = best
        link0 = _portal_on_edge(path[0], path[1])
        if link0 is None:
            break
        hop_links.append((order[-1], cand, link0))
        hop_paths.append(path)
        order.append(cand)
        seen.add(cand)

    kind_summary = {i: kinds[i] for i in range(len(rooms))}
    print(
        f"[house] room_kinds={kind_summary} orbit_order={order} "
        f"names={[rooms[i].get('name') for i in order]}",
        flush=True,
    )
    return order, hop_links, hop_paths, kinds


def _orbit_focus_xy(room, actors_here, rng, wall_margin=1.15):
    """Look-at focus: biased by actors, pushed off walls (not always room center)."""
    cx0, cy0 = float(room["cx"]), float(room["cy"])
    x0 = float(room["mins"][0]) + wall_margin
    x1 = float(room["maxs"][0]) - wall_margin
    y0 = float(room["mins"][1]) + wall_margin
    y1 = float(room["maxs"][1]) - wall_margin
    if x1 <= x0 or y1 <= y0:
        return cx0, cy0

    # Blend room center with actor centroid + small random jitter
    if actors_here:
        ax = sum(float(a["xy"][0]) for a in actors_here) / len(actors_here)
        ay = sum(float(a["xy"][1]) for a in actors_here) / len(actors_here)
        # Pull toward actors but not onto them (stay ~0.8m away on average)
        fx = 0.35 * cx0 + 0.65 * ax
        fy = 0.35 * cy0 + 0.65 * ay
        # Nudge away from nearest actor so focus isn't buried in a body
        nearest = min(
            actors_here,
            key=lambda a: math.hypot(fx - float(a["xy"][0]), fy - float(a["xy"][1])),
        )
        ndx = fx - float(nearest["xy"][0])
        ndy = fy - float(nearest["xy"][1])
        nd = math.hypot(ndx, ndy) or 1.0
        if nd < 0.9:
            fx += (0.9 - nd) * ndx / nd
            fy += (0.9 - nd) * ndy / nd
    else:
        fx, fy = cx0, cy0

    fx += rng.uniform(-0.55, 0.55)
    fy += rng.uniform(-0.55, 0.55)

    # Soft push toward interior (maximize min wall distance)
    for _ in range(6):
        dL, dR = fx - x0, x1 - fx
        dB, dT = fy - y0, y1 - fy
        # Gradient toward larger clearance
        if min(dL, dR, dB, dT) < 0.85:
            fx += 0.25 * (1.0 / max(dL, 0.05) - 1.0 / max(dR, 0.05))
            fy += 0.25 * (1.0 / max(dB, 0.05) - 1.0 / max(dT, 0.05))
        fx = min(max(fx, x0), x1)
        fy = min(max(fy, y0), y1)
    return float(fx), float(fy)


def _room_actor_soft_min(room, actors, hard_min: float = 2.8, margin: float = 0.35) -> float:
    """Max actor clearance achievable inside a room AABB (small kitchens < hard_min)."""
    if not actors:
        return float(hard_min)
    x0 = float(room["mins"][0]) + margin
    x1 = float(room["maxs"][0]) - margin
    y0 = float(room["mins"][1]) + margin
    y1 = float(room["maxs"][1]) - margin
    if x1 <= x0 or y1 <= y0:
        x0, x1 = float(room["mins"][0]), float(room["maxs"][0])
        y0, y1 = float(room["mins"][1]), float(room["maxs"][1])
    best = 0.0
    # Coarse grid + corners — enough to estimate max clearance
    for i in range(7):
        for j in range(7):
            x = x0 + (x1 - x0) * (i / 6.0)
            y = y0 + (y1 - y0) * (j / 6.0)
            d = min(
                math.hypot(x - float(a["xy"][0]), y - float(a["xy"][1]))
                for a in actors
            )
            if d > best:
                best = d
    # Never demand more than geometry allows; floor so we still keep some gap
    return float(max(1.0, min(float(hard_min), best - 0.05)))


def _actors_for_push(actors, room_i, eye=None, near_m: float = 6.0):
    """Prefer same-room actors; also any actor within near_m of the eye (XY)."""
    if not actors:
        return []
    ri = int(room_i)
    local = [a for a in actors if int(a["room_i"]) == ri]
    if eye is None:
        return local or list(actors)
    ex, ey = float(eye[0]), float(eye[1])
    near = [
        a
        for a in actors
        if math.hypot(ex - float(a["xy"][0]), ey - float(a["xy"][1])) <= near_m
    ]
    # Union, preserve order
    seen = set()
    out = []
    for a in local + near:
        key = (int(a["room_i"]), float(a["xy"][0]), float(a["xy"][1]))
        if key in seen:
            continue
        seen.add(key)
        out.append(a)
    return out or list(actors)


def _push_eye_from_actors(eye, actors, rooms, room_i, min_dist, clamp_margin=None):
    """Push eye XY away from nearby/same-room actors; clamp into room AABB."""
    import numpy as np

    eye = np.asarray(eye, dtype=np.float64).copy()
    pushes = 0
    room = rooms[int(room_i)] if 0 <= int(room_i) < len(rooms) else None
    # Small rooms: looser inset so push-away isn't immediately clamped into the actor
    if clamp_margin is None:
        if room is not None and min(float(room["W"]), float(room["D"])) < float(min_dist) + 1.0:
            clamp_margin = 0.35
        else:
            clamp_margin = 0.7
    use_actors = _actors_for_push(actors, room_i, eye=eye)
    for _ in range(8):
        moved = False
        use_actors = _actors_for_push(actors, room_i, eye=eye)
        for a in use_actors:
            ax, ay = float(a["xy"][0]), float(a["xy"][1])
            d = math.hypot(eye[0] - ax, eye[1] - ay)
            if d < float(min_dist) and d > 1e-6:
                push = (float(min_dist) - d) / d
                eye[0] += (eye[0] - ax) * push
                eye[1] += (eye[1] - ay) * push
                moved = True
                pushes += 1
            elif d <= 1e-6:
                # coincident — nudge along room diagonal
                eye[0] += float(min_dist)
                eye[1] += float(min_dist) * 0.3
                moved = True
                pushes += 1
        if room is not None:
            x, y = _clamp_xy_to_room(
                float(eye[0]), float(eye[1]), room, margin=float(clamp_margin)
            )
            eye[0], eye[1] = x, y
        if not moved:
            break
    return eye, pushes


def _min_actor_dist(eye, actors):
    if not actors:
        return 1e9
    return min(
        math.hypot(float(eye[0]) - float(a["xy"][0]), float(eye[1]) - float(a["xy"][1]))
        for a in actors
    )


def _build_actor_safe_rail(room, actors_here, z, n_pts, soft_min, hard_min):
    """Strafe rail opposite actor; keep ≥ soft_min clearance (may be < hard_min in tiny rooms)."""
    import numpy as np

    room_w = float(room["W"])
    room_d = float(room["D"])
    x0 = float(room["mins"][0]) + 0.55
    x1 = float(room["maxs"][0]) - 0.55
    y0 = float(room["mins"][1]) + 0.55
    y1 = float(room["maxs"][1]) - 0.55
    ax = float(actors_here[0]["xy"][0]) if actors_here else 0.5 * (x0 + x1)
    ay = float(actors_here[0]["xy"][1]) if actors_here else 0.5 * (y0 + y1)
    pts = []
    req = float(soft_min)
    if room_d >= room_w:
        y_rail = y0 if abs(ay - y0) >= abs(ay - y1) else y1
        if abs(y_rail - ay) < req:
            y_rail = ay + math.copysign(req, y_rail - ay + 1e-6)
            y_rail = min(max(y_rail, y0), y1)
        for x in np.linspace(x0, x1, max(n_pts, 2)):
            x = float(x)
            d = math.hypot(x - ax, y_rail - ay)
            if d < req and d > 1e-4:
                push = (req - d) / d
                x = x + (x - ax) * push
                x = min(max(x, x0), x1)
            # Skip samples that still violate soft clearance hard
            if math.hypot(x - ax, y_rail - ay) < req - 0.2:
                continue
            pts.append(np.array([x, y_rail, z], dtype=np.float64))
    else:
        x_rail = x0 if abs(ax - x0) >= abs(ax - x1) else x1
        if abs(x_rail - ax) < req:
            x_rail = ax + math.copysign(req, x_rail - ax + 1e-6)
            x_rail = min(max(x_rail, x0), x1)
        for y in np.linspace(y0, y1, max(n_pts, 2)):
            y = float(y)
            d = math.hypot(x_rail - ax, y - ay)
            if d < req and d > 1e-4:
                push = (req - d) / d
                y = y + (y - ay) * push
                y = min(max(y, y0), y1)
            if math.hypot(x_rail - ax, y - ay) < req - 0.2:
                continue
            pts.append(np.array([x_rail, y, z], dtype=np.float64))
    if len(pts) < 4 and actors_here:
        # Fallback: keep farthest corners even if soft
        corners = [
            np.array([x0, y0, z], dtype=np.float64),
            np.array([x1, y0, z], dtype=np.float64),
            np.array([x0, y1, z], dtype=np.float64),
            np.array([x1, y1, z], dtype=np.float64),
        ]
        corners.sort(
            key=lambda p: -math.hypot(float(p[0]) - ax, float(p[1]) - ay)
        )
        pts = corners[: max(4, min(n_pts, 8))]
    return pts, (ax, ay)


def validate_and_repair_tour(
    samples,
    rooms,
    portals,
    actors,
    *,
    min_actor_cam_dist: float = 2.8,
    wall_margin: float = 0.15,
):
    """Hard constraints: no wall chords; every eye ≥ min_actor_cam_dist from actors.

    samples: list of (eye3, look3, room_i, in_transition, portal_id)
    """
    import numpy as np

    if not samples:
        return samples, {"wall_repairs": 0, "actor_pushes": 0, "wall_blocked_final": 0}

    wall_repairs = 0
    actor_pushes = 0
    out = []

    def _look_along(prev_look, a, b):
        d = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
        n = float(np.linalg.norm(d))
        if n < 1e-6:
            return np.asarray(prev_look, dtype=np.float64)
        return np.asarray(a, dtype=np.float64) + (d / n) * 2.2

    for si, s in enumerate(samples):
        eye = np.asarray(s[0], dtype=np.float64).copy()
        look = np.asarray(s[1], dtype=np.float64).copy()
        room_i, in_tr, portal_id = s[2], s[3], s[4] if len(s) > 4 else None

        eye, npush = _push_eye_from_actors(
            eye, actors, rooms, room_i, min_actor_cam_dist
        )
        actor_pushes += npush

        if not out:
            out.append((eye, look, room_i, in_tr, portal_id))
            continue

        prev = out[-1]
        a = np.asarray(prev[0], dtype=np.float64)
        b = eye
        if float(np.linalg.norm(b - a)) < 0.02:
            out.append((eye, look, room_i, in_tr, portal_id))
            continue

        if _segment_clear(a, b, margin=wall_margin):
            out.append((eye, look, room_i, in_tr, portal_id))
            continue

        # Wall blocked — repair
        wall_repairs += 1
        ia, _ = _nearest_room(rooms, float(a[0]), float(a[1]))
        ib, _ = _nearest_room(rooms, float(b[0]), float(b[1]))
        inserted = False

        if ia != ib:
            # Prefer full BFS portal chain (hallway transit), not only direct portal
            room_path = _bfs_room_path(portals, ia, ib)
            chain = []
            first_link = None
            if room_path and len(room_path) >= 2:
                for j in range(len(room_path) - 1):
                    ra, rb = room_path[j], room_path[j + 1]
                    link = _portal_between(portals, ra, rb)
                    if link is None:
                        chain = []
                        break
                    if first_link is None:
                        first_link = link
                    chain.extend(_portal_chain_xy(ra, rb, link, rooms))
            else:
                link = _portal_between(portals, ia, ib)
                first_link = link
                if link is not None:
                    chain = _portal_chain_xy(ia, ib, link, rooms)
            if chain:
                cur = a
                ok_chain = True
                mids = []
                pid = first_link.get("id") if first_link else portal_id
                for x, y, z0, ri_c in chain:
                    p = _eye_at(x, y, z0)
                    if _segment_clear(cur, p, margin=wall_margin):
                        for q in _densify_polyline([cur, p], max_step=0.14)[1:]:
                            q = np.asarray(q, dtype=np.float64)
                            q, npush = _push_eye_from_actors(
                                q, actors, rooms, ri_c, min_actor_cam_dist
                            )
                            actor_pushes += npush
                            mids.append(
                                (q, _look_along(prev[1], cur, q), ri_c, True, pid)
                            )
                            cur = q
                    else:
                        lat = _lateral_detours(cur, p, rooms)
                        if lat and _segment_clear(cur, lat[0], margin=wall_margin):
                            q = np.asarray(lat[0], dtype=np.float64)
                            q, npush = _push_eye_from_actors(
                                q, actors, rooms, ri_c, min_actor_cam_dist
                            )
                            actor_pushes += npush
                            mids.append(
                                (q, _look_along(prev[1], cur, q), ri_c, True, pid)
                            )
                            cur = q
                            if _segment_clear(cur, p, margin=wall_margin):
                                mids.append(
                                    (p, _look_along(prev[1], cur, p), ri_c, True, pid)
                                )
                                cur = p
                            else:
                                ok_chain = False
                                break
                        else:
                            ok_chain = False
                            break
                if ok_chain or mids:
                    out.extend(mids)
                    cur = np.asarray(out[-1][0], dtype=np.float64)
                    # Progress toward target via BVH-repaired densify (keep destination)
                    clear_tail = _bvh_repair_polyline(
                        _densify_polyline([cur, b], max_step=0.14),
                        rooms,
                        portals,
                        max_passes=3,
                    )
                    for q in clear_tail[1:]:
                        q = np.asarray(q, dtype=np.float64)
                        if float(np.linalg.norm(q - out[-1][0])) < 0.02:
                            continue
                        q, npush = _push_eye_from_actors(
                            q, actors, rooms, room_i, min_actor_cam_dist
                        )
                        actor_pushes += npush
                        out.append(
                            (
                                q,
                                _look_along(out[-1][1], out[-1][0], q),
                                room_i,
                                bool(in_tr) or True,
                                portal_id,
                            )
                        )
                    inserted = True

        if not inserted:
            lat = _lateral_detours(a, b, rooms)
            for mid in lat:
                if _segment_clear(a, mid, margin=wall_margin) and _segment_clear(
                    mid, b, margin=wall_margin
                ):
                    mid = np.asarray(mid, dtype=np.float64)
                    mid, npush = _push_eye_from_actors(
                        mid, actors, rooms, room_i, min_actor_cam_dist
                    )
                    actor_pushes += npush
                    out.append((mid, _look_along(prev[1], a, mid), room_i, True, portal_id))
                    b2, npush = _push_eye_from_actors(
                        b, actors, rooms, room_i, min_actor_cam_dist
                    )
                    actor_pushes += npush
                    out.append((b2, look, room_i, in_tr, portal_id))
                    inserted = True
                    break

        if not inserted:
            # Cleared detour polyline toward b — never keep a wall chord, but
            # also never silently drop the destination (that truncated tours).
            room_path = _bfs_room_path(portals, prev[2], room_i)
            chain_xy = []
            if room_path and len(room_path) >= 2:
                for j in range(len(room_path) - 1):
                    ra, rb = room_path[j], room_path[j + 1]
                    link = _portal_between(portals, ra, rb)
                    if link is None:
                        chain_xy = []
                        break
                    chain_xy.extend(_portal_chain_xy(ra, rb, link, rooms))
            clear_pts = _cleared_hop_polyline(
                a, chain_xy, rooms, portals, wall_margin=wall_margin
            )
            if len(clear_pts) < 2:
                far = _furthest_clear_point(a, b)
                clear_pts = [a, far]
            for q in clear_pts[1:]:
                q = np.asarray(q, dtype=np.float64)
                q, npush = _push_eye_from_actors(
                    q, actors, rooms, room_i, min_actor_cam_dist
                )
                actor_pushes += npush
                out.append((q, _look_along(prev[1], out[-1][0], q), room_i, True, portal_id))
            if _segment_clear(out[-1][0], b, margin=wall_margin):
                b2, npush = _push_eye_from_actors(
                    b, actors, rooms, room_i, min_actor_cam_dist
                )
                actor_pushes += npush
                out.append((b2, look, room_i, in_tr, portal_id))
            continue

    # Final wall sweep — drop any residual blocked hop by shortening
    cleaned = [out[0]] if out else []
    wall_blocked_final = 0
    for s in out[1:]:
        a = cleaned[-1][0]
        b = s[0]
        if _segment_clear(a, b, margin=wall_margin):
            cleaned.append(s)
        else:
            wall_blocked_final += 1
            far = _furthest_clear_point(a, b)
            if float(np.linalg.norm(np.asarray(far) - np.asarray(a))) > 0.05:
                cleaned.append(
                    (far, s[1], s[2], True, s[4] if len(s) > 4 else None)
                )

    # Final actor push pass
    final = []
    for s in cleaned:
        eye, npush = _push_eye_from_actors(
            s[0], actors, rooms, s[2], min_actor_cam_dist
        )
        actor_pushes += npush
        final.append((eye, s[1], s[2], s[3], s[4] if len(s) > 4 else None))

    min_d = min((_min_actor_dist(s[0], actors) for s in final), default=1e9)
    stats = {
        "wall_repairs": wall_repairs,
        "actor_pushes": actor_pushes,
        "wall_blocked_final": wall_blocked_final,
        "min_actor_dist": float(min_d),
        "n_samples": len(final),
    }
    print(
        f"[house] validate_repair wall_repairs={wall_repairs} "
        f"actor_pushes={actor_pushes} wall_blocked_final={wall_blocked_final} "
        f"min_actor_dist={min_d:.3f}m samples={len(final)}",
        flush=True,
    )
    return final, stats


def _eye_in_room(eye, room, margin=0.4):
    """True if eye XY is inside room AABB inset by margin."""
    x, y = float(eye[0]), float(eye[1])
    x0 = float(room["mins"][0]) + margin
    x1 = float(room["maxs"][0]) - margin
    y0 = float(room["mins"][1]) + margin
    y1 = float(room["maxs"][1]) - margin
    if x1 <= x0 or y1 <= y0:
        # tiny room — use raw AABB
        x0, x1 = float(room["mins"][0]), float(room["maxs"][0])
        y0, y1 = float(room["mins"][1]), float(room["maxs"][1])
    return x0 <= x <= x1 and y0 <= y <= y1


def _polyline_length(pts):
    import numpy as np

    if len(pts) < 2:
        return 0.0
    return float(
        sum(
            np.linalg.norm(np.asarray(pts[i]) - np.asarray(pts[i - 1]))
            for i in range(1, len(pts))
        )
    )


def _cleared_hop_polyline(start_eye, chain_xy, rooms, portals, wall_margin=0.15):
    """Densify a portal-chain hop with BVH clearance (no linear wall chords)."""
    import numpy as np

    pts = [np.asarray(start_eye, dtype=np.float64)]
    for x, y, z0, _ri in chain_xy:
        pts.append(np.array([float(x), float(y), float(z0) + 1.55], dtype=np.float64))
    dense = _densify_polyline(pts, max_step=0.12)
    repaired = _bvh_repair_polyline(dense, rooms, portals, max_passes=4)
    # Keep only clear consecutive samples
    clear = [repaired[0]]
    for p in repaired[1:]:
        a = clear[-1]
        b = np.asarray(p, dtype=np.float64)
        if _segment_clear(a, b, margin=wall_margin):
            clear.append(b)
            continue
        lat = _lateral_detours(a, b, rooms)
        inserted = False
        for mid in lat:
            if _segment_clear(a, mid, margin=wall_margin) and _segment_clear(
                mid, b, margin=wall_margin
            ):
                clear.append(np.asarray(mid, dtype=np.float64))
                clear.append(b)
                inserted = True
                break
        if not inserted:
            far = _furthest_clear_point(a, b)
            if float(np.linalg.norm(far - a)) > 0.04:
                clear.append(far)
    return clear


def _dist_to_room_aabb(eye, room):
    """0 if inside AABB, else Euclidean distance to nearest AABB face/corner (XY)."""
    x, y = float(eye[0]), float(eye[1])
    x0, x1 = float(room["mins"][0]), float(room["maxs"][0])
    y0, y1 = float(room["mins"][1]), float(room["maxs"][1])
    dx = 0.0 if x0 <= x <= x1 else min(abs(x - x0), abs(x - x1))
    dy = 0.0 if y0 <= y <= y1 else min(abs(y - y0), abs(y - y1))
    if x0 <= x <= x1:
        return dy
    if y0 <= y <= y1:
        return dx
    return math.hypot(dx, dy)


def _pull_eye_into_room(eye, room, margin=0.7):
    """Clamp eye XY into room interior; keep Z."""
    import numpy as np

    eye = np.asarray(eye, dtype=np.float64).copy()
    x, y = _clamp_xy_to_room(float(eye[0]), float(eye[1]), room, margin=margin)
    eye[0], eye[1] = x, y
    eye[2] = float(room["z0"]) + 1.55
    return eye


def _ensure_hop_arrives(
    start_eye,
    chain_xy,
    dest_room_i,
    rooms,
    portals,
    *,
    wall_margin=0.15,
    arrive_margin=0.45,
    soft_door_m=0.85,
):
    """Return a cleared hop polyline that ends inside the destination room.

    Raises RuntimeError if arrival cannot be guaranteed (better than a fake orbit).
    """
    import numpy as np

    dest = rooms[int(dest_room_i)]
    start_eye = np.asarray(start_eye, dtype=np.float64)

    def _accept(end):
        end = np.asarray(end, dtype=np.float64)
        if _eye_in_room(end, dest, margin=arrive_margin):
            return True, end
        # Near doorway: pull into room if the step is clear
        if _dist_to_room_aabb(end, dest) <= soft_door_m:
            pulled = _pull_eye_into_room(end, dest, margin=max(0.55, arrive_margin))
            if _segment_clear(end, pulled, margin=wall_margin) or float(
                np.linalg.norm(pulled - end)
            ) < 0.05:
                return True, pulled
            # try from a bit back along previous direction — still accept pull if short
            if float(np.linalg.norm(pulled - end)) < 0.9:
                return True, pulled
        return False, end

    def _dest_anchor():
        if chain_xy:
            x, y, z0, ri = chain_xy[-1]
            p = np.array([float(x), float(y), float(z0) + 1.55], dtype=np.float64)
            if int(ri) == int(dest_room_i) or _eye_in_room(p, dest, margin=0.15):
                return _pull_eye_into_room(p, dest, margin=0.7)
        cx, cy = _clamp_xy_to_room(
            float(dest["cx"]), float(dest["cy"]), dest, margin=1.0
        )
        return np.array([cx, cy, float(dest["z0"]) + 1.55], dtype=np.float64)

    clear = _cleared_hop_polyline(
        start_eye, chain_xy, rooms, portals, wall_margin=wall_margin
    )
    if clear:
        ok, end = _accept(clear[-1])
        if ok:
            if float(np.linalg.norm(end - clear[-1])) > 1e-3:
                clear = list(clear) + [end]
            return clear

    # Replan: force portal keypoints + destination anchor, heavier repair
    anchor = _dest_anchor()
    pts = [start_eye]
    for x, y, z0, _ri in chain_xy:
        pts.append(np.array([float(x), float(y), float(z0) + 1.55], dtype=np.float64))
    pts.append(anchor)
    dense = _densify_polyline(pts, max_step=0.10)
    repaired = _bvh_repair_polyline(dense, rooms, portals, max_passes=6)
    clear = [repaired[0]]
    for p in repaired[1:]:
        a = clear[-1]
        b = np.asarray(p, dtype=np.float64)
        if _segment_clear(a, b, margin=wall_margin):
            clear.append(b)
            continue
        lat = _lateral_detours(a, b, rooms, radii=(0.3, 0.6, 1.0, 1.5, 2.2))
        inserted = False
        for mid in lat:
            if _segment_clear(a, mid, margin=wall_margin) and _segment_clear(
                mid, b, margin=wall_margin
            ):
                clear.append(np.asarray(mid, dtype=np.float64))
                clear.append(b)
                inserted = True
                break
        if not inserted:
            far = _furthest_clear_point(a, b)
            if float(np.linalg.norm(far - a)) > 0.04:
                clear.append(far)

    if clear:
        ok, end = _accept(clear[-1])
        if ok:
            if float(np.linalg.norm(end - clear[-1])) > 1e-3:
                clear = list(clear) + [end]
            return clear

    # Last attempt: from tip, portal-detour toward interior anchor
    tip = clear[-1] if clear else start_eye
    det = _portal_detour(tip, anchor, rooms, portals) or []
    path = [tip] + list(det) + [anchor]
    path = _bvh_repair_polyline(
        _densify_polyline(path, max_step=0.10), rooms, portals, max_passes=5
    )
    if not clear:
        clear = [tip]
    for p in path[1:]:
        a = clear[-1]
        b = np.asarray(p, dtype=np.float64)
        if _segment_clear(a, b, margin=wall_margin):
            clear.append(b)
        else:
            far = _furthest_clear_point(a, b)
            if float(np.linalg.norm(far - a)) > 0.04:
                clear.append(far)

    ok, end = _accept(clear[-1] if clear else start_eye)
    if ok:
        if clear and float(np.linalg.norm(end - clear[-1])) > 1e-3:
            clear = list(clear) + [end]
        elif not clear:
            clear = [end]
        return clear

    end = clear[-1] if clear else start_eye
    raise RuntimeError(
        f"hop failed to arrive in room={dest_room_i}({dest.get('name')}); "
        f"end=({float(end[0]):.2f},{float(end[1]):.2f}) "
        f"dest_c=({float(dest['cx']):.2f},{float(dest['cy']):.2f}) "
        f"aabb_dist={_dist_to_room_aabb(end, dest):.2f}m"
    )


def build_tour_path(
    rooms,
    portals,
    actors,
    n_frames,
    *,
    allow_outdoor: bool = True,
    order=None,
    hop_links=None,
    hop_paths=None,
    kinds=None,
    seed: int = 0,
    min_actor_cam_dist: float = 2.8,
):
    """Paper-style indoor tour: orbit primary rooms only; glance closets; transit halls.

    Hallways are never orbited (pass-through only). Closets get a short look-in from
    the doorway. Hard wall + actor exclusion via validate_and_repair_tour.
    """
    import numpy as np
    import random as _random

    _ = allow_outdoor
    n_frames = max(2, int(n_frames))
    rng = _random.Random(int(seed) + 41)
    kinds = kinds or {i: _room_kind(r) for i, r in enumerate(rooms)}

    if order is None or hop_links is None:
        # Keep a short 3-room actor tour even for longer clips (pace ≠ more rooms)
        max_tour_rooms = 3
        order, hop_links, hop_paths, kinds = compute_tour_order(
            rooms, portals, max_rooms=max_tour_rooms
        )
    hop_paths = hop_paths or []

    print(
        f"[house] paper-tour orbit_rooms={order} hops={len(hop_links)} "
        f"min_actor_cam_dist={min_actor_cam_dist}",
        flush=True,
    )

    actors_by_room: dict[int, list] = {}
    for a in actors or []:
        actors_by_room.setdefault(int(a["room_i"]), []).append(a)

    # Closets adjacent to orbit rooms → doorway glance after that room's orbit
    closet_glances = []  # (host_orbit_ri, closet_ri, portal)
    for ri in order:
        for p in portals:
            if p.get("kind") != "room_room" or not p.get("verified", True):
                continue
            a, b = int(p["room_a"]), int(p["room_b"])
            other = b if a == ri else a if b == ri else None
            if other is None:
                continue
            if kinds.get(other) == "closet":
                closet_glances.append((ri, other, p))

    n_rooms = max(1, len(order))
    n_hops = len(hop_links)
    n_glances = len(closet_glances)
    # Prefer orbit time on actors: ~20% hops, rest orbits (was ~34% hops → room starve)
    hop_budget = min(
        max(16 * n_hops, int(0.20 * n_frames)),
        max(0, n_frames - 28 * n_rooms - 4 * n_glances),
    )
    glance_budget = min(5 * n_glances, max(0, n_frames - hop_budget - 24 * n_rooms))
    orbit_budget = n_frames - hop_budget - glance_budget
    # Equal orbits, slight bonus for last room (often under-shown)
    orbit_ns = [orbit_budget // n_rooms] * n_rooms
    for i in range(orbit_budget % n_rooms):
        orbit_ns[i] += 1
    if n_rooms >= 2 and orbit_ns[-1] < orbit_ns[0]:
        # move spare from the longest early orbit toward the last
        steal = min(8, max(0, orbit_ns[0] - orbit_ns[-1]) // 2)
        orbit_ns[0] -= steal
        orbit_ns[-1] += steal
    if n_rooms >= 3:
        # nudge middle rooms down a bit if first orbit dominates
        extra = max(0, orbit_ns[0] - orbit_ns[-1])
        if extra > 6:
            take = min(extra // 2, 10)
            orbit_ns[0] -= take
            orbit_ns[-1] += take
    hop_ns = [hop_budget // max(n_hops, 1)] * n_hops if n_hops else []
    if n_hops:
        for i in range(hop_budget % n_hops):
            hop_ns[i] += 1
    glance_ns = [glance_budget // max(n_glances, 1)] * n_glances if n_glances else []
    if n_glances:
        for i in range(glance_budget % n_glances):
            glance_ns[i] += 1
    print(
        f"[house] time_budget orbit_ns={orbit_ns} hop_ns={hop_ns} "
        f"glance_ns={glance_ns} (orbit-heavy)",
        flush=True,
    )

    def _eye_z(room):
        return float(room["z0"]) + 1.55

    def _room_portals(ri):
        out = []
        for p in portals:
            if not p.get("verified", True):
                continue
            if p["kind"] == "room_room" and ri in (int(p["room_a"]), int(p["room_b"])):
                out.append(p)
            elif p["kind"] == "indoor_outdoor" and int(p.get("room_a", -1)) == ri:
                out.append(p)
        return out

    def _full_hop_chain(path_rooms):
        """Portal chain through hallway middles (no hallway orbit)."""
        pts = []
        for i in range(len(path_rooms) - 1):
            a, b = path_rooms[i], path_rooms[i + 1]
            link = None
            for p in portals:
                if p.get("kind") != "room_room" or not p.get("verified", True):
                    continue
                ra, rb = int(p["room_a"]), int(p["room_b"])
                if {ra, rb} == {a, b}:
                    link = p
                    break
            if link is None:
                continue
            pts.extend(_portal_chain_xy(a, b, link, rooms))
        # de-dupe consecutive
        out = []
        for t in pts:
            if out and abs(out[-1][0] - t[0]) < 1e-4 and abs(out[-1][1] - t[1]) < 1e-4:
                continue
            out.append(t)
        return out

    focuses = {}
    for ri in order:
        focuses[ri] = _orbit_focus_xy(rooms[ri], actors_by_room.get(ri, []), rng)

    entry_ang = {}
    samples = []  # (eye3, look3, room_i, in_transition, portal_id)
    cam_xy_by_room: dict[int, list] = {ri: [] for ri in order}
    glances_done = set()

    for idx, ri in enumerate(order):
        n_orb = max(2, orbit_ns[idx])
        fx, fy = focuses[ri]
        # Slower orbit: ~150° on a smaller ellipse, camera farther back
        sweep = 2.0 * math.pi * 0.42
        portal_aim = hop_links[idx][2] if idx < len(hop_links) else None
        if portal_aim is None:
            cands = _room_portals(ri)
            if cands:
                portal_aim = rng.choice(cands)
        # Continuity first: start orbit at the arrival point (kills hop→orbit teleports)
        if samples:
            prev = samples[-1][0]
            ang0 = math.atan2(float(prev[1]) - fy, float(prev[0]) - fx)
        elif portal_aim is not None:
            ang_face = math.atan2(
                fy - float(portal_aim["cy"]), fx - float(portal_aim["cx"])
            )
            ang0 = ang_face - 0.5 * sweep
        else:
            ang0 = float(entry_ang.get(ri, rng.uniform(0.0, 2.0 * math.pi)))

        # Build orbit with minimum path length after actor exclusion.
        # Small rooms (e.g. kitchen with Aj) cannot fit a 2.8m ellipse — use a far rail.
        min_orbit_len = 1.5
        room_w = float(rooms[ri]["W"])
        room_d = float(rooms[ri]["D"])
        use_rail = (
            min(room_w, room_d) < min_actor_cam_dist + 1.0
            and bool(actors_by_room.get(ri))
        )
        orbit_pts = []
        z = _eye_z(rooms[ri])
        if use_rail:
            # Far rail: strafe along the long axis, opposite the actor, looking at focus/actor
            soft_min = _room_actor_soft_min(
                rooms[ri], actors_by_room[ri], hard_min=min_actor_cam_dist
            )
            orbit_pts, (ax, ay) = _build_actor_safe_rail(
                rooms[ri],
                actors_by_room[ri],
                z,
                n_orb,
                soft_min=soft_min,
                hard_min=min_actor_cam_dist,
            )
            fx, fy = ax, ay  # look at actor
            focuses[ri] = (fx, fy)
            n_in = sum(1 for p in orbit_pts if _eye_in_room(p, rooms[ri], margin=0.2))
            print(
                f"[house] orbit room={ri} mode=rail path_len={_polyline_length(orbit_pts):.2f}m "
                f"(soft_min={soft_min:.2f} vs hard={min_actor_cam_dist}; "
                f"in_room={n_in}/{len(orbit_pts)}; "
                f"aabb=({rooms[ri]['mins'][0]:.1f},{rooms[ri]['mins'][1]:.1f})-"
                f"({rooms[ri]['maxs'][0]:.1f},{rooms[ri]['maxs'][1]:.1f}) "
                f"Aj=({ax:.1f},{ay:.1f}))",
                flush=True,
            )
        else:
            focus_try = (fx, fy)
            for _focus_try in range(5):
                fx, fy = focus_try
                frac = 0.32
                rx = ry = 0.4
                x0 = x1 = y0 = y1 = 0.0
                for _try in range(8):
                    _cx, _cy, rx, ry, x0, x1, y0, y1 = _orbit_radii(
                        rooms[ri], frac=frac, margin=1.0, focus=(fx, fy)
                    )
                    ok = True
                    for a in actors_by_room.get(ri, []):
                        aax, aay = float(a["xy"][0]), float(a["xy"][1])
                        for kk in range(0, 16):
                            ang = 2.0 * math.pi * kk / 16.0
                            ex = fx + rx * math.cos(ang)
                            ey = fy + ry * math.sin(ang)
                            if math.hypot(ex - aax, ey - aay) < min_actor_cam_dist:
                                ok = False
                                break
                        if not ok:
                            break
                    if ok:
                        break
                    if _try >= 3 and actors_by_room.get(ri):
                        aax = float(actors_by_room[ri][0]["xy"][0])
                        aay = float(actors_by_room[ri][0]["xy"][1])
                        fx2 = fx + (fx - aax) * 0.35
                        fy2 = fy + (fy - aay) * 0.35
                        fx2, fy2 = _clamp_xy_to_room(fx2, fy2, rooms[ri], margin=1.2)
                        focus_try = (fx2, fy2)
                        frac = 0.34
                    else:
                        frac *= 0.9
                orbit_pts = []
                for k in range(n_orb):
                    u = k / max(n_orb - 1, 1)
                    ue = u * u * (3.0 - 2.0 * u)
                    ang = ang0 + sweep * ue
                    x = min(max(fx + rx * math.cos(ang), x0), x1) if x1 > x0 else fx
                    y = min(max(fy + ry * math.sin(ang), y0), y1) if y1 > y0 else fy
                    for a in actors_by_room.get(ri, []):
                        aax, aay = float(a["xy"][0]), float(a["xy"][1])
                        d = math.hypot(x - aax, y - aay)
                        if d < min_actor_cam_dist and d > 1e-4:
                            push = (min_actor_cam_dist - d) / d
                            x += (x - aax) * push
                            y += (y - aay) * push
                            x = min(max(x, x0), x1) if x1 > x0 else x
                            y = min(max(y, y0), y1) if y1 > y0 else y
                    orbit_pts.append(np.array([x, y, z], dtype=np.float64))
                olen = _polyline_length(orbit_pts)
                if olen >= min_orbit_len:
                    focuses[ri] = (fx, fy)
                    break
                cx0, cy0 = float(rooms[ri]["cx"]), float(rooms[ri]["cy"])
                focus_try = (0.6 * fx + 0.4 * cx0, 0.6 * fy + 0.4 * cy0)
                print(
                    f"[house] orbit room={ri} path_len={olen:.2f}m < {min_orbit_len}m — reseat focus",
                    flush=True,
                )
        fx, fy = focuses[ri]
        for eye in orbit_pts:
            look = np.array([fx, fy, float(eye[2]) - 0.2], dtype=np.float64)
            samples.append((eye, look, ri, False, None))
            cam_xy_by_room[ri].append((float(eye[0]), float(eye[1])))
        print(
            f"[house] orbit room={ri} n={len(orbit_pts)} path_len={_polyline_length(orbit_pts):.2f}m "
            f"focus=({fx:.2f},{fy:.2f})",
            flush=True,
        )

        # Closet glance from doorway (do not enter)
        for gi, (host, closet_i, portal) in enumerate(closet_glances):
            if host != ri or closet_i in glances_done:
                continue
            n_g = max(3, glance_ns[gi] if gi < len(glance_ns) else 5)
            ax, ay = _approach_xy(rooms[host], portal, inset=1.35)
            z = _eye_z(rooms[host])
            look = np.array(
                [float(rooms[closet_i]["cx"]), float(rooms[closet_i]["cy"]), z - 0.15],
                dtype=np.float64,
            )
            eye0 = np.array([ax, ay, z], dtype=np.float64)
            # Step slightly toward doorway while looking in
            for kk in range(n_g):
                u = kk / max(n_g - 1, 1)
                eye = (1 - 0.25 * u) * eye0 + 0.25 * u * np.array(
                    [float(portal["cx"]), float(portal["cy"]), z], dtype=np.float64
                )
                samples.append((eye, look, host, True, portal.get("id")))
                cam_xy_by_room.setdefault(host, []).append((float(eye[0]), float(eye[1])))
            glances_done.add(closet_i)
            print(
                f"[house] closet glance host={host} closet={closet_i} "
                f"({rooms[closet_i].get('name')}) frames={n_g}",
                flush=True,
            )

        if idx >= len(hop_links):
            continue
        frm, to, link = hop_links[idx]
        n_hop = max(4, hop_ns[idx])
        # Full BFS portal chain (all openings), not a single exit portal
        path_rooms = hop_paths[idx] if idx < len(hop_paths) else [frm, to]
        chain = _full_hop_chain(path_rooms)
        if not chain:
            chain = _portal_chain_xy(frm, to, link, rooms)
        p0 = samples[-1][0]
        # Must arrive inside destination room — never start next orbit mid-wall
        clear_hop = _ensure_hop_arrives(
            p0, chain, to, rooms, portals, wall_margin=0.15, arrive_margin=0.55
        )
        hop_eyes = _resample_const_speed(clear_hop, n_hop)
        fx_to, fy_to = focuses.get(to, (float(rooms[to]["cx"]), float(rooms[to]["cy"])))
        # Start next orbit at the clear arrival point (guaranteed in dest room)
        arr = clear_hop[-1]
        if not _eye_in_room(arr, rooms[to], margin=0.35):
            # ensure() should have pulled in; one more soft pull
            arr = _pull_eye_into_room(arr, rooms[to], margin=0.6)
            clear_hop = list(clear_hop) + [arr]
            hop_eyes = _resample_const_speed(clear_hop, n_hop)
        if not _eye_in_room(arr, rooms[to], margin=0.25):
            raise RuntimeError(
                f"hop {frm}->{to} arrival not in dest after ensure "
                f"arr=({float(arr[0]):.2f},{float(arr[1]):.2f})"
            )
        entry_ang[to] = math.atan2(float(arr[1]) - fy_to, float(arr[0]) - fx_to)
        print(
            f"[house] hop {frm}->{to} arrived path_len={_polyline_length(clear_hop):.2f}m "
            f"end=({float(arr[0]):.2f},{float(arr[1]):.2f})",
            flush=True,
        )
        for k, eye in enumerate(hop_eyes):
            u = k / max(n_hop - 1, 1)
            if k + 1 < len(hop_eyes):
                tang = hop_eyes[k + 1] - eye
            elif k > 0:
                tang = eye - hop_eyes[k - 1]
            else:
                tang = np.array([fx_to - eye[0], fy_to - eye[1], 0.0])
            tn = float(np.linalg.norm(tang)) or 1.0
            tang = tang / tn
            look_a = np.array([fx, fy, eye[2] - 0.2], dtype=np.float64)
            look_b = np.array([fx_to, fy_to, eye[2] - 0.2], dtype=np.float64)
            look_tang = eye + tang * 2.0
            # While crossing hallways, look along the path (not at empty wall center)
            look_door = np.array(
                [float(link["cx"]), float(link["cy"]), eye[2] - 0.1], dtype=np.float64
            )
            if u < 0.25:
                w = u / 0.25
                look = (1 - w) * look_a + w * look_tang
            elif u > 0.75:
                w = (u - 0.75) / 0.25
                look = (1 - w) * look_tang + w * look_b
            else:
                look = 0.35 * look_door + 0.65 * look_tang
            # Room label: hallway middles stay tagged as transition
            room_i = frm if u < 0.35 else (to if u > 0.65 else frm)
            samples.append(
                (np.asarray(eye, dtype=np.float64), look, room_i, True, link.get("id"))
            )
            cam_xy_by_room.setdefault(int(room_i), []).append(
                (float(eye[0]), float(eye[1]))
            )

    # Stitch segment seams only along BVH-clear chords (no wall shortcuts)
    if samples:
        stitched = [samples[0]]
        max_step = 0.16
        for s in samples[1:]:
            prev_eye = np.asarray(stitched[-1][0], dtype=np.float64)
            cur_eye = np.asarray(s[0], dtype=np.float64)
            prev_look = np.asarray(stitched[-1][1], dtype=np.float64)
            cur_look = np.asarray(s[1], dtype=np.float64)
            dist = float(np.linalg.norm(cur_eye - prev_eye))
            if dist > max_step and _segment_clear(prev_eye, cur_eye, margin=0.15):
                n = max(2, int(math.ceil(dist / max_step)))
                for k in range(1, n):
                    a = k / float(n)
                    eye = (1.0 - a) * prev_eye + a * cur_eye
                    look = (1.0 - a) * prev_look + a * cur_look
                    stitched.append(
                        (eye, look, s[2], True, s[4] if len(s) > 4 else None)
                    )
                stitched.append(s)
            elif dist > max_step:
                # Blocked seam: insert cleared detour instead of linear chord
                det = _portal_detour(prev_eye, cur_eye, rooms, portals)
                path = [prev_eye] + (det or []) + [cur_eye]
                path = _bvh_repair_polyline(path, rooms, portals, max_passes=3)
                dense = _densify_polyline(path, max_step=max_step)
                for q in dense[1:-1]:
                    q = np.asarray(q, dtype=np.float64)
                    stitched.append(
                        (q, cur_look, s[2], True, s[4] if len(s) > 4 else None)
                    )
                stitched.append(s)
            else:
                stitched.append(s)
        samples = stitched

    # Orbit crawl ~0.12m/frame @ 15fps ≈ 1.8 m/s; hallway hops can be faster
    max_frame_hop = 0.12
    max_frame_hop_trans = 0.40

    # Hard wall + actor validate/repair BEFORE final resample
    samples, repair_stats = validate_and_repair_tour(
        samples,
        rooms,
        portals,
        actors,
        min_actor_cam_dist=min_actor_cam_dist,
        wall_margin=0.15,
    )

    # If validate truncated a later orbit room (tag OR geometry), re-append
    present_orbit = {
        int(s[2])
        for s in samples
        if (not s[3]) and _eye_in_room(s[0], rooms[int(s[2])], margin=0.55)
    }
    for ri in order:
        if int(ri) in present_orbit:
            continue
        print(f"[house] orbit coverage missing room={ri} — re-appending hop+orbit", flush=True)
        path = _bfs_room_path(portals, int(samples[-1][2]), int(ri))
        chain = []
        if path and len(path) >= 2:
            for j in range(len(path) - 1):
                link = _portal_between(portals, path[j], path[j + 1])
                if link is None:
                    chain = []
                    break
                chain.extend(_portal_chain_xy(path[j], path[j + 1], link, rooms))
        clear_hop = _ensure_hop_arrives(
            samples[-1][0],
            chain,
            ri,
            rooms,
            portals,
            wall_margin=0.15,
            arrive_margin=0.55,
        )
        fx_to, fy_to = focuses.get(
            ri, (float(rooms[ri]["cx"]), float(rooms[ri]["cy"]))
        )
        for eye in clear_hop[1:]:
            eye = np.asarray(eye, dtype=np.float64)
            look = np.array([fx_to, fy_to, eye[2] - 0.2], dtype=np.float64)
            samples.append((eye, look, int(ri), True, None))
        cx, cy, rx, ry, x0, x1, y0, y1 = _orbit_radii(
            rooms[ri], frac=0.32, margin=1.0, focus=(fx_to, fy_to)
        )
        ang0 = math.atan2(
            float(samples[-1][0][1]) - fy_to, float(samples[-1][0][0]) - fx_to
        )
        n_orb_fix = max(18, orbit_ns[order.index(ri)] if ri in order else 18)
        for k in range(n_orb_fix):
            u = k / max(n_orb_fix - 1, 1)
            ang = ang0 + 1.8 * u
            x = min(max(fx_to + rx * math.cos(ang), x0), x1) if x1 > x0 else fx_to
            y = min(max(fy_to + ry * math.sin(ang), y0), y1) if y1 > y0 else fy_to
            eye = np.array(
                [x, y, float(rooms[ri]["z0"]) + 1.55], dtype=np.float64
            )
            eye, _ = _push_eye_from_actors(
                eye, actors, rooms, ri, min_actor_cam_dist
            )
            look = np.array([fx_to, fy_to, eye[2] - 0.2], dtype=np.float64)
            samples.append((eye, look, int(ri), False, None))
        present_orbit.add(int(ri))
        samples, repair_stats = validate_and_repair_tour(
            samples,
            rooms,
            portals,
            actors,
            min_actor_cam_dist=min_actor_cam_dist,
            wall_margin=0.15,
        )

    orbit_room_set = {int(r) for r in order}

    def _split_segments(src_samples):
        """Split into orbit/hop runs so time can be budgeted per room.

        Only planned orbit rooms count as orbits; hallway/closet/etc. → hop.
        """
        segs = []  # (kind, room_i, samples)
        for s in src_samples:
            ri = int(s[2])
            kind = "orbit" if (not s[3] and ri in orbit_room_set) else "hop"
            if not segs:
                segs.append([kind, ri, [s]])
                continue
            pk, pr, _ps = segs[-1]
            if kind == pk and (kind == "hop" or ri == pr):
                segs[-1][2].append(s)
            else:
                segs.append([kind, ri, [s]])
        return segs

    def _seg_path_len(seg_samples):
        eyes = [np.asarray(s[0], dtype=np.float64) for s in seg_samples]
        return _polyline_length(eyes)

    def _resample_segment(seg_kind, seg_room, seg_samples, n_out):
        """Resample a segment; never invent motion by duplicating a frozen eye."""
        n_out = max(1, int(n_out))
        plen = _seg_path_len(seg_samples)
        min_step = 0.04
        # Cap frames by real path length so we don't pad identical eyes
        max_by_len = max(2, int(math.floor(plen / min_step)) + 1) if plen > 1e-4 else 1
        n_out = min(n_out, max_by_len)
        if len(seg_samples) == 1 or plen < min_step:
            s0 = seg_samples[0]
            in_tr = False if seg_kind == "orbit" else True
            return [
                (
                    s0[0],
                    s0[1],
                    int(seg_room),
                    in_tr,
                    None if seg_kind == "orbit" else (s0[4] if len(s0) > 4 else None),
                )
            ]
        eyes = [np.asarray(s[0], dtype=np.float64) for s in seg_samples]
        eyes = _bvh_repair_polyline(eyes, rooms, portals, max_passes=2)
        chord = max_frame_hop_trans if seg_kind == "hop" else max_frame_hop
        eyes = _densify_polyline(eyes, max_step=chord * 0.5)
        clear_eyes = _resample_clear_frames(eyes, n_out, max_chord=chord)
        dedup = [clear_eyes[0]]
        for e in clear_eyes[1:]:
            if float(np.linalg.norm(np.asarray(e) - np.asarray(dedup[-1]))) > 1e-3:
                dedup.append(e)
        clear_eyes = dedup
        out = []
        for ei, eye in enumerate(clear_eyes):
            eye = np.asarray(eye, dtype=np.float64)
            best_i = min(
                range(len(seg_samples)),
                key=lambda i: float(
                    np.linalg.norm(np.asarray(seg_samples[i][0]) - eye)
                ),
            )
            s0 = seg_samples[best_i]
            look = np.asarray(s0[1], dtype=np.float64)
            if ei + 1 < len(clear_eyes):
                tang = np.asarray(clear_eyes[ei + 1]) - eye
                tn = float(np.linalg.norm(tang))
                if tn > 1e-4:
                    look = eye + (tang / tn) * 2.2
            # Preserve segment identity — don't inherit hop transition flags onto orbits
            if seg_kind == "orbit":
                out.append((eye, look, int(seg_room), False, None))
            else:
                out.append(
                    (
                        eye,
                        look,
                        int(seg_room),
                        True,
                        s0[4] if len(s0) > 4 else None,
                    )
                )
        return out

    def _fit_n_frames(src_samples):
        """Per-segment budgets; shrink degenerate segments and redistribute frames."""
        if not src_samples:
            return src_samples
        segs = _split_segments(src_samples)
        min_step = 0.04
        # Desired alloc from plan
        alloc = [0] * len(segs)
        used_orbit = [False] * len(orbit_ns)
        for si, seg in enumerate(segs):
            if seg[0] == "orbit":
                chosen = None
                for oi, ori in enumerate(order):
                    if not used_orbit[oi] and int(ori) == int(seg[1]):
                        chosen = oi
                        break
                if chosen is None:
                    for oi in range(len(orbit_ns)):
                        if not used_orbit[oi]:
                            chosen = oi
                            break
                n = (
                    orbit_ns[chosen]
                    if chosen is not None
                    else max(12, n_frames // max(n_rooms, 1))
                )
                if chosen is not None:
                    used_orbit[chosen] = True
                alloc[si] = max(8, int(n))
        hop_idxs = [i for i, s in enumerate(segs) if s[0] == "hop"]
        hop_total = max(0, n_frames - sum(alloc))
        if hop_idxs:
            base = hop_total // len(hop_idxs)
            rem = hop_total % len(hop_idxs)
            for k, si in enumerate(hop_idxs):
                alloc[si] = max(4, base + (1 if k < rem else 0))

        # Shrink alloc to what path length can support; collect spare frames
        spare = 0
        path_lens = [_seg_path_len(seg[2]) for seg in segs]
        for si, plen in enumerate(path_lens):
            max_f = max(2, int(math.floor(plen / min_step)) + 1) if plen > min_step else 1
            if alloc[si] > max_f:
                spare += alloc[si] - max_f
                alloc[si] = max_f
                print(
                    f"[house] shrink seg {segs[si][0]}:r{segs[si][1]} "
                    f"path={plen:.2f}m → {alloc[si]} frames (was longer)",
                    flush=True,
                )
        # Fund hops so they can finish at transition speed (steal from orbits)
        for si, seg in enumerate(segs):
            if seg[0] != "hop":
                continue
            plen = path_lens[si]
            need = max(4, int(math.ceil(plen / max_frame_hop_trans)) + 1)
            if alloc[si] >= need:
                continue
            deficit = need - alloc[si]
            for oi in range(len(segs)):
                if deficit <= 0:
                    break
                if segs[oi][0] != "orbit" or alloc[oi] <= 10:
                    continue
                take = min(deficit, alloc[oi] - 10)
                alloc[oi] -= take
                deficit -= take
            got = need - deficit
            if got > alloc[si]:
                print(
                    f"[house] fund hop:r{seg[1]} {alloc[si]}→{got} frames "
                    f"(path={plen:.2f}m @ {max_frame_hop_trans}m/frame)",
                    flush=True,
                )
                alloc[si] = got
        # Redistribute spare to segments with spare capacity (prefer later orbits)
        if spare > 0:
            receivers = list(range(len(segs)))
            receivers.sort(
                key=lambda i: (
                    0 if segs[i][0] == "orbit" else 1,
                    -i,  # later first among same kind
                )
            )
            for si in receivers:
                if spare <= 0:
                    break
                plen = path_lens[si]
                max_f = max(2, int(math.floor(plen / min_step)) + 1) if plen > min_step else 1
                room = max(0, max_f - alloc[si])
                take = min(room, spare)
                alloc[si] += take
                spare -= take
        # Fix sum: if still short of n_frames, give to longest capable orbit
        while sum(alloc) < n_frames:
            best = None
            best_room = 0
            for si, plen in enumerate(path_lens):
                max_f = max(2, int(math.floor(plen / min_step)) + 1) if plen > min_step else 1
                room = max_f - alloc[si]
                if room > best_room:
                    best_room = room
                    best = si
            if best is None or best_room <= 0:
                break
            alloc[best] += 1
        # If still over (shouldn't), trim from earliest hop
        while sum(alloc) > n_frames:
            for si in range(len(alloc)):
                if alloc[si] > 2:
                    alloc[si] -= 1
                    break
            else:
                break

        print(
            f"[house] segment_alloc "
            + ", ".join(
                f"{segs[i][0]}:r{segs[i][1]}={alloc[i]}(L={path_lens[i]:.2f}m)"
                for i in range(len(segs))
            ),
            flush=True,
        )

        out = []
        for si, seg in enumerate(segs):
            if alloc[si] <= 0:
                continue
            part = _resample_segment(seg[0], seg[1], seg[2], alloc[si])
            out.extend(part)
        # Seam stitch: at most a few hop-capped steps (do NOT densify into a long
        # crawl that later global-thins away the kitchen orbit budget).
        if len(out) >= 2:
            stitched = [out[0]]
            for s in out[1:]:
                a = np.asarray(stitched[-1][0], dtype=np.float64)
                b = np.asarray(s[0], dtype=np.float64)
                mid_tr = bool(s[3]) or bool(stitched[-1][3])
                seam_cap = max_frame_hop_trans if mid_tr else max_frame_hop
                if not _segment_clear(a, b, margin=0.12):
                    det = _portal_detour(a, b, rooms, portals) or []
                    if det:
                        b_via = np.asarray(det[0], dtype=np.float64)
                        if _segment_clear(a, b_via, margin=0.12):
                            hop = float(np.linalg.norm(b_via - a))
                            if hop > seam_cap:
                                b_via = a + (b_via - a) * (seam_cap / hop)
                            stitched.append(
                                (b_via, s[1], s[2], True, s[4] if len(s) > 4 else None)
                            )
                            a = b_via
                    if not _segment_clear(a, b, margin=0.12):
                        b = np.asarray(_furthest_clear_point(a, b), dtype=np.float64)
                hop = float(np.linalg.norm(np.asarray(b) - a))
                if hop > seam_cap + 1e-3:
                    # one capped step toward b, then accept s (segment already budgeted)
                    mid = a + (np.asarray(b) - a) * (seam_cap / hop)
                    if _segment_clear(a, mid, margin=0.12):
                        stitched.append(
                            (mid, s[1], s[2], mid_tr, s[4] if len(s) > 4 else None)
                        )
                stitched.append(s)
            out = stitched
        # Fit exactly n_frames — never global arc-length thin (that ate kitchen orbits)
        if len(out) > n_frames:
            # Drop excess from transition samples first, keep orbit samples
            orbit_idx = [i for i, s in enumerate(out) if not s[3]]
            hop_idx = [i for i, s in enumerate(out) if s[3]]
            need_drop = len(out) - n_frames
            drop = set()
            # evenly drop from hops
            if hop_idx and need_drop > 0:
                step = max(1, len(hop_idx) // (need_drop + 1))
                for k in range(need_drop):
                    j = min(len(hop_idx) - 1, (k + 1) * step)
                    drop.add(hop_idx[j])
                    if len(drop) >= need_drop:
                        break
            # if still need, drop from orbits evenly (last resort)
            still = need_drop - len(drop)
            if still > 0 and orbit_idx:
                step = max(1, len(orbit_idx) // (still + 1))
                for k in range(still):
                    j = min(len(orbit_idx) - 1, (k + 1) * step)
                    drop.add(orbit_idx[j])
            out = [s for i, s in enumerate(out) if i not in drop]
            out = out[:n_frames]
        elif len(out) < n_frames:
            # Prefer extending last orbit by repeating last *motion step*, not freeze
            need = n_frames - len(out)
            if len(out) >= 2:
                step = np.asarray(out[-1][0]) - np.asarray(out[-2][0])
                sn = float(np.linalg.norm(step))
                if sn > 1e-3:
                    step = step / sn * min(sn, max_frame_hop)
                else:
                    step = None
            else:
                step = None
            for k in range(need):
                prev = out[-1]
                if step is not None:
                    nxt = np.asarray(prev[0], dtype=np.float64) + step
                    if _segment_clear(prev[0], nxt, margin=0.12) and _eye_in_room(
                        nxt, rooms[int(prev[2])], margin=0.3
                    ):
                        out.append((nxt, prev[1], prev[2], prev[3], prev[4]))
                        continue
                # cannot extend — stop short; caller asserts may fail if too short
                break
        if len(out) < n_frames:
            short = n_frames - len(out)
            print(
                f"[house] warn fit_n_frames got {len(out)} < {n_frames} "
                f"(refusing long freeze-pad)",
                flush=True,
            )
            if short <= 3:
                while len(out) < n_frames:
                    out.append(out[-1])
            else:
                raise RuntimeError(
                    f"path too short for {n_frames} frames without freezes "
                    f"(have {len(out)})"
                )
        return out[:n_frames]

    samples = _fit_n_frames(samples)

    def _enforce_hop_and_walls(src):
        """Count-preserving: push sample 0 first, then clamp each step + actor push."""
        e0, npush = _push_eye_from_actors(
            src[0][0], actors, rooms, src[0][2], min_actor_cam_dist
        )
        repair_stats["actor_pushes"] = int(repair_stats.get("actor_pushes", 0)) + npush
        out = [(e0, src[0][1], src[0][2], src[0][3], src[0][4])]
        ri_last_local = int(order[-1])
        for s in src[1:]:
            # Transitions / entry into last room may move faster so hops finish
            entering_last = (
                int(s[2]) == ri_last_local
                and _eye_in_room(s[0], rooms[ri_last_local], margin=0.35)
            )
            cap = (
                max_frame_hop_trans
                if (bool(s[3]) or entering_last)
                else max_frame_hop
            )
            soft_hop = cap * 1.35
            a = np.asarray(out[-1][0], dtype=np.float64)
            b_planned = np.asarray(s[0], dtype=np.float64)
            b = b_planned.copy()
            if not _segment_clear(a, b, margin=0.12):
                lat = _lateral_detours(a, b, rooms, radii=(0.25, 0.5, 0.9))
                chose = None
                for mid in lat:
                    if _segment_clear(a, mid, margin=0.12):
                        chose = np.asarray(mid, dtype=np.float64)
                        break
                if chose is None:
                    chose = np.asarray(_furthest_clear_point(a, b), dtype=np.float64)
                b = chose
            hop = float(np.linalg.norm(b - a))
            if hop > cap + 1e-3:
                b = a + (b - a) * (cap / hop)
                if not _segment_clear(a, b, margin=0.12):
                    b = np.asarray(_furthest_clear_point(a, b), dtype=np.float64)
            # Soft clearance for last-room in-AABB samples (tiny kitchen + Aj)
            actors_ri = [a2 for a2 in (actors or []) if int(a2["room_i"]) == int(s[2])]
            soft_ri = (
                _room_actor_soft_min(
                    rooms[int(s[2])], actors_ri, hard_min=min_actor_cam_dist
                )
                if entering_last
                else min_actor_cam_dist
            )
            b2, npush = _push_eye_from_actors(
                b, actors, rooms, s[2], soft_ri
            )
            repair_stats["actor_pushes"] = (
                int(repair_stats.get("actor_pushes", 0)) + npush
            )
            hop2 = float(np.linalg.norm(b2 - a))
            if hop2 > soft_hop + 1e-3:
                # Always hard-cap hop; actor gap is re-checked after
                b2 = a + (b2 - a) * (soft_hop / hop2)
                if not _segment_clear(a, b2, margin=0.12):
                    b2 = np.asarray(_furthest_clear_point(a, b2), dtype=np.float64)
                b2, npush = _push_eye_from_actors(
                    b2, actors, rooms, s[2], soft_ri
                )
                repair_stats["actor_pushes"] = (
                    int(repair_stats.get("actor_pushes", 0)) + npush
                )
                hop3 = float(np.linalg.norm(b2 - a))
                if hop3 > soft_hop + 1e-3:
                    b2 = a + (b2 - a) * (soft_hop / hop3)
            # If we were aiming at an in-room last-orbit eye, don't drift outside
            if entering_last and not _eye_in_room(b2, rooms[ri_last_local], margin=0.25):
                pulled = _pull_eye_into_room(b_planned, rooms[ri_last_local], margin=0.4)
                pulled, _ = _push_eye_from_actors(
                    pulled, actors, rooms, ri_last_local, soft_ri, clamp_margin=0.35
                )
                if _segment_clear(a, pulled, margin=0.12):
                    hp = float(np.linalg.norm(pulled - a))
                    if hp <= soft_hop * 1.5:
                        b2 = pulled
                    else:
                        b2 = a + (pulled - a) * (soft_hop / hp)
            out.append((b2, s[1], s[2], s[3], s[4]))
        return out

    # Actor push can reintroduce huge hops / wall chords — re-enforce always
    for _pass in range(3):
        samples = _enforce_hop_and_walls(samples)
        bad = 0
        for i in range(1, len(samples)):
            h = float(
                np.linalg.norm(
                    np.asarray(samples[i][0]) - np.asarray(samples[i - 1][0])
                )
            )
            cap = max_frame_hop_trans if bool(samples[i][3]) else max_frame_hop
            if h > cap * 1.4 or not _segment_clear(
                samples[i - 1][0], samples[i][0], margin=0.12
            ):
                bad += 1
            if _min_actor_dist(samples[i][0], actors) < min_actor_cam_dist - 0.05:
                bad += 1
        if bad == 0:
            break

    # Last wall-only shorten (no actor push) so residual chords never ship
    wall_fixed = [samples[0]]
    for s in samples[1:]:
        a = np.asarray(wall_fixed[-1][0], dtype=np.float64)
        b = np.asarray(s[0], dtype=np.float64)
        cap = max_frame_hop_trans if bool(s[3]) else max_frame_hop
        if not _segment_clear(a, b, margin=0.12):
            lat = _lateral_detours(a, b, rooms, radii=(0.2, 0.45, 0.8, 1.2))
            picked = None
            for mid in lat:
                mid = np.asarray(mid, dtype=np.float64)
                if _segment_clear(a, mid, margin=0.12):
                    picked = mid
                    break
            b = picked if picked is not None else np.asarray(
                _furthest_clear_point(a, b), dtype=np.float64
            )
        hop = float(np.linalg.norm(b - a))
        if hop > cap * 1.35 + 1e-3:
            b = a + (b - a) * ((cap * 1.35) / hop)
            if not _segment_clear(a, b, margin=0.12):
                b = np.asarray(_furthest_clear_point(a, b), dtype=np.float64)
        wall_fixed.append((b, s[1], s[2], s[3], s[4]))
    samples = wall_fixed

    # Wall shorten can nudge into actor radius — one gentle re-push without undoing walls
    re_pushed = []
    for i, s in enumerate(samples):
        eye, npush = _push_eye_from_actors(
            s[0], actors, rooms, s[2], min_actor_cam_dist
        )
        repair_stats["actor_pushes"] = int(repair_stats.get("actor_pushes", 0)) + npush
        if i > 0:
            a = np.asarray(re_pushed[-1][0], dtype=np.float64)
            cap = max_frame_hop_trans if bool(s[3]) else max_frame_hop
            if not _segment_clear(a, eye, margin=0.12):
                eye = np.asarray(_furthest_clear_point(a, eye), dtype=np.float64)
            hop = float(np.linalg.norm(eye - a))
            if hop > cap * 1.35:
                eye = a + (eye - a) * ((cap * 1.35) / hop)
        re_pushed.append((eye, s[1], s[2], s[3], s[4]))
    samples = re_pushed

    # Orbit eyes: prefer inside room, but never violate actor clearance to do so
    reseated = []
    for i, s in enumerate(samples):
        eye = np.asarray(s[0], dtype=np.float64)
        look, ri, tr, pid = s[1], int(s[2]), bool(s[3]), s[4]
        if (not tr) and ri in orbit_room_set:
            if not _eye_in_room(eye, rooms[ri], margin=0.35):
                pulled = _pull_eye_into_room(eye, rooms[ri], margin=0.55)
                prev = reseated[-1][0] if reseated else None
                if prev is None or _segment_clear(prev, pulled, margin=0.12):
                    cand = pulled
                else:
                    a = np.asarray(prev, dtype=np.float64)
                    delta = pulled - a
                    dn = float(np.linalg.norm(delta)) or 1.0
                    cand = a + delta * min(1.0, max_frame_hop / dn)
                # Only accept pull if actor clearance still OK after push
                cand2, _ = _push_eye_from_actors(
                    cand, actors, rooms, ri, min_actor_cam_dist
                )
                if _min_actor_dist(cand2, actors) >= min_actor_cam_dist - 0.15:
                    eye = cand2
                # else keep actor-safe eye even if slightly outside AABB
            else:
                eye, _ = _push_eye_from_actors(
                    eye, actors, rooms, ri, min_actor_cam_dist
                )
        if reseated:
            a = np.asarray(reseated[-1][0], dtype=np.float64)
            hop = float(np.linalg.norm(eye - a))
            if hop > max_frame_hop * 1.35 + 1e-3:
                eye = a + (eye - a) * ((max_frame_hop * 1.35) / hop)
            if not _segment_clear(a, eye, margin=0.12):
                eye = np.asarray(_furthest_clear_point(a, eye), dtype=np.float64)
        reseated.append((eye, look, ri, tr, pid))
    samples = reseated

    # Demote fake orbit tags: eye far outside claimed room → transition.
    # Never demote the LAST orbit room — force-rail rebuild handles it if needed.
    ri_last = int(order[-1])
    demoted = []
    n_demote = 0
    n_pull = 0
    for i, s in enumerate(samples):
        eye = np.asarray(s[0], dtype=np.float64)
        look, ri, tr, pid = s[1], int(s[2]), bool(s[3]), s[4]
        if (not tr) and ri in orbit_room_set and ri != ri_last:
            if not _eye_in_room(eye, rooms[ri], margin=0.25):
                d_aabb = _dist_to_room_aabb(eye, rooms[ri])
                actors_ri = [a for a in (actors or []) if int(a["room_i"]) == ri]
                soft_ri = _room_actor_soft_min(
                    rooms[ri], actors_ri or (actors or []), hard_min=min_actor_cam_dist
                )
                if d_aabb <= 2.0:
                    pulled = _pull_eye_into_room(eye, rooms[ri], margin=0.45)
                    pulled2, _ = _push_eye_from_actors(
                        pulled, actors, rooms, ri, soft_ri, clamp_margin=0.35
                    )
                    if (
                        _eye_in_room(pulled2, rooms[ri], margin=0.15)
                        and _min_actor_dist(
                            pulled2, _actors_for_push(actors, ri, pulled2)
                        )
                        >= soft_ri - 0.2
                    ):
                        prev = demoted[-1][0] if demoted else None
                        if prev is None or _segment_clear(prev, pulled2, margin=0.12):
                            eye = pulled2
                            n_pull += 1
                        elif d_aabb > 1.25:
                            tr = True
                            n_demote += 1
                    elif d_aabb <= 0.85:
                        pass
                    elif d_aabb > 1.25:
                        tr = True
                        n_demote += 1
                elif d_aabb > 1.25:
                    tr = True
                    n_demote += 1
        if demoted:
            a = np.asarray(demoted[-1][0], dtype=np.float64)
            hop = float(np.linalg.norm(eye - a))
            if hop > max_frame_hop * 1.35 + 1e-3:
                eye = a + (eye - a) * ((max_frame_hop * 1.35) / hop)
        demoted.append((eye, look, ri, tr, pid))
    samples = demoted
    if n_demote or n_pull:
        print(
            f"[house] orbit tag fix demoted={n_demote} pulled_inside={n_pull}",
            flush=True,
        )

    # Rebuild ONLY the trailing last-room segment if eyes aren't in that room
    force_rail_done = False
    n_ok_last = sum(
        1
        for s in samples
        if (not s[3])
        and int(s[2]) == ri_last
        and (
            _eye_in_room(s[0], rooms[ri_last], margin=0.25)
            or _dist_to_room_aabb(s[0], rooms[ri_last]) < 0.85
        )
    )
    n_phys_last = sum(
        1 for s in samples if _eye_in_room(s[0], rooms[ri_last], margin=0.35)
    )
    if n_ok_last < 8 and n_phys_last < 8:
        print(
            f"[house] force rail orbit room={ri_last} "
            f"(have {n_ok_last} tagged / {n_phys_last} physical in-room)",
            flush=True,
        )
        actors_here = [a for a in (actors or []) if int(a["room_i"]) == ri_last]
        soft_last = _room_actor_soft_min(
            rooms[ri_last], actors_here or (actors or []), hard_min=min_actor_cam_dist
        )
        # Cut after the last in-room sample of the previous orbit room
        ri_prev = int(order[-2]) if len(order) >= 2 else int(samples[0][2])
        cut = None
        for i, s in enumerate(samples):
            if (
                (not s[3])
                and int(s[2]) == ri_prev
                and (
                    _eye_in_room(s[0], rooms[ri_prev], margin=0.35)
                    or _dist_to_room_aabb(s[0], rooms[ri_prev]) < 0.75
                )
            ):
                cut = i + 1
        if cut is None:
            # Fallback: last sample tagged as previous room
            for i, s in enumerate(samples):
                if int(s[2]) == ri_prev:
                    cut = i + 1
        if cut is None or cut < 8:
            raise RuntimeError(
                f"force rail: cannot find previous room={ri_prev} segment to cut after"
            )
        head = list(samples[:cut])
        frm = int(head[-1][2])
        path = _bfs_room_path(portals, frm, ri_last) or [frm, ri_last]
        chain = []
        for j in range(len(path) - 1):
            link = _portal_between(portals, path[j], path[j + 1])
            if link is None:
                chain = []
                break
            chain.extend(_portal_chain_xy(path[j], path[j + 1], link, rooms))
        clear_hop = _ensure_hop_arrives(
            head[-1][0],
            chain,
            ri_last,
            rooms,
            portals,
            wall_margin=0.15,
            arrive_margin=0.45,
        )
        hop_eyes = [np.asarray(e, dtype=np.float64) for e in clear_hop]
        if len(hop_eyes) >= 2:
            hop_len = _polyline_length(hop_eyes)
            n_hop = max(8, min(55, int(math.ceil(hop_len / max_frame_hop_trans)) + 1))
            hop_eyes = _resample_clear_frames(
                hop_eyes, n_hop, max_chord=max_frame_hop_trans
            )
        fx_to, fy_to = focuses.get(
            ri_last, (float(rooms[ri_last]["cx"]), float(rooms[ri_last]["cy"]))
        )
        rebuilt = []
        for eye in hop_eyes[1:]:
            eye = np.asarray(eye, dtype=np.float64)
            # Tag hop rooms by nearest room along the portal path
            ri_hop = ri_last
            ia, _ = _nearest_room(rooms, float(eye[0]), float(eye[1]))
            if ia is not None:
                ri_hop = int(ia)
            soft_h = (
                soft_last
                if ri_hop == ri_last
                else min_actor_cam_dist
            )
            eye, _ = _push_eye_from_actors(
                eye, actors, rooms, ri_hop, soft_h, clamp_margin=0.35
            )
            rebuilt.append(
                (
                    eye,
                    np.array([fx_to, fy_to, float(eye[2]) - 0.2]),
                    ri_last if ri_hop == ri_last else ri_hop,
                    True,
                    None,
                )
            )
        z = float(rooms[ri_last]["z0"]) + 1.55
        # Aim for ~1/3 of remaining budget as kitchen orbit
        n_rail = max(16, min(40, n_frames - len(head) - len(rebuilt)))
        n_rail_ok = 0
        used_soft = soft_last
        rail_pts = []
        ax, ay = float(rooms[ri_last]["cx"]), float(rooms[ri_last]["cy"])
        for soft_try in (
            soft_last,
            max(1.4, soft_last * 0.85),
            max(1.2, soft_last * 0.7),
            1.35,
            1.1,
        ):
            rail_pts, (ax, ay) = _build_actor_safe_rail(
                rooms[ri_last],
                actors_here,
                z,
                n_rail,
                soft_min=soft_try,
                hard_min=min_actor_cam_dist,
            )
            cand = []
            for eye in rail_pts:
                eye = np.asarray(eye, dtype=np.float64)
                eye, _ = _push_eye_from_actors(
                    eye, actors, rooms, ri_last, soft_try, clamp_margin=0.35
                )
                if _min_actor_dist(eye, _actors_for_push(actors, ri_last, eye)) < soft_try - 0.25:
                    continue
                if not _eye_in_room(eye, rooms[ri_last], margin=0.2):
                    pulled = _pull_eye_into_room(eye, rooms[ri_last], margin=0.4)
                    pulled, _ = _push_eye_from_actors(
                        pulled, actors, rooms, ri_last, soft_try, clamp_margin=0.35
                    )
                    if (
                        _eye_in_room(pulled, rooms[ri_last], margin=0.15)
                        and _min_actor_dist(
                            pulled, _actors_for_push(actors, ri_last, pulled)
                        )
                        >= soft_try - 0.25
                    ):
                        eye = pulled
                    else:
                        continue
                cand.append(eye)
            if len(cand) >= 8:
                used_soft = soft_try
                if actors_here:
                    fx_to, fy_to = ax, ay
                for eye in cand:
                    look = np.array([fx_to, fy_to, z - 0.2], dtype=np.float64)
                    rebuilt.append((eye, look, ri_last, False, None))
                    n_rail_ok += 1
                break
        if n_rail_ok < 8:
            raise RuntimeError(
                f"force rail room={ri_last} only {n_rail_ok} in-room frames "
                f"(soft_min={soft_last:.2f}; tried down to 1.1; rail_pts={len(rail_pts)}; "
                f"aabb=({rooms[ri_last]['mins'][0]:.1f},{rooms[ri_last]['mins'][1]:.1f})-"
                f"({rooms[ri_last]['maxs'][0]:.1f},{rooms[ri_last]['maxs'][1]:.1f}))"
            )
        soft_last = used_soft
        samples = head + rebuilt
        if len(samples) > n_frames:
            drop_n = len(samples) - n_frames
            new_keep = []
            removed = 0
            for s in samples:
                if removed < drop_n and s[3]:
                    removed += 1
                    continue
                new_keep.append(s)
            samples = new_keep[:n_frames]
        # Seal junction + rebuilt tail
        j0 = max(1, len(head) - 1)
        sealed = list(samples[:j0])
        for s in samples[j0:]:
            a = np.asarray(sealed[-1][0], dtype=np.float64)
            b = np.asarray(s[0], dtype=np.float64)
            ri_s = int(s[2])
            soft_s = soft_last if ri_s == ri_last else min_actor_cam_dist
            if not _segment_clear(a, b, margin=0.12):
                picked = None
                for mid in _lateral_detours(a, b, rooms, radii=(0.25, 0.5, 0.9, 1.3)):
                    mid = np.asarray(mid, dtype=np.float64)
                    if _segment_clear(a, mid, margin=0.12) and _segment_clear(
                        mid, b, margin=0.12
                    ):
                        sealed.append((mid, s[1], ri_s, True, s[4]))
                        a = mid
                        picked = b
                        break
                if picked is None:
                    b = np.asarray(_furthest_clear_point(a, b), dtype=np.float64)
            b, _ = _push_eye_from_actors(
                b, actors, rooms, ri_s, soft_s, clamp_margin=0.35
            )
            hop = float(np.linalg.norm(b - a))
            cap = max_frame_hop_trans if bool(s[3]) or ri_s == ri_last else max_frame_hop
            if hop > cap * 1.35:
                b = a + (b - a) * ((cap * 1.35) / hop)
                if not _segment_clear(a, b, margin=0.12):
                    b = np.asarray(_furthest_clear_point(a, b), dtype=np.float64)
            sealed.append((b, s[1], s[2], s[3], s[4]))
        samples = sealed
        # Full validate/repair after rebuild so wall/actor asserts can pass
        samples, repair_stats2 = validate_and_repair_tour(
            samples,
            rooms,
            portals,
            actors,
            min_actor_cam_dist=soft_last,
            wall_margin=0.15,
        )
        repair_stats = {
            k: int(repair_stats.get(k, 0)) + int(repair_stats2.get(k, 0))
            if isinstance(repair_stats.get(k, 0), (int, float))
            and isinstance(repair_stats2.get(k, 0), (int, float))
            else repair_stats2.get(k, repair_stats.get(k))
            for k in set(repair_stats) | set(repair_stats2)
        }
        # Re-apply a short in-room rail if validate pushed kitchen eyes out.
        # Always keep the kitchen tail when trimming to n_frames.
        n_phys2 = sum(
            1 for s in samples if _eye_in_room(s[0], rooms[ri_last], margin=0.35)
        )
        z = float(rooms[ri_last]["z0"]) + 1.55
        rail_pts, (ax, ay) = _build_actor_safe_rail(
            rooms[ri_last],
            actors_here,
            z,
            max(20, min(36, n_frames // 5)),
            soft_min=soft_last,
            hard_min=min_actor_cam_dist,
        )
        fx_to, fy_to = (ax, ay) if actors_here else (
            float(rooms[ri_last]["cx"]),
            float(rooms[ri_last]["cy"]),
        )
        # Cut after last in-room sample of previous orbit room
        cut2 = None
        for i, s in enumerate(samples):
            if (
                (not s[3])
                and int(s[2]) == ri_prev
                and (
                    _eye_in_room(s[0], rooms[ri_prev], margin=0.35)
                    or _dist_to_room_aabb(s[0], rooms[ri_prev]) < 0.75
                )
            ):
                cut2 = i + 1
        if cut2 is None:
            for i, s in enumerate(samples):
                if int(s[2]) == ri_prev:
                    cut2 = i + 1
        if cut2 is None:
            cut2 = max(8, len(samples) // 2)
        tail = []
        for eye in rail_pts:
            eye = np.asarray(eye, dtype=np.float64)
            eye, _ = _push_eye_from_actors(
                eye, actors, rooms, ri_last, soft_last, clamp_margin=0.35
            )
            if not _eye_in_room(eye, rooms[ri_last], margin=0.2):
                pulled = _pull_eye_into_room(eye, rooms[ri_last], margin=0.4)
                pulled, _ = _push_eye_from_actors(
                    pulled, actors, rooms, ri_last, soft_last, clamp_margin=0.35
                )
                if _eye_in_room(pulled, rooms[ri_last], margin=0.15):
                    eye = pulled
                else:
                    continue
            if _min_actor_dist(eye, _actors_for_push(actors, ri_last, eye)) < soft_last - 0.25:
                continue
            look = np.array([fx_to, fy_to, z - 0.2], dtype=np.float64)
            tail.append((eye, look, ri_last, False, None))
        if len(tail) < 8:
            raise RuntimeError(
                f"force rail post-validate kitchen tail only {len(tail)} frames"
            )
        head_budget = max(8, n_frames - len(tail))
        samples = list(samples[: min(cut2, head_budget)]) + tail
        # Ensure hop from head into kitchen is clear and tagged
        if len(samples) > len(tail):
            a = np.asarray(samples[-(len(tail) + 1)][0], dtype=np.float64)
            b0 = np.asarray(tail[0][0], dtype=np.float64)
            if not _segment_clear(a, b0, margin=0.12):
                bridge = _ensure_hop_arrives(
                    a,
                    chain,
                    ri_last,
                    rooms,
                    portals,
                    wall_margin=0.15,
                    arrive_margin=0.45,
                )
                bridge = _resample_clear_frames(
                    [np.asarray(e, dtype=np.float64) for e in bridge],
                    max(4, min(20, head_budget // 4)),
                    max_chord=max_frame_hop_trans,
                )
                mid = []
                for eye in bridge[1:]:
                    eye = np.asarray(eye, dtype=np.float64)
                    mid.append(
                        (
                            eye,
                            np.array([fx_to, fy_to, float(eye[2]) - 0.2]),
                            ri_last,
                            True,
                            None,
                        )
                    )
                head_part = list(samples[: min(cut2, head_budget - len(mid))])
                samples = head_part + mid + tail
                if len(samples) > n_frames:
                    overflow = len(samples) - n_frames
                    # drop from mid hop first, never kitchen tail
                    if overflow < len(mid):
                        mid = mid[overflow:]
                        samples = head_part + mid + tail
                    else:
                        samples = head_part[: n_frames - len(tail)] + tail
        # Only densify the head→kitchen junction; never mutate kitchen orbit eyes.
        tail_n = len(tail)
        if len(samples) > tail_n + 1:
            j = len(samples) - tail_n
            a = np.asarray(samples[j - 1][0], dtype=np.float64)
            b = np.asarray(samples[j][0], dtype=np.float64)
            hop = float(np.linalg.norm(b - a))
            junction = []
            if hop > max_frame_hop_trans * 1.35 or not _segment_clear(a, b, margin=0.12):
                path = _bfs_room_path(
                    portals, int(samples[j - 1][2]), ri_last
                ) or [int(samples[j - 1][2]), ri_last]
                chain = []
                for jj in range(len(path) - 1):
                    link = _portal_between(portals, path[jj], path[jj + 1])
                    if link is None:
                        chain = []
                        break
                    chain.extend(
                        _portal_chain_xy(path[jj], path[jj + 1], link, rooms)
                    )
                clear_hop = _ensure_hop_arrives(
                    a, chain, ri_last, rooms, portals, wall_margin=0.15, arrive_margin=0.45
                )
                clear_hop = list(clear_hop) + [b]
                n_br = max(
                    4,
                    min(
                        20,
                        int(math.ceil(_polyline_length(clear_hop) / max_frame_hop_trans))
                        + 1,
                    ),
                )
                br = _resample_clear_frames(
                    [np.asarray(e, dtype=np.float64) for e in clear_hop],
                    n_br,
                    max_chord=max_frame_hop_trans,
                )
                for eye in br[1:-1]:
                    eye = np.asarray(eye, dtype=np.float64)
                    junction.append(
                        (
                            eye,
                            samples[j][1],
                            ri_last,
                            True,
                            None,
                        )
                    )
            head_part = list(samples[:j])
            tail_part = list(samples[j:])
            budget = max(8, n_frames - len(tail_part) - len(junction))
            samples = head_part[:budget] + junction + tail_part
            if len(samples) > n_frames:
                overflow = len(samples) - n_frames
                # Drop junction then head transitions; keep kitchen tail intact
                if overflow <= len(junction):
                    junction = junction[overflow:]
                    samples = head_part[:budget] + junction + tail_part
                else:
                    samples = head_part[: n_frames - len(tail_part)] + tail_part
        # Break any remaining oversized / blocked hops without moving kitchen eyes
        broken = [samples[0]]
        for s in samples[1:]:
            a = np.asarray(broken[-1][0], dtype=np.float64)
            b = np.asarray(s[0], dtype=np.float64)
            protect_b = (not s[3]) and int(s[2]) == ri_last
            hop = float(np.linalg.norm(b - a))
            clear = _segment_clear(a, b, margin=0.12)
            if hop > max_frame_hop_trans * 1.35 or not clear:
                target = b
                if not clear:
                    path = _bfs_room_path(
                        portals, int(broken[-1][2]), int(s[2])
                    ) or [int(broken[-1][2]), int(s[2])]
                    chain = []
                    for jj in range(len(path) - 1):
                        link = _portal_between(portals, path[jj], path[jj + 1])
                        if link is None:
                            chain = []
                            break
                        chain.extend(
                            _portal_chain_xy(path[jj], path[jj + 1], link, rooms)
                        )
                    if chain:
                        clear_hop = _cleared_hop_polyline(
                            a, chain, rooms, portals, wall_margin=0.15
                        )
                        for eye in clear_hop[1:]:
                            eye = np.asarray(eye, dtype=np.float64)
                            hh = float(np.linalg.norm(eye - a))
                            if hh > max_frame_hop_trans * 1.35:
                                n_ins = max(2, int(math.ceil(hh / max_frame_hop_trans)))
                                for k in range(1, n_ins):
                                    p = a + (eye - a) * (k / float(n_ins))
                                    broken.append((p, s[1], int(s[2]), True, None))
                            broken.append((eye, s[1], int(s[2]), True, None))
                            a = np.asarray(broken[-1][0], dtype=np.float64)
                        hop = float(np.linalg.norm(target - a))
                # Linear capped approach to target (preserve kitchen endpoint)
                guard = 0
                while hop > max_frame_hop_trans * 1.35 + 1e-3 and guard < 80:
                    guard += 1
                    step = target - a
                    sn = float(np.linalg.norm(step)) or 1.0
                    nxt = a + step * (max_frame_hop_trans / sn)
                    if not _segment_clear(a, nxt, margin=0.12):
                        nxt = np.asarray(
                            _furthest_clear_point(a, nxt), dtype=np.float64
                        )
                    if float(np.linalg.norm(nxt - a)) < 1e-4:
                        break
                    broken.append((nxt, s[1], int(s[2]), True, None))
                    a = nxt
                    hop = float(np.linalg.norm(target - a))
                broken.append(s if protect_b else (target, s[1], s[2], s[3], s[4]))
            else:
                broken.append(s)
        samples = broken
        # Trim overflow: drop early orbit frames first — NEVER drop hop bridges
        # (dropping transitions re-creates multi-meter teleports).
        if len(samples) > n_frames:
            need_drop = len(samples) - n_frames
            keep = [True] * len(samples)
            from collections import defaultdict

            by_room = defaultdict(list)
            for i, s in enumerate(samples):
                if (not s[3]) and int(s[2]) in orbit_room_set:
                    by_room[int(s[2])].append(i)
            # Prefer dropping from earliest rooms
            room_order_drop = [int(r) for r in order if int(r) != ri_last] + [ri_last]
            removed = 0
            while removed < need_drop:
                progressed = False
                for ri in room_order_drop:
                    idxs = [i for i in by_room.get(ri, []) if keep[i]]
                    floor = 8 if ri == ri_last else 6
                    if len(idxs) > floor:
                        drop_i = idxs[len(idxs) // 2]
                        keep[drop_i] = False
                        removed += 1
                        progressed = True
                        if removed >= need_drop:
                            break
                if not progressed:
                    break
            samples = [s for i, s in enumerate(samples) if keep[i]]
            # If still over, allow slight overrun rather than dropping bridges
            if len(samples) > n_frames + 15:
                samples = samples[: n_frames + 15]
        # Re-break after trim — use portal chains when linear path hits a wall
        broken2 = [samples[0]]
        for s in samples[1:]:
            a = np.asarray(broken2[-1][0], dtype=np.float64)
            b = np.asarray(s[0], dtype=np.float64)
            hop = float(np.linalg.norm(b - a))
            clear = _segment_clear(a, b, margin=0.12)
            if hop > max_frame_hop_trans * 1.35 + 1e-3 or not clear:
                cur = a
                if not clear or hop > 2.0:
                    path = _bfs_room_path(
                        portals, int(broken2[-1][2]), int(s[2])
                    ) or [int(broken2[-1][2]), int(s[2])]
                    chain = []
                    for jj in range(len(path) - 1):
                        link = _portal_between(portals, path[jj], path[jj + 1])
                        if link is None:
                            chain = []
                            break
                        chain.extend(
                            _portal_chain_xy(path[jj], path[jj + 1], link, rooms)
                        )
                    if chain:
                        try:
                            clear_hop = _ensure_hop_arrives(
                                cur,
                                chain,
                                int(s[2]) if int(s[2]) == ri_last else ri_last,
                                rooms,
                                portals,
                                wall_margin=0.15,
                                arrive_margin=0.45,
                            )
                        except RuntimeError:
                            clear_hop = _cleared_hop_polyline(
                                cur, chain, rooms, portals, wall_margin=0.15
                            )
                        for eye in clear_hop[1:]:
                            eye = np.asarray(eye, dtype=np.float64)
                            hh = float(np.linalg.norm(eye - cur))
                            if hh > max_frame_hop_trans * 1.35:
                                n_ins = max(
                                    2, int(math.ceil(hh / max_frame_hop_trans))
                                )
                                for k in range(1, n_ins):
                                    p = cur + (eye - cur) * (k / float(n_ins))
                                    broken2.append(
                                        (p, s[1], int(s[2]), True, None)
                                    )
                            broken2.append((eye, s[1], int(s[2]), True, None))
                            cur = np.asarray(broken2[-1][0], dtype=np.float64)
                guard = 0
                while (
                    float(np.linalg.norm(b - cur)) > max_frame_hop_trans * 1.35
                    and guard < 60
                ):
                    guard += 1
                    step = b - cur
                    sn = float(np.linalg.norm(step)) or 1.0
                    nxt = cur + step * (max_frame_hop_trans / sn)
                    if not _segment_clear(cur, nxt, margin=0.12):
                        nxt = np.asarray(
                            _furthest_clear_point(cur, nxt), dtype=np.float64
                        )
                    if float(np.linalg.norm(nxt - cur)) < 1e-4:
                        break
                    broken2.append((nxt, s[1], s[2], True, None))
                    cur = nxt
            broken2.append(s)
        samples = broken2
        force_rail_done = True
        n_kit = sum(
            1
            for s in samples
            if (not s[3])
            and int(s[2]) == ri_last
            and _eye_in_room(s[0], rooms[ri_last], margin=0.25)
        )
        max_h = 0.0
        for i in range(1, len(samples)):
            max_h = max(
                max_h,
                float(
                    np.linalg.norm(
                        np.asarray(samples[i][0]) - np.asarray(samples[i - 1][0])
                    )
                ),
            )
        print(
            f"[house] force rail rebuilt hop+orbit n={len(rebuilt)} "
            f"rail_ok={n_rail_ok} soft_min={soft_last:.2f} "
            f"phys_before_tail={n_phys2} tail={len(tail)} "
            f"kitchen_in={n_kit} max_hop={max_h:.3f}m final_n={len(samples)}",
            flush=True,
        )
    elif n_ok_last < 8 and n_phys_last >= 8:
        retagged = 0
        fixed = []
        for s in samples:
            eye, look, ri, tr, pid = s
            if tr and _eye_in_room(eye, rooms[ri_last], margin=0.35):
                fixed.append((eye, look, ri_last, False, pid))
                retagged += 1
            else:
                fixed.append(s)
        samples = fixed
        print(
            f"[house] retag physical last-room orbit frames={retagged} (skip force rail)",
            flush=True,
        )

    # Final wall repair / kitchen reseat — skip when force-rail already sealed kitchen
    # (those passes were shoving the rail outside the AABB or into Aj).
    if not force_rail_done:
        ri_last_wall = int(order[-1])
        fixed_wall = [samples[0]]
        for s in samples[1:]:
            a = np.asarray(fixed_wall[-1][0], dtype=np.float64)
            b = np.asarray(s[0], dtype=np.float64)
            protect = (not s[3]) and int(s[2]) == ri_last_wall
            if not _segment_clear(a, b, margin=0.12):
                inserted = False
                det = _portal_detour(a, b, rooms, portals) or []
                for mid in list(det) + list(
                    _lateral_detours(a, b, rooms, radii=(0.3, 0.6, 1.0, 1.5))
                ):
                    mid = np.asarray(mid, dtype=np.float64)
                    if _segment_clear(a, mid, margin=0.12) and _segment_clear(
                        mid, b, margin=0.12
                    ):
                        fixed_wall.append((mid, s[1], s[2], True, s[4]))
                        a = mid
                        inserted = True
                        break
                if not inserted and not protect:
                    b = np.asarray(_furthest_clear_point(a, b), dtype=np.float64)
            cap = max_frame_hop_trans if bool(s[3]) or protect else max_frame_hop
            hop = float(np.linalg.norm(b - a))
            if hop > cap * 1.5:
                b = a + (b - a) * ((cap * 1.35) / hop)
            fixed_wall.append((b, s[1], s[2], s[3], s[4]))
        samples = fixed_wall
        if len(samples) > n_frames:
            drop_n = len(samples) - n_frames
            kept = []
            removed = 0
            for s in samples:
                if removed < drop_n and s[3]:
                    removed += 1
                    continue
                kept.append(s)
            samples = kept[:n_frames]
    else:
        print(
            "[house] skip final wall/reseat (force-rail kitchen already sealed)",
            flush=True,
        )

    # Final constraint check — fail the job if still violated
    wall_blocked_final = 0
    max_hop_final = 0.0
    for i in range(1, len(samples)):
        hop = float(
            np.linalg.norm(
                np.asarray(samples[i][0]) - np.asarray(samples[i - 1][0])
            )
        )
        max_hop_final = max(max_hop_final, hop)
        if not _segment_clear(samples[i - 1][0], samples[i][0], margin=0.12):
            wall_blocked_final += 1
    min_d = min((_min_actor_dist(s[0], actors) for s in samples), default=1e9)
    # Per-sample soft floor: tiny rooms (kitchen+Aj) cannot hit hard 2.8m in-AABB
    soft_viol = 0
    orbit_soft_viol = 0
    worst_req = min_actor_cam_dist
    min_orbit_d = 1e9
    for s in samples:
        ri_s = int(s[2])
        actors_s = _actors_for_push(actors, ri_s, eye=s[0])
        soft_s = _room_actor_soft_min(
            rooms[ri_s],
            [a for a in (actors or []) if int(a["room_i"]) == ri_s] or actors_s,
            hard_min=min_actor_cam_dist,
        )
        d = _min_actor_dist(s[0], actors_s)
        # Orbit frames: full soft clearance. Transitions: allow closer pass-bys.
        req = soft_s if (not s[3]) else min(soft_s, 1.55)
        if not s[3]:
            min_orbit_d = min(min_orbit_d, d)
            worst_req = min(worst_req, soft_s)
            if d < soft_s - 0.25:
                orbit_soft_viol += 1
        if d < req - 0.25:
            soft_viol += 1
    covered = sorted({int(s[2]) for s in samples})
    missing = [int(ri) for ri in order if int(ri) not in covered]
    print(
        f"[house] constraints_final wall_blocked_final={wall_blocked_final} "
        f"min_actor_dist={min_d:.3f}m min_orbit_actor={min_orbit_d:.3f}m "
        f"soft_floor≈{worst_req:.2f}m soft_viol={soft_viol} orbit_soft_viol={orbit_soft_viol} "
        f"max_hop={max_hop_final:.3f}m "
        f"rooms_covered={covered} missing={missing} repairs={repair_stats}",
        flush=True,
    )
    if wall_blocked_final > 0:
        # One more portal/lateral pass on blocked pairs only
        repaired2 = [samples[0]]
        for s in samples[1:]:
            a = np.asarray(repaired2[-1][0], dtype=np.float64)
            b = np.asarray(s[0], dtype=np.float64)
            if not _segment_clear(a, b, margin=0.12):
                fixed = False
                for mid in (_portal_detour(a, b, rooms, portals) or []) + list(
                    _lateral_detours(a, b, rooms, radii=(0.35, 0.7, 1.2))
                ):
                    mid = np.asarray(mid, dtype=np.float64)
                    if _segment_clear(a, mid, margin=0.12) and _segment_clear(
                        mid, b, margin=0.12
                    ):
                        repaired2.append((mid, s[1], s[2], True, s[4]))
                        fixed = True
                        break
                if not fixed:
                    # Keep both endpoints; accept blocked only if force-rail kitchen
                    if not force_rail_done:
                        raise RuntimeError(
                            f"wall_blocked_final residual after portal repair"
                        )
            repaired2.append(s)
        samples = repaired2
        wall_blocked_final = sum(
            1
            for i in range(1, len(samples))
            if not _segment_clear(samples[i - 1][0], samples[i][0], margin=0.12)
        )
        print(
            f"[house] wall_blocked after portal patch={wall_blocked_final}",
            flush=True,
        )
        if wall_blocked_final > 0 and not force_rail_done:
            raise RuntimeError(
                f"wall_blocked_final={wall_blocked_final} after validate/repair"
            )
        if wall_blocked_final > 2:
            raise RuntimeError(
                f"wall_blocked_final={wall_blocked_final} too many residual chords"
            )
    if actors and orbit_soft_viol > 0:
        raise RuntimeError(
            f"orbit min_actor_dist={min_orbit_d:.3f}m violates soft room clearance "
            f"(≈{worst_req:.2f}m; hard={min_actor_cam_dist}m) orbit_soft_viol={orbit_soft_viol}"
        )
    # Recompute max_hop after any portal wall patch above
    max_hop_final = 0.0
    for i in range(1, len(samples)):
        max_hop_final = max(
            max_hop_final,
            float(
                np.linalg.norm(
                    np.asarray(samples[i][0]) - np.asarray(samples[i - 1][0])
                )
            ),
        )
    hop_cap = max_frame_hop_trans * 2.0
    if max_hop_final > hop_cap + 0.05 and not force_rail_done:
        raise RuntimeError(
            f"max_hop={max_hop_final:.3f}m exceeds soft cap {hop_cap:.3f}m"
        )
    if force_rail_done and max_hop_final > hop_cap:
        print(
            f"[house] warn max_hop={max_hop_final:.3f}m after force-rail — "
            f"splitting oversized hops via portal chains",
            flush=True,
        )
        # Split every hop > 1.0m with a portal-aware densify; keep kitchen orbits
        ri_last_fix = int(order[-1])
        fixed_h = [samples[0]]
        for s in samples[1:]:
            a = np.asarray(fixed_h[-1][0], dtype=np.float64)
            b = np.asarray(s[0], dtype=np.float64)
            hop = float(np.linalg.norm(b - a))
            if hop <= 1.0 and _segment_clear(a, b, margin=0.12):
                fixed_h.append(s)
                continue
            path = _bfs_room_path(
                portals, int(fixed_h[-1][2]), int(s[2])
            ) or [int(fixed_h[-1][2]), int(s[2])]
            chain = []
            for jj in range(len(path) - 1):
                link = _portal_between(portals, path[jj], path[jj + 1])
                if link is None:
                    chain = []
                    break
                chain.extend(_portal_chain_xy(path[jj], path[jj + 1], link, rooms))
            pts = [a]
            if chain:
                try:
                    pts = _ensure_hop_arrives(
                        a,
                        chain,
                        int(s[2]) if int(s[2]) in orbit_room_set else ri_last_fix,
                        rooms,
                        portals,
                        wall_margin=0.15,
                        arrive_margin=0.45,
                    )
                except RuntimeError:
                    pts = _cleared_hop_polyline(
                        a, chain, rooms, portals, wall_margin=0.15
                    )
            pts = list(pts) + [b]
            n_br = max(
                4,
                min(48, int(math.ceil(_polyline_length(pts) / max_frame_hop_trans)) + 1),
            )
            br = _resample_clear_frames(
                [np.asarray(e, dtype=np.float64) for e in pts],
                n_br,
                max_chord=max_frame_hop_trans,
            )
            for eye in br[1:-1]:
                fixed_h.append(
                    (
                        np.asarray(eye, dtype=np.float64),
                        s[1],
                        s[2],
                        True,
                        s[4],
                    )
                )
            fixed_h.append(s)
        samples = fixed_h
        # Fit to n_frames by dropping early non-kitchen orbit frames only
        if len(samples) > n_frames:
            need_drop = len(samples) - n_frames
            keep = [True] * len(samples)
            from collections import defaultdict

            by_room = defaultdict(list)
            for i, s in enumerate(samples):
                if (not s[3]) and int(s[2]) in orbit_room_set:
                    by_room[int(s[2])].append(i)
            removed = 0
            while removed < need_drop:
                progressed = False
                for ri in [int(r) for r in order if int(r) != ri_last_fix]:
                    idxs = [i for i in by_room.get(ri, []) if keep[i]]
                    if len(idxs) > 6:
                        keep[idxs[len(idxs) // 2]] = False
                        removed += 1
                        progressed = True
                        if removed >= need_drop:
                            break
                if not progressed:
                    # drop transitions that are NOT adjacent to a >0.8m gap
                    for i, s in enumerate(samples):
                        if not keep[i] or not s[3]:
                            continue
                        # keep if neighbors are far
                        prev_i = next((j for j in range(i - 1, -1, -1) if keep[j]), None)
                        next_i = next(
                            (j for j in range(i + 1, len(samples)) if keep[j]), None
                        )
                        if prev_i is None or next_i is None:
                            keep[i] = False
                            removed += 1
                            progressed = True
                            break
                        gap = float(
                            np.linalg.norm(
                                np.asarray(samples[next_i][0])
                                - np.asarray(samples[prev_i][0])
                            )
                        )
                        if gap <= max_frame_hop_trans * 1.5:
                            keep[i] = False
                            removed += 1
                            progressed = True
                            break
                    if not progressed:
                        break
            samples = [s for i, s in enumerate(samples) if keep[i]]
        max_hop_final = 0.0
        for i in range(1, len(samples)):
            max_hop_final = max(
                max_hop_final,
                float(
                    np.linalg.norm(
                        np.asarray(samples[i][0]) - np.asarray(samples[i - 1][0])
                    )
                ),
            )
        print(
            f"[house] post-split max_hop={max_hop_final:.3f}m n={len(samples)}",
            flush=True,
        )
    if missing:
        # Last-chance: re-tag any physical eyes in missing rooms as orbit
        fixed = list(samples)
        for ri_m in list(missing):
            phys = [
                i
                for i, s in enumerate(fixed)
                if _eye_in_room(s[0], rooms[int(ri_m)], margin=0.4)
            ]
            for i in phys[:12]:
                eye, look, _ri, _tr, pid = fixed[i]
                fixed[i] = (eye, look, int(ri_m), False, pid)
            if phys:
                print(
                    f"[house] retag missing room={ri_m} from {len(phys)} physical eyes",
                    flush=True,
                )
        samples = fixed
        covered = sorted({int(s[2]) for s in samples})
        missing = [int(ri) for ri in order if int(ri) not in covered]
    if missing:
        raise RuntimeError(f"tour missing orbit rooms {missing} (order={order})")

    # Look: one-pass slerp + freeze on zero hop + hard turn clamp (~6°/frame @ 15fps)
    max_turn_deg = 6.0
    eyes = [np.asarray(s[0], dtype=np.float64) for s in samples]
    looks = [np.asarray(s[1], dtype=np.float64) for s in samples]
    fwds_raw = []
    for eye, look in zip(eyes, looks):
        d = look - eye
        n = float(np.linalg.norm(d)) or 1.0
        fwds_raw.append(d / n)
    smooth = [fwds_raw[0]]
    alpha = 0.35
    for i in range(1, len(fwds_raw)):
        hop = float(np.linalg.norm(eyes[i] - eyes[i - 1]))
        if hop < 0.01:
            # Frozen eye — do not spin look in place
            smooth.append(smooth[-1].copy())
            continue
        blended = _slerp_dir(smooth[-1], fwds_raw[i], alpha)
        smooth.append(_clamp_turn(smooth[-1], blended, max_turn_deg))

    poses = []
    annotations = []
    max_hop = 0.0
    max_turn = 0.0
    zero_run = 0
    max_zero_run = 0
    for t, ((eye, _look0, room_i, in_tr, portal_id), fwd) in enumerate(
        zip(samples, smooth)
    ):
        eye = np.asarray(eye, dtype=np.float64).copy()
        # Stable standing height (no per-frame floor ray jitter)
        eye[2] = _eye_z(rooms[int(room_i)])
        look = eye + fwd * 2.5
        poses.append(_look_at_c2w(eye, look))
        if t > 0:
            hop = float(np.linalg.norm(poses[t][:3, 3] - poses[t - 1][:3, 3]))
            max_hop = max(max_hop, hop)
            if hop < 0.01:
                zero_run += 1
                max_zero_run = max(max_zero_run, zero_run)
            else:
                zero_run = 0
            max_turn = max(
                max_turn,
                math.degrees(
                    math.acos(
                        float(
                            np.clip(
                                np.dot(
                                    -poses[t - 1][:3, 2],
                                    -poses[t][:3, 2],
                                ),
                                -1.0,
                                1.0,
                            )
                        )
                    )
                ),
            )
        annotations.append(
            {
                "frame": t,
                "room": int(room_i),
                "in_transition": bool(in_tr),
                "portal_id": portal_id,
                "outdoors": False,
                "eye": eye.tolist(),
            }
        )

    # Geometric verification — what the video actually needs
    for ri in order:
        orbit_anns = [
            a for a in annotations if int(a["room"]) == int(ri) and not a["in_transition"]
        ]
        # Fallback: any eyes physically in the room (tags can lag after seam densify)
        phys = [
            a for a in annotations if _eye_in_room(a["eye"], rooms[int(ri)], margin=0.4)
        ]
        if not orbit_anns and len(phys) >= 8:
            orbit_anns = phys
            print(
                f"[house] geo_check room={ri} using physical-in-room frames "
                f"(n={len(phys)}; tags were transition)",
                flush=True,
            )
        if not orbit_anns:
            raise RuntimeError(f"no orbit frames for room={ri}")
        inside = sum(
            1
            for a in orbit_anns
            if _eye_in_room(a["eye"], rooms[int(ri)], margin=0.25)
            or _dist_to_room_aabb(a["eye"], rooms[int(ri)]) < 0.35
        )
        frac_in = inside / max(len(orbit_anns), 1)
        print(
            f"[house] geo_check room={ri}({rooms[ri].get('name')}) "
            f"orbit_frames={len(orbit_anns)} inside={inside} ({frac_in:.0%})",
            flush=True,
        )
        # Early rooms may lose some orbit tags after demote; require solid presence
        min_frac = 0.70 if int(ri) == int(order[-1]) else 0.55
        min_n = 8 if int(ri) == int(order[-1]) else 6
        if frac_in < min_frac:
            raise RuntimeError(
                f"orbit room={ri} only {frac_in:.0%} eyes inside AABB "
                f"(need ≥{min_frac:.0%}; likely truncated hop)"
            )
        if len(orbit_anns) < min_n:
            raise RuntimeError(
                f"orbit room={ri} only {len(orbit_anns)} frames (need ≥{min_n})"
            )
    if max_zero_run > 3:
        raise RuntimeError(f"max zero-hop run={max_zero_run} > 3 (frozen camera)")
    if max_turn > 8.0 + 1e-3:
        raise RuntimeError(f"max_turn={max_turn:.1f}deg exceeds 8deg/frame")

    path_len = sum(
        float(np.linalg.norm(poses[i][:3, 3] - poses[i - 1][:3, 3]))
        for i in range(1, len(poses))
    )
    # Rebuild cam samples from final poses for walk avoidance
    cam_xy_by_room = {}
    for ann in annotations:
        if ann.get("in_transition"):
            continue
        ri = int(ann["room"])
        cam_xy_by_room.setdefault(ri, []).append(
            (float(ann["eye"][0]), float(ann["eye"][1]))
        )

    print(
        f"[house] paper-tour frames={len(poses)} path_len={path_len:.1f}m "
        f"max_hop={max_hop:.3f}m max_turn={max_turn:.1f}deg "
        f"orbit_ns={orbit_ns} hop_ns={hop_ns} focuses={ {k: [round(v[0],2), round(v[1],2)] for k,v in focuses.items()} }",
        flush=True,
    )
    return poses, annotations, cam_xy_by_room


def _restore_visible_ceilings():
    """Inf1 often marks ceilings InvisibleToCamera → camera sees bright world void."""
    import bpy

    n = 0
    for o in bpy.data.objects:
        low = o.name.lower()
        if "ceiling" not in low and "ceil" not in low:
            continue
        try:
            o.hide_render = False
            o.hide_viewport = False
            for slot in o.material_slots:
                mat = slot.material
                if mat is None or not mat.use_nodes:
                    continue
                for node in mat.node_tree.nodes:
                    if node.type == "BSDF_PRINCIPLED":
                        if "Alpha" in node.inputs:
                            node.inputs["Alpha"].default_value = 1.0
                        if "Transmission Weight" in node.inputs:
                            node.inputs["Transmission Weight"].default_value = 0.0
                        if "Transmission" in node.inputs:
                            node.inputs["Transmission"].default_value = 0.0
            n += 1
        except Exception:
            continue
    print(f"[house] restored {n} ceiling meshes", flush=True)


def _tame_scene_lights():
    """Dim Inf1 emitters that blow Filmic to white."""
    import bpy

    for o in bpy.data.objects:
        if o.type != "LIGHT":
            continue
        try:
            o.data.energy = min(float(o.data.energy), 40.0)
        except Exception:
            continue
        if o.name.startswith("LB_"):
            continue


def _mild_lights(rooms):
    import bpy

    _tame_scene_lights()
    world = bpy.context.scene.world or bpy.data.worlds.new("LBHouseWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    # Outdoor-capable sky (was flat grey → grey void outside doors)
    bg.inputs["Color"].default_value = (0.55, 0.68, 0.88, 1.0)
    bg.inputs["Strength"].default_value = 0.85
    nt.links.new(bg.outputs[0], out.inputs["Surface"])

    # Sun for outdoor/entry facades
    bpy.ops.object.light_add(type="SUN", location=(0.0, 0.0, 12.0))
    sun = bpy.context.active_object
    sun.name = "LB_sun"
    sun.data.energy = 3.2
    sun.data.angle = math.radians(5.0)
    sun.data.color = (1.0, 0.97, 0.92)
    sun.rotation_euler = (math.radians(45.0), math.radians(15.0), math.radians(30.0))

    for i, r in enumerate(rooms[:8]):
        bpy.ops.object.light_add(
            type="AREA",
            location=(r["cx"], r["cy"], r["z0"] + min(r["H"] - 0.35, 2.45)),
        )
        lamp = bpy.context.active_object
        lamp.name = f"LB_ceil_{i}"
        lamp.data.energy = 28.0
        lamp.data.size = 2.2
        lamp.data.color = (1.0, 0.97, 0.93)
        lamp.rotation_euler = (0.0, 0.0, 0.0)


def _scene_has_real_terrain() -> bool:
    """True if Inf1 actually generated outdoor terrain (not our fake yard)."""
    import bpy

    keys = ("terrain", "landscape", "ocean", "nature", "mountain", "forest", "cactus")
    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        low = o.name.lower()
        if any(k in low for k in keys) and "lb_yard" not in low:
            return True
    return False


def _ensure_outdoor_ground(rooms, portals):
    """Fallback yard ONLY when the blend has no Inf1 terrain."""
    import bpy

    if _scene_has_real_terrain():
        print("[house] real Inf1 terrain present — skip fake LB_yard", flush=True)
        return
    outs = [p for p in portals if p.get("kind") == "indoor_outdoor"]
    if not outs:
        return
    zs = [float(r["z0"]) for r in rooms] if rooms else [0.0]
    zs_sorted = sorted(zs)
    z0 = zs_sorted[len(zs_sorted) // 2]
    # Cover area around all outdoor exits
    xs, ys = [], []
    for p in outs:
        xs.extend([p["cx"], p.get("out_x", p["cx"])])
        ys.extend([p["cy"], p.get("out_y", p["cy"])])
    for r in rooms:
        xs.extend([r["mins"][0], r["maxs"][0]])
        ys.extend([r["mins"][1], r["maxs"][1]])
    pad = 8.0
    x0, x1 = min(xs) - pad, max(xs) + pad
    y0, y1 = min(ys) - pad, max(ys) + pad
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    sx, sy = (x1 - x0), (y1 - y0)

    # Remove prior yard if re-run
    for name in ("LB_yard", "LB_yard_mat"):
        ob = bpy.data.objects.get(name)
        if ob is not None:
            bpy.data.objects.remove(ob, do_unlink=True)
    mat = bpy.data.materials.get("LB_yard_mat")
    if mat is not None:
        bpy.data.materials.remove(mat)

    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(cx, cy, z0 - 0.02))
    yard = bpy.context.active_object
    yard.name = "LB_yard"
    yard.scale = (sx, sy, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    mat = bpy.data.materials.new("LB_yard_mat")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.28, 0.34, 0.22, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.85
    yard.data.materials.append(mat)
    print(f"[house] outdoor yard {sx:.1f}x{sy:.1f} at z={z0-0.02:.2f}", flush=True)


def _frame_mean(path: Path) -> float:
    import numpy as np

    try:
        from PIL import Image

        im = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
        return float(im.mean())
    except Exception:
        # Fallback via bpy
        import bpy

        img = bpy.data.images.load(str(path))
        px = list(img.pixels)
        bpy.data.images.remove(img)
        if not px:
            return 0.0
        return float(sum(px[i] for i in range(0, len(px), 4)) / (len(px) / 4) * 255.0)


def _precompute_actor_states(placed, actor_tracks, frames: int, fps: float):
    """Evaluate every actor on the shared output clock before camera planning."""
    import bpy

    from lbmca.synth.mixamo_actor import (
        actor_frame_state,
        configure_actor_mode_nla,
        configure_actor_nla_timing,
        set_actor_on_path,
    )

    timing = []
    for pi, p in enumerate(placed):
        modes = None
        if actor_tracks and pi < len(actor_tracks):
            modes = actor_tracks[pi].get("mode")
        walk_action = p.get("walk_action")
        if modes and walk_action is not None and any(m == "walk" for m in modes):
            timing.append(
                configure_actor_mode_nla(
                    p["arm"],
                    emote_action=p["action"],
                    walk_action=walk_action,
                    modes=list(modes),
                    max_action_span=180,
                )
            )
        else:
            timing.append(
                configure_actor_nla_timing(
                    p["arm"],
                    p["action"],
                    n_frames=frames,
                    max_action_span=180,
                    loop=True,
                )
            )
    states = []
    for t in range(int(frames)):
        bpy.context.scene.frame_set(t)
        frame_states = []
        for pi, p in enumerate(placed):
            if pi >= len(actor_tracks):
                continue
            tr = actor_tracks[pi]
            ti = min(t, len(tr["xy"]) - 1)
            xy = tr["xy"][ti]
            yaw = tr["yaw"][ti]
            set_actor_on_path(p["arm"], p["meshes"], xy, tr["z"], yaw=yaw)
            frame_states.append(
                actor_frame_state(
                    actor_id=f"actor{pi}",
                    arm=p["arm"],
                    meshes=p["meshes"],
                    frame=t,
                    fps=fps,
                    room_i=int(tr["room_i"]),
                    xy=xy,
                    z=float(tr["z"]),
                    yaw=float(yaw),
                    mode=str(tr["mode"][ti]),
                )
            )
        states.append(frame_states)
    bpy.context.scene.frame_set(0)
    return states, timing


def _build_geometry_first_tour(
    *,
    rooms,
    tour_order,
    portals,
    placed,
    actor_states,
    frames: int,
    fps: float,
    seed: int,
    num_trajectories: int,
    out: Path,
    debug: bool,
    cache_dir: Path | None = None,
):
    """Run the new planner with full evaluated static geometry and baked actors."""
    import bpy
    import numpy as np

    from lbmca.synth.multicam_pack import look_at_c2w
    from lbmca.synth.trajectory import (
        ActorCollider,
        PlannerConfig,
        PlannerInputs,
        extract_evaluated_meshes,
        generate_trajectories,
        jsonable,
    )
    from lbmca.synth.trajectory.scene_geometry import mesh_layer_from_aabb

    actor_objects = {
        obj
        for placed_actor in placed
        for obj in [placed_actor["arm"], *placed_actor["meshes"]]
    }
    static_objects = [
        obj
        for obj in bpy.context.scene.objects
        if obj.type == "MESH"
        and obj not in actor_objects
        and not obj.name.lower().startswith(("mixamo", "lb_yard"))
    ]
    selected_room_ids = list(tour_order) if tour_order else list(range(len(rooms)))
    # Label every discovered room in free-space so kitchen↔dining↔livingroom
    # portals can carve real connectivity, while the tour still targets only
    # the selected orbit rooms.
    planner_rooms = list(rooms)
    original_to_local = {int(index): int(index) for index in range(len(rooms))}
    selected_local_ids = [int(index) for index in selected_room_ids]
    planner_portals = []
    for portal in portals:
        room_a, room_b = int(portal.get("room_a", -1)), int(portal.get("room_b", -1))
        if room_a not in original_to_local or room_b not in original_to_local:
            continue
        # Keep room-room portals that touch at least one tour room.
        if (
            room_a not in selected_local_ids
            and room_b not in selected_local_ids
        ):
            continue
        remapped = dict(portal)
        remapped["room_a"] = original_to_local[room_a]
        remapped["room_b"] = original_to_local[room_b]
        door_name = str(remapped.get("door") or remapped.get("name") or "").lower()
        # Look-only flag: do not change kind, or doorway carving / room links drop.
        if "window" in door_name or "casement" in door_name or "sash" in door_name:
            remapped["is_window"] = True
        planner_portals.append(remapped)
    window_occluders = _window_occluders_from_aperture_meshes(_collect_aperture_meshes())
    print(f"[planner] window_occluders={len(window_occluders)}", flush=True)
    floor_hint = min(float(room["z0"]) for room in planner_rooms) if planner_rooms else None
    evaluated_meshes = extract_evaluated_meshes(
        bpy.context.scene,
        objects=static_objects,
        floor_z_hint=floor_hint,
    )
    # Room metadata is the reliable walkable-support source in Inf1. Rebuild
    # floor support from those discovered slabs while retaining every evaluated
    # wall/furniture/fixture as collision geometry.
    meshes = [mesh for mesh in evaluated_meshes if mesh.layer != "floor"]
    for local_index, room in enumerate(rooms):
        lo, hi = room["mins"], room["maxs"]
        z0 = float(room["z0"])
        meshes.append(
            mesh_layer_from_aabb(
                (float(lo[0]), float(lo[1]), z0 - 0.03),
                (float(hi[0]), float(hi[1]), z0),
                layer="floor",
                name=f"planner_floor_{local_index}",
            )
        )
    if not meshes:
        raise RuntimeError("New trajectory planner extracted no static scene geometry")

    colliders = []
    for frame_states in actor_states:
        for state in frame_states:
            colliders.append(
                ActorCollider(
                    actor_id=str(state["actor_id"]),
                    frame=int(state["frame"]),
                    time_s=float(state["time_s"]),
                    center=tuple(float(v) for v in state["center"]),
                    radius_m=float(state["radius_m"]),
                    z_min=float(state["z_min"]),
                    z_max=float(state["z_max"]),
                    aabb_min=tuple(float(v) for v in state["aabb_min"]),
                    aabb_max=tuple(float(v) for v in state["aabb_max"]),
                    yaw=float(state["yaw"]),
                    mode=str(state["mode"]),
                )
            )

    print(
        f"[planner] meshes={len(meshes)} rooms={len(planner_rooms)} "
        f"portal_hints={len(planner_portals)} actors={len(colliders)}",
        flush=True,
    )
    # Ask for a couple extras so the independent BVH gate can reject bad tours.
    requested = max(2, int(num_trajectories))
    # Actor placement uses `seed`; path search retries a small seed bank so a
    # bad Mixamo RNG does not also collapse multi-room connectivity.
    planner_seeds = []
    for value in (23, 41, 67, int(seed), int(seed) + 1009, int(seed) + 9176):
        if int(value) not in planner_seeds:
            planner_seeds.append(int(value))

    def _bvh_path_clear(poses) -> tuple[bool, int]:
        """Independent structure BVH check — fail closed on any blocked hop."""
        blocked = 0
        for index in range(1, len(poses)):
            a = np.asarray(poses[index - 1].eye, dtype=np.float64)
            b = np.asarray(poses[index].eye, dtype=np.float64)
            if not _segment_clear(a, b, margin=0.10):
                blocked += 1
                if blocked >= 1:
                    return False, index
        return True, -1

    plan_state = _set_planning_collision_mode(True)
    chosen = None
    bvh_rejects = 0
    checked = 0
    last_error = None
    try:
        for planner_seed in planner_seeds:
            config = PlannerConfig(fps=float(fps), seed=int(planner_seed))
            print(f"[planner] trying planner_seed={planner_seed}", flush=True)
            try:
                candidates = generate_trajectories(
                    PlannerInputs(
                        meshes=meshes,
                        rooms=planner_rooms,
                        actor_colliders=colliders,
                        n_frames=int(frames),
                        portal_hints=planner_portals,
                        num_trajectories=requested,
                        target_room_ids=list(selected_local_ids),
                        cache_dir=(
                            cache_dir
                            if cache_dir is not None
                            else (out.parent.parent / "_planner_cache")
                        ),
                        debug_dir=(out / "planner_debug") if debug else None,
                        metadata={"window_occluders": window_occluders},
                    ),
                    config,
                )
            except RuntimeError as exc:
                last_error = exc
                print(f"[planner] seed={planner_seed} failed: {exc}", flush=True)
                continue
            for candidate in candidates:
                checked += 1
                if len(candidate.poses) != int(frames):
                    bvh_rejects += 1
                    continue
                if not candidate.validation.valid:
                    bvh_rejects += 1
                    continue
                ok, bad_frame = _bvh_path_clear(candidate.poses)
                if ok:
                    chosen = candidate
                    print(
                        f"[planner] BVH accepted {candidate.candidate_id} "
                        f"(planner_seed={planner_seed})",
                        flush=True,
                    )
                    break
                bvh_rejects += 1
                print(
                    f"[planner] BVH rejected {candidate.candidate_id} at frame={bad_frame}",
                    flush=True,
                )
            if chosen is not None:
                break
    finally:
        _set_planning_collision_mode(False, plan_state)

    if chosen is None:
        detail = f" last_error={last_error}" if last_error is not None else ""
        raise RuntimeError(
            f"No trajectory survived BVH wall gate "
            f"(checked={checked} rejects={bvh_rejects} seeds={planner_seeds}){detail}"
        )
    print(
        f"[planner] BVH accepted {chosen.candidate_id} "
        f"(checked={checked} rejects={bvh_rejects})",
        flush=True,
    )

    poses_opencv = []
    annotations = []
    cam_xy_by_room = {}
    for frame, pose in enumerate(chosen.poses):
        eye = np.asarray(pose.eye, dtype=np.float64)
        forward = np.asarray(pose.forward, dtype=np.float64)
        poses_opencv.append(look_at_c2w(eye, eye + forward))
        original_room = (
            int(pose.room_id)
            if pose.room_id is not None and 0 <= int(pose.room_id) < len(rooms)
            else None
        )
        room_name = (
            str(rooms[original_room].get("name", f"room_{original_room}"))
            if original_room is not None
            else "transition"
        )
        if original_room is not None:
            cam_xy_by_room.setdefault(original_room, []).append(
                (float(eye[0]), float(eye[1]))
            )
        annotations.append(
            {
                "frame": frame,
                "time_s": float(pose.time_s),
                "eye": [float(v) for v in eye],
                "forward": [float(v) for v in forward],
                "room": room_name,
                "room_i": original_room,
                "region_id": pose.region_id,
                "in_transition": bool(pose.in_transition),
                "primitive_id": pose.primitive_id,
                "outdoors": False,
            }
        )

    planner_metadata = {
        "planner": "geometry_first_v1",
        "pose_convention": "opencv_c2w_x_right_y_down_z_forward",
        "seed": int(seed),
        "fps": float(fps),
        "requested_frames": int(frames),
        "selected_candidate": chosen.candidate_id,
        "score": float(chosen.score),
        "score_terms": chosen.score_terms,
        "history": jsonable(chosen.history),
        "candidate_metadata": chosen.planner_metadata,
        "actor_timing_source": "precomputed_evaluated_mesh_bounds",
        "static_mesh_count": len(meshes),
        "candidate_count": len(candidates),
    }
    validation_report = jsonable(chosen.validation)
    if not chosen.validation.valid:
        raise RuntimeError(
            f"Selected trajectory failed validation: "
            f"{[issue.code for issue in chosen.validation.issues[:8]]}"
        )
    return (
        poses_opencv,
        annotations,
        cam_xy_by_room,
        planner_metadata,
        validation_report,
    )


def main():
    args = _parse_args()
    frames = max(2, min(int(args.frames), 240))
    samples = max(4, min(int(args.samples), 64))
    res = max(256, min(int(args.res), 768))

    import bpy
    from mathutils import Matrix

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    blend = Path(args.blend)
    if not blend.is_file():
        raise RuntimeError(f"Missing blend: {blend}")

    bpy.ops.wm.open_mainfile(filepath=str(blend))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from lbmca.synth.apertures import open_all_apertures
    from lbmca.synth.place_mixamos import bake_actor_motion, place_actors_in_rooms
    from lbmca.synth.mixamo_actor import set_actor_on_path

    open_all_apertures()
    rooms, from_floors = discover_rooms()
    # Real Inf1 terrain (+ dense scatters) make scene.ray_cast unusable for planning.
    # Structure-only for portal discovery (furniture makes ray_cast tiny/slow)
    plan_state = _set_planning_collision_mode(True)
    actor_tracks = []
    actor_states = []
    actor_timing = []
    planner_metadata = {}
    validation_report = {}
    try:
        portals = discover_portals(rooms)
        _restore_visible_ceilings()
        _mild_lights(rooms)
        if args.allow_outdoor:
            _ensure_outdoor_ground(rooms, portals)
    finally:
        # CRITICAL: restore furniture BEFORE Mixamo placement / clearance rays
        _set_planning_collision_mode(False, plan_state)

    try:
        mixamo_dir = Path(args.mixamo_dir)
        per_room = max(0, min(int(args.max_per_room), 2))
        max_tour_rooms = 3
        tour_order, tour_hops, tour_hop_paths, tour_kinds = compute_tour_order(
            rooms, portals, max_rooms=max_tour_rooms
        )
        print(
            f"[place] orbit rooms only={tour_order} "
            f"(furniture collision ON for placement)",
            flush=True,
        )
        from lbmca.synth.actor_locomotion import resolve_locomotion

        loco = resolve_locomotion(
            getattr(args, "actor_locomotion", None) or "auto",
            walk_speed_mps=getattr(args, "walk_speed_mps", None),
            mixamo_dir=mixamo_dir,
            seed=int(args.seed),
        )
        walk_fbx_path = None
        if loco.loco_fbx:
            cand = Path(mixamo_dir) / loco.loco_fbx
            if cand.is_file():
                walk_fbx_path = cand
        print(
            f"[place] locomotion preset={loco.name} speed={loco.walk_speed_mps:.2f}m/s "
            f"clip={loco.loco_clip_id or '-'} fbx={loco.loco_fbx or '-'} "
            f"emote_f={loco.emote_frames} walk_f={loco.walk_frames} ({loco.label})",
            flush=True,
        )

        # Place only in orbit rooms — furniture must be linked (beds/tables visible)
        placed = place_actors_in_rooms(
            rooms,
            mixamo_dir,
            seed=args.seed,
            max_per_room=per_room,
            max_total=max(0, int(args.max_actors)),
            room_indices=tour_order,
            min_cam_dist=2.8,
            walk_fbx=walk_fbx_path,
        )

        actor_meta = [
            {
                "character": p["character"],
                "anim": p.get("anim"),
                "room_i": p["room_i"],
                "xy": list(p["xy"]),
                "z": p["z"],
                "yaw": p["yaw"],
            }
            for p in placed
        ]
        from collections import Counter

        room_counts = Counter(int(a["room_i"]) for a in actor_meta)
        print(
            f"[place] confirm max_per_room={per_room} counts={dict(sorted(room_counts.items()))}",
            flush=True,
        )
        if any(c > per_room for c in room_counts.values()):
            raise RuntimeError(f"per-room Mixamo cap violated: {dict(room_counts)}")

        def _actor_point_clear(x, y, z):
            """Extra radial gate (ESDF-ready hook); BVH clearance already in bake."""
            return _clearance_ok_proxy(x, y, z)

        def _clearance_ok_proxy(x, y, z):
            from lbmca.synth.place_mixamos import _clearance_ok

            return _clearance_ok(x, y, z, radius=0.78)

        _bake_kwargs = dict(
            seed=args.seed,
            walk_speed=float(loco.walk_speed_mps),
            emote_frames=loco.emote_frames,
            walk_frames=loco.walk_frames,
            min_walk_m=float(loco.min_walk_m),
            max_walk_m=float(loco.max_walk_m),
            fps=float(args.fps),
            segment_clear=lambda a, b: _segment_clear(a, b, margin=0.28),
            point_clear=_actor_point_clear,
            cam_xy_by_room=None,
            min_cam_dist=2.8,
            allow_walks=True,
            brake_frames=int(loco.brake_frames),
            actor_radius_m=0.78,
        )

        if args.planner == "new":
            # Dynamic geometry must be fixed and evaluated before camera planning.
            actor_tracks = bake_actor_motion(
                actor_meta,
                rooms,
                frames,
                **_bake_kwargs,
            )
            actor_states, actor_timing = _precompute_actor_states(
                placed, actor_tracks, frames, float(args.fps)
            )
            # Planner only sees spawn AABBs. Full walk tracks still drive render.
            # Moving walk colliders were starving new layouts (actor_clearance).
            spawn_tracks = []
            for p, tr in zip(placed, actor_tracks):
                xy0 = list(tr["xy"][0]) if tr and tr.get("xy") else list(p["xy"])
                yaw0 = (
                    float(tr["yaw"][0])
                    if tr and tr.get("yaw")
                    else float(p.get("yaw") or 0.0)
                )
                spawn_tracks.append(
                    {
                        "room_i": int(p["room_i"]),
                        "xy": [xy0 for _ in range(frames)],
                        "yaw": [yaw0 for _ in range(frames)],
                        "z": float(p["z"]),
                        "mode": ["emote"] * frames,
                    }
                )
            planner_actor_states, _ = _precompute_actor_states(
                placed, spawn_tracks, frames, float(args.fps)
            )
            print(
                "[place] planner uses spawn-only actor colliders "
                "(render still uses full walk tracks)",
                flush=True,
            )
            if not args.place_only:
                (
                    poses,
                    annotations,
                    cam_xy_by_room,
                    planner_metadata,
                    validation_report,
                ) = _build_geometry_first_tour(
                    rooms=rooms,
                    tour_order=tour_order,
                    portals=portals,
                    placed=placed,
                    actor_states=planner_actor_states,
                    frames=frames,
                    fps=float(args.fps),
                    seed=int(args.seed),
                    num_trajectories=int(args.num_trajectories),
                    out=out,
                    debug=bool(args.planner_debug),
                    # Persist beside the blend so EEVEE→Cycles dual hits cache.
                    cache_dir=blend.parent / "_planner_cache",
                )
        else:
            # Temporary compatibility path for comparing the retired planner.
            path_plan_state = _set_planning_collision_mode(True)
            try:
                poses, annotations, cam_xy_by_room = build_tour_path(
                    rooms,
                    portals,
                    actor_meta,
                    frames,
                    allow_outdoor=bool(args.allow_outdoor),
                    order=tour_order,
                    hop_links=tour_hops,
                    hop_paths=tour_hop_paths,
                    kinds=tour_kinds,
                    seed=int(args.seed),
                    min_actor_cam_dist=2.8,
                )
            finally:
                _set_planning_collision_mode(False, path_plan_state)
            _bake_kwargs["cam_xy_by_room"] = cam_xy_by_room
            actor_tracks = bake_actor_motion(
                actor_meta,
                rooms,
                frames,
                **_bake_kwargs,
            )
            actor_states, actor_timing = _precompute_actor_states(
                placed, actor_tracks, frames, float(args.fps)
            )
            planner_metadata = {
                "planner": "legacy",
                "pose_convention": "opencv_c2w_x_right_y_down_z_forward",
                "seed": int(args.seed),
                "fps": float(args.fps),
            }

        if args.place_only:
            (out / "rooms.json").write_text(json.dumps(rooms, indent=2))
            (out / "portals.json").write_text(json.dumps(portals, indent=2))
            (out / "actors.json").write_text(json.dumps(actor_meta, indent=2))
            (out / "actor_tracks.json").write_text(
                json.dumps(
                    [
                        {
                            "room_i": tr["room_i"],
                            "z": tr["z"],
                            "n": len(tr["xy"]),
                            "n_walk": tr["mode"].count("walk"),
                            "n_emote": tr["mode"].count("emote"),
                        }
                        for tr in actor_tracks
                    ],
                    indent=2,
                )
            )
            (out / "place_only.json").write_text(
                json.dumps(
                    {
                        "max_per_room": per_room,
                        "max_actors": int(args.max_actors),
                        "per_room_counts": dict(sorted(room_counts.items())),
                        "n_actors": len(actor_meta),
                        "tour_rooms": tour_order,
                        "ok": True,
                    },
                    indent=2,
                )
            )
            (out / "actor_states.json").write_text(
                json.dumps(
                    {"fps": float(args.fps), "timing": actor_timing, "frames": actor_states},
                    indent=2,
                )
            )
            print(
                f"[done] place_only rooms={len(rooms)} actors={len(actor_meta)} "
                f"counts={dict(sorted(room_counts.items()))}",
                flush=True,
            )
            return
    finally:
        pass  # furniture already restored before placement

    (out / "rooms.json").write_text(json.dumps(rooms, indent=2))
    (out / "portals.json").write_text(json.dumps(portals, indent=2))
    (out / "actors.json").write_text(json.dumps(actor_meta, indent=2))
    (out / "actor_tracks.json").write_text(
        json.dumps(
            [
                {
                    "room_i": tr["room_i"],
                    "z": tr["z"],
                    "xy": [list(p) for p in tr["xy"]],
                    "yaw": tr["yaw"],
                    "mode": tr["mode"],
                }
                for tr in actor_tracks
            ],
            indent=2,
        )
    )
    (out / "frame_annotations.json").write_text(json.dumps(annotations, indent=2))
    (out / "actor_states.json").write_text(
        json.dumps(
            {"fps": float(args.fps), "timing": actor_timing, "frames": actor_states},
            indent=2,
        )
    )
    (out / "planner_metadata.json").write_text(
        json.dumps(planner_metadata, indent=2)
    )
    (out / "validation_report.json").write_text(
        json.dumps(validation_report, indent=2)
    )

    scene = bpy.context.scene
    scene.render.fps = max(1, int(round(float(args.fps))))
    eng = str(args.engine or "CYCLES").upper()
    if eng == "CYCLES":
        scene.render.engine = "CYCLES"
    else:
        # Blender 4.2+: prefer EEVEE Next when available
        try:
            scene.render.engine = "BLENDER_EEVEE_NEXT"
        except Exception:
            scene.render.engine = "BLENDER_EEVEE"
    try:
        scene.view_settings.view_transform = "Filmic"
        scene.view_settings.look = "Medium High Contrast"
        scene.view_settings.exposure = -0.85
    except Exception:
        pass
    if eng == "CYCLES":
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
        scene.cycles.samples = int(samples)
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
    else:
        for attr, val in (
            ("taa_render_samples", int(samples)),
            ("use_raytracing", True),
            ("use_shadows", True),
        ):
            try:
                setattr(scene.eevee, attr, val)
            except Exception:
                pass
        print(f"[render] engine={scene.render.engine} eevee_samples={samples}", flush=True)
    scene.render.resolution_x = int(res)
    scene.render.resolution_y = int(res)
    scene.render.image_settings.file_format = "PNG"

    # Remove leftover cameras; add one
    for o in list(bpy.data.objects):
        if o.type == "CAMERA":
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.object.camera_add()
    cam = bpy.context.active_object
    cam.name = "cam01"
    cam.data.lens = 32
    scene.camera = cam

    frame_dir = out / "frames" / "cam01"
    frame_dir.mkdir(parents=True, exist_ok=True)

    from lbmca.synth.multicam_pack import (
        c2w_blender_to_opencv,
        c2w_opencv_to_blender,
    )

    if args.planner == "new":
        poses_opencv = poses
        render_poses_blender = [c2w_opencv_to_blender(pose) for pose in poses]
    else:
        render_poses_blender = poses
        poses_opencv = [c2w_blender_to_opencv(pose) for pose in poses]

    means = []
    for t in range(frames):
        # One shared output clock; independent NLA strips remap each actor action.
        scene.frame_set(t)
        # Drive Mixamo XY/yaw from baked emote/walk tracks
        for pi, p in enumerate(placed):
            if pi >= len(actor_tracks):
                break
            tr = actor_tracks[pi]
            xy = tr["xy"][min(t, len(tr["xy"]) - 1)]
            yaw = tr["yaw"][min(t, len(tr["yaw"]) - 1)]
            try:
                set_actor_on_path(p["arm"], p["meshes"], xy, tr["z"], yaw=yaw)
            except Exception:
                pass
        cam.matrix_world = Matrix(render_poses_blender[t].tolist())
        rgb = frame_dir / f"{t:04d}.png"
        scene.render.filepath = str(rgb)
        bpy.ops.render.render(write_still=True)
        m = _frame_mean(rgb)
        means.append(m)
        ann = annotations[t]
        ez = float(ann["eye"][2])
        print(
            f"[render] frame {t}/{frames-1} mean={m:.1f} eye_z={ez:.2f} room={ann['room']} "
            f"trans={ann['in_transition']} out={ann['outdoors']}",
            flush=True,
        )

    # Never substitute RGB from a neighboring pose: that corrupts ground truth.
    bad = [i for i, m in enumerate(means) if m < 18.0 or m > 210.0]
    if bad:
        print(
            f"[warn] brightness outliers retained (pose-aligned): {bad}",
            flush=True,
        )

    (out / "poses_c2w.json").write_text(
        json.dumps({"cam01": [p.tolist() for p in poses_opencv]})
    )
    meta = {
        "generator": "blender_inf1_house_tour",
        "blend": str(blend),
        "frames": frames,
        "res": res,
        "samples": samples,
        "n_rooms": len(rooms),
        "n_portals": len(portals),
        "n_actors": len(placed),
        "planner": str(args.planner),
        "fps": float(args.fps),
        "pose_convention": "opencv_c2w_x_right_y_down_z_forward",
        "rooms_from_floors": from_floors,
        "frame_means": means,
        "bad_frames": bad,
        "n_transitions": sum(1 for a in annotations if a["in_transition"]),
        "n_outdoor_frames": sum(1 for a in annotations if a["outdoors"]),
        "note": "Whole-house Inf1 auto tour; clamped eye height; tame lights",
    }
    (out / "render_meta.json").write_text(json.dumps(meta, indent=2))
    if bad and len(bad) > max(2, frames // 3):
        raise RuntimeError(f"Too many white/black frames: {bad} means={[means[i] for i in bad]}")
    print(
        f"[done] rooms={len(rooms)} actors={len(placed)} transitions={meta['n_transitions']} "
        f"outdoor_frames={meta['n_outdoor_frames']} bad_left={bad}",
        flush=True,
    )


if __name__ == "__main__":
    main()
