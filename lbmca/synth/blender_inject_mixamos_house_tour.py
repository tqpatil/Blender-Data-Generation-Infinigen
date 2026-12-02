"""Inject Mixamo actors into an official Infinigen house_tour .blend.

Placement rules:
- Stay off furniture/walls (BVH clearance, Inf1-scale radius).
- Stay off the camera trajectory by >= min_cam_dist.
- Prefer spots *beside* the path (lateral offset) so they appear on-screen.
- Walks use clearance-validated open-space home↔away chords (not cam-offset).
- Emotes/locos are randomly resampled + yaw-oriented until collision-free.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path


def _parse(argv=None):
    argv = argv if argv is not None else sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out-blend", required=True)
    ap.add_argument("--mixamo-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", type=int, nargs=2, default=(1, 240))
    ap.add_argument("--max-actors", type=int, default=36)
    ap.add_argument("--max-per-room", type=int, default=6)
    ap.add_argument("--min-cam-dist", type=float, default=1.6)
    ap.add_argument("--max-cam-dist", type=float, default=2.8)
    ap.add_argument(
        "--walk-speed-mps",
        type=float,
        default=0.72,
        help="Root travel speed for Mixamo patrol walks (m/s)",
    )
    ap.add_argument(
        "--enable-walks",
        action="store_true",
        default=True,
        help="Bake clearance-safe walk chords (default on)",
    )
    ap.add_argument(
        "--no-enable-walks",
        action="store_false",
        dest="enable_walks",
        help="Stand/emote only",
    )
    ap.add_argument("--resample-tries", type=int, default=32)
    ap.add_argument("--meta-out", default="")
    return ap.parse_args(argv)


def _camera_trajectory(
    frame_start: int, frame_end: int, step: int = 1, *, thin_m: float | None = 0.35
):
    """Return list of (x, y, z, yaw_forward[, frame]) along the animated camera."""
    import bpy

    cams = [o for o in bpy.data.objects if o.type == "CAMERA"]
    if not cams:
        return []
    cam = next((o for o in cams if o.name == "Camera"), cams[0])
    pts = []
    scene = bpy.context.scene
    for f in range(int(frame_start), int(frame_end) + 1, max(1, int(step))):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        mw = cam.matrix_world
        loc = mw.translation
        forward = mw.to_3x3() @ __import__("mathutils").Vector((0.0, 0.0, -1.0))
        yaw = math.atan2(float(forward.y), float(forward.x))
        pts.append((float(loc.x), float(loc.y), float(loc.z), float(yaw), int(f)))
    if thin_m is None or thin_m <= 0:
        return pts
    out = []
    for p in pts:
        if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > float(thin_m):
            out.append(p)
    return out


def _offset_xy(x: float, y: float, yaw: float, side: float, dist: float, ahead: float = 0.8):
    fx, fy = math.cos(yaw), math.sin(yaw)
    lx, ly = -fy, fx
    return (
        x + side * lx * dist + fx * ahead,
        y + side * ly * dist + fy * ahead,
    )


def _dist_to_polyline(x: float, y: float, poly) -> float:
    if not poly:
        return 1e9
    best = 1e9
    for i, (ax, ay, *_rest) in enumerate(poly):
        best = min(best, math.hypot(x - ax, y - ay))
        if i + 1 >= len(poly):
            continue
        bx, by = poly[i + 1][0], poly[i + 1][1]
        abx, aby = bx - ax, by - ay
        ab2 = abx * abx + aby * aby
        if ab2 < 1e-8:
            continue
        t = max(0.0, min(1.0, ((x - ax) * abx + (y - ay) * aby) / ab2))
        px, py = ax + t * abx, ay + t * aby
        best = min(best, math.hypot(x - px, y - py))
    return best


def _is_mixamo_material(mat) -> bool:
    name = (mat.name or "").lower()
    if any(
        k in name
        for k in (
            "alpha_",
            "ch0",
            "ch1",
            "ch2",
            "ch3",
            "ch4",
            "ch5",
            "ch6",
            "body",
            "joint",
            "eyelash",
            "mixamo",
            "skin",
            "hair",
        )
    ):
        return True
    if mat.use_nodes and mat.node_tree is not None:
        return any(n.type == "NORMAL_MAP" for n in mat.node_tree.nodes)
    return False


def _sanitize_mixamo_materials() -> int:
    """Replace Mixamo FBX graphs with simple UV+Principled (Infinigen-safe)."""
    import bpy

    n_fixed = 0
    for mat in bpy.data.materials:
        if not mat or not _is_mixamo_material(mat):
            continue
        mat.use_nodes = True
        nt = mat.node_tree
        base_rgb = (0.55, 0.45, 0.38, 1.0)
        base_img = None
        for node in nt.nodes:
            if node.type == "BSDF_PRINCIPLED":
                sock = node.inputs.get("Base Color")
                if sock is not None and sock.is_linked:
                    from_node = sock.links[0].from_node
                    if from_node.type == "TEX_IMAGE" and from_node.image is not None:
                        base_img = from_node.image
                elif sock is not None:
                    try:
                        base_rgb = tuple(sock.default_value)
                    except Exception:
                        pass
            if node.type == "TEX_IMAGE" and node.image is not None and base_img is None:
                base_img = node.image
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = (0, 0)
        out.location = (250, 0)
        if base_img is not None:
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = base_img
            tex.location = (-450, 0)
            uv = nt.nodes.new("ShaderNodeUVMap")
            uv.location = (-650, 0)
            nt.links.new(uv.outputs["UV"], tex.inputs["Vector"])
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        else:
            bsdf.inputs["Base Color"].default_value = base_rgb
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        n_fixed += 1
    return n_fixed


def _candidate_spots(traj, min_d: float, max_d: float, stride: int = 4):
    """Lateral (+ slight forward) offsets so actors sit in the walking FOV."""
    spots = []
    for i in range(0, len(traj), max(1, stride)):
        x, y, z, yaw = traj[i][0], traj[i][1], traj[i][2], traj[i][3]
        fx, fy = math.cos(yaw), math.sin(yaw)
        lx, ly = -fy, fx
        for side in (-1.0, 1.0):
            for dist in (min_d + 0.1, 0.5 * (min_d + max_d), max_d - 0.1):
                for ahead in (0.4, 1.0, 1.6):
                    spots.append(
                        (
                            x + side * lx * dist + fx * ahead,
                            y + side * ly * dist + fy * ahead,
                            z,
                            yaw + side * (math.pi * 0.85),
                            side,
                            dist,
                            ahead,
                            i,
                        )
                    )
    return spots


def _delete_actor(arm, meshes, root=None) -> None:
    import bpy

    for m in list(meshes or []):
        try:
            if m is not None and m.name in bpy.data.objects:
                bpy.data.objects.remove(m, do_unlink=True)
        except Exception:
            pass
    try:
        if arm is not None and arm.name in bpy.data.objects:
            bpy.data.objects.remove(arm, do_unlink=True)
    except Exception:
        pass
    try:
        if root is not None and root.name in bpy.data.objects:
            bpy.data.objects.remove(root, do_unlink=True)
    except Exception:
        pass


def _is_cyclic_walk_clip(path: Path) -> bool:
    """True for cyclic stroll clips — not transition / turn / run variants."""
    stem = path.stem.lower().replace("_", " ").replace("-", " ")
    bad = (
        "from standing",
        "to stop",
        "to standing",
        "turn",
        "strafe",
        "roll",
        "run",
        "jog",
        "sprint",
        "jump",
        "crawl",
        "crouch",
        "backwards",
        "backward",
        "change direction",
        "against object",
        "silly",
    )
    if any(b in stem for b in bad):
        return False
    good = ("walking", "walk ", " walk", "ybot walking")
    if stem in {"walking", "ybot walking", "ybot_walking"}:
        return True
    return any(g in stem for g in good) or stem.endswith("walk")


def _is_standing_emote_clip(path: Path) -> bool:
    """Standing in-place gestures only — never locomotion / translation clips."""
    stem = path.stem.lower().replace("_", " ").replace("-", " ")
    bad = (
        "sit",
        "seated",
        "lying",
        "lie ",
        "prone",
        "kneel",
        "crouch",
        "crawl",
        "swim",
        "sleep",
        "fall",
        "death",
        "plank",
        "push up",
        "pushup",
        # Locomotion / root-travel — those belong to the walker role.
        "walk",
        "walking",
        "run",
        "running",
        "jog",
        "sprint",
        "strafe",
        "loco",
        "locomotion",
        "march",
        "trot",
        "pace",
        "step forward",
        "steps forward",
        "moving",
        "shuffle",
        "jump",
        "hop",
        "leap",
        "dance",
        "flip",
        "punch",
        "kick",
        "uppercut",
        "combat",
        "attack",
        "hit reaction",
        "hit to",
        "rifle",
        "sword",
        "death",
        "injured",
    )
    return not any(b in stem for b in bad)


def _forward_headroom_ok(
    tx: float,
    ty: float,
    z_hit: float,
    dx: float,
    dy: float,
    *,
    clearance_ok,
    floor_hit_ok,
    radius: float,
        offsets: tuple[float, ...] = (0.25, 0.50),
) -> bool:
    """True if points ahead of (tx, ty) along travel stay clear and floored."""
    dn = max(math.hypot(dx, dy), 1e-6)
    ux, uy = dx / dn, dy / dn
    # Slightly tighter body radius for look-ahead so corridors remain usable.
    ahead_r = max(0.42, float(radius) * 0.72)
    for off in offsets:
        ix = tx + ux * float(off)
        iy = ty + uy * float(off)
        if floor_hit_ok(ix, iy, float(z_hit)) is None:
            return False
        if not clearance_ok(ix, iy, float(z_hit), radius=ahead_r):
            return False
    return True


def _chord_clear(
    sx: float,
    sy: float,
    tx: float,
    ty: float,
    z_hit: float,
    *,
    traj,
    min_d: float,
    max_d: float,
    used_xy,
    clearance_ok,
    segment_clear,
    floor_hit_ok,
    radius: float,
    min_wall_clearance_fn=None,
    require_forward_headroom: bool = True,
) -> bool:
    dist = math.hypot(tx - sx, ty - sy)
    if dist < 0.65 or dist > 8.5:
        return False
    d_end = _dist_to_polyline(tx, ty, traj)
    # Keep off the camera path, but leave room for open interior lanes in
    # small orbit rooms (room centers are often inside the camera ring).
    cam_clear = max(0.90, float(radius) + 0.20)
    if d_end < cam_clear or d_end > max_d + 4.0:
        return False
    if any(math.hypot(tx - px, ty - py) < 1.15 for px, py in used_xy):
        return False
    if floor_hit_ok(tx, ty, float(z_hit)) is None:
        return False
    if not clearance_ok(tx, ty, float(z_hit), radius=radius):
        return False
    # Endpoint must sit in open interior space, not flush against a wall.
    if min_wall_clearance_fn is not None:
        open_end = float(min_wall_clearance_fn(tx, ty, float(z_hit)))
        if open_end < max(0.55, float(radius) * 0.75):
            return False
    if not segment_clear(sx, sy, tx, ty, float(z_hit), margin=0.22, height=0.9):
        return False
    # Require open space ahead of the destination so the walker never marches into a wall.
    if require_forward_headroom and not _forward_headroom_ok(
        tx,
        ty,
        float(z_hit),
        tx - sx,
        ty - sy,
        clearance_ok=clearance_ok,
        floor_hit_ok=floor_hit_ok,
        radius=radius,
    ):
        return False
    steps = max(6, int(dist / 0.22))
    support_r = min(0.42, max(0.20, float(radius) * 0.35))
    for k in range(1, steps + 1):
        u = k / steps
        ix = sx + (tx - sx) * u
        iy = sy + (ty - sy) * u
        if _dist_to_polyline(ix, iy, traj) < cam_clear:
            return False
        if floor_hit_ok(ix, iy, float(z_hit)) is None:
            return False
        for ox, oy in (
            (support_r, 0.0),
            (-support_r, 0.0),
            (0.0, support_r),
            (0.0, -support_r),
        ):
            if floor_hit_ok(ix + ox, iy + oy, float(z_hit)) is None:
                return False
        if not clearance_ok(ix, iy, float(z_hit), radius=radius):
            return False
        if k > 1:
            px = sx + (tx - sx) * ((k - 1) / steps)
            py = sy + (ty - sy) * ((k - 1) / steps)
            if not segment_clear(px, py, ix, iy, float(z_hit), margin=0.18, height=0.9):
                return False
    return True


def _find_safe_chord(
    sx: float,
    sy: float,
    z_hit: float,
    *,
    traj,
    min_d: float,
    max_d: float,
    used_xy,
    rng: random.Random,
    clearance_ok,
    segment_clear,
    floor_hit_ok,
    radius: float = 0.78,
    tries: int = 40,
    min_wall_clearance_fn=None,
    prefer_xy: tuple[float, float] | None = None,
):
    """Return (tx, ty, walk_m, open_m) for a long open-space one-way chord, or None."""
    cands = []
    for _ in range(max(24, int(tries))):
        ang = rng.uniform(0.0, math.tau)
        # Bias ~40% of samples toward room interior / preferred open point.
        if prefer_xy is not None and rng.random() < 0.70:
            px, py = prefer_xy
            ang = math.atan2(py - sy, px - sx) + rng.uniform(-0.55, 0.55)
        walk_m = rng.uniform(1.6, 6.5)
        tx = sx + math.cos(ang) * walk_m
        ty = sy + math.sin(ang) * walk_m
        if _chord_clear(
            sx,
            sy,
            tx,
            ty,
            z_hit,
            traj=traj,
            min_d=min_d,
            max_d=max_d,
            used_xy=used_xy,
            clearance_ok=clearance_ok,
            segment_clear=segment_clear,
            floor_hit_ok=floor_hit_ok,
            radius=radius,
            min_wall_clearance_fn=min_wall_clearance_fn,
        ):
            open_m = (
                float(min_wall_clearance_fn(tx, ty, float(z_hit)))
                if min_wall_clearance_fn is not None
                else 1.0
            )
            cands.append((tx, ty, walk_m, open_m))
    if not cands:
        # Short fallback only when destination is still clearly open ahead.
        for _ in range(20):
            ang = rng.uniform(0.0, math.tau)
            if prefer_xy is not None and rng.random() < 0.50:
                px, py = prefer_xy
                ang = math.atan2(py - sy, px - sx) + rng.uniform(-0.40, 0.40)
            walk_m = rng.uniform(1.2, 2.4)
            tx = sx + math.cos(ang) * walk_m
            ty = sy + math.sin(ang) * walk_m
            if not _chord_clear(
                sx,
                sy,
                tx,
                ty,
                z_hit,
                traj=traj,
                min_d=min_d,
                max_d=max_d,
                used_xy=used_xy,
                clearance_ok=clearance_ok,
                segment_clear=segment_clear,
                floor_hit_ok=floor_hit_ok,
                radius=radius,
                min_wall_clearance_fn=min_wall_clearance_fn,
            ):
                continue
            open_m = (
                float(min_wall_clearance_fn(tx, ty, float(z_hit)))
                if min_wall_clearance_fn is not None
                else 1.0
            )
            if open_m < 0.70:
                continue
            if not _forward_headroom_ok(
                tx,
                ty,
                float(z_hit),
                tx - sx,
                ty - sy,
                clearance_ok=clearance_ok,
                floor_hit_ok=floor_hit_ok,
                radius=radius,
            ):
                continue
            cands.append((tx, ty, walk_m, open_m))
    if not cands:
        return None
    # Prefer longer chords that end in more open space.
    cands.sort(key=lambda c: (c[2] + 0.85 * c[3]), reverse=True)
    return cands[0]


def _find_wander_path(
    sx: float,
    sy: float,
    z_hit: float,
    *,
    traj,
    min_d: float,
    max_d: float,
    used_xy,
    rng: random.Random,
    clearance_ok,
    segment_clear,
    floor_hit_ok,
    radius: float,
    walk_speed: float,
    n_out: int,
    fps: float,
    max_legs: int = 36,
    min_wall_clearance_fn=None,
    prefer_xy: tuple[float, float] | None = None,
    interior_waypoints: list[tuple[float, float]] | None = None,
):
    """Chain open-space chords into a multi-leg wander. Return (legs, total_m) or None.

    Each leg is ``(ax, ay, bx, by, walk_m)``. Rejects paths that are too short
    or that would march the walker into a wall.
    """
    target_m = max(8.0, 1.05 * float(walk_speed) * (float(n_out) / max(fps, 1e-3)))
    legs: list[tuple[float, float, float, float, float]] = []
    total = 0.0
    prev_dir = None
    block_xy = list(used_xy)
    open_waypoints: list[tuple[float, float]] = []
    if prefer_xy is not None:
        open_waypoints.append((float(prefer_xy[0]), float(prefer_xy[1])))
    for wp in interior_waypoints or []:
        open_waypoints.append((float(wp[0]), float(wp[1])))
    # Deduplicate nearby waypoints.
    uniq_wps: list[tuple[float, float]] = []
    for wx, wy in open_waypoints:
        if any(math.hypot(wx - px, wy - py) < 0.55 for px, py in uniq_wps):
            continue
        uniq_wps.append((wx, wy))
    open_waypoints = uniq_wps

    # Start from the nearest open waypoint (or spawn) so we never begin in a dead-end.
    cx, cy = float(sx), float(sy)
    if open_waypoints:
        open_waypoints.sort(key=lambda p: math.hypot(p[0] - sx, p[1] - sy))
        start = open_waypoints[0]
        if math.hypot(start[0] - sx, start[1] - sy) > 0.35:
            if _chord_clear(
                sx,
                sy,
                start[0],
                start[1],
                float(z_hit),
                traj=traj,
                min_d=min_d,
                max_d=max_d,
                used_xy=block_xy,
                clearance_ok=clearance_ok,
                segment_clear=segment_clear,
                floor_hit_ok=floor_hit_ok,
                radius=radius,
                min_wall_clearance_fn=min_wall_clearance_fn,
                require_forward_headroom=False,
            ) or (
                clearance_ok(start[0], start[1], float(z_hit), radius=radius)
                and floor_hit_ok(start[0], start[1], float(z_hit)) is not None
            ):
                # Relocate start into open space (first hop may be short).
                wm0 = max(0.65, math.hypot(start[0] - sx, start[1] - sy))
                if wm0 >= 0.65 and _chord_clear(
                    sx,
                    sy,
                    start[0],
                    start[1],
                    float(z_hit),
                    traj=traj,
                    min_d=min_d,
                    max_d=max_d,
                    used_xy=block_xy,
                    clearance_ok=clearance_ok,
                    segment_clear=segment_clear,
                    floor_hit_ok=floor_hit_ok,
                    radius=radius,
                    min_wall_clearance_fn=min_wall_clearance_fn,
                ):
                    legs.append((sx, sy, start[0], start[1], wm0))
                    total += wm0
                cx, cy = float(start[0]), float(start[1])

    # Build a clear cycle among open waypoints (preferred open-space patrol).
    if len(open_waypoints) >= 2:
        # Greedy TSP-like cycle from current position through open waypoints.
        remaining = [p for p in open_waypoints if math.hypot(p[0] - cx, p[1] - cy) > 0.45]
        rng.shuffle(remaining)
        tour: list[tuple[float, float]] = []
        cur = (cx, cy)
        while remaining and len(tour) < 8:
            best = None
            best_d = 1e9
            for p in remaining:
                d = math.hypot(p[0] - cur[0], p[1] - cur[1])
                if d < 0.85 or d > 8.5:
                    continue
                if not _chord_clear(
                    cur[0],
                    cur[1],
                    p[0],
                    p[1],
                    float(z_hit),
                    traj=traj,
                    min_d=min_d,
                    max_d=max_d,
                    used_xy=block_xy,
                    clearance_ok=clearance_ok,
                    segment_clear=segment_clear,
                    floor_hit_ok=floor_hit_ok,
                    radius=radius,
                    min_wall_clearance_fn=min_wall_clearance_fn,
                ):
                    continue
                if d < best_d:
                    best_d = d
                    best = p
            if best is None:
                break
            tour.append(best)
            remaining = [p for p in remaining if p != best]
            cur = best
        # Continuous ping-pong along the tour polyline (never modulo-wrap to start).
        if len(tour) >= 1:
            poly = [(cx, cy)] + list(tour)
            # Dedup consecutive duplicates.
            clean: list[tuple[float, float]] = [poly[0]]
            for p in poly[1:]:
                if math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) >= 0.65:
                    clean.append(p)
            poly = clean
            if len(poly) >= 2:
                forward = True
                max_ping_legs = max(int(max_legs) * 4, 96)
                while total < target_m and len(legs) < max_ping_legs:
                    seq = poly if forward else list(reversed(poly))
                    # Start only at a vertex matching the current endpoint.
                    start_i = None
                    for i in range(len(seq) - 1):
                        if math.hypot(seq[i][0] - cx, seq[i][1] - cy) <= 0.05:
                            start_i = i
                            break
                    if start_i is None:
                        break
                    added = False
                    for i in range(start_i, len(seq) - 1):
                        a, b = seq[i], seq[i + 1]
                        wm = math.hypot(b[0] - a[0], b[1] - a[1])
                        if wm < 0.65:
                            break
                        if not _chord_clear(
                            a[0],
                            a[1],
                            b[0],
                            b[1],
                            float(z_hit),
                            traj=traj,
                            min_d=min_d,
                            max_d=max_d,
                            used_xy=block_xy,
                            clearance_ok=clearance_ok,
                            segment_clear=segment_clear,
                            floor_hit_ok=floor_hit_ok,
                            radius=radius,
                            min_wall_clearance_fn=min_wall_clearance_fn,
                        ):
                            # Stop this direction; never skip to a non-adjacent segment.
                            break
                        legs.append((a[0], a[1], b[0], b[1], float(wm)))
                        total += float(wm)
                        cx, cy = float(b[0]), float(b[1])
                        prev_dir = ((b[0] - a[0]) / wm, (b[1] - a[1]) / wm)
                        added = True
                        if total >= target_m:
                            break
                    if not added:
                        break
                    forward = not forward

    for _ in range(max(4, int(max_legs))):
        if total >= target_m:
            break
        chord = None
        for _attempt in range(8):
            cand = _find_safe_chord(
                cx,
                cy,
                float(z_hit),
                traj=traj,
                min_d=min_d,
                max_d=max_d,
                used_xy=block_xy,
                rng=rng,
                clearance_ok=clearance_ok,
                segment_clear=segment_clear,
                floor_hit_ok=floor_hit_ok,
                radius=radius,
                tries=30,
                min_wall_clearance_fn=min_wall_clearance_fn,
                prefer_xy=prefer_xy,
            )
            if cand is None:
                continue
            tx, ty, wm, _open = cand
            dx, dy = tx - cx, ty - cy
            dn = max(math.hypot(dx, dy), 1e-6)
            direction = (dx / dn, dy / dn)
            if prev_dir is not None:
                dot = prev_dir[0] * direction[0] + prev_dir[1] * direction[1]
                if dot < -0.75:
                    continue
            chord = cand
            prev_dir = direction
            break
        if chord is None:
            break
        tx, ty, wm, _open = chord
        legs.append((cx, cy, float(tx), float(ty), float(wm)))
        total += float(wm)
        cx, cy = float(tx), float(ty)

    # Continuous ping-pong of already-accepted legs (no teleport between segments).
    if legs and total >= 1.2 and total < target_m:
        base_legs = list(legs)
        reverse_phase = True
        max_ping_legs = max(int(max_legs) * 4, 96)
        while total < target_m and len(legs) < max_ping_legs:
            added = False
            seq = list(reversed(base_legs)) if reverse_phase else list(base_legs)
            cur_x, cur_y = float(legs[-1][2]), float(legs[-1][3])
            started = False
            for ax, ay, bx, by, wm in seq:
                if reverse_phase:
                    start, end = (bx, by), (ax, ay)
                else:
                    start, end = (ax, ay), (bx, by)
                # Require continuity with the current path endpoint.
                if math.hypot(start[0] - cur_x, start[1] - cur_y) > 0.05:
                    if started:
                        break
                    continue
                if not _forward_headroom_ok(
                    end[0],
                    end[1],
                    float(z_hit),
                    end[0] - start[0],
                    end[1] - start[1],
                    clearance_ok=clearance_ok,
                    floor_hit_ok=floor_hit_ok,
                    radius=radius,
                ):
                    if started:
                        break
                    continue
                if min_wall_clearance_fn is not None:
                    if float(min_wall_clearance_fn(end[0], end[1], float(z_hit))) < max(
                        0.55, float(radius) * 0.75
                    ):
                        if started:
                            break
                        continue
                legs.append((start[0], start[1], end[0], end[1], float(wm)))
                total += float(wm)
                cur_x, cur_y = float(end[0]), float(end[1])
                added = True
                started = True
                if total >= target_m:
                    break
            if not added:
                break
            reverse_phase = not reverse_phase

    if legs and not legs_are_continuous(legs):
        return None
    # Accept partial open routes (>=3.5m or >=35% of target) and hold facing open space.
    min_accept = min(target_m, max(3.5, 0.35 * target_m))
    if not legs or total < min_accept:
        return None
    return legs, total


def legs_are_continuous(legs, *, tol: float = 1e-3) -> bool:
    """True if each leg starts where the previous leg ended (no teleports)."""
    if not legs:
        return True
    for a, b in zip(legs, legs[1:]):
        if math.hypot(float(b[0]) - float(a[2]), float(b[1]) - float(a[3])) > float(tol):
            return False
    return True


def max_baked_step_m(xs, ys) -> float:
    """Largest consecutive XY step in a baked root track."""
    peak = 0.0
    for i in range(1, min(len(xs), len(ys))):
        step = math.hypot(float(xs[i]) - float(xs[i - 1]), float(ys[i]) - float(ys[i - 1]))
        if step > peak:
            peak = step
    return float(peak)


def max_allowed_bake_step_m(walk_speed: float, fps: float) -> float:
    """Reject teleports: allow small overshoot above nominal per-frame walk step."""
    return float(max(0.08, 2.5 * float(walk_speed) / max(float(fps), 1e-3)))


def _bake_wander_track(
    legs: list[tuple[float, float, float, float, float]],
    *,
    n_out: int,
    walk_speed: float,
    fps: float,
    hold_yaw: float | None = None,
):
    """Keyframe XY/yaw along wander legs. Returns (xs, ys, yaws, n_move).

    Moving frames use the walk cycle; leftover frames hold final XY (frozen
    pose — never loop a walk cycle in place). Hold yaw faces open space when
    provided so the actor does not stand facing a wall.
    """
    from lbmca.synth.mixamo_actor import face_yaw_from_tangent

    xs: list[float] = []
    ys: list[float] = []
    raw_yaws: list[float] = []
    for ax, ay, bx, by, wm in legs:
        n_leg = max(8, int(float(wm) / max(float(walk_speed), 1e-3) * float(fps)))
        face = face_yaw_from_tangent((bx - ax, by - ay))
        for k in range(1, n_leg + 1):
            if len(xs) >= n_out:
                break
            u = k / n_leg
            xs.append(ax + (bx - ax) * u)
            ys.append(ay + (by - ay) * u)
            raw_yaws.append(float(face))
        if len(xs) >= n_out:
            break
    n_move = len(xs)
    if n_move == 0:
        ax, ay, bx, by, _wm = legs[0]
        face = float(hold_yaw) if hold_yaw is not None else face_yaw_from_tangent((bx - ax, by - ay))
        while len(xs) < n_out:
            xs.append(ax)
            ys.append(ay)
            raw_yaws.append(float(face))
        return xs, ys, raw_yaws, 0
    yaws: list[float] = [raw_yaws[0]]
    max_step = math.radians(4.0)
    for target in raw_yaws[1:]:
        prev = yaws[-1]
        delta = (float(target) - prev + math.pi) % (2.0 * math.pi) - math.pi
        delta = max(-max_step, min(max_step, delta))
        yaws.append(prev + delta)
    hx, hy, hyaw = xs[-1], ys[-1], yaws[-1]
    if hold_yaw is not None:
        target_hold = float(hold_yaw)
        while len(xs) < n_out:
            delta = (target_hold - hyaw + math.pi) % (2.0 * math.pi) - math.pi
            delta = max(-max_step, min(max_step, delta))
            hyaw = hyaw + delta
            xs.append(hx)
            ys.append(hy)
            yaws.append(hyaw)
    else:
        while len(xs) < n_out:
            xs.append(hx)
            ys.append(hy)
            yaws.append(hyaw)
    return xs, ys, yaws, n_move


def _build_static_obstacle_bvh(floor_z: float):
    """Build one evaluated static-scene BVH (before Mixamo imports)."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    from lbmca.synth.trajectory.scene_geometry import extract_evaluated_meshes

    layers = extract_evaluated_meshes(
        floor_z_hint=float(floor_z),
        include_layers=("obstacle", "ceiling"),
    )
    verts = []
    faces = []
    offset = 0
    for layer in layers:
        lv = layer.vertices.tolist()
        lf = layer.faces.tolist()
        verts.extend(Vector(tuple(float(v) for v in p)) for p in lv)
        faces.extend(tuple(int(i) + offset for i in tri) for tri in lf)
        offset += len(lv)
    if not verts or not faces:
        return None
    bvh = BVHTree.FromPolygons(verts, faces, all_triangles=True, epsilon=0.005)
    print(
        f"[inject] static obstacle BVH layers={len(layers)} "
        f"verts={len(verts)} tris={len(faces)}",
        flush=True,
    )
    return bvh


def _bvh_distance(bvh, xyz) -> float:
    from mathutils import Vector

    if bvh is None:
        return float("inf")
    hit = bvh.find_nearest(Vector(tuple(float(v) for v in xyz)))
    if hit is None or hit[0] is None:
        return float("inf")
    return float(hit[3])


def _validate_final_actor(
    *,
    root,
    arm,
    meshes,
    floor_z: float,
    radius: float,
    role: str,
    n_frames: int,
    prior_actors,
    clearance_ok,
    floor_hit_ok,
    min_wall_clearance_fn,
    obstacle_bvh,
    traj=None,
):
    """Authoritative validation of final NLA + root motion on every output frame."""
    import bpy
    import numpy as np

    from lbmca.synth.mixamo_actor import find_hips, mesh_world_pts

    scene = bpy.context.scene
    cam_obj = scene.camera or next(
        (o for o in bpy.data.objects if o.type == "CAMERA"), None
    )
    prev_frame = int(scene.frame_current)
    min_mesh_z = float("inf")
    min_hips_z = float("inf")
    min_clearance = float("inf")
    min_cam_mesh_dist = float("inf")
    move_frames = 0
    max_turn = 0.0
    prev_xy = None
    prev_yaw = None
    error = None
    error_frame = None
    root_xy = []
    try:
        for frame in range(int(n_frames)):
            scene.frame_set(frame)
            bpy.context.view_layer.update()
            x = float(root.matrix_world.translation.x)
            y = float(root.matrix_world.translation.y)
            yaw = float(root.rotation_euler.z)
            root_xy.append((x, y))
            if prev_xy is not None and math.hypot(x - prev_xy[0], y - prev_xy[1]) > 0.004:
                move_frames += 1
            if prev_yaw is not None:
                dyaw = abs((yaw - prev_yaw + math.pi) % (2.0 * math.pi) - math.pi)
                max_turn = max(max_turn, dyaw)
            prev_xy, prev_yaw = (x, y), yaw

            if frame % 12 == 0:
                min_clearance = min(
                    min_clearance,
                    float(min_wall_clearance_fn(x, y, float(floor_z))),
                )

            # Floor support at center and four footprint points.
            support_r = min(0.42, max(0.18, float(radius) * 0.35))
            for dx, dy in (
                (0.0, 0.0),
                (support_r, 0.0),
                (-support_r, 0.0),
                (0.0, support_r),
                (0.0, -support_r),
            ):
                if floor_hit_ok(x + dx, y + dy, float(floor_z)) is None:
                    error, error_frame = "missing_floor_support", frame
                    break
            if error is not None:
                break

            arr = mesh_world_pts(meshes)
            if arr is None:
                error, error_frame = "missing_evaluated_mesh", frame
                break
            zmin = float(arr[:, 2].min())
            min_mesh_z = min(min_mesh_z, zmin)
            if zmin < float(floor_z) - 0.02:
                error, error_frame = "floor_penetration", frame
                break
            hips = find_hips(arm)
            if hips is not None:
                hz = float((arm.matrix_world @ hips.head).z)
                min_hips_z = min(min_hips_z, hz)
                if hz < float(floor_z) + 0.62:
                    error, error_frame = "hips_below_standing_height", frame
                    break

            # Evaluated-pose collision proxy against the static obstacle BVH:
            # padded torso core plus actual horizontal bounds.
            lo = arr.min(axis=0)
            hi = arr.max(axis=0)
            cx = 0.5 * float(lo[0] + hi[0])
            cy = 0.5 * float(lo[1] + hi[1])
            for h in (0.32, 0.75, 1.15, 1.50):
                if _bvh_distance(obstacle_bvh, (cx, cy, float(floor_z) + h)) < 0.22:
                    error, error_frame = "body_core_obstacle_overlap", frame
                    break
            if error is not None:
                break
            # AABB corners are usually empty; query a deterministic sample of
            # actual evaluated skin vertices instead.
            stride = max(1, len(arr) // 320)
            for vertex in arr[::stride]:
                if (
                    float(vertex[2]) > float(floor_z) + 0.06
                    and _bvh_distance(obstacle_bvh, vertex) < 0.035
                ):
                    error, error_frame = "animated_bounds_obstacle_overlap", frame
                    break
            if error is not None:
                break

            # Time-aligned camera-vs-actor collision check (mesh vertices + torso core).
            if cam_obj is not None:
                cpos = cam_obj.matrix_world.translation
                cam_pt = np.array(
                    [float(cpos.x), float(cpos.y), float(cpos.z)], dtype=np.float64
                )
                d_verts = np.linalg.norm(arr - cam_pt[None, :], axis=1)
                frame_min_d = float(d_verts.min()) if len(d_verts) > 0 else float("inf")
                min_cam_mesh_dist = min(min_cam_mesh_dist, frame_min_d)
                cam_xy_d = math.hypot(cx - float(cpos.x), cy - float(cpos.y))
                if frame_min_d < 0.60 or cam_xy_d < max(0.85, float(radius) + 0.25):
                    error, error_frame = "camera_actor_collision", frame
                    break
            if frame == 0 and role == "emoter" and traj:
                if _dist_to_polyline(cx, cy, traj) < max(0.85, float(radius) + 0.20):
                    error, error_frame = "camera_actor_collision", frame
                    break

            # Time-aligned separation from already accepted actors.
            for other in prior_actors:
                oxy = other["xy"][min(frame, len(other["xy"]) - 1)]
                need = (
                    min(0.85, float(radius) * 0.68)
                    + min(0.85, float(other["radius"]) * 0.68)
                    + 0.12
                )
                if math.hypot(x - oxy[0], y - oxy[1]) < need:
                    error, error_frame = "actor_overlap", frame
                    break
            if error is not None:
                break

        moving_ratio = move_frames / max(1, int(n_frames) - 1)
        if error is None and role == "walker" and moving_ratio < 0.90:
            error, error_frame = "detached_or_short_root_motion", 0
        if error is None and max_turn > math.radians(5.0):
            error, error_frame = "excessive_turn_rate", 0
        max_root_step = 0.0
        teleport_frame = None
        for i in range(1, len(root_xy)):
            step = math.hypot(
                float(root_xy[i][0]) - float(root_xy[i - 1][0]),
                float(root_xy[i][1]) - float(root_xy[i - 1][1]),
            )
            if step > max_root_step:
                max_root_step = step
                teleport_frame = i
        # Hard reject teleports (~meters); nominal walk step is ~walk_speed/fps.
        if error is None and role == "walker" and max_root_step > 0.12:
            error, error_frame = "root_teleport", int(teleport_frame or 0)
        return {
            "ok": error is None,
            "error": error,
            "error_frame": error_frame,
            "min_mesh_z": min_mesh_z if min_mesh_z != float("inf") else None,
            "min_hips_z": min_hips_z if min_hips_z != float("inf") else None,
            "min_obstacle_clearance_m": (
                min_clearance if min_clearance != float("inf") else None
            ),
            "min_cam_mesh_dist_m": (
                round(min_cam_mesh_dist, 4)
                if min_cam_mesh_dist != float("inf")
                else None
            ),
            "moving_frame_ratio": moving_ratio,
            "max_turn_deg_per_frame": math.degrees(max_turn),
            "max_root_step_m": round(float(max_root_step), 4),
            "root_distance_m": sum(
                math.hypot(b[0] - a[0], b[1] - a[1])
                for a, b in zip(root_xy, root_xy[1:])
            ),
            "root_xy": root_xy,
        }
    finally:
        scene.frame_set(prev_frame)
        bpy.context.view_layer.update()


def main():
    import bpy

    args = _parse()
    blend = Path(args.blend)
    out_blend = Path(args.out_blend)
    mixamo_dir = Path(args.mixamo_dir)
    if not blend.is_file():
        raise SystemExit(f"missing blend: {blend}")
    if not mixamo_dir.is_dir():
        raise SystemExit(f"missing mixamo dir: {mixamo_dir}")

    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    bpy.ops.wm.open_mainfile(filepath=str(blend))
    frame_start, frame_end = int(args.frames[0]), int(args.frames[1])
    bpy.context.scene.frame_start = frame_start
    bpy.context.scene.frame_end = frame_end

    step = max(1, (frame_end - frame_start) // 240)
    traj = _camera_trajectory(frame_start, frame_end, step=step, thin_m=0.35)
    print(
        f"[inject] camera traj samples={len(traj)} frames={frame_start}-{frame_end}",
        flush=True,
    )
    if len(traj) < 2:
        raise SystemExit("camera trajectory too short / missing")

    from lbmca.synth.place_mixamos import (
        _clearance_ok,
        _floor_hit_ok,
        _floor_ray_z,
        list_emote_clips,
        list_loco_clips,
        min_wall_clearance,
        segment_clear_xy,
    )
    from lbmca.synth.mixamo_actor import (
        action_envelope_radius,
        action_footprint_clear,
        action_loops_cleanly,
        configure_actor_nla_timing,
        configure_walker_nla,
        create_actor_root,
        final_nla_envelope,
        ground_final_nla,
        import_mixamo_actor,
        load_mixamo_action,
        set_actor_on_path,
    )

    rng = random.Random(int(args.seed))
    min_d = float(args.min_cam_dist)
    max_d = float(args.max_cam_dist)
    actor_radius = 0.68
    walk_radius = 0.58
    spots = _candidate_spots(traj, min_d, max_d, stride=max(1, len(traj) // 36))
    # Room floor once: prefer median of down-ray hits along the camera path.
    # Eye-height proxy is only a seed / fallback — never legitimizes seat tops.
    eye_proxy = sorted(float(p[2]) - 1.45 for p in traj)
    mid = len(eye_proxy) // 2
    if not eye_proxy:
        floor_proxy = float(traj[0][2]) - 1.45
    elif len(eye_proxy) % 2:
        floor_proxy = eye_proxy[mid]
    else:
        floor_proxy = 0.5 * (eye_proxy[mid - 1] + eye_proxy[mid])
    # Cast from eye-proxy height (not camera_z+2.4) so we don't hit upper slabs.
    raw_hits: list[float] = []
    for p in traj[:: max(1, len(traj) // 48)]:
        zh = _floor_ray_z(float(p[0]), float(p[1]), float(floor_proxy))
        if zh is None:
            continue
        # Keep only ground-level hits near the eye proxy (reject ceilings/lofts).
        if abs(float(zh) - float(floor_proxy)) <= 0.55:
            raw_hits.append(float(zh))
    floor_hits = list(raw_hits)
    if floor_hits:
        floor_hits.sort()
        # Prefer the low cluster (true floor), drop residual furniture tops.
        q1 = floor_hits[max(0, len(floor_hits) // 4)]
        low = [z for z in floor_hits if abs(z - q1) <= 0.15]
        if len(low) >= max(3, len(floor_hits) // 5):
            floor_hits = low
        hm = len(floor_hits) // 2
        floor_est = (
            floor_hits[hm]
            if len(floor_hits) % 2
            else 0.5 * (floor_hits[hm - 1] + floor_hits[hm])
        )
    else:
        floor_est = float(floor_proxy)
    print(
        f"[inject] floor_est={floor_est:.4f} "
        f"(ray_hits={len(floor_hits)} eye_proxy={floor_proxy:.4f})",
        flush=True,
    )
    static_obstacle_bvh = _build_static_obstacle_bvh(float(floor_est))
    # Prefer open spots (farther from walls); keep a large candidate pool.
    scored = []
    for spot in spots:
        sx, sy = spot[0], spot[1]
        d_path = _dist_to_polyline(sx, sy, traj)
        if d_path < min_d * 0.9 or d_path > max_d + 0.55:
            continue
        # Strict: only accept hits within ±0.12 of room floor (no chair retries).
        z_hit = _floor_hit_ok(sx, sy, floor_est)
        if z_hit is None:
            continue
        if abs(float(z_hit) - floor_est) > 0.12:
            continue
        if not _clearance_ok(sx, sy, float(z_hit), radius=max(0.55, actor_radius * 0.85)):
            continue
        open_m = min_wall_clearance(sx, sy, float(z_hit))
        if open_m < 0.42:
            continue
        scored.append((open_m, spot, float(z_hit), d_path))
    scored.sort(key=lambda t: t[0], reverse=True)

    from lbmca.synth.house_tour_layout import (
        assign_room_id,
        load_layout_json,
        nearest_traj_yaw,
        rank_candidates_by_visibility,
        sample_room_actor_quotas,
        sample_room_interior_points,
    )

    layout_path = blend.parent / "doorways.json"
    rooms = []
    orbits = []
    if layout_path.is_file():
        try:
            layout = load_layout_json(layout_path)
            rooms = list(layout.get("rooms") or [])
            orbits = list(layout.get("orbits") or [])
            print(
                f"[inject] layout rooms={len(rooms)} orbits={len(orbits)} path={layout_path}",
                flush=True,
            )
        except Exception as e:
            print(f"[inject] layout load failed: {e}", flush=True)
            rooms = []

    room_ids = [int(r["id"]) for r in rooms]
    if room_ids:
        room_quotas = sample_room_actor_quotas(
            room_ids,
            seed=int(args.seed),
            max_per_room=max(0, int(args.max_per_room)),
        )
    else:
        # Fallback when room footprints are missing: one virtual room.
        room_quotas = {
            -1: min(max(1, int(args.max_actors)), max(0, int(args.max_per_room)))
        }
    print(f"[inject] room_quotas={room_quotas}", flush=True)

    # Orbit paths often hug walls, so lateral path offsets alone can yield zero
    # open spots. Supplement with room-interior samples, then keep those that are
    # clearance-safe and near enough to the camera for visibility ranking.
    if rooms:
        interior_rej = {"dist": 0, "floor": 0, "clear": 0, "open": 0}
        # Always try room centers first — densest free space in many layouts.
        center_samples = []
        for room in rooms:
            c = room.get("center") or [0.0, 0.0, 0.0]
            center_samples.append(
                {
                    "room_id": int(room["id"]),
                    "x": float(c[0]),
                    "y": float(c[1]),
                    "source": "room_center",
                }
            )
        for sample in center_samples + sample_room_interior_points(
            rooms, rng=rng, n_per_room=64, margin=0.28
        ):
            sx, sy = float(sample["x"]), float(sample["y"])
            yaw, d_path = nearest_traj_yaw(sx, sy, traj)
            # Keep every actor well outside the camera corridor so the camera
            # can never fly through a stationary or walking body.
            if d_path < max(1.05, min_d * 0.65) or d_path > max_d + 6.5:
                interior_rej["dist"] += 1
                continue
            z_hit = _floor_hit_ok(sx, sy, floor_est)
            if z_hit is None or abs(float(z_hit) - floor_est) > 0.22:
                # Fallback: stand on estimated floor when rays hit furniture tops.
                if _clearance_ok(sx, sy, float(floor_est), radius=0.34):
                    z_hit = float(floor_est)
                else:
                    interior_rej["floor"] += 1
                    continue
            if not _clearance_ok(sx, sy, float(z_hit), radius=0.34):
                interior_rej["clear"] += 1
                continue
            open_m = min_wall_clearance(sx, sy, float(z_hit))
            if open_m < 0.22:
                interior_rej["open"] += 1
                continue
            face_yaw = float(yaw) + math.pi  # prefer facing the camera path
            spot = (sx, sy, float(z_hit), face_yaw, 0.0, d_path, 0.0, 0)
            scored.append((float(open_m), spot, float(z_hit), float(d_path)))
        scored.sort(key=lambda t: t[0], reverse=True)
        print(
            f"[inject] open_spots_after_room_interior={len(scored)} "
            f"interior_rej={interior_rej}",
            flush=True,
        )

    candidates = []
    for open_m, spot, z_hit, d_path in scored:
        sx, sy = float(spot[0]), float(spot[1])
        if rooms:
            rid = assign_room_id(sx, sy, rooms)
            if rid is None:
                continue
        else:
            rid = -1
        if int(room_quotas.get(int(rid), 0)) <= 0:
            continue
        candidates.append(
            {
                "open_m": float(open_m),
                "spot": spot,
                "z_hit": float(z_hit),
                "d_path": float(d_path),
                "x": sx,
                "y": sy,
                "z": float(z_hit),
                "room_id": int(rid),
            }
        )
    ranked = rank_candidates_by_visibility(candidates, traj)
    # Visibility first; keep a light open-space shuffle among near-ties later via order.
    # Cap work so dense rooms with large quotas cannot thrash for hours / get preempted.
    quota_sum = int(sum(int(v) for v in room_quotas.values()))
    cand_cap = max(24, min(len(ranked), max(8, quota_sum * 4)))
    scored_ordered = ranked[:cand_cap]
    print(
        f"[inject] visibility-ranked candidates={len(scored_ordered)}/"
        f"{len(ranked)} (from open_spots={len(scored)} quota_sum={quota_sum})",
        flush=True,
    )

    roster_paths = []
    for name in ("Remy", "Michelle", "Aj", "James", "YBot_Walking"):
        p = mixamo_dir / f"{name}.fbx"
        if p.is_file():
            roster_paths.append(p)
    chars_dir = mixamo_dir / "chars"
    if chars_dir.is_dir():
        roster_paths.extend(sorted(chars_dir.glob("*.fbx")))
    if not roster_paths:
        raise SystemExit(f"No Mixamo character FBX in {mixamo_dir}")
    emotes_all = list_emote_clips(mixamo_dir)
    emotes = [p for p in emotes_all if _is_standing_emote_clip(p)]
    if not emotes:
        # Last resort: standing filter emptied the pool — keep non-loco names only.
        emotes = [
            p
            for p in emotes_all
            if not _is_cyclic_walk_clip(p)
            and "walk" not in p.stem.lower()
            and "run" not in p.stem.lower()
        ] or list(emotes_all)
    loco_all = list_loco_clips(mixamo_dir)
    loco_pool = [p for p in loco_all if _is_cyclic_walk_clip(p)]
    if not loco_pool:
        loco_pool = [
            p
            for p in loco_all
            if p.stem.lower() in {"walking", "ybot_walking", "ybot walking"}
        ]
    print(
        f"[inject] pool emotes={len(emotes)}/{len(emotes_all)} "
        f"loco={len(loco_pool)}/{len(loco_all)} "
        f"skins={len(roster_paths)} open_spots={len(scored)} "
        f"ranked={len(scored_ordered)}",
        flush=True,
    )

    placed = []
    actor_trajectories = []
    used_xy = []
    rejects = {"clip": 0, "yaw": 0, "chord": 0, "import": 0}
    max_actors = max(0, int(args.max_actors))
    room_placed = {int(k): 0 for k in room_quotas}
    n_out = int(frame_end) + 1
    fps = float(getattr(bpy.context.scene.render, "fps", 24) or 24)
    resample_tries = max(8, int(args.resample_tries))

    for cand in scored_ordered:
        if len(placed) >= max_actors:
            break
        room_id = int(cand["room_id"])
        quota = int(room_quotas.get(room_id, 0))
        if room_placed.get(room_id, 0) >= quota:
            continue
        open_m = float(cand["open_m"])
        spot = cand["spot"]
        z_hit = float(cand["z_hit"])
        d_path = float(cand["d_path"])
        sx, sy, _sz, face_yaw, *_rest = spot
        if any(math.hypot(sx - px, sy - py) < 1.15 for px, py in used_xy):
            continue

        fbx = rng.choice(roster_paths)
        # Bootstrap import with a random emote (or skin).
        bootstrap = rng.choice(emotes) if emotes else fbx
        try:
            arm, meshes, scale, bootstrap_action = import_mixamo_actor(
                fbx, bootstrap, 1.72, place_xy=(sx, sy), floor_z=float(z_hit)
            )
        except Exception as e:
            rejects["import"] += 1
            print(f"[inject] import fail {fbx.stem}: {e}", flush=True)
            continue
        arm.name = f"mixamo_actor_path_{len(placed)}"
        for mi, m in enumerate(meshes):
            m.name = f"mixamo_skin_path_{len(placed)}_{mi}"

        # Role split: walker (one loco + wander path) OR emoter (one looping emote).
        # Never hybrid emote↔walk NLA on the same actor.
        yaw_cands = [face_yaw + k * (math.pi / 4.0) for k in range(8)]
        rng.shuffle(yaw_cands)
        yaw_cands = [face_yaw] + yaw_cands
        # Fresh shuffle each actor so loco picks vary across runs/seeds.
        walk_prefs = list(loco_pool)
        rng.shuffle(walk_prefs)
        walk_speed = max(0.35, float(args.walk_speed_mps))
        want_walker = (
            bool(args.enable_walks)
            and bool(walk_prefs)
            and float(open_m) >= 0.50
            and (len(placed) == 0 or rng.random() < 0.55)
        )

        role = None  # "walker" | "emoter"
        yaw = float(face_yaw)
        walk_action = None
        loco_path = None
        wander = None
        walk_envelope_radius = None
        emote_path = Path(bootstrap)
        emote_action = bootstrap_action
        emote_loops = False

        if want_walker:
            for _try in range(resample_tries):
                cand_loco = rng.choice(walk_prefs)
                try:
                    wa = load_mixamo_action(cand_loco, global_scale=float(scale))
                except Exception:
                    rejects["clip"] += 1
                    continue
                if not action_loops_cleanly(arm, wa, max_action_span=120):
                    rejects["clip"] += 1
                    continue
                envelope_radius = action_envelope_radius(
                    arm,
                    meshes,
                    wa,
                    (sx, sy),
                    max_action_span=180,
                    sample_count=20,
                    padding=0.14,
                )
                if envelope_radius > 1.35:
                    rejects["clip"] += 1
                    continue
                planning_radius = min(
                    0.82, max(0.62, float(envelope_radius) * 0.72)
                )
                room_rec = next((r for r in rooms if int(r["id"]) == room_id), None)
                prefer_xy = None
                interior_wps: list[tuple[float, float]] = []
                if room_rec is not None:
                    scored_wps: list[tuple[float, float, float, float]] = []
                    c = room_rec.get("center") or [sx, sy, 0.0]
                    cand_xy = [(float(c[0]), float(c[1]))]
                    for sample in sample_room_interior_points(
                        [room_rec], rng=rng, n_per_room=20, margin=0.35
                    ):
                        cand_xy.append((float(sample["x"]), float(sample["y"])))
                    for wx, wy in cand_xy:
                        d_cam = _dist_to_polyline(wx, wy, traj)
                        if d_cam < 0.90:
                            continue
                        open_wp = float(min_wall_clearance(wx, wy, float(z_hit)))
                        if open_wp < max(0.55, planning_radius * 0.75):
                            continue
                        if not _clearance_ok(
                            wx, wy, float(z_hit), radius=max(0.48, planning_radius * 0.75)
                        ):
                            continue
                        scored_wps.append((open_wp, d_cam, wx, wy))
                    scored_wps.sort(key=lambda t: (t[0], t[1]), reverse=True)
                    interior_wps = [(wx, wy) for _o, _d, wx, wy in scored_wps[:12]]
                    if scored_wps:
                        prefer_xy = (scored_wps[0][2], scored_wps[0][3])
                path = _find_wander_path(
                    sx,
                    sy,
                    float(z_hit),
                    traj=traj,
                    min_d=min_d,
                    max_d=max_d,
                    used_xy=used_xy,
                    rng=rng,
                    clearance_ok=_clearance_ok,
                    segment_clear=segment_clear_xy,
                    floor_hit_ok=_floor_hit_ok,
                    radius=max(walk_radius, planning_radius),
                    walk_speed=walk_speed,
                    n_out=n_out,
                    fps=fps,
                    min_wall_clearance_fn=min_wall_clearance,
                    prefer_xy=prefer_xy,
                    interior_waypoints=interior_wps,
                )
                if path is None:
                    rejects["chord"] += 1
                    continue
                legs, total_m = path
                # Yaw from first leg direction + footprint of walk clip.
                ax0, ay0, bx0, by0, _ = legs[0]
                from lbmca.synth.mixamo_actor import face_yaw_from_tangent

                face0 = face_yaw_from_tangent((bx0 - ax0, by0 - ay0))
                yaw_ok = None
                for y in [face0] + yaw_cands:
                    if action_footprint_clear(
                        arm,
                        meshes,
                        wa,
                        (sx, sy),
                        float(z_hit),
                        float(y),
                        clearance_fn=_clearance_ok,
                        n_samples=4,
                        max_action_span=48,
                        radius_scale=0.48,
                        min_radius=0.48,
                    ):
                        yaw_ok = float(y)
                        break
                    rejects["yaw"] += 1
                if yaw_ok is None:
                    set_actor_on_path(arm, meshes, (sx, sy), float(z_hit), yaw=float(face0))
                    if _clearance_ok(sx, sy, float(z_hit), radius=0.55):
                        yaw_ok = float(face0)
                if yaw_ok is None:
                    continue
                role = "walker"
                yaw = float(yaw_ok)
                walk_action = wa
                loco_path = Path(cand_loco)
                wander = (legs, total_m)
                walk_envelope_radius = float(envelope_radius)
                break
            if role is None:
                # Fall through to emoter.
                pass

        if role is None:
            best = None
            for _try in range(resample_tries):
                ep = rng.choice(emotes) if emotes else Path(bootstrap)
                try:
                    ea = (
                        bootstrap_action
                        if Path(ep).resolve() == Path(bootstrap).resolve()
                        else load_mixamo_action(ep, global_scale=float(scale))
                    )
                except Exception:
                    rejects["clip"] += 1
                    continue
                loop_ok = action_loops_cleanly(arm, ea, max_action_span=90)
                if not loop_ok:
                    rejects["clip"] += 1
                    # Prefer looping; keep as weak fallback only.
                yaw_ok = None
                for y in yaw_cands:
                    if action_footprint_clear(
                        arm,
                        meshes,
                        ea,
                        (sx, sy),
                        float(z_hit),
                        float(y),
                        clearance_fn=_clearance_ok,
                        n_samples=4,
                        max_action_span=48,
                        radius_scale=0.48,
                        min_radius=0.48,
                    ):
                        yaw_ok = float(y)
                        break
                    rejects["yaw"] += 1
                if yaw_ok is None:
                    for y in yaw_cands[:4]:
                        set_actor_on_path(
                            arm, meshes, (sx, sy), float(z_hit), yaw=float(y)
                        )
                        if _clearance_ok(sx, sy, float(z_hit), radius=0.55):
                            yaw_ok = float(y)
                            break
                        rejects["yaw"] += 1
                if yaw_ok is None:
                    continue
                emote_pick = {
                    "emote_path": Path(ep),
                    "emote_action": ea,
                    "yaw": yaw_ok,
                    "emote_loops": bool(loop_ok),
                }
                if loop_ok:
                    best = emote_pick
                    break
                if best is None:
                    best = emote_pick
            if best is None:
                print(
                    f"[inject] skip {fbx.stem} at ({sx:.2f},{sy:.2f}): "
                    f"no collision-free clip/yaw after {resample_tries} tries "
                    f"(open={open_m:.2f}m)",
                    flush=True,
                )
                _delete_actor(arm, meshes)
                continue
            role = "emoter"
            yaw = float(best["yaw"])
            emote_path = best["emote_path"]
            emote_action = best["emote_action"]
            emote_loops = bool(best["emote_loops"])

        floor_z = float(z_hit)
        walk_meta = {"enabled": False}
        nla_meta = None
        did_walk = False
        anim_name = emote_path.stem
        root_obj = None
        ground_meta = None
        envelope_radius = None
        actor_root_xy = []

        if role == "walker" and walk_action is not None and wander is not None:
            legs, total_m = wander
            # Hold facing open space (room center / max clearance), never a wall.
            end_x, end_y = float(legs[-1][2]), float(legs[-1][3])
            hold_yaw = None
            room_rec = next((r for r in rooms if int(r["id"]) == room_id), None)
            if room_rec is not None:
                c = room_rec.get("center") or [end_x, end_y, 0.0]
                from lbmca.synth.mixamo_actor import face_yaw_from_tangent

                hold_yaw = face_yaw_from_tangent((float(c[0]) - end_x, float(c[1]) - end_y))
            else:
                best_open = -1.0
                best_ang = 0.0
                for k in range(12):
                    ang = k * (math.tau / 12.0)
                    px = end_x + math.cos(ang) * 0.85
                    py = end_y + math.sin(ang) * 0.85
                    om = float(min_wall_clearance(px, py, float(floor_z)))
                    if om > best_open:
                        best_open = om
                        best_ang = ang
                from lbmca.synth.mixamo_actor import face_yaw_from_tangent

                hold_yaw = face_yaw_from_tangent((math.cos(best_ang), math.sin(best_ang)))
            xs, ys, yaws, n_move = _bake_wander_track(
                legs,
                n_out=n_out,
                walk_speed=walk_speed,
                fps=fps,
                hold_yaw=hold_yaw,
            )
            max_step = max_baked_step_m(xs, ys)
            step_limit = max_allowed_bake_step_m(walk_speed, fps)
            if (not legs_are_continuous(legs)) or max_step > step_limit:
                rejects["teleport"] = rejects.get("teleport", 0) + 1
                print(
                    f"[inject] reject walker {fbx.stem}: teleport "
                    f"continuous={legs_are_continuous(legs)} "
                    f"max_step={max_step:.4f}>{step_limit:.4f}",
                    flush=True,
                )
                _delete_actor(arm, meshes, None)
                continue
            # Prefer nearly full-clip motion; short holds only when open graph is exhausted.
            if int(n_move) < int(0.95 * n_out):
                rejects["short_walk"] = rejects.get("short_walk", 0) + 1
                print(
                    f"[inject] reject walker {fbx.stem}: short walk "
                    f"n_move={n_move}/{n_out}",
                    flush=True,
                )
                _delete_actor(arm, meshes, None)
                continue
            # Configure skeletal NLA first; root motion lives on a separate Empty.
            set_actor_on_path(arm, meshes, (xs[0], ys[0]), floor_z, yaw=float(yaws[0]))
            nla_meta = configure_walker_nla(
                arm,
                walk_action,
                n_frames=n_out,
                n_move_frames=int(n_move),
                max_action_span=180,
            )
            root_obj = create_actor_root(
                arm,
                f"mixamo_root_{len(placed)}",
                (xs[0], ys[0]),
                float(yaws[0]),
            )
            ground_meta = ground_final_nla(
                arm,
                meshes,
                floor_z,
                n_frames=n_out,
                sample_count=24,
            )
            if not ground_meta.get("ok"):
                rejects["ground"] = rejects.get("ground", 0) + 1
                print(
                    f"[inject] reject walker {fbx.stem}: grounding={ground_meta}",
                    flush=True,
                )
                _delete_actor(arm, meshes, root_obj)
                continue
            envelope_radius = final_nla_envelope(
                arm,
                meshes,
                root_obj,
                n_frames=min(n_out, 180),
                sample_count=24,
                padding=0.14,
            )
            if envelope_radius > 1.40:
                rejects["envelope"] = rejects.get("envelope", 0) + 1
                _delete_actor(arm, meshes, root_obj)
                continue
            for fi in range(n_out):
                root_obj.location.x = float(xs[fi])
                root_obj.location.y = float(ys[fi])
                root_obj.location.z = 0.0
                root_obj.rotation_euler[2] = float(yaws[fi])
                root_obj.keyframe_insert(data_path="location", frame=fi)
                root_obj.keyframe_insert(data_path="rotation_euler", frame=fi)
                actor_root_xy.append((float(xs[fi]), float(ys[fi])))
            if root_obj.animation_data and root_obj.animation_data.action:
                for fc in root_obj.animation_data.action.fcurves:
                    if fc.data_path in ("location", "rotation_euler"):
                        for kp in fc.keyframe_points:
                            kp.interpolation = "LINEAR"
            ex, ey = xs[min(n_move - 1, len(xs) - 1)], ys[min(n_move - 1, len(ys) - 1)]
            hold_at_end = int(n_move) < int(n_out)
            walk_meta = {
                "enabled": True,
                "mode": "validated_wander",
                "moved_m": round(float(total_m), 3),
                "n_legs": len(legs),
                "legs_continuous": bool(legs_are_continuous(legs)),
                "max_baked_step_m": round(float(max_step), 4),
                "hold_at_end": bool(hold_at_end),
                "endpoint": [float(ex), float(ey)],
                "n_move_frames": int(n_move),
                "walk_speed_mps": walk_speed,
                "floor_pin_z": round(floor_z, 4),
                "envelope_radius_m": round(float(envelope_radius), 4),
                "loco": loco_path.stem if loco_path else None,
            }
            did_walk = True
            anim_name = loco_path.stem if loco_path else "Walking"
        else:
            set_actor_on_path(arm, meshes, (sx, sy), floor_z, yaw=yaw)
            nla_meta = configure_actor_nla_timing(
                arm,
                emote_action,
                n_frames=n_out,
                max_action_span=180,
                loop=True,
                allow_repeat=bool(emote_loops),
            )
            root_obj = create_actor_root(
                arm,
                f"mixamo_root_{len(placed)}",
                (sx, sy),
                yaw,
            )
            ground_meta = ground_final_nla(
                arm,
                meshes,
                floor_z,
                n_frames=n_out,
                sample_count=24,
            )
            if not ground_meta.get("ok"):
                rejects["ground"] = rejects.get("ground", 0) + 1
                print(
                    f"[inject] reject emoter {fbx.stem}/{emote_path.stem}: "
                    f"grounding={ground_meta}",
                    flush=True,
                )
                _delete_actor(arm, meshes, root_obj)
                continue
            envelope_radius = final_nla_envelope(
                arm,
                meshes,
                root_obj,
                n_frames=min(n_out, 180),
                sample_count=24,
                padding=0.12,
            )
            actor_root_xy = [(float(sx), float(sy))] * n_out

        validation = _validate_final_actor(
            root=root_obj,
            arm=arm,
            meshes=meshes,
            floor_z=floor_z,
            radius=float(envelope_radius),
            role=role,
            n_frames=n_out,
            prior_actors=actor_trajectories,
            clearance_ok=_clearance_ok,
            floor_hit_ok=_floor_hit_ok,
            min_wall_clearance_fn=min_wall_clearance,
            obstacle_bvh=static_obstacle_bvh,
            traj=traj,
        )
        if not validation.get("ok"):
            validation.pop("root_xy", None)
            rejects["post_validate"] = rejects.get("post_validate", 0) + 1
            print(
                f"[inject] reject {role} {fbx.stem}: validation={validation}",
                flush=True,
            )
            _delete_actor(arm, meshes, root_obj)
            continue
        # Keep the large trajectory out of persisted actor metadata.
        actor_root_xy = validation.pop("root_xy")

        # Time-aligned frustum + unobstructed LOS visibility across the clip.
        time_vis_frames = 0
        try:
            from mathutils import Vector

            cam_obj = bpy.context.scene.camera or next(
                (o for o in bpy.data.objects if o.type == "CAMERA"), None
            )
            if cam_obj is not None and actor_root_xy:
                vis_step = 4
                for fi in range(0, min(n_out, len(actor_root_xy)), vis_step):
                    bpy.context.scene.frame_set(fi)
                    bpy.context.view_layer.update()
                    cpos = cam_obj.matrix_world.translation
                    cfwd = -(cam_obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
                    ax, ay = actor_root_xy[fi]
                    tgt = Vector((float(ax), float(ay), float(floor_z) + 1.1))
                    delta = tgt - cpos
                    dist = float(delta.length)
                    if dist < 0.55 or dist > 8.0:
                        continue
                    vdir = delta / dist
                    if float(cfwd.dot(vdir)) < 0.45:
                        continue
                    if static_obstacle_bvh is not None:
                        hit_loc, _hn, _hi, _hd = static_obstacle_bvh.ray_cast(
                            cpos, vdir, max(0.05, dist - 0.30)
                        )
                        if hit_loc is not None:
                            continue
                    time_vis_frames += vis_step
        except Exception as exc:
            print(f"[inject] warn time_vis_frames failed: {exc}", flush=True)
            time_vis_frames = 0

        used_xy.append((sx, sy))
        room_placed[room_id] = int(room_placed.get(room_id, 0)) + 1
        placed.append(
            {
                "character": fbx.stem,
                "role": role,
                "room_id": room_id,
                "room_quota": quota,
                "x": sx,
                "y": sy,
                "z": round(floor_z, 4),
                "floor_est": round(float(floor_est), 4),
                "root_object": root_obj.name if root_obj is not None else None,
                "armature_local_z": round(float(arm.location.z), 4),
                "grounding": ground_meta,
                "validation": validation,
                "envelope_radius_m": round(float(envelope_radius), 4),
                "cam_dist": d_path,
                "open_m": round(float(open_m), 3),
                "visibility": cand.get("visibility"),
                "visibility_score": round(float(cand.get("visibility_score", 0.0)), 4),
                "time_aligned_visible_frames": int(time_vis_frames),
                "walker_visible_frames": int(time_vis_frames) if role == "walker" else None,
                "anim": anim_name,
                "loco": loco_path.stem if (did_walk and loco_path) else None,
                "yaw": yaw,
                "emote_loops": bool(emote_loops) if role == "emoter" else None,
                "nla": nla_meta,
                "walk": walk_meta,
            }
        )
        actor_trajectories.append(
            {
                "root": root_obj,
                "arm": arm,
                "meshes": meshes,
                "xy": actor_root_xy,
                "radius": float(envelope_radius),
                "floor_z": floor_z,
                "role": role,
            }
        )
        print(
            f"[inject] {fbx.stem} role={role} at ({sx:.2f},{sy:.2f}) "
            f"cam_dist={d_path:.2f}m open={open_m:.2f}m anim={anim_name} "
            f"walk={did_walk} moved={walk_meta.get('moved_m')} "
            f"legs={walk_meta.get('n_legs')}",
            flush=True,
        )

    n_mat = _sanitize_mixamo_materials()
    print(
        f"[inject] sanitized_mixamo_materials={n_mat} placed={len(placed)} "
        f"rejects={rejects}",
        flush=True,
    )
    if not placed:
        print(
            "[inject] no Mixamos placed (valid for zero quotas / failed validation)",
            flush=True,
        )

    cams = [o for o in bpy.data.objects if o.type == "CAMERA"]
    keep = next((c for c in cams if c.name == "Camera"), cams[0] if cams else None)
    removed_cams = 0
    for c in cams:
        if keep is not None and c != keep:
            bpy.data.objects.remove(c, do_unlink=True)
            removed_cams += 1
    if keep is not None:
        keep.name = "Camera"
        bpy.context.scene.camera = keep
    print(f"[inject] cameras kept=1 removed={removed_cams}", flush=True)

    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    room_summary = []
    for rid, quota in sorted(room_quotas.items(), key=lambda kv: kv[0]):
        room_summary.append(
            {
                "room_id": int(rid),
                "quota": int(quota),
                "placed": int(room_placed.get(int(rid), 0)),
            }
        )
    meta = {
        "ok": True,
        "pipeline_version": "room-orbit-v1",
        "blend_in": str(blend),
        "blend_out": str(out_blend),
        "n_placed": len(placed),
        "min_cam_dist": min_d,
        "max_cam_dist": max_d,
        "traj_samples": len(traj),
        "rejects": rejects,
        "room_quotas": room_quotas,
        "room_summary": room_summary,
        "orbits": orbits,
        "actors": placed,
    }
    if args.meta_out:
        Path(args.meta_out).write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)
    print(f"[done] inject → {out_blend}", flush=True)


if __name__ == "__main__":
    main()
