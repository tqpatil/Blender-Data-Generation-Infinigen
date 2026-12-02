"""Pure helpers for room orbits, actor quotas, and camera visibility scoring."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Iterable, Sequence


def load_layout_json(path: Path | str) -> dict[str, Any]:
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError(f"layout json must be an object: {path}")
    return data


def room_bounds_xy(room: dict[str, Any]) -> tuple[tuple[float, float], tuple[float, float]]:
    bounds = room.get("bounds_xy") or [[0.0, 0.0], [0.0, 0.0]]
    lo, hi = bounds[0], bounds[1]
    return (float(lo[0]), float(lo[1])), (float(hi[0]), float(hi[1]))


def room_center_xy(room: dict[str, Any]) -> tuple[float, float]:
    if "center" in room and room["center"] is not None:
        c = room["center"]
        return float(c[0]), float(c[1])
    (x0, y0), (x1, y1) = room_bounds_xy(room)
    return 0.5 * (x0 + x1), 0.5 * (y0 + y1)


def point_in_room_bounds(x: float, y: float, room: dict[str, Any], *, margin: float = 0.0) -> bool:
    (x0, y0), (x1, y1) = room_bounds_xy(room)
    return (x0 + margin) <= float(x) <= (x1 - margin) and (y0 + margin) <= float(y) <= (y1 - margin)


def assign_room_id(
    x: float,
    y: float,
    rooms: Sequence[dict[str, Any]],
    *,
    margin: float = 0.0,
) -> int | None:
    """Return the first matching room id, preferring the smallest containing room."""
    hits: list[tuple[float, int]] = []
    for room in rooms:
        if not point_in_room_bounds(x, y, room, margin=margin):
            continue
        (x0, y0), (x1, y1) = room_bounds_xy(room)
        area = max(1e-6, (x1 - x0) * (y1 - y0))
        hits.append((area, int(room["id"])))
    if not hits:
        return None
    hits.sort()
    return hits[0][1]


def sample_room_actor_quotas(
    room_ids: Sequence[int],
    *,
    seed: int,
    max_per_room: int = 6,
) -> dict[int, int]:
    """Independent uniform integer quotas in [0, max_per_room] per room."""
    lo = 0
    hi = max(0, int(max_per_room))
    rng = random.Random(int(seed) ^ 0xA11CE)
    return {int(rid): int(rng.randint(lo, hi)) for rid in room_ids}


def longest_true_run(flags: Sequence[bool]) -> tuple[int, int]:
    """Return (start_index, length) of the longest contiguous True run.

    Treats the sequence as circular so a wrap-around orbit still counts as one arc.
    """
    n = len(flags)
    if n == 0:
        return 0, 0
    if all(flags):
        return 0, n
    if not any(flags):
        return 0, 0

    # Duplicate once to capture wrap-around runs.
    best_start = 0
    best_len = 0
    cur_start = 0
    cur_len = 0
    doubled = list(flags) + list(flags)
    for i, ok in enumerate(doubled):
        if ok:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
            if cur_len > best_len and cur_len <= n:
                best_len = cur_len
                best_start = cur_start % n
        else:
            cur_len = 0
    return best_start, best_len


def select_orbit_waypoints(
    points_xyz: Sequence[Sequence[float]],
    center_xy: tuple[float, float],
    *,
    n_bins: int = 16,
    min_waypoints: int = 4,
) -> dict[str, Any]:
    """Pick an ordered orbit/arc from clearance-valid XYZ samples around a room center."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    n_bins = max(4, int(n_bins))
    bins: list[list[tuple[float, tuple[float, float, float]]]] = [[] for _ in range(n_bins)]
    for p in points_xyz:
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        ang = math.atan2(y - cy, x - cx)
        if ang < 0.0:
            ang += 2.0 * math.pi
        # Round avoids float truncation holes at exact bin boundaries.
        idx = int(round((ang / (2.0 * math.pi)) * n_bins)) % n_bins
        radius = math.hypot(x - cx, y - cy)
        bins[idx].append((radius, (x, y, z)))

    occupied = [bool(b) for b in bins]
    start, run = longest_true_run(occupied)
    if run < max(1, int(min_waypoints)):
        # Fallback: keep any available bins ordered by angle.
        start, run = 0, n_bins
        occupied = [True] * n_bins

    waypoints: list[list[float]] = []
    used_bins = 0
    for k in range(run):
        bi = (start + k) % n_bins
        if not bins[bi]:
            continue
        # Prefer a mid-radius sample so the camera stays away from walls and the center.
        samples = sorted(bins[bi], key=lambda t: t[0])
        mid = samples[len(samples) // 2][1]
        waypoints.append([float(mid[0]), float(mid[1]), float(mid[2])])
        used_bins += 1

    coverage_deg = 360.0 * float(used_bins) / float(n_bins)
    full_orbit = used_bins >= n_bins and all(occupied)
    return {
        "waypoints": waypoints,
        "n_bins": n_bins,
        "used_bins": used_bins,
        "coverage_deg": round(coverage_deg, 2),
        "full_orbit": bool(full_orbit),
        "fallback": "longest_safe_arc" if not full_orbit else "full_orbit",
        "center_xy": [cx, cy],
    }


def gather_orbit_from_room_point(
    room_point,
    room,
    *,
    center_xy: tuple[float, float],
    n_samples: int = 64,
    n_bins: int = 16,
    min_waypoints: int = 4,
) -> dict[str, Any]:
    """Sample clearance-valid room points and convert them into an orbit/arc."""
    pts = []
    for _ in range(max(8, int(n_samples))):
        try:
            p = room_point(room)
        except Exception:
            continue
        if p is None:
            continue
        pts.append([float(p[0]), float(p[1]), float(p[2])])
    meta = select_orbit_waypoints(
        pts,
        center_xy,
        n_bins=n_bins,
        min_waypoints=min_waypoints,
    )
    meta["n_samples"] = len(pts)
    return meta


def path_length_xyz(points: Sequence[Sequence[float]]) -> float:
    if len(points) < 2:
        return 0.0
    total = 0.0
    for i in range(1, len(points)):
        ax, ay, az = float(points[i - 1][0]), float(points[i - 1][1]), float(points[i - 1][2])
        bx, by, bz = float(points[i][0]), float(points[i][1]), float(points[i][2])
        total += math.sqrt((bx - ax) ** 2 + (by - ay) ** 2 + (bz - az) ** 2)
    return float(total)


def speed_for_duration(
    path_length_m: float,
    *,
    duration_sec: float = 30.0,
    speed_lo: float = 0.08,
    speed_hi: float = 2.5,
) -> float:
    """Constant speed that covers path_length in duration_sec, clamped."""
    dur = max(1e-3, float(duration_sec))
    speed = float(path_length_m) / dur
    return float(min(max(speed, float(speed_lo)), float(speed_hi)))


def preorder_spanning_tree(
    adjacency: dict[int, Sequence[int]],
    start: int,
    *,
    rng: random.Random | None = None,
) -> tuple[list[int], dict[int, int | None]]:
    """Randomized DFS preorder and parent map over a connected adjacency dict."""
    rng = rng or random.Random(0)
    start = int(start)
    parent: dict[int, int | None] = {start: None}
    preorder: list[int] = []
    stack = [start]
    seen = {start}
    # Explicit stack DFS that records preorder on first visit.
    while stack:
        rid = stack.pop()
        if rid in preorder:
            continue
        preorder.append(int(rid))
        nbrs = [int(n) for n in adjacency.get(rid, [])]
        rng.shuffle(nbrs)
        for nxt in reversed(nbrs):
            if nxt in seen:
                continue
            seen.add(nxt)
            parent[nxt] = rid
            stack.append(nxt)
    return preorder, parent


def tree_path(parent: dict[int, int | None], src: int, dst: int) -> list[int]:
    """Return the unique path src..dst on a tree defined by parent links."""
    src, dst = int(src), int(dst)
    if src == dst:
        return [src]
    up: dict[int, int | None] = {}
    cur: int | None = src
    while cur is not None:
        up[cur] = parent.get(cur)
        cur = parent.get(cur)
    # Climb from dst until hitting the src-root chain.
    chain_dst = [dst]
    cur = dst
    while cur not in up:
        p = parent.get(cur)
        if p is None:
            break
        cur = p
        chain_dst.append(cur)
    meet = chain_dst[-1]
    chain_src = [src]
    cur = src
    while cur != meet:
        p = parent.get(cur)
        if p is None:
            break
        cur = p
        chain_src.append(cur)
    return chain_src + list(reversed(chain_dst[:-1]))


def ordered_orbit_room_ids(
    adjacency: dict[int, Sequence[int]],
    start: int,
    *,
    rng: random.Random | None = None,
) -> tuple[list[int], dict[int, int | None]]:
    """Rooms to orbit exactly once, in calm tour order."""
    preorder, parent = preorder_spanning_tree(adjacency, start, rng=rng)
    return preorder, parent


def largest_connected_room_ids(
    adjacency: dict[int, Sequence[int]],
) -> list[int]:
    """Return room ids in the largest connected component of adjacency."""
    remaining = {int(k) for k in adjacency}
    best: list[int] = []
    while remaining:
        start = remaining.pop()
        stack = [start]
        comp: list[int] = []
        seen = {start}
        while stack:
            rid = stack.pop()
            comp.append(rid)
            for nxt in adjacency.get(rid, ()):
                n = int(nxt)
                if n in seen or n not in adjacency:
                    continue
                seen.add(n)
                remaining.discard(n)
                stack.append(n)
        if len(comp) > len(best):
            best = comp
    return best


def inset_orbit_radius(bounds_xy: Sequence[Sequence[float]], *, margin: float = 0.55) -> float:
    (x0, y0), (x1, y1) = bounds_xy[0], bounds_xy[1]
    half_w = 0.5 * abs(float(x1) - float(x0))
    half_h = 0.5 * abs(float(y1) - float(y0))
    r = min(half_w, half_h) - float(margin)
    return float(max(0.35, r))


def propose_orbit_ring(
    center_xy: tuple[float, float],
    radius: float,
    *,
    height: float = 1.45,
    n: int = 10,
    start_angle: float = 0.0,
) -> list[list[float]]:
    """Angularly uniform ring waypoints starting at start_angle."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    n = max(3, int(n))
    out = []
    for i in range(n):
        ang = float(start_angle) + 2.0 * math.pi * i / float(n)
        out.append(
            [
                cx + float(radius) * math.cos(ang),
                cy + float(radius) * math.sin(ang),
                float(height),
            ]
        )
    return out


def select_clearance_orbit_ring(
    room_point,
    room,
    *,
    center_xy: tuple[float, float],
    bounds_xy: Sequence[Sequence[float]],
    entry_xy: Sequence[float] | None = None,
    n: int = 10,
    n_samples: int = 96,
    min_waypoints: int = 5,
) -> dict[str, Any]:
    """Build a smooth orbit/arc by snapping clearance-valid samples onto a ring."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    radius = inset_orbit_radius(bounds_xy, margin=0.55)
    start_angle = 0.0
    if entry_xy is not None:
        start_angle = math.atan2(float(entry_xy[1]) - cy, float(entry_xy[0]) - cx)

    # Collect clearance-valid samples via Inf2 room_point.
    samples = []
    heights = []
    for _ in range(max(16, int(n_samples))):
        try:
            p = room_point(room)
        except Exception:
            continue
        if p is None:
            continue
        samples.append([float(p[0]), float(p[1]), float(p[2])])
        heights.append(float(p[2]))
    height = (
        sorted(heights)[len(heights) // 2]
        if heights
        else 1.45
    )

    # For each ring slot, keep the valid sample nearest the ideal ring point.
    ideal = propose_orbit_ring((cx, cy), radius, height=height, n=n, start_angle=start_angle)
    slot_pts: list[list[float] | None] = [None] * len(ideal)
    slot_dist = [1e18] * len(ideal)
    for p in samples:
        ang = math.atan2(p[1] - cy, p[0] - cx)
        # Map angle relative to start_angle into slot index.
        rel = (ang - start_angle) % (2.0 * math.pi)
        idx = int(round(rel / (2.0 * math.pi) * len(ideal))) % len(ideal)
        ix, iy, iz = ideal[idx]
        d = math.hypot(p[0] - ix, p[1] - iy)
        # Reject samples that are far from the intended ring.
        if d > max(0.55, 0.65 * radius):
            continue
        if d < slot_dist[idx]:
            slot_dist[idx] = d
            slot_pts[idx] = [p[0], p[1], p[2]]

    flags = [pt is not None for pt in slot_pts]
    start, run = longest_true_run(flags)
    if run < max(1, int(min_waypoints)):
        # Fall back to binning whatever clearance samples we have.
        meta = select_orbit_waypoints(samples, (cx, cy), n_bins=max(8, n), min_waypoints=min_waypoints)
        meta["radius"] = radius
        meta["height"] = height
        meta["start_angle"] = start_angle
        meta["n_samples"] = len(samples)
        meta["fallback"] = "sample_bins"
        return meta

    waypoints = []
    for k in range(run):
        pt = slot_pts[(start + k) % len(slot_pts)]
        if pt is not None:
            waypoints.append(pt)
    coverage_deg = 360.0 * float(len(waypoints)) / float(len(ideal))
    full_orbit = len(waypoints) >= len(ideal) and all(flags)
    return {
        "waypoints": waypoints,
        "n_bins": len(ideal),
        "used_bins": len(waypoints),
        "coverage_deg": round(coverage_deg, 2),
        "full_orbit": bool(full_orbit),
        "fallback": "full_orbit" if full_orbit else "longest_safe_arc",
        "center_xy": [cx, cy],
        "radius": radius,
        "height": height,
        "start_angle": start_angle,
        "n_samples": len(samples),
    }


def allocate_segment_frames(
    segment_lengths: Sequence[float],
    *,
    n_frames: int,
) -> list[int]:
    """Allocate positive integer frames proportional to segment lengths."""
    n = max(1, int(n_frames))
    lengths = [max(0.0, float(x)) for x in segment_lengths]
    if not lengths:
        return []
    total = sum(lengths)
    if total <= 1e-8:
        base = n // len(lengths)
        alloc = [max(1, base) for _ in lengths]
    else:
        raw = [n * (L / total) for L in lengths]
        alloc = [max(1, int(math.floor(x))) for x in raw]
    # Fix sum by distributing remainder to largest fractional parts.
    while sum(alloc) > n and any(a > 1 for a in alloc):
        i = max(range(len(alloc)), key=lambda j: alloc[j])
        alloc[i] -= 1
    rem = n - sum(alloc)
    fracs = sorted(
        range(len(lengths)),
        key=lambda j: (lengths[j] / total if total > 1e-8 else 0.0) - math.floor(
            (n * (lengths[j] / total)) if total > 1e-8 else 0.0
        ),
        reverse=True,
    )
    k = 0
    while rem > 0 and fracs:
        alloc[fracs[k % len(fracs)]] += 1
        rem -= 1
        k += 1
    return alloc


def _as_look_xyz(raw: Sequence[float] | None, *, default_z: float = 1.35) -> tuple[float, float, float]:
    if raw is None:
        return (0.0, 0.0, float(default_z))
    if len(raw) == 2:
        return (float(raw[0]), float(raw[1]), float(default_z))
    return (float(raw[0]), float(raw[1]), float(raw[2]) if len(raw) > 2 else float(default_z))


def look_target_for_progress(
    segments: Sequence[dict[str, Any]],
    path_progress_m: float,
) -> tuple[float, float, float]:
    """Pick a look-at target for a distance along the annotated goal polyline."""
    if not segments:
        return (0.0, 0.0, 1.4)
    d = max(0.0, float(path_progress_m))
    for seg in segments:
        lo = float(seg.get("path_start_m") or 0.0)
        hi = float(seg.get("path_end_m") or lo)
        if d <= hi + 1e-6:
            if seg.get("kind") == "orbit":
                return _as_look_xyz(seg.get("look_at") or seg.get("center_xy"))
            return _as_look_xyz(seg.get("look_at") or seg.get("end_xyz"), default_z=1.4)
    last = segments[-1]
    return _as_look_xyz(last.get("look_at") or last.get("center_xy") or last.get("end_xyz"))


def _lerp3(
    a: Sequence[float],
    b: Sequence[float],
    t: float,
) -> tuple[float, float, float]:
    u = max(0.0, min(1.0, float(t)))
    return (
        float(a[0]) + (float(b[0]) - float(a[0])) * u,
        float(a[1]) + (float(b[1]) - float(a[1])) * u,
        float(a[2]) + (float(b[2]) - float(a[2])) * u,
    )


def smoothed_look_targets(
    segments: Sequence[dict[str, Any]],
    path_samples_m: Sequence[float],
    *,
    blend_m: float = 1.0,
) -> list[tuple[float, float, float]]:
    """Look-at XYZ for each path sample, lerped across segment boundaries.

    Hard switches at orbit↔transit boundaries cause camera snaps; blend over
    ``blend_m`` meters of path so orientation changes continuously.
    """
    samples = [max(0.0, float(x)) for x in path_samples_m]
    if not samples:
        return []
    if not segments:
        return [(0.0, 0.0, 1.4) for _ in samples]

    # Canonical look per segment (constant within the segment before blending).
    seg_looks: list[tuple[float, float, float]] = []
    seg_bounds: list[tuple[float, float]] = []
    for seg in segments:
        lo = float(seg.get("path_start_m") or 0.0)
        hi = float(seg.get("path_end_m") or lo)
        seg_bounds.append((lo, hi))
        if seg.get("kind") == "orbit":
            seg_looks.append(_as_look_xyz(seg.get("look_at") or seg.get("center_xy")))
        else:
            seg_looks.append(_as_look_xyz(seg.get("look_at") or seg.get("end_xyz"), default_z=1.4))

    blend = max(1e-3, float(blend_m))
    # Boundary blend centers: end of segment i / start of i+1.
    boundaries: list[tuple[float, tuple[float, float, float], tuple[float, float, float]]] = []
    for i in range(len(seg_looks) - 1):
        # Prefer shared path meter at junction.
        b = 0.5 * (seg_bounds[i][1] + seg_bounds[i + 1][0])
        boundaries.append((b, seg_looks[i], seg_looks[i + 1]))

    out: list[tuple[float, float, float]] = []
    for d in samples:
        # Base look from containing segment.
        base = look_target_for_progress(segments, d)
        # Soften across nearest boundary if within blend window.
        for b, a_look, b_look in boundaries:
            half = 0.5 * blend
            if abs(d - b) <= half:
                # Map [b-half, b+half] → [0, 1] with smoothstep.
                t = (d - (b - half)) / blend
                t = t * t * (3.0 - 2.0 * t)
                base = _lerp3(a_look, b_look, t)
                break
        out.append(base)
    return out


def chaikin_smooth_polyline(
    points: Sequence[Sequence[float]],
    *,
    iterations: int = 1,
    max_displace_m: float = 0.08,
) -> list[list[float]]:
    """Corner-cutting smooth with per-vertex displacement clamp vs original path."""
    if len(points) < 3 or iterations <= 0:
        return [[float(p[0]), float(p[1]), float(p[2])] for p in points]

    cur = [[float(p[0]), float(p[1]), float(p[2])] for p in points]
    for _ in range(max(1, int(iterations))):
        nxt: list[list[float]] = [cur[0][:]]
        for i in range(len(cur) - 1):
            ax, ay, az = cur[i]
            bx, by, bz = cur[i + 1]
            q = [0.75 * ax + 0.25 * bx, 0.75 * ay + 0.25 * by, 0.75 * az + 0.25 * bz]
            r = [0.25 * ax + 0.75 * bx, 0.25 * ay + 0.75 * by, 0.25 * az + 0.75 * bz]
            nxt.extend([q, r])
        nxt.append(cur[-1][:])
        cur = nxt

    # Resample back to original count, then clamp displacement to original polyline.
    n = len(points)
    if len(cur) < 2:
        return [[float(p[0]), float(p[1]), float(p[2])] for p in points]
    # Arc-length resample of smoothed curve to n samples.
    cum = [0.0]
    for i in range(1, len(cur)):
        dx = cur[i][0] - cur[i - 1][0]
        dy = cur[i][1] - cur[i - 1][1]
        dz = cur[i][2] - cur[i - 1][2]
        cum.append(cum[-1] + math.sqrt(dx * dx + dy * dy + dz * dz))
    total = cum[-1]
    resampled: list[list[float]] = []
    if total <= 1e-9:
        resampled = [[float(p[0]), float(p[1]), float(p[2])] for p in points]
    else:
        for k in range(n):
            target = total * (k / max(1, n - 1))
            j = 1
            while j < len(cum) and cum[j] < target:
                j += 1
            j = min(j, len(cur) - 1)
            lo = cum[j - 1]
            hi = cum[j]
            t = 0.0 if hi <= lo + 1e-12 else (target - lo) / (hi - lo)
            resampled.append(list(_lerp3(cur[j - 1], cur[j], t)))

    # Clamp each sample toward original to keep clearance.
    max_d = max(0.0, float(max_displace_m))
    out: list[list[float]] = []
    for i, p in enumerate(resampled):
        ox, oy, oz = float(points[i][0]), float(points[i][1]), float(points[i][2])
        dx, dy, dz = p[0] - ox, p[1] - oy, p[2] - oz
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist > max_d and dist > 1e-12:
            s = max_d / dist
            out.append([ox + dx * s, oy + dy * s, oz + dz * s])
        else:
            out.append([p[0], p[1], p[2]])
    return out


def look_direction_delta_deg(
    eye_a: Sequence[float],
    look_a: Sequence[float],
    eye_b: Sequence[float],
    look_b: Sequence[float],
) -> float:
    """Angle in degrees between two look directions."""
    def _dir(eye, look):
        dx = float(look[0]) - float(eye[0])
        dy = float(look[1]) - float(eye[1])
        dz = float(look[2]) - float(eye[2])
        n = math.sqrt(dx * dx + dy * dy + dz * dz)
        if n < 1e-12:
            return (1.0, 0.0, 0.0)
        return (dx / n, dy / n, dz / n)

    a = _dir(eye_a, look_a)
    b = _dir(eye_b, look_b)
    dot = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))
    return float(math.degrees(math.acos(dot)))


def camera_hfov_rad(*, focal_mm: float = 8.0, sensor_width_mm: float = 36.0) -> float:
    return 2.0 * math.atan((0.5 * float(sensor_width_mm)) / max(1e-6, float(focal_mm)))


def camera_vfov_rad(
    *,
    focal_mm: float = 8.0,
    sensor_width_mm: float = 36.0,
    aspect: float = 640.0 / 360.0,
) -> float:
    hfov = camera_hfov_rad(focal_mm=focal_mm, sensor_width_mm=sensor_width_mm)
    # Derive vertical FOV from horizontal FOV and aspect ratio.
    return 2.0 * math.atan(math.tan(0.5 * hfov) / max(1e-6, float(aspect)))


def point_in_camera_frustum(
    point_xyz: Sequence[float],
    cam_xyz: Sequence[float],
    cam_yaw: float,
    *,
    cam_pitch: float = 0.0,
    focal_mm: float = 8.0,
    sensor_width_mm: float = 36.0,
    aspect: float = 640.0 / 360.0,
    min_depth: float = 0.45,
    max_depth: float = 8.5,
    torso_z: float | None = None,
) -> dict[str, Any]:
    """Approximate frustum test for a yaw/pitch camera looking horizontally in XY.

    Convention matches house-tour trajectory samples: yaw=0 looks toward +X,
    Blender-style camera axes are X=right, Y=up, -Z=forward.
    """
    px, py, pz = float(point_xyz[0]), float(point_xyz[1]), float(point_xyz[2])
    if torso_z is not None:
        pz = float(torso_z)
    cx, cy, cz = float(cam_xyz[0]), float(cam_xyz[1]), float(cam_xyz[2])
    dx, dy, dz = px - cx, py - cy, pz - cz

    yaw = float(cam_yaw)
    pitch = float(cam_pitch)
    fwd = (math.cos(yaw), math.sin(yaw), 0.0)
    right = (-math.sin(yaw), math.cos(yaw), 0.0)
    # Pitch tilts forward/up in the forward-up plane.
    cp, sp = math.cos(pitch), math.sin(pitch)
    fwd_p = (fwd[0] * cp, fwd[1] * cp, sp)
    up_p = (-fwd[0] * sp, -fwd[1] * sp, cp)

    depth = dx * fwd_p[0] + dy * fwd_p[1] + dz * fwd_p[2]
    x_cam = dx * right[0] + dy * right[1] + dz * right[2]
    y_cam = dx * up_p[0] + dy * up_p[1] + dz * up_p[2]
    if depth < float(min_depth) or depth > float(max_depth):
        return {
            "visible": False,
            "depth": float(depth),
            "ndc_x": None,
            "ndc_y": None,
            "center_score": 0.0,
        }

    hfov = camera_hfov_rad(focal_mm=focal_mm, sensor_width_mm=sensor_width_mm)
    vfov = camera_vfov_rad(focal_mm=focal_mm, sensor_width_mm=sensor_width_mm, aspect=aspect)
    ndc_x = x_cam / (depth * math.tan(0.5 * hfov))
    ndc_y = y_cam / (depth * math.tan(0.5 * vfov))
    visible = abs(ndc_x) <= 1.0 and abs(ndc_y) <= 1.0
    center_score = 0.0
    if visible:
        center_score = max(0.0, 1.0 - 0.5 * (abs(ndc_x) + abs(ndc_y)))
    return {
        "visible": bool(visible),
        "depth": float(depth),
        "ndc_x": float(ndc_x),
        "ndc_y": float(ndc_y),
        "center_score": float(center_score),
    }


def score_trajectory_visibility(
    point_xyz: Sequence[float],
    traj: Sequence[Sequence[float]],
    *,
    torso_height: float = 1.15,
    focal_mm: float = 8.0,
    sensor_width_mm: float = 36.0,
    aspect: float = 640.0 / 360.0,
    min_depth: float = 0.45,
    max_depth: float = 8.5,
) -> dict[str, Any]:
    """Score a candidate actor spot against a camera trajectory sample list.

    Each traj sample is (x, y, z, yaw[, frame]).
    """
    flags: list[bool] = []
    center_sum = 0.0
    px, py = float(point_xyz[0]), float(point_xyz[1])
    floor_z = float(point_xyz[2]) if len(point_xyz) > 2 else 0.0
    torso = [px, py, floor_z + float(torso_height)]
    for sample in traj:
        cam = (float(sample[0]), float(sample[1]), float(sample[2]))
        yaw = float(sample[3]) if len(sample) > 3 else 0.0
        hit = point_in_camera_frustum(
            torso,
            cam,
            yaw,
            focal_mm=focal_mm,
            sensor_width_mm=sensor_width_mm,
            aspect=aspect,
            min_depth=min_depth,
            max_depth=max_depth,
        )
        flags.append(bool(hit["visible"]))
        center_sum += float(hit["center_score"])
    visible_frames = int(sum(1 for f in flags if f))
    _start, longest = longest_true_run(flags)
    n = max(1, len(flags))
    score = (
        4.0 * visible_frames
        + 2.5 * longest
        + 1.5 * center_sum
    ) / float(n)
    return {
        "score": float(score),
        "visible_frames": visible_frames,
        "longest_visible_streak": int(longest),
        "traj_samples": len(flags),
        "center_bias": float(center_sum / float(n)),
        "visible_ratio": float(visible_frames / float(n)),
    }


def rank_candidates_by_visibility(
    candidates: Iterable[dict[str, Any]],
    traj: Sequence[Sequence[float]],
    *,
    torso_height: float = 1.15,
) -> list[dict[str, Any]]:
    ranked = []
    for cand in candidates:
        vis = score_trajectory_visibility(
            (cand["x"], cand["y"], cand.get("z", 0.0)),
            traj,
            torso_height=torso_height,
        )
        row = dict(cand)
        row["visibility"] = vis
        row["visibility_score"] = float(vis["score"])
        ranked.append(row)
    ranked.sort(
        key=lambda r: (
            -float(r["visibility_score"]),
            -float(r["visibility"]["longest_visible_streak"]),
            -float(r["visibility"]["visible_frames"]),
            -float(r.get("open_m", 0.0)),
        )
    )
    return ranked


def sample_room_interior_points(
    rooms: Sequence[dict[str, Any]],
    *,
    rng: random.Random,
    n_per_room: int = 28,
    margin: float = 0.45,
) -> list[dict[str, Any]]:
    """Uniform XY samples inside serialized room bounds (camera-independent)."""
    out: list[dict[str, Any]] = []
    for room in rooms:
        rid = int(room["id"])
        (x0, y0), (x1, y1) = room_bounds_xy(room)
        cx, cy = room_center_xy(room)
        width = max(0.0, (x1 - x0) - 2.0 * margin)
        height = max(0.0, (y1 - y0) - 2.0 * margin)
        for _ in range(max(0, int(n_per_room))):
            if width <= 1e-3 or height <= 1e-3:
                x, y = cx, cy
            else:
                x = float(x0 + margin + rng.random() * width)
                y = float(y0 + margin + rng.random() * height)
            out.append({"room_id": rid, "x": x, "y": y, "source": "room_interior"})
    return out


def nearest_traj_yaw(
    x: float,
    y: float,
    traj: Sequence[Sequence[float]],
) -> tuple[float, float]:
    """Return (yaw, cam_dist) for the nearest trajectory sample."""
    best_d = 1e18
    best_yaw = 0.0
    for sample in traj:
        d = math.hypot(float(x) - float(sample[0]), float(y) - float(sample[1]))
        if d < best_d:
            best_d = d
            best_yaw = float(sample[3]) if len(sample) > 3 else 0.0
    return best_yaw, float(best_d)
