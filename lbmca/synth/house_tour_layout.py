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
