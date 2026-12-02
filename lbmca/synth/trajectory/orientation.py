"""Forward-vector optimization with spherical interpolation and rate limits."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from .types import ActorCollider, PlannerConfig, TimedPose


Array = np.ndarray
_EPS = 1e-10


def _clamp_xy_to_bounds(
    xy: Array,
    bounds_xy: Sequence[float],
    *,
    inset_m: float = 0.35,
) -> Array:
    x0, y0, x1, y1 = (float(v) for v in bounds_xy)
    lo_x = min(x0, x1) + inset_m
    hi_x = max(x0, x1) - inset_m
    lo_y = min(y0, y1) + inset_m
    hi_y = max(y0, y1) - inset_m
    if hi_x <= lo_x:
        lo_x = hi_x = 0.5 * (x0 + x1)
    if hi_y <= lo_y:
        lo_y = hi_y = 0.5 * (y0 + y1)
    return np.asarray(
        [float(np.clip(xy[0], lo_x, hi_x)), float(np.clip(xy[1], lo_y, hi_y))],
        dtype=np.float64,
    )


def _point_in_bounds_xy(xy: Sequence[float], bounds_xy: Sequence[float], pad: float = 0.05) -> bool:
    x0, y0, x1, y1 = (float(v) for v in bounds_xy)
    lo_x, hi_x = min(x0, x1) - pad, max(x0, x1) + pad
    lo_y, hi_y = min(y0, y1) - pad, max(y0, y1) + pad
    return lo_x <= float(xy[0]) <= hi_x and lo_y <= float(xy[1]) <= hi_y


def clamp_look_pitch(
    eye: Sequence[float],
    look: Sequence[float],
    *,
    max_down_pitch_deg: float = 18.0,
    min_horiz_m: float = 0.75,
    fallback_xy: Sequence[float] | None = None,
) -> Array:
    """Keep look targets from staring into the floor when XY aim is nearby.

    Ensures a minimum horizontal aim distance, then lifts ``look_z`` so downward
    pitch cannot exceed ``max_down_pitch_deg``.
    """
    eye_xyz = np.asarray(eye, dtype=np.float64)
    look_xyz = np.asarray(look, dtype=np.float64).copy()
    delta_xy = look_xyz[:2] - eye_xyz[:2]
    horiz = float(np.linalg.norm(delta_xy))
    if horiz < float(min_horiz_m):
        direction = delta_xy
        if horiz <= _EPS:
            if fallback_xy is not None:
                direction = np.asarray(fallback_xy[:2], dtype=np.float64) - eye_xyz[:2]
            if float(np.linalg.norm(direction)) <= _EPS:
                direction = np.asarray([0.0, 1.0], dtype=np.float64)
        direction = _unit(np.asarray([direction[0], direction[1], 0.0], dtype=np.float64))[:2]
        look_xyz[0] = float(eye_xyz[0] + float(min_horiz_m) * direction[0])
        look_xyz[1] = float(eye_xyz[1] + float(min_horiz_m) * direction[1])
        horiz = float(min_horiz_m)
    max_drop = float(np.tan(np.deg2rad(max_down_pitch_deg))) * horiz
    look_xyz[2] = max(float(look_xyz[2]), float(eye_xyz[2]) - max_drop)
    return look_xyz


def _rotate_xy(vector: Array, angle_rad: float) -> Array:
    cosine = float(np.cos(angle_rad))
    sine = float(np.sin(angle_rad))
    return np.asarray(
        [
            cosine * float(vector[0]) - sine * float(vector[1]),
            sine * float(vector[0]) + cosine * float(vector[1]),
        ],
        dtype=np.float64,
    )


def aabb_ray_distance(
    eye_xy: Sequence[float],
    direction_xy: Sequence[float],
    bounds_xy: Sequence[float],
) -> float:
    """Distance from eye to the AABB boundary along a unit-ish XY ray."""
    origin = np.asarray(eye_xy[:2], dtype=np.float64)
    direction = np.asarray(direction_xy[:2], dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if norm <= _EPS:
        return 0.0
    direction = direction / norm
    x0, y0, x1, y1 = (float(v) for v in bounds_xy)
    lo_x, hi_x = min(x0, x1), max(x0, x1)
    lo_y, hi_y = min(y0, y1), max(y0, y1)
    hits: list[float] = []
    for axis, lo, hi in ((0, lo_x, hi_x), (1, lo_y, hi_y)):
        if abs(float(direction[axis])) <= _EPS:
            continue
        for bound in (lo, hi):
            t = (bound - float(origin[axis])) / float(direction[axis])
            if t <= 1e-4:
                continue
            point = origin + t * direction
            if (
                lo_x - 1e-4 <= float(point[0]) <= hi_x + 1e-4
                and lo_y - 1e-4 <= float(point[1]) <= hi_y + 1e-4
            ):
                hits.append(float(t))
    return min(hits) if hits else 0.0


def _point_in_aperture_xy(
    point_xy: Sequence[float],
    aperture: Mapping[str, Any],
    *,
    expand_m: float = 0.05,
) -> bool:
    """Axis-aligned portal disk/slot test in XY (furniture ignored)."""
    center = np.asarray(aperture.get("center_xy", (0.0, 0.0)), dtype=np.float64)
    delta = np.asarray(point_xy[:2], dtype=np.float64) - center
    half_along = float(aperture.get("half_along_m", 0.35)) + float(expand_m)
    half_through = float(aperture.get("half_through_m", 0.25)) + float(expand_m)
    normal = np.asarray(aperture.get("normal_xy", (1.0, 0.0)), dtype=np.float64)
    nrm = float(np.linalg.norm(normal))
    if nrm <= _EPS:
        return float(np.linalg.norm(delta)) <= half_along + 1e-9
    normal = normal / nrm
    tangent = np.asarray([-normal[1], normal[0]], dtype=np.float64)
    along = abs(float(np.dot(delta, tangent)))
    through = abs(float(np.dot(delta, normal)))
    return along <= half_along + 1e-9 and through <= half_through + 1e-9


def _is_window_aperture(aperture: Mapping[str, Any]) -> bool:
    """True for exterior/window openings that must not count as indoor open space."""
    kind = str(aperture.get("kind", "")).lower()
    if kind in {"window", "indoor_outdoor", "exterior", "outdoor"}:
        return True
    blob = " ".join(
        str(aperture.get(key, ""))
        for key in ("portal_id", "door", "name", "source", "label")
    ).lower()
    if "window" in blob or "casement" in blob or "sash" in blob:
        return True
    return bool(aperture.get("is_window", False))


def indoor_look_apertures(
    apertures: Sequence[Mapping[str, Any]] | None,
) -> list[Mapping[str, Any]]:
    """Keep only interior doorways for look rays (windows count as walls)."""
    if not apertures:
        return []
    kept: list[Mapping[str, Any]] = []
    for aperture in apertures:
        if _is_window_aperture(aperture):
            continue
        room_a = int(aperture.get("room_a", -1))
        room_b = int(aperture.get("room_b", -1))
        if room_a < 0 or room_b < 0 or room_a == room_b:
            continue
        kept.append(aperture)
    return kept


def _point_hits_window(
    point_xy: Sequence[float],
    windows: Sequence[Mapping[str, Any]] | None,
    *,
    expand_m: float = 0.08,
) -> bool:
    if not windows:
        return False
    return any(_point_in_aperture_xy(point_xy, win, expand_m=expand_m) for win in windows)


def clear_view_distance(
    eye_xy: Sequence[float],
    direction_xy: Sequence[float],
    *,
    grid: Any | None = None,
    bounds_xy: Sequence[float] | None = None,
    room_bounds: Sequence[Sequence[float]] | None = None,
    apertures: Sequence[Mapping[str, Any]] | None = None,
    window_occluders: Sequence[Mapping[str, Any]] | None = None,
    max_range_m: float = 12.0,
    walls_only: bool = True,
) -> float:
    """Distance until a wall is hit (furniture/objects are ignored by default).

    ``walls_only=True`` (default) marches through room AABBs and interior door
    apertures only — windows are solid wall, so rays do not continue outdoors.
    Set ``walls_only=False`` to use free-space occupancy (legacy).
    """
    direction = np.asarray(direction_xy[:2], dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if norm <= _EPS:
        return 0.0
    direction = direction / norm
    origin = np.asarray(eye_xy[:2], dtype=np.float64)
    max_range = float(max_range_m)
    look_apertures = indoor_look_apertures(apertures)

    if walls_only:
        bounds_list: list[Sequence[float]] = []
        if room_bounds:
            bounds_list.extend(room_bounds)
        elif bounds_xy is not None:
            bounds_list.append(bounds_xy)
        if not bounds_list and not look_apertures:
            return 0.0
        step = 0.12
        dist = 0.0
        while dist + step <= max_range + 1e-9:
            dist += step
            point = origin + dist * direction
            # Windows are opaque for look: terminate before outdoor leak.
            if _point_hits_window(point, window_occluders):
                return max(float(dist - step), 0.0)
            inside = any(_point_in_bounds_xy(point, b, pad=0.02) for b in bounds_list)
            if not inside and look_apertures:
                # Door throat only bridges if another indoor room is ahead.
                in_door = any(_point_in_aperture_xy(point, ap) for ap in look_apertures)
                if in_door:
                    peek = origin + (dist + 0.40) * direction
                    inside = any(
                        _point_in_bounds_xy(peek, b, pad=0.05) for b in bounds_list
                    )
            if not inside:
                return max(float(dist - step), 0.0)
        return max_range

    # Legacy furniture-aware free-space ray.
    if grid is not None:
        step = max(float(getattr(grid, "resolution_m", 0.05)) * 0.75, 0.04)
        dist = 0.0
        while dist + step <= max_range + 1e-9:
            dist += step
            point = origin + dist * direction
            cell = grid.world_to_cell(point)
            if not grid.in_bounds(cell):
                return float(dist)
            if not bool(grid.free[cell]):
                return max(float(dist - step), 0.0)
        return max_range
    if bounds_xy is not None:
        return min(aabb_ray_distance(origin, direction, bounds_xy), max_range)
    return 0.0


def furthest_visible_direction(
    eye_xy: Sequence[float],
    *,
    bounds_xy: Sequence[float] | None = None,
    grid: Any | None = None,
    room_bounds: Sequence[Sequence[float]] | None = None,
    apertures: Sequence[Mapping[str, Any]] | None = None,
    window_occluders: Sequence[Mapping[str, Any]] | None = None,
    n_samples: int = 48,
    max_range_m: float = 12.0,
    prefer_dir: Sequence[float] | None = None,
    prefer_bonus_m: float = 0.35,
    min_prefer_align: float = -1.0,
    walls_only: bool = True,
) -> tuple[Array, float]:
    """Unit XY direction with the longest indoor wall-clear view from the eye.

    Window hits are heavily down-weighted so the camera prefers interior open
    volume / doorways over staring through glass to the outdoors.
    """
    best_dir = np.asarray([0.0, 1.0], dtype=np.float64)
    best_score = -1.0
    best_dist = 0.0
    prefer = None
    if prefer_dir is not None:
        prefer = np.asarray(prefer_dir[:2], dtype=np.float64)
        if float(np.linalg.norm(prefer)) > _EPS:
            prefer = prefer / float(np.linalg.norm(prefer))
        else:
            prefer = None
    origin = np.asarray(eye_xy[:2], dtype=np.float64)
    samples = max(8, int(n_samples))
    for index in range(samples):
        angle = (2.0 * math.pi * index) / samples
        direction = np.asarray([math.cos(angle), math.sin(angle)], dtype=np.float64)
        if prefer is not None and float(np.dot(direction, prefer)) < float(min_prefer_align):
            continue
        dist = clear_view_distance(
            eye_xy,
            direction,
            grid=grid,
            bounds_xy=bounds_xy,
            room_bounds=room_bounds,
            apertures=apertures,
            window_occluders=window_occluders,
            max_range_m=max_range_m,
            walls_only=walls_only,
        )
        score = float(dist)
        # Windows are already opaque in clear_view_distance (walls). Only punish
        # short outward peeks beside glass — do not discard a long indoor axis
        # that simply ends on a window wall (kitchen north, etc.).
        if window_occluders and dist < 2.25:
            window_hit = False
            for back in (0.0, 0.12, 0.28, 0.55, 0.90):
                probe = origin + max(float(dist) - back, 0.0) * direction
                if _point_hits_window(probe, window_occluders, expand_m=0.28):
                    window_hit = True
                    break
            outward = False
            for win in window_occluders:
                normal = np.asarray(win.get("normal_xy", (0.0, 0.0)), dtype=np.float64)
                nrm = float(np.linalg.norm(normal))
                if nrm <= _EPS:
                    continue
                normal = normal / nrm
                if abs(float(np.dot(direction, normal))) >= 0.48:
                    center = np.asarray(win.get("center_xy", origin), dtype=np.float64)
                    to_win = center - origin
                    if float(np.dot(to_win, direction)) > 0.0:
                        outward = True
                        break
            if window_hit or outward:
                score *= 0.08
        if prefer is not None:
            score += float(prefer_bonus_m) * max(0.0, float(np.dot(direction, prefer)))
        if score > best_score:
            best_score = score
            best_dist = float(dist)
            best_dir = direction
    return best_dir, best_dist


def furthest_wall_direction(
    eye_xy: Sequence[float],
    bounds_xy: Sequence[float],
) -> tuple[Array, float]:
    """Backward-compatible alias: densest AABB-boundary visible direction."""
    return furthest_visible_direction(
        eye_xy,
        bounds_xy=bounds_xy,
        grid=None,
        n_samples=48,
    )


def room_survey_focus(
    eye: Sequence[float],
    *,
    centroid_xy: Sequence[float],
    bounds_xy: Sequence[float] | None = None,
    ahead_xy: Sequence[float] | None = None,
    travel_weight: float = 0.15,
    max_down_pitch_deg: float = 18.0,
    yaw_offset_rad: float = 0.0,
    min_far_align: float = 0.70,
    grid: Any | None = None,
    prefer_dir: Sequence[float] | None = None,
    room_bounds: Sequence[Sequence[float]] | None = None,
    apertures: Sequence[Mapping[str, Any]] | None = None,
    window_occluders: Sequence[Mapping[str, Any]] | None = None,
) -> Array:
    """Look toward the furthest indoor wall-visible open direction.

    Furniture/objects are ignored; windows count as walls. Only interior door
    apertures bridge rooms. Travel blend and yaw sweep stay on the open side.
    """
    del grid  # look uses walls-only; free-space furniture must not bias aim
    eye_xy = np.asarray(eye[:2], dtype=np.float64)
    centroid = np.asarray(centroid_xy[:2], dtype=np.float64)
    far_dir, far_dist = furthest_visible_direction(
        eye_xy,
        bounds_xy=bounds_xy,
        room_bounds=room_bounds,
        apertures=apertures,
        window_occluders=window_occluders,
        n_samples=48,
        prefer_dir=prefer_dir,
        walls_only=True,
    )
    if far_dist <= _EPS:
        through = centroid + 0.85 * (centroid - eye_xy)
        far_dir = None
    else:
        aim_span = max(0.80 * far_dist, 1.50)
        through = eye_xy + aim_span * far_dir
        if bounds_xy is not None:
            # Keep aim inside the room AABB when we have one, but do not
            # collapse a portal look that intentionally leaves the AABB.
            clamped = _clamp_xy_to_bounds(through, bounds_xy, inset_m=0.20)
            if clear_view_distance(
                eye_xy,
                clamped - eye_xy,
                bounds_xy=bounds_xy,
                room_bounds=room_bounds,
                apertures=apertures,
                window_occluders=window_occluders,
                walls_only=True,
            ) >= 0.65 * far_dist:
                through = clamped

    focus_xy = through
    if ahead_xy is not None and float(np.linalg.norm(np.asarray(ahead_xy[:2]) - eye_xy)) > _EPS:
        ahead = np.asarray(ahead_xy[:2], dtype=np.float64)
        w = float(np.clip(travel_weight, 0.0, 1.0))
        blended = (1.0 - w) * through + w * ahead
        if far_dir is None:
            focus_xy = blended
        else:
            to_blend = blended - eye_xy
            blend_norm = float(np.linalg.norm(to_blend))
            if blend_norm > _EPS:
                align = float(np.dot(to_blend / blend_norm, far_dir))
                blend_clear = clear_view_distance(
                    eye_xy,
                    to_blend,
                    bounds_xy=bounds_xy,
                    room_bounds=room_bounds,
                    apertures=apertures,
                    window_occluders=window_occluders,
                    walls_only=True,
                )
                # Accept mild travel bias only if the view stays open.
                if align >= 0.5 * float(min_far_align) and blend_clear >= 0.55 * max(
                    far_dist, 1e-3
                ):
                    focus_xy = blended

    if abs(float(yaw_offset_rad)) > _EPS:
        offset = _rotate_xy(focus_xy - eye_xy, float(yaw_offset_rad))
        if far_dir is not None:
            offset_norm = float(np.linalg.norm(offset))
            if offset_norm > _EPS:
                align = float(np.dot(offset / offset_norm, far_dir))
                if align < float(min_far_align):
                    lateral = np.asarray([-far_dir[1], far_dir[0]], dtype=np.float64)
                    lat = float(np.dot(offset, lateral))
                    far_len = max(float(min_far_align) * offset_norm, 0.45)
                    offset = far_len * far_dir + lat * lateral
        focus_xy = eye_xy + offset

    # Hard guard: if the chosen look still faces a short wall, snap to far view.
    if far_dir is not None and far_dist > _EPS:
        to_focus = focus_xy - eye_xy
        focus_norm = float(np.linalg.norm(to_focus))
        look_clear = (
            clear_view_distance(
                eye_xy,
                to_focus,
                bounds_xy=bounds_xy,
                room_bounds=room_bounds,
                apertures=apertures,
                window_occluders=window_occluders,
                walls_only=True,
            )
            if focus_norm > _EPS
            else 0.0
        )
        align = (
            float(np.dot(to_focus / focus_norm, far_dir)) if focus_norm > _EPS else -1.0
        )
        if (
            focus_norm <= _EPS
            or align < float(min_far_align)
            or look_clear < max(1.25, 0.45 * far_dist)
        ):
            focus_xy = eye_xy + max(0.80 * far_dist, 1.50) * far_dir

    z = float(eye[2]) - 0.08 if len(eye) > 2 else 1.2
    look = np.asarray([focus_xy[0], focus_xy[1], z], dtype=np.float64)
    return clamp_look_pitch(
        eye,
        look,
        max_down_pitch_deg=max_down_pitch_deg,
        fallback_xy=ahead_xy if ahead_xy is not None else centroid_xy,
    )


def _room_progress(
    room_ids: Sequence[int | None],
    times_s: Array,
) -> Array:
    """Normalized 0→1 progress through each contiguous same-room stay."""
    progress = np.zeros(len(room_ids), dtype=np.float64)
    index = 0
    n = len(room_ids)
    while index < n:
        end = index + 1
        while end < n and room_ids[end] == room_ids[index]:
            end += 1
        if end - index == 1 or room_ids[index] is None:
            progress[index:end] = 0.5
        else:
            t0 = float(times_s[index])
            t1 = float(times_s[end - 1])
            span = max(t1 - t0, 1e-9)
            for k in range(index, end):
                progress[k] = (float(times_s[k]) - t0) / span
        index = end
    return progress


def _stable_room_far_axis(
    eye_xy: Sequence[float],
    *,
    bounds_xy: Sequence[float] | None,
    window_occluders: Sequence[Mapping[str, Any]] | None,
    prefer_dir: Sequence[float] | None = None,
    min_prefer_align: float = -1.0,
    apertures: Sequence[Mapping[str, Any]] | None = None,
    allow_door_rays: bool = False,
) -> tuple[Array, float]:
    """Furthest indoor open axis inside one room AABB (windows count as walls).

    When ``allow_door_rays`` is True, interior doorways are treated as open so the
    camera can prefer looking toward the next portal instead of a near wall.
    """
    direction, dist = furthest_visible_direction(
        eye_xy,
        bounds_xy=bounds_xy,
        room_bounds=[bounds_xy] if bounds_xy is not None else None,
        apertures=apertures if allow_door_rays else None,
        window_occluders=window_occluders,
        n_samples=36,
        prefer_dir=prefer_dir,
        prefer_bonus_m=0.55,
        min_prefer_align=min_prefer_align,
        walls_only=True,
    )
    # If a continuity cone emptied the sample set, fall back unconstrained.
    if dist <= _EPS and prefer_dir is not None and float(min_prefer_align) > -1.0 + 1e-9:
        return furthest_visible_direction(
            eye_xy,
            bounds_xy=bounds_xy,
            room_bounds=[bounds_xy] if bounds_xy is not None else None,
            apertures=apertures if allow_door_rays else None,
            window_occluders=window_occluders,
            n_samples=36,
            prefer_dir=prefer_dir,
            prefer_bonus_m=0.55,
            min_prefer_align=-1.0,
            walls_only=True,
        )
    return direction, dist


def _portal_between_rooms(
    apertures: Sequence[Mapping[str, Any]] | None,
    room_a: int | None,
    room_b: int | None,
) -> Mapping[str, Any] | None:
    if apertures is None or room_a is None or room_b is None:
        return None
    a, b = int(room_a), int(room_b)
    best = None
    best_score = -1.0
    for aperture in indoor_look_apertures(apertures):
        ra = int(aperture.get("room_a", -1))
        rb = int(aperture.get("room_b", -1))
        if {ra, rb} != {a, b}:
            continue
        # Prefer wider / better-centered interior doors.
        half = float(aperture.get("half_along_m", 0.35))
        score = half
        if score > best_score:
            best_score = score
            best = aperture
    return best


def portal_aim_direction(
    eye_xy: Sequence[float],
    aperture: Mapping[str, Any],
    *,
    bounds_xy: Sequence[float] | None = None,
    window_occluders: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[Array, float, bool]:
    """Unit XY toward a portal center, clear distance, and whether the door is visible."""
    origin = np.asarray(eye_xy[:2], dtype=np.float64)
    center = np.asarray(aperture.get("center_xy", origin), dtype=np.float64)
    delta = center - origin
    nrm = float(np.linalg.norm(delta))
    if nrm <= _EPS:
        return np.asarray([0.0, 1.0], dtype=np.float64), 0.0, False
    direction = delta / nrm
    dist = clear_view_distance(
        origin,
        direction,
        bounds_xy=bounds_xy,
        apertures=[aperture],
        window_occluders=window_occluders,
        walls_only=True,
        max_range_m=max(nrm + 0.5, 4.0),
    )
    # Visible if we can see most of the way to the portal (doorway counts as open).
    visible = dist >= max(0.55 * nrm, 0.85)
    return direction, float(dist), bool(visible)


def open_side_direction(
    eye_xy: Sequence[float],
    *,
    bounds_xy: Sequence[float] | None,
    window_occluders: Sequence[Mapping[str, Any]] | None = None,
    apertures: Sequence[Mapping[str, Any]] | None = None,
    prefer_dir: Sequence[float] | None = None,
) -> tuple[Array, float]:
    """Longest clear indoor view (the 'more open' side), optionally door-aware."""
    return furthest_visible_direction(
        eye_xy,
        bounds_xy=bounds_xy,
        room_bounds=[bounds_xy] if bounds_xy is not None else None,
        apertures=apertures,
        window_occluders=window_occluders,
        n_samples=48,
        prefer_dir=prefer_dir,
        prefer_bonus_m=0.35 if prefer_dir is not None else 0.0,
        min_prefer_align=-0.15 if prefer_dir is not None else -1.0,
        walls_only=True,
    )


def compose_room_survey_looks(
    eyes: Sequence[Sequence[float]] | Array,
    times_s: Sequence[float] | Array,
    *,
    room_ids: Sequence[int | None],
    room_info: Mapping[int, Mapping[str, Any]],
    actors: Sequence[ActorCollider] | Mapping[str, Sequence[ActorCollider]] = (),
    leave_horizon_s: float = 1.5,
    actor_max_dist_m: float = 8.0,
    travel_weight: float = 0.05,
    max_down_pitch_deg: float = 18.0,
    room_sweep_half_deg: float = 0.0,
    sweep_rate_deg_s: float = 0.0,
    sweep_jitter: float = 0.0,
    rng: np.random.Generator | None = None,
    grid: Any | None = None,
    room_bounds: Sequence[Sequence[float]] | None = None,
    apertures: Sequence[Mapping[str, Any]] | None = None,
    window_occluders: Sequence[Mapping[str, Any]] | None = None,
    handoff_clear_m: float = 7.5,
) -> Array:
    """Build look targets: open-side lock with smooth portal handoff.

    Start each room facing the more-open indoor hemisphere. If the doorway to
    the next room is visible, ease toward it; otherwise hold the open axis and
    slerp to the portal as clearance / path remaining shrinks (no snaps).
    """
    del actors, leave_horizon_s, actor_max_dist_m, room_sweep_half_deg
    del sweep_rate_deg_s, sweep_jitter, rng, grid, room_bounds

    eye = _as_xyz(eyes, "eyes")
    times = np.asarray(times_s, dtype=np.float64)
    if times.shape != (len(eye),):
        raise ValueError("times_s must match eyes")
    if len(room_ids) != len(eye):
        raise ValueError("room_ids must match eyes")

    door_apertures = indoor_look_apertures(apertures)
    looks = np.empty_like(eye)
    index = 0
    prev_dir: Array | None = None
    # Slightly longer handoff window → less doorway jitter.
    handoff_start = max(float(handoff_clear_m), 1.0)
    while index < len(eye):
        end = index + 1
        while end < len(room_ids) and room_ids[end] == room_ids[index]:
            end += 1
        rid = room_ids[index]
        info = room_info.get(int(rid)) if rid is not None else None
        bounds = info.get("bounds_xy") if info is not None else None
        mid = index + (end - index) // 2
        if info is not None:
            centroid = info["centroid_xy"]
        else:
            ahead_i = min(end - 1, mid + max(1, (end - index) // 4))
            centroid = (float(eye[ahead_i][0]), float(eye[ahead_i][1]))

        next_rid = room_ids[end] if end < len(eye) else None
        portal = _portal_between_rooms(door_apertures, rid, next_rid)
        portal_dir = None
        portal_visible = False
        if portal is not None:
            portal_dir, _portal_dist, portal_visible = portal_aim_direction(
                eye[index][:2],
                portal,
                bounds_xy=bounds,
                window_occluders=window_occluders,
            )

        # Next aim: portal first (stable through doorways), else next-room open axis.
        next_dir = None
        if portal_dir is not None:
            next_dir = portal_dir
        elif end < len(eye):
            next_info = (
                room_info.get(int(next_rid)) if next_rid is not None else None
            )
            next_bounds = next_info.get("bounds_xy") if next_info is not None else None
            next_dir, _ = open_side_direction(
                eye[end][:2],
                bounds_xy=next_bounds,
                window_occluders=window_occluders,
                apertures=None,
            )

        # Open-side lock at entry (do not inherit a near-wall bias from next_dir).
        open_dir, open_dist = open_side_direction(
            eye[index][:2],
            bounds_xy=bounds,
            window_occluders=window_occluders,
            apertures=door_apertures if portal_visible else None,
            prefer_dir=portal_dir if portal_visible else None,
        )
        mid_dir, mid_dist = open_side_direction(
            eye[mid][:2],
            bounds_xy=bounds,
            window_occluders=window_occluders,
            apertures=None,
            prefer_dir=open_dir,
        )
        if float(mid_dist) > float(open_dist) + 0.25 and float(
            np.dot(mid_dir, open_dir)
        ) >= -0.15:
            locked_dir, locked_dist = mid_dir, mid_dist
        else:
            locked_dir, locked_dist = open_dir, open_dist

        # If the first portal is already visible, start partway toward it so we
        # don't stare into a short wall when the open axis is orthogonal to travel.
        start_dir = locked_dir
        if portal_visible and portal_dir is not None:
            align = float(np.dot(locked_dir, portal_dir))
            # Soft pull toward the door when open axis is not already door-aligned.
            if align < 0.85:
                a3 = np.asarray([locked_dir[0], locked_dir[1], 0.0], dtype=np.float64)
                b3 = np.asarray([portal_dir[0], portal_dir[1], 0.0], dtype=np.float64)
                # Keep majority open-side; door gets a modest early weight.
                start_dir = slerp(a3, b3, 0.35)[:2]
                nrm = float(np.linalg.norm(start_dir))
                start_dir = start_dir / nrm if nrm > _EPS else locked_dir

        if locked_dist <= 0.35 and bounds is not None:
            locked_dir, locked_dist = furthest_wall_direction(eye[mid][:2], bounds)
            start_dir = locked_dir
        if locked_dist <= 0.35:
            delta = np.asarray(
                [
                    float(centroid[0]) - float(eye[mid][0]),
                    float(centroid[1]) - float(eye[mid][1]),
                ],
                dtype=np.float64,
            )
            nrm = float(np.linalg.norm(delta))
            if nrm <= _EPS:
                ahead = eye[min(mid + 1, len(eye) - 1)][:2] - eye[mid][:2]
                nrm = float(np.linalg.norm(ahead))
                delta = ahead if nrm > _EPS else np.asarray([0.0, 1.0], dtype=np.float64)
                nrm = float(np.linalg.norm(delta))
            locked_dir = (
                delta / nrm if nrm > _EPS else np.asarray([0.0, 1.0], dtype=np.float64)
            )
            locked_dist = 2.0
            start_dir = locked_dir
        if bounds is None and info is None and end - index >= 2:
            travel = eye[end - 1][:2] - eye[index][:2]
            travel_n = float(np.linalg.norm(travel))
            if travel_n > _EPS and float(np.dot(locked_dir, travel / travel_n)) < -0.15:
                locked_dir = travel / travel_n
                locked_dist = max(float(locked_dist), 2.0)
                start_dir = locked_dir
        if next_dir is None:
            next_dir = locked_dir

        # Ease from start_dir → locked open axis over the first ~1s of the stay
        # when the door was not initially visible (user's interpolate case).
        t0 = float(times[index])
        ease_s = 1.15
        remain = np.zeros(end - index, dtype=np.float64)
        acc = 0.0
        for k in range(end - 1, index - 1, -1):
            if k < end - 1:
                acc += float(np.linalg.norm(eye[k + 1][:2] - eye[k][:2]))
            remain[k - index] = acc

        for i in range(index, end):
            # Base lock: open-side (with optional early door bias via start_dir).
            u_ease = float(np.clip((float(times[i]) - t0) / ease_s, 0.0, 1.0))
            u_ease = u_ease * u_ease * (3.0 - 2.0 * u_ease)
            a3 = np.asarray([start_dir[0], start_dir[1], 0.0], dtype=np.float64)
            b3 = np.asarray([locked_dir[0], locked_dir[1], 0.0], dtype=np.float64)
            direction = slerp(a3, b3, u_ease)[:2]
            nrm = float(np.linalg.norm(direction))
            direction = direction / nrm if nrm > _EPS else locked_dir

            dist = clear_view_distance(
                eye[i][:2],
                direction,
                bounds_xy=bounds,
                apertures=door_apertures,
                window_occluders=window_occluders,
                walls_only=True,
            )
            path_left = float(remain[i - index])
            # Prefer path remaining for handoff so we don't whip toward the door
            # solely because the open-side wall is close beside us.
            trigger = 0.65 * path_left + 0.35 * float(dist)
            if end < len(eye) and trigger < handoff_start:
                blend = 1.0 - trigger / handoff_start
                blend = float(np.clip(blend, 0.0, 1.0))
                blend = blend * blend * (3.0 - 2.0 * blend)
                # Cap early handoff so doorway turns stay gradual.
                blend = min(blend, 0.92)
                a3 = np.asarray([direction[0], direction[1], 0.0], dtype=np.float64)
                b3 = np.asarray([next_dir[0], next_dir[1], 0.0], dtype=np.float64)
                s = slerp(a3, b3, blend)
                direction = np.asarray([s[0], s[1]], dtype=np.float64)
                nrm = float(np.linalg.norm(direction))
                direction = direction / nrm if nrm > _EPS else locked_dir
            if dist < 0.5:
                dist = max(float(locked_dist), 1.5)
            aim_span = max(0.85 * max(float(dist), 2.5), 2.0)
            ahead = eye[min(i + 1, len(eye) - 1)]
            focus_xy = eye[i][:2] + aim_span * direction
            if travel_weight > _EPS:
                w = float(np.clip(travel_weight, 0.0, 0.12))
                focus_xy = (1.0 - w) * focus_xy + w * ahead[:2]
            look = np.asarray(
                [float(focus_xy[0]), float(focus_xy[1]), float(eye[i][2]) - 0.06],
                dtype=np.float64,
            )
            looks[i] = clamp_look_pitch(
                eye[i],
                look,
                max_down_pitch_deg=max_down_pitch_deg,
                fallback_xy=ahead,
            )
        prev_dir = locked_dir
        index = end
    return looks


def _unit(vector: Array, fallback: Array | None = None) -> Array:
    norm = float(np.linalg.norm(vector))
    if norm > _EPS:
        return vector / norm
    if fallback is not None:
        return np.asarray(fallback, dtype=np.float64).copy()
    return np.array([0.0, 1.0, 0.0], dtype=np.float64)


def slerp(
    start: Sequence[float] | Array,
    end: Sequence[float] | Array,
    fraction: float,
) -> Array:
    """Spherically interpolate unit directions, including antipodal inputs."""
    a = _unit(np.asarray(start, dtype=np.float64))
    b = _unit(np.asarray(end, dtype=np.float64), a)
    amount = float(np.clip(fraction, 0.0, 1.0))
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 1.0 - 1e-8:
        return _unit((1.0 - amount) * a + amount * b, a)
    if dot < -1.0 + 1e-8:
        basis = np.eye(3)[int(np.argmin(np.abs(a)))]
        orthogonal = _unit(np.cross(a, basis))
        return _unit(np.cos(np.pi * amount) * a + np.sin(np.pi * amount) * orthogonal)
    angle = float(np.arccos(dot))
    scale = np.sin(angle)
    return _unit(
        np.sin((1.0 - amount) * angle) / scale * a
        + np.sin(amount * angle) / scale * b
    )


def angular_distance(a: Sequence[float] | Array, b: Sequence[float] | Array) -> float:
    """Unsigned angular separation in radians."""
    ua = _unit(np.asarray(a, dtype=np.float64))
    ub = _unit(np.asarray(b, dtype=np.float64), ua)
    return float(np.arccos(np.clip(np.dot(ua, ub), -1.0, 1.0)))


def _as_xyz(values: Sequence[Sequence[float]] | Array, name: str) -> Array:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 3 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must have finite shape (N, 3)")
    return result


def clamp_forward_pitch(
    forward: Sequence[float] | Array,
    *,
    max_down_pitch_deg: float = 18.0,
    max_up_pitch_deg: float = 25.0,
) -> Array:
    """Clamp a unit forward so pitch stays within cinematic bounds.

    Needed after look/velocity blends: looking back into a room while walking
    out cancels horizontal components and amplifies a small downward residual.
    """
    direction = _unit(np.asarray(forward, dtype=np.float64))
    horiz = float(np.linalg.norm(direction[:2]))
    pitch = float(np.arctan2(-direction[2], max(horiz, _EPS)))
    lo = -float(np.deg2rad(max_up_pitch_deg))
    hi = float(np.deg2rad(max_down_pitch_deg))
    pitch = float(np.clip(pitch, lo, hi))
    if horiz <= _EPS:
        # Degenerate: rebuild from yaw of previous-ish XY or default +Y.
        yaw_xy = np.asarray([0.0, 1.0], dtype=np.float64)
    else:
        yaw_xy = direction[:2] / horiz
    return _unit(
        np.asarray(
            [
                yaw_xy[0] * float(np.cos(pitch)),
                yaw_xy[1] * float(np.cos(pitch)),
                -float(np.sin(pitch)),
            ],
            dtype=np.float64,
        )
    )


def desired_forwards(
    eyes: Sequence[Sequence[float]] | Array,
    *,
    look_targets: Sequence[Sequence[float]] | Array | None = None,
    look_weight: float = 0.25,
    velocity_weight: float = 0.75,
    initial_forward: Sequence[float] = (0.0, 1.0, 0.0),
    stationary_epsilon_m: float = 1e-4,
    max_down_pitch_deg: float = 18.0,
) -> Array:
    """Blend look-target and velocity directions.

    A stationary sample retains its preceding direction.  In particular, a
    moving look target cannot cause camera rotation while the eye is frozen.
    """
    eye = _as_xyz(eyes, "eyes")
    if len(eye) == 0:
        return np.empty((0, 3), dtype=np.float64)
    target = None if look_targets is None else _as_xyz(look_targets, "look_targets")
    if target is not None and len(target) != len(eye):
        raise ValueError("look_targets must match eyes")
    if look_weight < 0.0 or velocity_weight < 0.0:
        raise ValueError("orientation weights cannot be negative")

    velocity = np.zeros_like(eye)
    if len(eye) > 1:
        velocity[0] = eye[1] - eye[0]
        velocity[-1] = eye[-1] - eye[-2]
    if len(eye) > 2:
        velocity[1:-1] = eye[2:] - eye[:-2]

    result = np.empty_like(eye)
    previous = _unit(np.asarray(initial_forward, dtype=np.float64))
    for i in range(len(eye)):
        eye_motion = 0.0 if i == 0 else float(np.linalg.norm(eye[i] - eye[i - 1]))
        if i > 0 and eye_motion <= stationary_epsilon_m:
            result[i] = previous
            continue
        components = np.zeros(3, dtype=np.float64)
        if target is not None:
            look = target[i] - eye[i]
            if np.linalg.norm(look) > _EPS:
                components += look_weight * _unit(look)
        if np.linalg.norm(velocity[i]) > _EPS:
            components += velocity_weight * _unit(velocity[i])
        previous = clamp_forward_pitch(
            _unit(components, previous),
            max_down_pitch_deg=max_down_pitch_deg,
        )
        result[i] = previous
    return result


def constrain_angular_rates(
    desired: Sequence[Sequence[float]] | Array,
    times_s: Sequence[float] | Array,
    *,
    max_angular_velocity_rad_s: float,
    max_angular_acceleration_rad_s2: float,
    initial_forward: Sequence[float] | Array | None = None,
    turn_rate_jitter: float = 0.0,
    rng: np.random.Generator | None = None,
    eyes: Sequence[Sequence[float]] | Array | None = None,
    grid: Any | None = None,
    bounds_by_index: Sequence[Sequence[float] | None] | None = None,
    near_wall_clear_m: float = 1.35,
    room_ids: Sequence[int | None] | None = None,
    room_catchup_rad_s: float | None = None,
    room_catchup_s: float = 0.65,
) -> Array:
    """Track desired directions with a constant cruise turn (no snaps).

    Room-boundary catch-up boosts are ignored — look handoff must come from
    pre-blended targets, not instantaneous yaw resets.
    """
    del eyes, grid, bounds_by_index, near_wall_clear_m  # unused; smooth tracking only
    del room_ids, room_catchup_rad_s, room_catchup_s  # no snap / no catch-up boost
    target = _as_xyz(desired, "desired")
    times = np.asarray(times_s, dtype=np.float64)
    if times.shape != (len(target),):
        raise ValueError("times_s must match desired")
    if len(target) > 1 and np.any(np.diff(times) <= 0.0):
        raise ValueError("times_s must be strictly increasing")
    if max_angular_velocity_rad_s <= 0.0 or max_angular_acceleration_rad_s2 <= 0.0:
        raise ValueError("angular limits must be positive")
    if len(target) == 0:
        return target.copy()

    result = np.empty_like(target)
    result[0] = _unit(
        target[0] if initial_forward is None else np.asarray(initial_forward, dtype=np.float64)
    )
    # Constant cruise for the whole clip.
    cruise = 0.90 * float(max_angular_velocity_rad_s)
    previous_rate = 0.0
    del turn_rate_jitter, rng  # constant cruise — ignore jitter knobs
    vmax = float(max_angular_velocity_rad_s)
    accel = float(max_angular_acceleration_rad_s2)

    def stopping_distance(rate: float, dt: float) -> float:
        decrement = accel * dt
        distance = 0.0
        while rate > _EPS:
            distance += rate * dt
            rate -= decrement
        return distance

    def stopping_rate(distance: float, dt: float) -> float:
        low, high = 0.0, vmax
        for _ in range(40):
            middle = 0.5 * (low + high)
            if stopping_distance(middle, dt) <= distance:
                low = middle
            else:
                high = middle
        return low

    for i in range(1, len(target)):
        dt = float(times[i] - times[i - 1])
        remaining = angular_distance(result[i - 1], target[i])
        rate_limit = min(vmax, cruise)
        if remaining > rate_limit * dt * 1.5:
            requested_rate = rate_limit
        else:
            requested_rate = min(rate_limit, remaining / dt, stopping_rate(remaining, dt))
        lower = max(0.0, previous_rate - accel * dt)
        upper = min(vmax, previous_rate + accel * dt)
        rate = float(np.clip(requested_rate, lower, upper))
        step = min(remaining, rate * dt)
        result[i] = slerp(
            result[i - 1],
            target[i],
            1.0 if remaining <= _EPS else step / remaining,
        )
        previous_rate = angular_distance(result[i - 1], result[i]) / max(dt, _EPS)
    return result


def smooth_look_targets(
    eyes: Sequence[Sequence[float]] | Array,
    looks: Sequence[Sequence[float]] | Array,
    times_s: Sequence[float] | Array,
    *,
    max_look_turn_deg_s: float = 28.0,
    passes: int = 1,
    room_ids: Sequence[int | None] | None = None,
    room_info: Mapping[int, Mapping[str, Any]] | None = None,
    window_occluders: Sequence[Mapping[str, Any]] | None = None,
    room_catchup_deg_s: float = 55.0,
    room_catchup_s: float = 0.65,
    near_wall_clear_m: float = 5.25,
) -> Array:
    """Temporally smooth look points with a constant cruise turn (no snaps).

    Room catch-up / hard resets are disabled; handoff must already be baked into
    the desired looks. Soft near-wall nudge only slerps toward a safer axis.
    """
    del room_catchup_deg_s, room_catchup_s  # constant cruise only
    eye = _as_xyz(eyes, "eyes")
    look = _as_xyz(looks, "looks")
    times = np.asarray(times_s, dtype=np.float64)
    if len(look) != len(eye) or times.shape != (len(eye),):
        raise ValueError("eyes, looks, and times_s must match")
    if len(eye) == 0:
        return look.copy()
    if room_ids is not None and len(room_ids) != len(eye):
        raise ValueError("room_ids must match eyes")

    cruise = float(np.deg2rad(max_look_turn_deg_s))
    rate_cap = np.full(len(eye), cruise, dtype=np.float64)

    current = look.copy()
    desired = look.copy()
    for _ in range(max(1, int(passes))):
        directions = np.empty_like(eye)
        distances = np.empty(len(eye), dtype=np.float64)
        for i in range(len(eye)):
            delta = current[i] - eye[i]
            distances[i] = float(np.linalg.norm(delta))
            directions[i] = _unit(
                delta if distances[i] > _EPS else np.asarray([0.0, 1.0, 0.0])
            )

        smoothed = np.empty_like(directions)
        smoothed[0] = _unit(desired[0] - eye[0])
        for i in range(1, len(directions)):
            dt = max(float(times[i] - times[i - 1]), _EPS)
            target_dir = directions[i]
            remaining = angular_distance(smoothed[i - 1], target_dir)
            step = min(remaining, float(rate_cap[i]) * dt)
            smoothed[i] = slerp(
                smoothed[i - 1],
                target_dir,
                1.0 if remaining <= _EPS else step / remaining,
            )

            # Soft near-wall nudge (slerped) — never hard-retarget.
            if room_info is not None and near_wall_clear_m > 0.0:
                rid = room_ids[i] if room_ids is not None else None
                info = room_info.get(int(rid)) if rid is not None else None
                bounds = info.get("bounds_xy") if info is not None else None
                if bounds is not None:
                    aim_clear = clear_view_distance(
                        eye[i][:2],
                        smoothed[i][:2],
                        bounds_xy=bounds,
                        window_occluders=window_occluders,
                        walls_only=True,
                    )
                    desired_dir = _unit(desired[i] - eye[i])
                    aim_vs_desired = float(np.dot(smoothed[i], desired_dir))
                    if (
                        aim_clear < float(near_wall_clear_m)
                        and aim_vs_desired < 0.55
                    ):
                        far_dir, far_dist = _stable_room_far_axis(
                            eye[i][:2],
                            bounds_xy=bounds,
                            window_occluders=window_occluders,
                            prefer_dir=desired_dir[:2],
                            min_prefer_align=0.15,
                        )
                        if far_dist >= 2.0 * max(aim_clear, 0.25):
                            safer = _unit(
                                np.asarray(
                                    [far_dir[0], far_dir[1], 0.0], dtype=np.float64
                                )
                            )
                            nudge = angular_distance(smoothed[i], safer)
                            step_n = min(nudge, float(rate_cap[i]) * dt)
                            smoothed[i] = slerp(
                                smoothed[i],
                                safer,
                                1.0 if nudge <= _EPS else step_n / nudge,
                            )

        dist_smooth = float(distances[0])
        out = np.empty_like(current)
        out[0] = eye[0] + max(dist_smooth, 1.25) * smoothed[0]
        for i in range(1, len(eye)):
            dt = max(float(times[i] - times[i - 1]), _EPS)
            alpha = 1.0 - float(np.exp(-dt / 0.35))
            dist_smooth = (1.0 - alpha) * dist_smooth + alpha * float(distances[i])
            out[i] = eye[i] + max(dist_smooth, 1.25) * smoothed[i]
        current = out
    return current


def optimize_forwards(
    eyes: Sequence[Sequence[float]] | Array,
    times_s: Sequence[float] | Array,
    *,
    look_targets: Sequence[Sequence[float]] | Array | None = None,
    look_weight: float = 0.25,
    velocity_weight: float = 0.75,
    initial_forward: Sequence[float] = (0.0, 1.0, 0.0),
    stationary_epsilon_m: float = 1e-4,
    max_turn_deg_s: float = 90.0,
    max_turn_accel_deg_s2: float = 300.0,
    max_down_pitch_deg: float = 18.0,
    turn_rate_jitter: float = 0.0,
    rng: np.random.Generator | None = None,
    grid: Any | None = None,
    bounds_by_index: Sequence[Sequence[float] | None] | None = None,
    room_ids: Sequence[int | None] | None = None,
    room_catchup_deg_s: float = 55.0,
    room_catchup_s: float = 0.65,
) -> Array:
    """Optimize look/velocity forward vectors and enforce both turn caps."""
    desired = desired_forwards(
        eyes,
        look_targets=look_targets,
        look_weight=look_weight,
        velocity_weight=velocity_weight,
        initial_forward=initial_forward,
        stationary_epsilon_m=stationary_epsilon_m,
        max_down_pitch_deg=max_down_pitch_deg,
    )
    if len(desired) <= 1:
        return np.asarray(
            [clamp_forward_pitch(d, max_down_pitch_deg=max_down_pitch_deg) for d in desired],
            dtype=np.float64,
        )
    constrained = constrain_angular_rates(
        desired,
        times_s,
        max_angular_velocity_rad_s=np.deg2rad(max_turn_deg_s),
        max_angular_acceleration_rad_s2=np.deg2rad(max_turn_accel_deg_s2),
        initial_forward=initial_forward,
        turn_rate_jitter=turn_rate_jitter,
        rng=rng,
        eyes=eyes,
        grid=grid,
        bounds_by_index=bounds_by_index,
        room_ids=room_ids,
        room_catchup_rad_s=np.deg2rad(room_catchup_deg_s),
        room_catchup_s=room_catchup_s,
    )
    return np.asarray(
        [clamp_forward_pitch(d, max_down_pitch_deg=max_down_pitch_deg) for d in constrained],
        dtype=np.float64,
    )


def orient_poses(
    poses: Sequence[TimedPose],
    *,
    look_targets: Sequence[Sequence[float]] | Array | None = None,
    config: PlannerConfig | None = None,
    **kwargs: Any,
) -> list[TimedPose]:
    """Return copies of poses carrying optimized forward vectors."""
    if not poses:
        return []
    cfg = config or PlannerConfig()
    eyes = np.asarray([pose.eye for pose in poses], dtype=np.float64)
    times = np.asarray([pose.time_s for pose in poses], dtype=np.float64)
    room_ids = kwargs.get("room_ids")
    room_info = kwargs.pop("room_info", None)
    window_occluders = kwargs.pop("window_occluders", None)
    # Drop unused hard-guard knobs; handoff is baked into look targets.
    kwargs.pop("near_wall_clear_m", None)
    kwargs.pop("room_info", None)
    del room_info, window_occluders, room_ids
    options: dict[str, Any] = {
        "initial_forward": poses[0].forward,
        "max_turn_deg_s": cfg.max_turn_deg_s,
        "max_turn_accel_deg_s2": cfg.max_turn_accel_deg_s2,
    }
    options.update(kwargs)
    forwards = optimize_forwards(
        eyes,
        times,
        look_targets=look_targets,
        **options,
    )

    return [
        replace(pose, forward=tuple(float(value) for value in forward))
        for pose, forward in zip(poses, forwards)
    ]


optimize_orientation = optimize_forwards
slerp_vectors = slerp


__all__ = [
    "angular_distance",
    "clamp_forward_pitch",
    "clamp_look_pitch",
    "compose_room_survey_looks",
    "constrain_angular_rates",
    "desired_forwards",
    "optimize_forwards",
    "optimize_orientation",
    "orient_poses",
    "aabb_ray_distance",
    "clear_view_distance",
    "furthest_visible_direction",
    "indoor_look_apertures",
    "furthest_wall_direction",
    "room_survey_focus",
    "smooth_look_targets",
    "slerp",
    "slerp_vectors",
]
