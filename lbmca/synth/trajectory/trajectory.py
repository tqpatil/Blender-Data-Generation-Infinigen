"""Collision-aware geometric and temporal trajectory utilities.

All distances are metres and all times are seconds.  The module deliberately
depends only on NumPy; SciPy is used opportunistically for spline smoothing.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .types import FreeSpaceGrid, PlannerConfig, TimedPose


Array = np.ndarray
SafetyFn = Callable[..., bool]


def _points(value: Sequence[Sequence[float]] | Array) -> Array:
    points = np.asarray(value, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] not in (2, 3):
        raise ValueError("points must have shape (N, 2) or (N, 3)")
    if len(points) == 0 or not np.all(np.isfinite(points)):
        raise ValueError("points must be non-empty and finite")
    return points


def _cumulative_distance(points: Array) -> Array:
    if len(points) == 1:
        return np.zeros(1, dtype=np.float64)
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def _call_safety(fn: SafetyFn | None, point: Array, time_s: float | None) -> bool:
    if fn is None:
        return True
    try:
        return bool(fn(point, time_s))
    except TypeError:
        return bool(fn(point))


def point_is_safe(
    point: Sequence[float] | Array,
    *,
    grid: FreeSpaceGrid | None = None,
    clearance_m: float = 0.0,
    time_s: float | None = None,
    static_safe: SafetyFn | None = None,
    dynamic_safe: SafetyFn | None = None,
) -> bool:
    """Return whether a point passes every supplied independent safety test."""
    p = np.asarray(point, dtype=np.float64)
    if p.ndim != 1 or p.size not in (2, 3) or not np.all(np.isfinite(p)):
        return False
    if grid is not None:
        cell = grid.world_to_cell(p[:2])
        if not grid.in_bounds(cell) or not bool(grid.free[cell]):
            return False
        if float(grid.esdf_m[cell]) + 1e-12 < float(clearance_m):
            return False
        # Prefer chords that stay near a portal center when inside carved solids.
        solid = grid.solid_occupied()
        if bool(solid[cell]):
            from .free_space import any_portal_aperture_contains

            apertures = grid.metadata.get("portal_apertures") or []
            if apertures and not any_portal_aperture_contains(
                p[:2], apertures, for_validation=True, expand_m=0.15
            ):
                # Allow the chord only when ESDF still looks like a real throat.
                if float(grid.esdf_m[cell]) + 1e-12 < max(float(clearance_m), 0.18):
                    return False
    return _call_safety(static_safe, p, time_s) and _call_safety(
        dynamic_safe, p, time_s
    )


def segment_is_safe(
    start: Sequence[float] | Array,
    end: Sequence[float] | Array,
    *,
    start_time_s: float = 0.0,
    end_time_s: float | None = None,
    sample_step_m: float = 0.025,
    grid: FreeSpaceGrid | None = None,
    clearance_m: float = 0.0,
    static_safe: SafetyFn | None = None,
    dynamic_safe: SafetyFn | None = None,
) -> bool:
    """Conservatively sample a segment in space and time for safety."""
    a = np.asarray(start, dtype=np.float64)
    b = np.asarray(end, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("segment endpoints must have equal one-dimensional shapes")
    if sample_step_m <= 0.0:
        raise ValueError("sample_step_m must be positive")
    length = float(np.linalg.norm(b - a))
    count = max(1, int(np.ceil(length / sample_step_m)))
    t1 = start_time_s if end_time_s is None else float(end_time_s)
    for alpha in np.linspace(0.0, 1.0, count + 1):
        p = (1.0 - alpha) * a + alpha * b
        t = (1.0 - alpha) * start_time_s + alpha * t1
        if not point_is_safe(
            p,
            grid=grid,
            clearance_m=clearance_m,
            time_s=t,
            static_safe=static_safe,
            dynamic_safe=dynamic_safe,
        ):
            return False
    return True


def shortcut_polyline(
    points: Sequence[Sequence[float]] | Array,
    *,
    times_s: Sequence[float] | Array | None = None,
    grid: FreeSpaceGrid | None = None,
    clearance_m: float = 0.0,
    static_safe: SafetyFn | None = None,
    dynamic_safe: SafetyFn | None = None,
    sample_step_m: float = 0.025,
    max_passes: int = 4,
) -> Array:
    """Greedily shortcut a polyline, accepting only fully safe chords.

    Dynamic tests use the original endpoint times, so a shortcut cannot evade
    an obstacle merely by discarding intermediate waypoints.
    """
    path = _points(points)
    if len(path) <= 2:
        return path.copy()
    if times_s is None:
        times = _cumulative_distance(path)
    else:
        times = np.asarray(times_s, dtype=np.float64)
        if times.shape != (len(path),) or np.any(np.diff(times) < 0.0):
            raise ValueError("times_s must be monotonic and match points")

    indices = list(range(len(path)))
    for _ in range(max(1, int(max_passes))):
        reduced = [indices[0]]
        cursor = 0
        while cursor < len(indices) - 1:
            chosen = cursor + 1
            for candidate in range(len(indices) - 1, cursor, -1):
                i, j = indices[cursor], indices[candidate]
                if segment_is_safe(
                    path[i],
                    path[j],
                    start_time_s=float(times[i]),
                    end_time_s=float(times[j]),
                    sample_step_m=sample_step_m,
                    grid=grid,
                    clearance_m=clearance_m,
                    static_safe=static_safe,
                    dynamic_safe=dynamic_safe,
                ):
                    chosen = candidate
                    break
            reduced.append(indices[chosen])
            cursor = chosen
        if reduced == indices:
            break
        indices = reduced
    return path[np.asarray(indices, dtype=np.int64)].copy()


def _distance_to_polyline(samples: Array, path: Array) -> Array:
    if len(path) == 1:
        return np.linalg.norm(samples - path[0], axis=1)
    best = np.full(len(samples), np.inf, dtype=np.float64)
    for a, b in zip(path[:-1], path[1:]):
        edge = b - a
        denom = float(np.dot(edge, edge))
        u = np.zeros(len(samples)) if denom == 0.0 else (
            np.clip(((samples - a) @ edge) / denom, 0.0, 1.0)
        )
        best = np.minimum(best, np.linalg.norm(samples - (a + u[:, None] * edge), axis=1))
    return best


def smooth_polyline(
    points: Sequence[Sequence[float]] | Array,
    *,
    smoothing: float = 0.15,
    trust_radius_m: float = 0.25,
    method: str = "cubic",
    samples_per_m: float = 20.0,
    grid: FreeSpaceGrid | None = None,
    clearance_m: float = 0.0,
    static_safe: SafetyFn | None = None,
    dynamic_safe: SafetyFn | None = None,
    start_time_s: float = 0.0,
    speed_mps: float = 1.0,
    sample_step_m: float = 0.025,
) -> Array:
    """Return a SciPy-smoothed path, or the input when constraints fail.

    Every candidate must remain within ``trust_radius_m`` of the source
    polyline and pass collision checks.  SciPy absence is a supported case.
    """
    path = _points(points)
    if len(path) < 3 or smoothing <= 0.0:
        return path.copy()
    if trust_radius_m < 0.0 or samples_per_m <= 0.0 or speed_mps <= 0.0:
        raise ValueError("trust radius, samples_per_m, and speed must be valid")
    distance = _cumulative_distance(path)
    keep = np.r_[True, np.diff(distance) > 1e-10]
    source = path[keep]
    distance = distance[keep]
    if len(source) < 3 or distance[-1] <= 0.0:
        return path.copy()
    u = distance / distance[-1]
    n = max(len(source), int(np.ceil(distance[-1] * samples_per_m)) + 1)
    uq = np.linspace(0.0, 1.0, n)
    try:
        if method.lower() in {"bspline", "b-spline", "splprep"}:
            from scipy.interpolate import splprep, splev

            degree = min(3, len(source) - 1)
            tck, _ = splprep(
                source.T,
                u=u,
                k=degree,
                s=float(smoothing) * len(source),
            )
            candidate = np.column_stack(splev(uq, tck))
        elif method.lower() in {"cubic", "cubicspline"}:
            from scipy.interpolate import CubicSpline

            cubic = CubicSpline(u, source, axis=0, bc_type="natural")
            raw = np.asarray(cubic(uq), dtype=np.float64)
            linear = np.column_stack(
                [np.interp(uq, u, source[:, d]) for d in range(source.shape[1])]
            )
            candidate = linear + float(np.clip(smoothing, 0.0, 1.0)) * (raw - linear)
        else:
            raise ValueError("method must be 'cubic' or 'bspline'")
    except ImportError:
        return path.copy()
    except (ValueError, TypeError):
        return path.copy()

    candidate[0], candidate[-1] = path[0], path[-1]
    if np.max(_distance_to_polyline(candidate, path), initial=0.0) > trust_radius_m + 1e-12:
        return path.copy()
    candidate_s = _cumulative_distance(candidate)
    for i in range(len(candidate) - 1):
        if not segment_is_safe(
            candidate[i],
            candidate[i + 1],
            start_time_s=start_time_s + candidate_s[i] / speed_mps,
            end_time_s=start_time_s + candidate_s[i + 1] / speed_mps,
            sample_step_m=sample_step_m,
            grid=grid,
            clearance_m=clearance_m,
            static_safe=static_safe,
            dynamic_safe=dynamic_safe,
        ):
            return path.copy()
    return candidate


def chaikin_smooth(
    points: Sequence[Sequence[float]] | Array,
    *,
    iterations: int = 4,
    trust_radius_m: float = 0.25,
    grid: FreeSpaceGrid | None = None,
    clearance_m: float = 0.0,
    dynamic_safe: SafetyFn | None = None,
    start_time_s: float = 0.0,
    speed_mps: float = 1.0,
    sample_step_m: float = 0.025,
) -> Array:
    """Round corners while retaining only collision-safe, trust-region passes."""
    source = _points(points)
    candidate = source.copy()
    accepted = source.copy()
    for _ in range(max(0, int(iterations))):
        rounded = [candidate[0]]
        for left, right in zip(candidate[:-1], candidate[1:]):
            rounded.extend((0.75 * left + 0.25 * right, 0.25 * left + 0.75 * right))
        rounded.append(candidate[-1])
        candidate = np.asarray(rounded, dtype=np.float64)
        if (
            np.max(_distance_to_polyline(candidate, source), initial=0.0)
            > float(trust_radius_m) + 1e-12
        ):
            break
        distance = _cumulative_distance(candidate)
        safe = all(
            segment_is_safe(
                candidate[i],
                candidate[i + 1],
                start_time_s=start_time_s + distance[i] / speed_mps,
                end_time_s=start_time_s + distance[i + 1] / speed_mps,
                sample_step_m=sample_step_m,
                grid=grid,
                clearance_m=clearance_m,
                dynamic_safe=dynamic_safe,
            )
            for i in range(len(candidate) - 1)
        )
        if not safe:
            break
        accepted = candidate.copy()
    return accepted


def time_parameterize(
    points: Sequence[Sequence[float]] | Array,
    *,
    max_speed_mps: float,
    max_accel_mps2: float,
    fps: float | None = None,
    start_time_s: float = 0.0,
    start_speed_mps: float = 0.0,
    end_speed_mps: float = 0.0,
) -> Array:
    """Assign SI timestamps with forward/backward acceleration limits.

    When ``fps`` is supplied, duration is rounded *up* to a frame interval by
    uniformly slowing the trajectory.  This makes exact-FPS output possible
    without repeated endpoint padding.
    """
    path = _points(points)
    if max_speed_mps <= 0.0 or max_accel_mps2 <= 0.0:
        raise ValueError("speed and acceleration limits must be positive")
    if fps is not None and fps <= 0.0:
        raise ValueError("fps must be positive")
    ds = np.linalg.norm(np.diff(path, axis=0), axis=1)
    if len(path) == 1:
        return np.array([float(start_time_s)])
    speed = np.full(len(path), float(max_speed_mps), dtype=np.float64)
    speed[0] = min(max_speed_mps, max(0.0, start_speed_mps))
    speed[-1] = min(max_speed_mps, max(0.0, end_speed_mps))
    for i, length in enumerate(ds):
        speed[i + 1] = min(
            speed[i + 1],
            np.sqrt(max(0.0, speed[i] ** 2 + 2.0 * max_accel_mps2 * length)),
        )
    for i in range(len(ds) - 1, -1, -1):
        speed[i] = min(
            speed[i],
            np.sqrt(max(0.0, speed[i + 1] ** 2 + 2.0 * max_accel_mps2 * ds[i])),
        )
    denom = speed[:-1] + speed[1:]
    dt = np.divide(2.0 * ds, denom, out=np.zeros_like(ds), where=denom > 1e-12)
    times = np.r_[0.0, np.cumsum(dt)]
    if fps is not None and times[-1] > 0.0:
        frame_count = max(1, int(np.ceil(times[-1] * fps - 1e-12)))
        quantized = frame_count / fps
        times *= quantized / times[-1]
    return times + float(start_time_s)


def sample_fixed_fps(
    points: Sequence[Sequence[float]] | Array,
    times_s: Sequence[float] | Array,
    *,
    fps: float,
) -> tuple[Array, Array]:
    """Interpolate at exact frame intervals, never padding duplicate samples."""
    path = _points(points)
    times = np.asarray(times_s, dtype=np.float64)
    if fps <= 0.0 or times.shape != (len(path),) or np.any(np.diff(times) < 0.0):
        raise ValueError("fps must be positive and timestamps monotonic")
    keep = np.r_[True, np.diff(times) > 1e-12]
    path, times = path[keep], times[keep]
    if len(times) == 1:
        return path.copy(), times.copy()
    duration_frames = (times[-1] - times[0]) * fps
    rounded = int(np.rint(duration_frames))
    if not np.isclose(duration_frames, rounded, atol=1e-8):
        raise ValueError("trajectory duration is not an integer number of frames")
    frame_times = times[0] + np.arange(rounded + 1, dtype=np.float64) / fps
    sampled = np.column_stack(
        [np.interp(frame_times, times, path[:, d]) for d in range(path.shape[1])]
    )
    return sampled, frame_times


def build_timed_poses(
    points: Sequence[Sequence[float]] | Array,
    *,
    config: PlannerConfig,
    forward: Sequence[Sequence[float]] | Array | None = None,
    start_time_s: float = 0.0,
    **pose_fields: Any,
) -> list[TimedPose]:
    """Convenience wrapper for parameterization and exact fixed-FPS sampling."""
    path = _points(points)
    times = time_parameterize(
        path,
        max_speed_mps=config.max_speed_mps,
        max_accel_mps2=config.max_accel_mps2,
        fps=config.fps,
        start_time_s=start_time_s,
    )
    sampled, frame_times = sample_fixed_fps(path, times, fps=config.fps)
    if sampled.shape[1] == 2:
        sampled = np.column_stack(
            [sampled, np.full(len(sampled), float(config.eye_height_m))]
        )
    if forward is None:
        delta = np.gradient(sampled, axis=0) if len(sampled) > 1 else np.array([[0, 1, 0]])
        norms = np.linalg.norm(delta, axis=1)
        dirs = np.divide(
            delta,
            norms[:, None],
            out=np.tile(np.array([0.0, 1.0, 0.0]), (len(sampled), 1)),
            where=norms[:, None] > 1e-10,
        )
    else:
        source_forward = _points(forward)
        source_s = np.linspace(0.0, 1.0, len(source_forward))
        sample_s = np.linspace(0.0, 1.0, len(sampled))
        dirs = np.column_stack(
            [np.interp(sample_s, source_s, source_forward[:, d]) for d in range(3)]
        )
    return [
        TimedPose(
            time_s=float(t),
            eye=tuple(float(v) for v in eye),
            forward=tuple(float(v) for v in direction),
            **pose_fields,
        )
        for eye, direction, t in zip(sampled, dirs, frame_times)
    ]


# Clear aliases for callers using verb-oriented naming.
parameterize_time = time_parameterize
resample_fixed_fps = sample_fixed_fps


__all__ = [
    "build_timed_poses",
    "chaikin_smooth",
    "parameterize_time",
    "point_is_safe",
    "resample_fixed_fps",
    "sample_fixed_fps",
    "segment_is_safe",
    "shortcut_polyline",
    "smooth_polyline",
    "time_parameterize",
]
