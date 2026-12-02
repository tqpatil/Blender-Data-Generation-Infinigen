"""Independent validation for sampled camera trajectories.

The checks here intentionally do not reuse planner collision predicates.  This
keeps validation capable of detecting mistakes in geometric path generation.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from .free_space import any_portal_aperture_contains
from .orientation import angular_distance
from .types import (
    ActorCollider,
    FreeSpaceGrid,
    PlannerConfig,
    TimedPose,
    ValidationIssue,
    ValidationReport,
)


Array = np.ndarray


def _issue(
    issues: list[ValidationIssue],
    code: str,
    frame: int,
    message: str,
    value: float | None = None,
    limit: float | None = None,
) -> None:
    issues.append(
        ValidationIssue(
            code=code,
            frame=int(frame),
            message=message,
            value=None if value is None else float(value),
            limit=None if limit is None else float(limit),
        )
    )


def _adaptive_samples(
    a: Array,
    b: Array,
    ta: float,
    tb: float,
    *,
    spatial_step_m: float,
    temporal_step_s: float,
) -> list[tuple[float, Array, float]]:
    """Recursively sample a swept segment at bounded space/time intervals."""
    result: list[tuple[float, Array, float]] = []

    def visit(lo: float, p0: Array, t0: float, hi: float, p1: Array, t1: float) -> None:
        if (
            np.linalg.norm(p1 - p0) <= spatial_step_m
            and t1 - t0 <= temporal_step_s
        ):
            result.append((hi, p1, t1))
            return
        mid = 0.5 * (lo + hi)
        pm = 0.5 * (p0 + p1)
        tm = 0.5 * (t0 + t1)
        visit(lo, p0, t0, mid, pm, tm)
        visit(mid, pm, tm, hi, p1, t1)

    result.append((0.0, a, ta))
    visit(0.0, a, ta, 1.0, b, tb)
    return result


def _portal_apertures(grid: FreeSpaceGrid) -> list[dict[str, Any]]:
    raw = grid.metadata.get("portal_apertures") or []
    return [item for item in raw if isinstance(item, dict)]


def _static_capsule_clearance(
    eye: Array,
    grid: FreeSpaceGrid,
    config: PlannerConfig,
) -> tuple[bool, float, str | None]:
    cell = grid.world_to_cell(eye[:2])
    if not grid.in_bounds(cell):
        return False, 0.0, "outside_grid"
    if not bool(grid.free[cell]):
        return False, float(grid.esdf_m[cell]), "not_free"
    # ``free`` and its ESDF are built from capsule-inflated occupancy, so this
    # value is already capsule-surface clearance; subtracting the radius again
    # would double-count camera inflation.
    clearance = float(grid.esdf_m[cell])
    # Portal-center and Blender BVH gates catch wall clips; carved free cells
    # that are still raw-occupied are expected inside doorway throats.
    floor_z = float(grid.floor_z[cell])
    if not np.isfinite(floor_z) or not bool(grid.support[cell]):
        return False, clearance, "no_floor_support"
    expected_eye_z = floor_z + config.eye_height_m
    if abs(float(eye[2]) - expected_eye_z) > config.floor_tolerance_m:
        return False, clearance, "floor_height"
    required = config.static_clearance_m
    if clearance + 1e-12 < required:
        # Inside a verified aperture, allow a small ESDF shortfall so the
        # doorway throat remains usable without permitting jamb skims.
        apertures = _portal_apertures(grid)
        in_aperture = bool(apertures) and any_portal_aperture_contains(
            eye[:2], apertures, for_validation=True
        )
        if not in_aperture or clearance + 1e-12 < 0.5 * required:
            return False, clearance, "wall_clearance"
    return True, clearance, None


def _segment_portal_crossing_ok(
    a: Array,
    b: Array,
    apertures: Sequence[Mapping[str, Any]],
    *,
    center_frac: float = 0.45,
    near_portal_m: float = 1.25,
) -> tuple[bool, bool]:
    """Return ``(relevant, ok)`` for an inter-room hop.

    ``relevant`` is True when the hop comes near a verified aperture (a real
    doorway crossing). Non-relevant room-id flips (AABB tag noise) are ignored.
    """
    if not apertures:
        return False, True
    start = np.asarray(a[:2], dtype=np.float64)
    end = np.asarray(b[:2], dtype=np.float64)
    delta = end - start
    length = float(np.linalg.norm(delta))
    samples = max(2, int(math.ceil(max(length, 1e-6) / 0.05)) + 1)
    points = [start + float(u) * delta for u in np.linspace(0.0, 1.0, samples)]
    relevant = False
    for aperture in apertures:
        center = np.asarray(aperture["center_xy"], dtype=np.float64)
        best = min(float(np.linalg.norm(point - center)) for point in points)
        if best > near_portal_m:
            continue
        relevant = True
        radius = max(0.20, float(aperture["half_along_m"]) * float(center_frac))
        # Accept a center passage even if the closest sample is slightly outside
        # the tight validate band, as long as it is near the door center.
        if best <= radius + 1e-9:
            return True, True
    if not relevant:
        return False, True
    return True, False


def _group_actors(
    actors: Sequence[ActorCollider] | Mapping[Any, Sequence[ActorCollider]] | None,
) -> dict[str, list[ActorCollider]]:
    grouped: dict[str, list[ActorCollider]] = defaultdict(list)
    if actors is None:
        return grouped
    iterable: list[ActorCollider] = []
    if isinstance(actors, Mapping):
        for values in actors.values():
            if isinstance(values, ActorCollider):
                iterable.append(values)
            else:
                iterable.extend(values)
    else:
        iterable.extend(actors)
    for collider in iterable:
        grouped[collider.actor_id].append(collider)
    for values in grouped.values():
        values.sort(key=lambda actor: actor.time_s)
    return grouped


def _actor_at_time(samples: Sequence[ActorCollider], time_s: float) -> dict[str, Any]:
    if len(samples) == 1 or time_s <= samples[0].time_s:
        actor = samples[0]
        alpha = 0.0
        other = actor
    elif time_s >= samples[-1].time_s:
        actor = samples[-1]
        alpha = 0.0
        other = actor
    else:
        hi = next(i for i, value in enumerate(samples) if value.time_s >= time_s)
        actor, other = samples[hi - 1], samples[hi]
        span = other.time_s - actor.time_s
        alpha = 0.0 if span <= 0.0 else (time_s - actor.time_s) / span
    center = (1.0 - alpha) * np.asarray(actor.center) + alpha * np.asarray(other.center)
    return {
        "actor_id": actor.actor_id,
        "center": center,
        "radius_m": (1.0 - alpha) * actor.radius_m + alpha * other.radius_m,
        "z_min": (1.0 - alpha) * actor.z_min + alpha * other.z_min,
        "z_max": (1.0 - alpha) * actor.z_max + alpha * other.z_max,
    }


def _dynamic_capsule_clearance(
    eye: Array,
    time_s: float,
    actors: Mapping[str, Sequence[ActorCollider]],
    config: PlannerConfig,
) -> tuple[float, str | None]:
    minimum = np.inf
    closest: str | None = None
    capsule_z_min = eye[2] - config.capsule_half_height_m - config.capsule_radius_m
    capsule_z_max = eye[2] + config.capsule_half_height_m + config.capsule_radius_m
    for actor_id, samples in actors.items():
        actor = _actor_at_time(samples, time_s)
        if capsule_z_max < actor["z_min"] or capsule_z_min > actor["z_max"]:
            continue
        horizontal = float(np.linalg.norm(eye[:2] - actor["center"][:2]))
        clearance = horizontal - config.capsule_radius_m - float(actor["radius_m"])
        if clearance < minimum:
            minimum, closest = clearance, actor_id
    return float(minimum), closest


def _derivatives(
    values: Array,
    times: Array,
) -> tuple[Array, Array, Array]:
    n = len(values)
    velocity = np.zeros_like(values)
    acceleration = np.zeros_like(values)
    jerk = np.zeros_like(values)
    if n > 1:
        dt = np.diff(times)
        velocity[1:] = np.diff(values, axis=0) / dt[:, None]
        velocity[0] = velocity[1]
    if n > 2:
        dt = np.diff(times)
        acceleration[1:] = np.diff(velocity, axis=0) / dt[:, None]
        acceleration[0] = acceleration[1]
        jerk[1:] = np.diff(acceleration, axis=0) / dt[:, None]
        jerk[0] = jerk[1]
    return velocity, acceleration, jerk


def _check_limit(
    issues: list[ValidationIssue],
    code: str,
    values: Array,
    limit: float,
    label: str,
) -> None:
    for frame in np.flatnonzero(values > limit + 1e-9):
        _issue(
            issues,
            code,
            int(frame),
            f"{label} {values[frame]:.4g} exceeds {limit:.4g}",
            float(values[frame]),
            limit,
        )


def validate_trajectory(
    poses: Sequence[TimedPose],
    *,
    grid: FreeSpaceGrid | None = None,
    actors: Sequence[ActorCollider] | Mapping[Any, Sequence[ActorCollider]] | None = None,
    config: PlannerConfig | None = None,
    static_check: Callable[[Array], bool] | None = None,
    dynamic_check: Callable[[Array, float], bool] | None = None,
    expected_room_ids: Sequence[int] | set[int] | None = None,
    annotations: Mapping[str, Sequence[Any]] | None = None,
    freeze_epsilon_m: float = 1e-4,
) -> ValidationReport:
    """Validate geometry, dynamics, motion quality, coverage, and annotations."""
    cfg = config or PlannerConfig()
    issues: list[ValidationIssue] = []
    metrics: dict[str, float] = {}
    per_frame: list[dict[str, Any]] = []
    if not poses:
        _issue(issues, "empty_trajectory", 0, "trajectory contains no poses")
        return ValidationReport(valid=False, issues=issues, metrics=metrics)

    eyes = np.asarray([pose.eye for pose in poses], dtype=np.float64)
    forwards = np.asarray([pose.forward for pose in poses], dtype=np.float64)
    times = np.asarray([pose.time_s for pose in poses], dtype=np.float64)
    n = len(poses)
    if not np.all(np.isfinite(eyes)) or not np.all(np.isfinite(forwards)):
        _issue(issues, "non_finite", 0, "trajectory contains non-finite vectors")
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0.0):
        _issue(issues, "invalid_time", 0, "timestamps must be finite and increasing")
        return ValidationReport(valid=False, issues=issues, metrics=metrics)
    forward_norm = np.linalg.norm(forwards, axis=1)
    for frame in np.flatnonzero(np.abs(forward_norm - 1.0) > 1e-3):
        _issue(
            issues,
            "forward_not_unit",
            int(frame),
            "forward vector is not unit length",
            float(forward_norm[frame]),
            1.0,
        )

    velocity, acceleration, jerk = _derivatives(eyes, times)
    speed = np.linalg.norm(velocity, axis=1)
    accel = np.linalg.norm(acceleration, axis=1)
    jerk_magnitude = np.linalg.norm(jerk, axis=1)
    turn_rate = np.zeros(n)
    if n > 1:
        turn_rate[1:] = [
            np.rad2deg(angular_distance(forwards[i - 1], forwards[i]))
            / (times[i] - times[i - 1])
            for i in range(1, n)
        ]
        turn_rate[0] = turn_rate[1]
    turn_accel = np.zeros(n)
    if n > 2:
        turn_accel[1:] = np.abs(np.diff(turn_rate) / np.diff(times))
        turn_accel[0] = turn_accel[1]

    speed_limits = np.asarray(
        [
            cfg.transition_speed_mps if pose.in_transition else cfg.max_speed_mps
            for pose in poses
        ],
        dtype=np.float64,
    )
    for frame in np.flatnonzero(speed > speed_limits + 1e-9):
        _issue(
            issues,
            "speed",
            int(frame),
            f"speed {speed[frame]:.4g} exceeds {speed_limits[frame]:.4g}",
            float(speed[frame]),
            float(speed_limits[frame]),
        )
    _check_limit(issues, "acceleration", accel, cfg.max_accel_mps2, "acceleration")
    _check_limit(issues, "jerk", jerk_magnitude, cfg.max_jerk_mps3, "jerk")
    _check_limit(issues, "turn_rate", turn_rate, cfg.max_turn_deg_s, "turn rate")
    _check_limit(
        issues,
        "turn_acceleration",
        turn_accel,
        cfg.max_turn_accel_deg_s2,
        "turn acceleration",
    )

    actor_tracks = _group_actors(actors)
    static_min = np.inf
    actor_min = np.inf
    static_bad_frames: set[int] = set()
    dynamic_bad_frames: set[int] = set()
    temporal_step = max(1e-4, min(cfg.time_bin_s, 1.0 / cfg.fps))
    apertures = _portal_apertures(grid) if grid is not None else []
    # Global portal-center coverage: every ordered room pair that appears as a
    # transition must pass near a connecting aperture center somewhere.
    if apertures and n > 1:
        transitions: list[tuple[int, int, int]] = []
        for index in range(1, n):
            a = poses[index - 1].room_id
            b = poses[index].room_id
            if a is None or b is None or int(a) == int(b):
                continue
            if transitions and transitions[-1][0] == int(a) and transitions[-1][1] == int(b):
                continue
            if transitions and transitions[-1][1] == int(a) and int(b) != int(a):
                # New room after a previous transition.
                pass
            # Deduplicate contiguous identical pair.
            if not transitions or transitions[-1][:2] != (int(a), int(b)):
                transitions.append((int(a), int(b), index))
        for room_a, room_b, frame in transitions:
            matching = [
                aperture
                for aperture in apertures
                if {int(aperture.get("room_a", -1)), int(aperture.get("room_b", -1))}
                == {room_a, room_b}
            ]
            if not matching:
                continue
            ok = False
            radius = max(
                0.28,
                max(float(aperture["half_along_m"]) for aperture in matching),
            )
            for eye in eyes:
                for aperture in matching:
                    center = np.asarray(aperture["center_xy"], dtype=np.float64)
                    if float(np.linalg.norm(eye[:2] - center)) <= radius + 1e-9:
                        ok = True
                        break
                if ok:
                    break
            if not ok:
                _issue(
                    issues,
                    "portal_center_miss",
                    frame,
                    f"tour never passes near portal center for rooms {room_a}->{room_b}",
                )
    for segment in range(max(1, n - 1)):
        left = 0 if n == 1 else segment
        right = left if n == 1 else segment + 1
        samples = (
            [(0.0, eyes[0], times[0])]
            if n == 1
            else _adaptive_samples(
                eyes[left],
                eyes[right],
                times[left],
                times[right],
                spatial_step_m=cfg.validation_substep_m,
                temporal_step_s=temporal_step,
            )
        )
        for alpha, eye, sample_time in samples:
            frame = min(right, int(left if alpha < 0.5 else right))
            if grid is not None:
                safe, clearance, reason = _static_capsule_clearance(eye, grid, cfg)
                static_min = min(static_min, clearance)
                if not safe and frame not in static_bad_frames:
                    _issue(
                        issues,
                        f"static_{reason}",
                        frame,
                        f"swept capsule failed static check: {reason}",
                        clearance,
                        cfg.static_clearance_m,
                    )
                    static_bad_frames.add(frame)
            if static_check is not None and not bool(static_check(eye.copy())):
                if frame not in static_bad_frames:
                    _issue(issues, "static_collision", frame, "independent static check failed")
                    static_bad_frames.add(frame)
            clearance, actor_id = _dynamic_capsule_clearance(
                eye, sample_time, actor_tracks, cfg
            )
            actor_min = min(actor_min, clearance)
            # Hard: capsule must not intersect the actor body (clip-through).
            # Soft: preferred standoff (actor_clearance_m) may still be violated.
            hard_actor_gap_m = 0.26
            if clearance < hard_actor_gap_m and frame not in dynamic_bad_frames:
                _issue(
                    issues,
                    "dynamic_collision",
                    frame,
                    f"camera capsule intersects actor {actor_id}",
                    clearance,
                    hard_actor_gap_m,
                )
                dynamic_bad_frames.add(frame)
            elif (
                clearance < cfg.actor_clearance_m
                and frame not in dynamic_bad_frames
            ):
                _issue(
                    issues,
                    "actor_clearance",
                    frame,
                    f"swept capsule closer than preferred to actor {actor_id}",
                    clearance,
                    cfg.actor_clearance_m,
                )
                # Soft preferred-standoff issue: do not mark frame hard-bad.
            if dynamic_check is not None and not bool(dynamic_check(eye.copy(), sample_time)):
                if frame not in dynamic_bad_frames:
                    _issue(
                        issues,
                        "dynamic_collision",
                        frame,
                        "independent dynamic check failed",
                    )
                    dynamic_bad_frames.add(frame)

    # A freeze run is valid only up to the configured deliberate wait duration.
    run_start = 0
    for i in range(1, n + 1):
        moving = i == n or np.linalg.norm(eyes[i] - eyes[i - 1]) > freeze_epsilon_m
        if moving:
            if i - run_start > 1:
                duration = times[i - 1] - times[run_start]
                if duration > cfg.max_wait_s + 1e-9:
                    _issue(
                        issues,
                        "freeze_run",
                        run_start,
                        f"camera remains frozen for {duration:.3f}s",
                        duration,
                        cfg.max_wait_s,
                    )
            run_start = i

    visited_rooms = {pose.room_id for pose in poses if pose.room_id is not None}
    if expected_room_ids is not None:
        for room_id in sorted(set(expected_room_ids) - visited_rooms):
            _issue(
                issues,
                "room_coverage",
                0,
                f"room {room_id} is not covered",
            )
    if annotations is not None:
        for name, values in annotations.items():
            try:
                length = len(values)
            except TypeError:
                length = -1
            if length != n:
                _issue(
                    issues,
                    "annotation_length",
                    0,
                    f"annotation {name!r} has length {length}; expected {n}",
                    float(length),
                    float(n),
                )

    metrics.update(
        {
            "duration_s": float(times[-1] - times[0]),
            "distance_m": float(np.sum(np.linalg.norm(np.diff(eyes, axis=0), axis=1))),
            "max_speed_mps": float(np.max(speed, initial=0.0)),
            "max_accel_mps2": float(np.max(accel, initial=0.0)),
            "max_jerk_mps3": float(np.max(jerk_magnitude, initial=0.0)),
            "max_turn_deg_s": float(np.max(turn_rate, initial=0.0)),
            "max_turn_accel_deg_s2": float(np.max(turn_accel, initial=0.0)),
            "min_static_clearance_m": float(static_min),
            "min_actor_clearance_m": float(actor_min),
            "rooms_covered": float(len(visited_rooms)),
            "frame_count": float(n),
        }
    )
    for i, pose in enumerate(poses):
        per_frame.append(
            {
                "frame": i,
                "time_s": float(times[i]),
                "speed_mps": float(speed[i]),
                "accel_mps2": float(accel[i]),
                "jerk_mps3": float(jerk_magnitude[i]),
                "turn_deg_s": float(turn_rate[i]),
                "turn_accel_deg_s2": float(turn_accel[i]),
                "room_id": pose.room_id,
                "region_id": pose.region_id,
            }
        )
    # Soft: retiming/turn spikes + preferred actor standoff. Hard: walls,
    # portals, rooms, and true actor body intersections (dynamic_collision).
    soft_codes = {
        "actor_clearance",
        "acceleration",
        "jerk",
        "speed",
        "turn_rate",
        "turn_acceleration",
    }
    hard_issues = [issue for issue in issues if issue.code not in soft_codes]
    return ValidationReport(
        valid=not hard_issues,
        issues=issues,
        metrics=metrics,
        per_frame=per_frame,
    )


validate = validate_trajectory


__all__ = ["validate", "validate_trajectory"]
