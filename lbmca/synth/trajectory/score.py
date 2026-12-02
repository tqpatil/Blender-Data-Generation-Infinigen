"""Feasibility gating, quality scoring, and diverse trajectory selection."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Mapping, Sequence

import numpy as np

from .types import TimedPose, TrajectoryCandidate


DEFAULT_WEIGHTS: dict[str, float] = {
    "clearance": 1.5,
    "smoothness": 1.2,
    "coverage": 1.0,
    "efficiency": 0.5,
    "shot_quality": 1.0,
}


def hard_feasible(candidate: TrajectoryCandidate) -> bool:
    """Apply the non-negotiable gate before any quality term is considered."""
    # Soft validation issues (preferred actor_clearance) may remain on a valid report.
    if not candidate.validation.valid or not candidate.poses:
        return False
    values = np.asarray([pose.eye for pose in candidate.poses], dtype=np.float64)
    times = np.asarray([pose.time_s for pose in candidate.poses], dtype=np.float64)
    if values.shape != (len(candidate.poses), 3) or not np.isfinite(values).all():
        return False
    if not np.isfinite(times).all() or np.any(np.diff(times) < 0.0):
        return False
    return True


def _metric(candidate: TrajectoryCandidate, names: Sequence[str]) -> float | None:
    for name in names:
        if name in candidate.validation.metrics:
            value = float(candidate.validation.metrics[name])
            if math.isfinite(value):
                return value
    return None


def _kinematic_smoothness(poses: Sequence[TimedPose]) -> float:
    if len(poses) < 3:
        return 1.0
    xyz = np.asarray([pose.eye for pose in poses], dtype=np.float64)
    times = np.asarray([pose.time_s for pose in poses], dtype=np.float64)
    dt = np.diff(times)
    if np.any(dt <= 1e-9):
        return 0.0
    velocity = np.diff(xyz, axis=0) / dt[:, None]
    if len(velocity) < 2:
        return 1.0
    accel_dt = np.maximum(0.5 * (dt[:-1] + dt[1:]), 1e-9)
    acceleration = np.diff(velocity, axis=0) / accel_dt[:, None]
    accel_rms = float(np.sqrt(np.mean(np.sum(acceleration * acceleration, axis=1))))

    forward = np.asarray([pose.forward for pose in poses], dtype=np.float64)
    norms = np.linalg.norm(forward, axis=1)
    valid = norms > 1e-9
    forward[valid] /= norms[valid, None]
    dots = np.clip(np.sum(forward[:-1] * forward[1:], axis=1), -1.0, 1.0)
    turn_rms = float(np.sqrt(np.mean((np.arccos(dots) / dt) ** 2)))
    # Bounded in (0, 1], with useful scale around normal handheld motion.
    return float(math.exp(-0.2 * accel_rms - 0.15 * turn_rms))


def _coverage_quality(candidate: TrajectoryCandidate) -> float:
    history = candidate.history
    distinct = (
        len(history.rooms)
        + len(history.actors)
        + len(history.surfaces)
        + len(set(history.primitive_kinds))
    )
    transition_bonus = sum(pose.in_transition for pose in candidate.poses) / len(candidate.poses)
    return float(1.0 - math.exp(-0.35 * distinct)) + 0.1 * float(transition_bonus)


def _path_efficiency(poses: Sequence[TimedPose]) -> float:
    if len(poses) < 2:
        return 1.0
    xyz = np.asarray([pose.eye for pose in poses], dtype=np.float64)
    path_length = float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum())
    if path_length <= 1e-9:
        return 1.0
    displacement = float(np.linalg.norm(xyz[-1] - xyz[0]))
    # A curved shot should not be punished to zero; this maps ratios to [0.5, 1].
    return 0.5 + 0.5 * displacement / path_length


def _clearance_quality(candidate: TrajectoryCandidate) -> float:
    static = _metric(
        candidate,
        ("min_static_clearance_m", "static_clearance_m", "min_clearance_m", "clearance_m"),
    )
    actor = _metric(candidate, ("min_actor_clearance_m", "actor_clearance_m"))
    values = [value for value in (static, actor) if value is not None]
    if not values:
        per_frame = [
            float(frame[key])
            for frame in candidate.validation.per_frame
            for key in ("static_clearance_m", "actor_clearance_m", "clearance_m")
            if key in frame and math.isfinite(float(frame[key]))
        ]
        values = per_frame
    if not values:
        return 0.5
    return float(math.tanh(max(0.0, min(values))))


def _shot_quality(candidate: TrajectoryCandidate) -> float:
    """Read optional validator/planner shot metrics without making them required."""
    values: list[float] = []
    for source in (candidate.validation.metrics, candidate.planner_metadata):
        for key in ("shot_quality", "framing_score", "visibility_score", "target_visibility"):
            if key in source:
                try:
                    value = float(source[key])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    values.append(float(np.clip(value, 0.0, 1.0)))
    return float(np.mean(values)) if values else 0.5


def quality_terms(candidate: TrajectoryCandidate) -> dict[str, float]:
    """Compute normalized soft terms. Infeasible candidates have no terms."""
    if not hard_feasible(candidate):
        return {}
    return {
        "clearance": _clearance_quality(candidate),
        "smoothness": _kinematic_smoothness(candidate.poses),
        "coverage": _coverage_quality(candidate),
        "efficiency": _path_efficiency(candidate.poses),
        "shot_quality": _shot_quality(candidate),
    }


def score_candidate(
    candidate: TrajectoryCandidate,
    *,
    weights: Mapping[str, float] | None = None,
) -> float:
    """Return ``-inf`` on hard failure, otherwise a weighted mean quality."""
    terms = quality_terms(candidate)
    if not terms:
        return -math.inf
    active_weights = dict(DEFAULT_WEIGHTS)
    if weights is not None:
        active_weights.update({str(key): float(value) for key, value in weights.items()})
    denominator = sum(max(0.0, active_weights.get(name, 0.0)) for name in terms)
    if denominator <= 0.0:
        return 0.0
    return float(
        sum(max(0.0, active_weights.get(name, 0.0)) * value for name, value in terms.items())
        / denominator
    )


def with_score(
    candidate: TrajectoryCandidate,
    *,
    weights: Mapping[str, float] | None = None,
) -> TrajectoryCandidate:
    """Return a shallow candidate copy carrying reproducible score fields."""
    terms = quality_terms(candidate)
    score = score_candidate(candidate, weights=weights)
    return replace(candidate, score=score, score_terms=terms)


def rank_candidates(
    candidates: Sequence[TrajectoryCandidate],
    *,
    weights: Mapping[str, float] | None = None,
) -> list[TrajectoryCandidate]:
    """Score, reject hard failures, and sort with deterministic tie-breaking."""
    scored = [with_score(candidate, weights=weights) for candidate in candidates]
    feasible = [candidate for candidate in scored if math.isfinite(candidate.score)]
    return sorted(feasible, key=lambda item: (-item.score, item.candidate_id))


def _resample_poses(candidate: TrajectoryCandidate, count: int) -> tuple[np.ndarray, np.ndarray]:
    eyes = np.asarray([pose.eye for pose in candidate.poses], dtype=np.float64)
    forwards = np.asarray([pose.forward for pose in candidate.poses], dtype=np.float64)
    if len(eyes) == 1:
        return np.repeat(eyes, count, axis=0), np.repeat(forwards, count, axis=0)
    source = np.linspace(0.0, 1.0, len(eyes))
    target = np.linspace(0.0, 1.0, count)
    sampled_eyes = np.column_stack([
        np.interp(target, source, eyes[:, dimension]) for dimension in range(3)
    ])
    sampled_forwards = np.column_stack([
        np.interp(target, source, forwards[:, dimension]) for dimension in range(3)
    ])
    norms = np.linalg.norm(sampled_forwards, axis=1)
    valid = norms > 1e-9
    sampled_forwards[valid] /= norms[valid, None]
    return sampled_eyes, sampled_forwards


def trajectory_shot_distance(
    left: TrajectoryCandidate,
    right: TrajectoryCandidate,
    *,
    samples: int = 16,
    position_scale_m: float = 2.0,
) -> float:
    """Distance combining camera path, view direction, timing, and shot type."""
    if samples < 2:
        raise ValueError("samples must be at least two")
    left_eye, left_forward = _resample_poses(left, samples)
    right_eye, right_forward = _resample_poses(right, samples)
    position = float(
        np.sqrt(np.mean(np.sum((left_eye - right_eye) ** 2, axis=1)))
        / max(float(position_scale_m), 1e-9)
    )
    dots = np.clip(np.sum(left_forward * right_forward, axis=1), -1.0, 1.0)
    view = float(np.mean(np.arccos(dots)) / math.pi)
    left_duration = left.poses[-1].time_s - left.poses[0].time_s
    right_duration = right.poses[-1].time_s - right.poses[0].time_s
    timing = abs(left_duration - right_duration) / max(
        abs(left_duration), abs(right_duration), 1.0
    )
    left_kinds = frozenset(left.history.primitive_kinds)
    right_kinds = frozenset(right.history.primitive_kinds)
    union = left_kinds | right_kinds
    shot = 0.0 if not union else 1.0 - len(left_kinds & right_kinds) / len(union)
    return float(0.55 * position + 0.25 * view + 0.10 * timing + 0.10 * shot)


def select_diverse_candidates(
    candidates: Sequence[TrajectoryCandidate],
    count: int,
    *,
    weights: Mapping[str, float] | None = None,
    diversity_weight: float = 0.35,
    distance_samples: int = 16,
) -> list[TrajectoryCandidate]:
    """Greedy quality-plus-max-min selection after the hard feasibility gate."""
    if count <= 0:
        return []
    ranked = rank_candidates(candidates, weights=weights)
    if len(ranked) <= count:
        return ranked

    selected = [ranked[0]]
    remaining = ranked[1:]
    while remaining and len(selected) < count:
        quality_values = np.asarray([candidate.score for candidate in remaining])
        q_min, q_max = float(quality_values.min()), float(quality_values.max())
        if q_max - q_min <= 1e-12:
            normalized_quality = np.ones(len(remaining), dtype=np.float64)
        else:
            normalized_quality = (quality_values - q_min) / (q_max - q_min)
        min_distances = np.asarray([
            min(
                trajectory_shot_distance(
                    candidate, chosen, samples=distance_samples
                )
                for chosen in selected
            )
            for candidate in remaining
        ])
        max_distance = float(min_distances.max())
        normalized_distance = (
            min_distances / max_distance
            if max_distance > 1e-12
            else np.zeros_like(min_distances)
        )
        objective = (
            (1.0 - float(diversity_weight)) * normalized_quality
            + float(diversity_weight) * normalized_distance
        )
        # np.argmax chooses the earliest item, preserving ranked/id tie-breaking.
        index = int(np.argmax(objective))
        selected.append(remaining.pop(index))
    return selected


# Planner-friendly concise aliases.
feasible = hard_feasible
score = score_candidate
feature_distance = trajectory_shot_distance
select_diverse = select_diverse_candidates
score_candidates = rank_candidates
