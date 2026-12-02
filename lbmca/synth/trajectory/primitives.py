"""Deterministic, locally feasible camera motion primitives."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Iterable, Mapping, Sequence

import numpy as np

from .dynamic import ActorTracks, colliders_at_time, collides_with_actors
from .types import (
    ActorCollider,
    CoverageHistory,
    FreeSpaceGrid,
    MotionPrimitive,
    PlannerConfig,
    Region,
)


def _times(start_time_s: float, end_time_s: float, fps: float) -> np.ndarray:
    if end_time_s < start_time_s:
        raise ValueError("end_time_s must be >= start_time_s")
    count = max(2, int(math.ceil((end_time_s - start_time_s) * fps)) + 1)
    return np.linspace(float(start_time_s), float(end_time_s), count)


def _duration(start_time_s: float, end_time_s: float) -> float:
    duration = float(end_time_s) - float(start_time_s)
    if duration < 0.0:
        raise ValueError("end_time_s must be >= start_time_s")
    return duration


def _ease(u: np.ndarray) -> np.ndarray:
    return u * u * (3.0 - 2.0 * u)


def _floor_eye(grid: FreeSpaceGrid, xy: Sequence[float], eye_height_m: float) -> np.ndarray:
    cell = grid.world_to_cell(xy)
    if not grid.in_bounds(cell):
        return np.array([float(xy[0]), float(xy[1]), eye_height_m], dtype=np.float64)
    return np.array(
        [float(xy[0]), float(xy[1]), float(grid.floor_z[cell]) + eye_height_m],
        dtype=np.float64,
    )


def _sample_polyline(points: Sequence[Sequence[float]], count: int) -> np.ndarray:
    xyz = np.asarray(points, dtype=np.float64)
    if len(xyz) == 0:
        return np.empty((0, 3), dtype=np.float64)
    if len(xyz) == 1:
        return np.repeat(xyz, count, axis=0)
    lengths = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    if cumulative[-1] <= 1e-12:
        return np.repeat(xyz[:1], count, axis=0)
    result: list[np.ndarray] = []
    for distance in np.linspace(0.0, cumulative[-1], count):
        index = min(int(np.searchsorted(cumulative, distance, side="right") - 1), len(xyz) - 2)
        span = cumulative[index + 1] - cumulative[index]
        u = 0.0 if span <= 0.0 else (distance - cumulative[index]) / span
        result.append(xyz[index] + u * (xyz[index + 1] - xyz[index]))
    return np.asarray(result)


def path_is_locally_feasible(
    grid: FreeSpaceGrid,
    points: Sequence[Sequence[float]],
    start_time_s: float,
    end_time_s: float,
    *,
    dynamic_tracks: ActorTracks | Sequence[ActorCollider] = (),
    config: PlannerConfig = PlannerConfig(),
    ignore_actor_ids: Iterable[str] = (),
) -> bool:
    """Check static ESDF and dynamic actors at each local path sample."""
    xyz = np.asarray(points, dtype=np.float64)
    if (
        xyz.ndim != 2
        or xyz.shape[1] != 3
        or len(xyz) == 0
        or not np.all(np.isfinite(xyz))
    ):
        return False
    sample_count = max(
        len(xyz),
        int(math.ceil(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()
                      / max(config.validation_substep_m, 1e-9))) + 1,
    )
    sampled = _sample_polyline(xyz, sample_count)
    times = np.linspace(float(start_time_s), float(end_time_s), sample_count)
    for point, time_s in zip(sampled, times):
        cell = grid.world_to_cell(point[:2])
        if not grid.in_bounds(cell) or not bool(grid.free[cell]):
            return False
        if float(grid.esdf_m[cell]) < float(config.static_clearance_m):
            return False
        expected_z = float(grid.floor_z[cell]) + float(config.eye_height_m)
        if abs(float(point[2]) - expected_z) > float(config.floor_tolerance_m):
            return False
        if collides_with_actors(
            point,
            float(time_s),
            dynamic_tracks,
            radius_m=config.capsule_radius_m,
            half_height_m=config.capsule_half_height_m,
            clearance_m=config.actor_clearance_m,
            ignore_actor_ids=ignore_actor_ids,
        ):
            return False
    return True


def _primitive(
    primitive_id: str,
    kind: str,
    target_id: str,
    points: np.ndarray,
    look_targets: np.ndarray,
    start_time_s: float,
    end_time_s: float,
    room_id: int | None,
    coverage_keys: Iterable[str],
) -> MotionPrimitive:
    if len(points) != len(look_targets):
        raise ValueError("points and look_targets must have equal lengths")
    return MotionPrimitive(
        primitive_id=primitive_id,
        kind=kind,
        target_id=target_id,
        points=tuple(tuple(float(v) for v in point) for point in points),
        look_targets=tuple(tuple(float(v) for v in point) for point in look_targets),
        nominal_duration_s=_duration(start_time_s, end_time_s),
        room_id=room_id,
        coverage_keys=tuple(coverage_keys),
    )


def _accept(
    candidate: MotionPrimitive,
    grid: FreeSpaceGrid,
    start_time_s: float,
    end_time_s: float,
    dynamic_tracks: ActorTracks | Sequence[ActorCollider],
    config: PlannerConfig,
    ignore_actor_ids: Iterable[str] = (),
) -> MotionPrimitive | None:
    return candidate if path_is_locally_feasible(
        grid,
        candidate.points,
        start_time_s,
        end_time_s,
        dynamic_tracks=dynamic_tracks,
        config=config,
        ignore_actor_ids=ignore_actor_ids,
    ) else None


def actor_orbit_candidates(
    grid: FreeSpaceGrid,
    actor_id: str,
    dynamic_tracks: ActorTracks | Sequence[ActorCollider],
    start_time_s: float,
    end_time_s: float,
    *,
    radii_m: Sequence[float] = (1.4, 1.8, 2.2),
    arc_degrees: float = 70.0,
    config: PlannerConfig = PlannerConfig(),
    room_id: int | None = None,
) -> list[MotionPrimitive]:
    """Orbit the actor at the interval midpoint from deterministic bearings."""
    times = _times(start_time_s, end_time_s, config.fps)
    midpoint = 0.5 * (float(start_time_s) + float(end_time_s))
    actor = next(
        (item for item in colliders_at_time(dynamic_tracks, midpoint) if item.actor_id == actor_id),
        None,
    )
    if actor is None:
        return []
    target = np.asarray(actor.center, dtype=np.float64)
    target[2] = 0.5 * (actor.z_min + actor.z_max)
    output: list[MotionPrimitive] = []
    for radius_index, radius in enumerate(radii_m):
        for direction in (-1.0, 1.0):
            center_angle = actor.yaw + math.pi
            angles = center_angle + direction * np.linspace(
                -0.5 * math.radians(arc_degrees),
                0.5 * math.radians(arc_degrees),
                len(times),
            )
            points = np.asarray([
                _floor_eye(
                    grid,
                    target[:2] + float(radius) * np.array([math.cos(a), math.sin(a)]),
                    config.eye_height_m,
                )
                for a in angles
            ])
            looks = np.repeat(target[None, :], len(points), axis=0)
            candidate = _primitive(
                f"actor_orbit:{actor_id}:{radius_index}:{'ccw' if direction > 0 else 'cw'}",
                "actor_orbit",
                actor_id,
                points,
                looks,
                start_time_s,
                end_time_s,
                room_id,
                (f"actor:{actor_id}", "kind:actor_orbit"),
            )
            accepted = _accept(
                candidate, grid, start_time_s, end_time_s, dynamic_tracks, config
            )
            if accepted is not None:
                output.append(accepted)
    return output


def room_sweep_candidates(
    grid: FreeSpaceGrid,
    room: Region,
    start_time_s: float,
    end_time_s: float,
    *,
    dynamic_tracks: ActorTracks | Sequence[ActorCollider] = (),
    config: PlannerConfig = PlannerConfig(),
) -> list[MotionPrimitive]:
    """Generate horizontal and vertical traversals through a room."""
    count = len(_times(start_time_s, end_time_s, config.fps))
    x0, y0, x1, y1 = room.bounds_xy
    cx, cy = room.centroid_xy
    # Reserve the spline trust region in addition to hard clearance so the
    # optimizer can round the connection into a sweep without grazing a wall.
    desired_margin = max(
        config.static_clearance_m + config.spline_trust_radius_m,
        2.0 * grid.resolution_m,
    )
    available_inset = 0.25 * min(x1 - x0, y1 - y0)
    margin = max(
        config.static_clearance_m,
        min(desired_margin, available_inset),
    )
    endpoint_pairs = (
        ((x0 + margin, cy), (x1 - margin, cy), "x+"),
        ((x1 - margin, cy), (x0 + margin, cy), "x-"),
        ((cx, y0 + margin), (cx, y1 - margin), "y+"),
        ((cx, y1 - margin), (cx, y0 + margin), "y-"),
    )
    output: list[MotionPrimitive] = []
    for start_xy, end_xy, suffix in endpoint_pairs:
        u = _ease(np.linspace(0.0, 1.0, count))
        xy = np.asarray(start_xy) + u[:, None] * (np.asarray(end_xy) - np.asarray(start_xy))
        points = np.asarray([_floor_eye(grid, p, config.eye_height_m) for p in xy])
        look = _floor_eye(grid, room.centroid_xy, 1.1)
        looks = np.repeat(look[None, :], count, axis=0)
        candidate = _primitive(
            f"room_sweep:{room.region_id}:{suffix}",
            "room_sweep",
            str(room.region_id),
            points,
            looks,
            start_time_s,
            end_time_s,
            room.room_index,
            (f"room:{room.region_id}", "kind:room_sweep"),
        )
        accepted = _accept(candidate, grid, start_time_s, end_time_s, dynamic_tracks, config)
        if accepted is not None:
            output.append(accepted)
    return output


def dolly_candidates(
    grid: FreeSpaceGrid,
    target_id: str,
    target: Sequence[float],
    start_time_s: float,
    end_time_s: float,
    *,
    distances_m: Sequence[tuple[float, float]] = ((2.8, 1.5), (1.5, 2.8)),
    bearings_rad: Sequence[float] = (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0),
    dynamic_tracks: ActorTracks | Sequence[ActorCollider] = (),
    config: PlannerConfig = PlannerConfig(),
    room_id: int | None = None,
) -> list[MotionPrimitive]:
    target_xyz = np.asarray(target, dtype=np.float64)
    count = len(_times(start_time_s, end_time_s, config.fps))
    output: list[MotionPrimitive] = []
    for bearing_index, bearing in enumerate(bearings_rad):
        direction = np.array([math.cos(bearing), math.sin(bearing)])
        for distance_index, (start_distance, end_distance) in enumerate(distances_m):
            distances = start_distance + _ease(np.linspace(0.0, 1.0, count)) * (
                end_distance - start_distance
            )
            points = np.asarray([
                _floor_eye(grid, target_xyz[:2] + distance * direction, config.eye_height_m)
                for distance in distances
            ])
            looks = np.repeat(target_xyz[None, :], count, axis=0)
            candidate = _primitive(
                f"dolly:{target_id}:{bearing_index}:{distance_index}",
                "dolly",
                target_id,
                points,
                looks,
                start_time_s,
                end_time_s,
                room_id,
                (f"target:{target_id}", "kind:dolly"),
            )
            accepted = _accept(candidate, grid, start_time_s, end_time_s, dynamic_tracks, config)
            if accepted is not None:
                output.append(accepted)
    return output


def reveal_candidates(
    grid: FreeSpaceGrid,
    target_id: str,
    target: Sequence[float],
    start_time_s: float,
    end_time_s: float,
    *,
    radius_m: float = 2.0,
    reveal_degrees: float = 45.0,
    bearings_rad: Sequence[float] = (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0),
    dynamic_tracks: ActorTracks | Sequence[ActorCollider] = (),
    config: PlannerConfig = PlannerConfig(),
    room_id: int | None = None,
) -> list[MotionPrimitive]:
    """Generate short eased arcs ending with a direct view of the target."""
    target_xyz = np.asarray(target, dtype=np.float64)
    count = len(_times(start_time_s, end_time_s, config.fps))
    output: list[MotionPrimitive] = []
    for bearing_index, end_angle in enumerate(bearings_rad):
        for side in (-1.0, 1.0):
            angles = end_angle + side * math.radians(reveal_degrees) * (
                1.0 - _ease(np.linspace(0.0, 1.0, count))
            )
            points = np.asarray([
                _floor_eye(
                    grid,
                    target_xyz[:2] + radius_m * np.array([math.cos(a), math.sin(a)]),
                    config.eye_height_m,
                )
                for a in angles
            ])
            looks = np.repeat(target_xyz[None, :], count, axis=0)
            candidate = _primitive(
                f"reveal:{target_id}:{bearing_index}:{'left' if side > 0 else 'right'}",
                "reveal",
                target_id,
                points,
                looks,
                start_time_s,
                end_time_s,
                room_id,
                (f"target:{target_id}", "kind:reveal"),
            )
            accepted = _accept(candidate, grid, start_time_s, end_time_s, dynamic_tracks, config)
            if accepted is not None:
                output.append(accepted)
    return output


def lateral_rail_candidates(
    grid: FreeSpaceGrid,
    target_id: str,
    target: Sequence[float],
    start_time_s: float,
    end_time_s: float,
    *,
    distance_m: float = 2.0,
    rail_length_m: float = 2.0,
    bearings_rad: Sequence[float] = (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0),
    dynamic_tracks: ActorTracks | Sequence[ActorCollider] = (),
    config: PlannerConfig = PlannerConfig(),
    room_id: int | None = None,
) -> list[MotionPrimitive]:
    target_xyz = np.asarray(target, dtype=np.float64)
    count = len(_times(start_time_s, end_time_s, config.fps))
    output: list[MotionPrimitive] = []
    for bearing_index, bearing in enumerate(bearings_rad):
        normal = np.array([math.cos(bearing), math.sin(bearing)])
        tangent = np.array([-normal[1], normal[0]])
        for direction in (-1.0, 1.0):
            offsets = direction * np.linspace(-0.5 * rail_length_m, 0.5 * rail_length_m, count)
            xy = target_xyz[:2] + distance_m * normal + offsets[:, None] * tangent
            points = np.asarray([_floor_eye(grid, p, config.eye_height_m) for p in xy])
            looks = np.repeat(target_xyz[None, :], count, axis=0)
            candidate = _primitive(
                f"lateral_rail:{target_id}:{bearing_index}:{'forward' if direction > 0 else 'reverse'}",
                "lateral_rail",
                target_id,
                points,
                looks,
                start_time_s,
                end_time_s,
                room_id,
                (f"target:{target_id}", "kind:lateral_rail"),
            )
            accepted = _accept(candidate, grid, start_time_s, end_time_s, dynamic_tracks, config)
            if accepted is not None:
                output.append(accepted)
    return output


def dwell_candidates(
    grid: FreeSpaceGrid,
    target_id: str,
    target: Sequence[float],
    start_time_s: float,
    end_time_s: float,
    *,
    positions: Sequence[Sequence[float]] | None = None,
    distances_m: Sequence[float] = (1.8, 2.4),
    dynamic_tracks: ActorTracks | Sequence[ActorCollider] = (),
    config: PlannerConfig = PlannerConfig(),
    room_id: int | None = None,
) -> list[MotionPrimitive]:
    """Generate stationary holds at explicit or cardinal positions."""
    target_xyz = np.asarray(target, dtype=np.float64)
    if positions is None:
        positions = tuple(
            target_xyz[:2] + distance * np.array([math.cos(angle), math.sin(angle)])
            for distance in distances_m
            for angle in (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0)
        )
    count = len(_times(start_time_s, end_time_s, config.fps))
    output: list[MotionPrimitive] = []
    for index, position in enumerate(positions):
        eye = _floor_eye(grid, position[:2], config.eye_height_m)
        points = np.repeat(eye[None, :], count, axis=0)
        looks = np.repeat(target_xyz[None, :], count, axis=0)
        candidate = _primitive(
            f"dwell:{target_id}:{index}",
            "dwell",
            target_id,
            points,
            looks,
            start_time_s,
            end_time_s,
            room_id,
            (f"target:{target_id}", "kind:dwell"),
        )
        accepted = _accept(candidate, grid, start_time_s, end_time_s, dynamic_tracks, config)
        if accepted is not None:
            output.append(accepted)
    return output


def select_actor_targets(
    tracks: ActorTracks | Sequence[ActorCollider],
    history: CoverageHistory,
    time_s: float,
) -> list[ActorCollider]:
    """Prefer unseen actors, then stable actor-id order."""
    return sorted(
        colliders_at_time(tracks, time_s),
        key=lambda item: (item.actor_id in history.actors, item.actor_id),
    )


def select_room_targets(
    grid: FreeSpaceGrid,
    history: CoverageHistory,
) -> list[Region]:
    """Prefer unseen rooms, then larger regions, deterministically."""
    return sorted(
        grid.regions,
        key=lambda region: (
            (region.room_index if region.room_index is not None else region.region_id)
            in history.rooms,
            -region.cell_count,
            region.region_id,
        ),
    )


def select_targets(
    grid: FreeSpaceGrid,
    tracks: ActorTracks | Sequence[ActorCollider],
    history: CoverageHistory,
    time_s: float,
) -> dict[str, list[object]]:
    return {
        "actors": list(select_actor_targets(tracks, history, time_s)),
        "rooms": list(select_room_targets(grid, history)),
    }


def history_with_primitive(
    history: CoverageHistory,
    primitive: MotionPrimitive,
) -> CoverageHistory:
    """Return a copied history updated from a selected primitive."""
    updated = CoverageHistory(
        rooms=set(history.rooms),
        actors=set(history.actors),
        surfaces=set(history.surfaces),
        primitive_kinds=list(history.primitive_kinds),
    )
    if primitive.room_id is not None:
        updated.rooms.add(primitive.room_id)
    if primitive.kind == "actor_orbit":
        updated.actors.add(primitive.target_id)
    for key in primitive.coverage_keys:
        if key.startswith("actor:"):
            updated.actors.add(key.split(":", 1)[1])
        elif key.startswith("surface:"):
            updated.surfaces.add(key.split(":", 1)[1])
    updated.primitive_kinds.append(primitive.kind)
    return updated


# Direct names are convenient in recipe/config dispatch tables.
actor_orbit = actor_orbit_candidates
room_sweep = room_sweep_candidates
dolly = dolly_candidates
reveal = reveal_candidates
lateral_rail = lateral_rail_candidates
dwell = dwell_candidates
update_history = history_with_primitive
local_feasible = path_is_locally_feasible
generate_actor_orbit_candidates = actor_orbit_candidates
generate_room_sweep_candidates = room_sweep_candidates
generate_dolly_candidates = dolly_candidates
generate_reveal_candidates = reveal_candidates
generate_lateral_rail_candidates = lateral_rail_candidates
generate_dwell_candidates = dwell_candidates
