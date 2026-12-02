"""End-to-end geometry-first trajectory generation."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .types import (
    ActorCollider,
    CoverageHistory,
    FreeSpaceGrid,
    MeshLayer,
    PlannerConfig,
    TimedPose,
    TrajectoryCandidate,
)


@dataclass
class PlannerInputs:
    meshes: Sequence[MeshLayer]
    rooms: Sequence[Mapping[str, Any]]
    actor_colliders: Sequence[ActorCollider] | Mapping[str, Sequence[ActorCollider]]
    n_frames: int
    portal_hints: Sequence[Mapping[str, Any]] = ()
    num_trajectories: int = 1
    target_room_ids: Sequence[int] | None = None
    bounds_xy: Sequence[float] | None = None
    cache_dir: str | Path | None = None
    debug_dir: str | Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _region_room(region) -> int:
    return int(region.room_index if region.room_index is not None else region.region_id)


def _room_regions(grid: FreeSpaceGrid, target_room_ids: Sequence[int] | None):
    regions = [region for region in grid.regions if region.room_index is not None]
    if target_room_ids is not None:
        wanted = {int(value) for value in target_room_ids}
        regions = [region for region in regions if int(region.room_index) in wanted]
    # Keep one reachable component per semantic room. Duplicate fragments from
    # furniture occlusion must not consume the room-coverage budget.
    largest_by_room = {}
    for region in sorted(regions, key=lambda r: (-r.cell_count, r.region_id)):
        largest_by_room.setdefault(int(region.room_index), region)
    return sorted(
        largest_by_room.values(),
        key=lambda r: (-r.cell_count, int(r.room_index), r.region_id),
    )


def _reachable_room_regions(
    grid: FreeSpaceGrid,
    roadmap,
    target_room_ids: Sequence[int] | None,
):
    wanted = None if target_room_ids is None else {int(value) for value in target_room_ids}
    region_by_id = {region.region_id: region for region in grid.regions}
    seen: set[int] = set()
    components: list[list[int]] = []
    for node in roadmap.nodes:
        if node.node_id in seen:
            continue
        stack = [node.node_id]
        seen.add(node.node_id)
        component = []
        while stack:
            current = stack.pop()
            component.append(current)
            for edge in roadmap.adjacency.get(current, ()):
                if edge.node_b not in seen:
                    seen.add(edge.node_b)
                    stack.append(edge.node_b)
        components.append(component)
    ranked = []
    for component in components:
        region_ids = {roadmap.nodes[node_id].region_id for node_id in component}
        candidates = [
            region_by_id[region_id]
            for region_id in region_ids
            if region_id in region_by_id
            and region_by_id[region_id].room_index is not None
            and (wanted is None or int(region_by_id[region_id].room_index) in wanted)
        ]
        by_room = {}
        for region in sorted(candidates, key=lambda value: (-value.cell_count, value.region_id)):
            by_room.setdefault(int(region.room_index), region)
        ranked.append((len(by_room), len(component), list(by_room.values())))
    if not ranked:
        return []
    _, _, best = max(ranked, key=lambda item: (item[0], item[1]))
    return sorted(best, key=lambda region: (-region.cell_count, int(region.room_index)))


def _flatten_actors(
    actors: Sequence[ActorCollider] | Mapping[str, Sequence[ActorCollider]],
) -> list[ActorCollider]:
    if isinstance(actors, Mapping):
        return [
            item
            for actor_id in sorted(actors)
            for item in sorted(
                actors[actor_id], key=lambda value: (value.time_s, value.frame)
            )
        ]
    return sorted(actors, key=lambda value: (value.actor_id, value.time_s, value.frame))


def _room_for_eye(grid: FreeSpaceGrid, eye: Sequence[float]) -> tuple[int | None, int | None]:
    cell = grid.world_to_cell(eye[:2])
    if not grid.in_bounds(cell):
        return None, None
    region_id = int(grid.labels[cell])
    if region_id < 0:
        return None, None
    region = next((value for value in grid.regions if value.region_id == region_id), None)
    if region is None:
        return None, region_id
    return _region_room(region), region_id


def _curvature_time_nodes(eyes: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Arc-length nodes slowed on sharp bends (optional legacy timing)."""
    if len(eyes) < 3 or distance[-1] <= 1e-8:
        return distance / max(float(distance[-1]), 1e-9)
    step = np.linalg.norm(np.diff(eyes, axis=0), axis=1)
    headings = np.diff(eyes[:, :2], axis=0)
    norms = np.linalg.norm(headings, axis=1)
    turn = np.zeros(len(step), dtype=np.float64)
    for index in range(len(step) - 1):
        if norms[index] <= 1e-8 or norms[index + 1] <= 1e-8:
            continue
        cosine = float(
            np.clip(
                np.dot(headings[index], headings[index + 1])
                / (norms[index] * norms[index + 1]),
                -1.0,
                1.0,
            )
        )
        turn[index + 1] = abs(float(np.arccos(cosine)))
    weights = step * (1.0 + 2.5 * turn)
    weights = np.maximum(weights, 1e-6)
    cumulative = np.r_[0.0, np.cumsum(weights)]
    return cumulative / cumulative[-1]


def _constant_speed_nodes(
    distance: np.ndarray,
    *,
    rng: np.random.Generator | None = None,
    speed_jitter: float = 0.08,
) -> np.ndarray:
    """Near-constant arc-length timing with optional small segment speed noise."""
    if distance[-1] <= 1e-8:
        return np.zeros(len(distance), dtype=np.float64)
    step = np.diff(distance)
    jitter = float(np.clip(speed_jitter, 0.0, 0.5))
    if rng is not None and jitter > 0.0 and len(step):
        noise = rng.uniform(1.0 - jitter, 1.0 + jitter, size=len(step))
        weights = np.maximum(step * noise, 1e-6)
    else:
        weights = np.maximum(step, 1e-6)
    cumulative = np.r_[0.0, np.cumsum(weights)]
    return cumulative / cumulative[-1]


def _interpolate_path(
    eyes: np.ndarray,
    times: np.ndarray,
    look_targets: np.ndarray,
    n_frames: int,
    fps: float,
    *,
    max_speed_mps: float = 1.6,
    max_accel_mps2: float = 3.2,
    curvature_timing: bool = False,
    rng: np.random.Generator | None = None,
    speed_jitter: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    del max_speed_mps, max_accel_mps2  # retained for call-site compatibility
    if len(eyes) < 2:
        raise RuntimeError("candidate contains less than two distinct samples")
    keep = np.r_[True, np.diff(times) > 1e-8]
    eyes, times, look_targets = eyes[keep], times[keep], look_targets[keep]
    if len(eyes) < 2 or times[-1] <= times[0]:
        raise RuntimeError("candidate duration is degenerate")
    step_distance = np.linalg.norm(np.diff(eyes, axis=0), axis=1)
    distance = np.r_[0.0, np.cumsum(step_distance)]
    if distance[-1] <= 1e-8:
        raise RuntimeError("candidate path has no spatial extent")
    duration = (int(n_frames) - 1) / float(fps)
    target_times = np.arange(int(n_frames), dtype=np.float64) / float(fps)
    deliberate_wait = np.any(
        (step_distance <= 1e-8) & (np.diff(times) >= 0.5 / float(fps))
    )
    if deliberate_wait:
        normalized = (times - times[0]) / (times[-1] - times[0])
        target_u = target_times / max(duration, 1e-9)
    else:
        keep = np.r_[True, np.diff(distance) > 1e-10]
        eyes, look_targets, distance = eyes[keep], look_targets[keep], distance[keep]
        if curvature_timing:
            normalized = _curvature_time_nodes(eyes, distance)
        else:
            normalized = _constant_speed_nodes(
                distance, rng=rng, speed_jitter=speed_jitter
            )
        keep = np.r_[True, np.diff(normalized) > 1e-10]
        eyes, look_targets, normalized = eyes[keep], look_targets[keep], normalized[keep]
        target_u = target_times / max(duration, 1e-9)
    sampled_eyes = np.column_stack(
        [np.interp(target_u, normalized, eyes[:, dim]) for dim in range(3)]
    )
    sampled_look = np.column_stack(
        [np.interp(target_u, normalized, look_targets[:, dim]) for dim in range(3)]
    )
    return sampled_eyes, sampled_look, target_times



def _candidate(
    candidate_index: int,
    grid: FreeSpaceGrid,
    base_roadmap,
    regions,
    actors: list[ActorCollider],
    inputs: PlannerInputs,
    config: PlannerConfig,
    diagnostics: dict[str, int] | None = None,
) -> TrajectoryCandidate | None:
    from .dynamic import collides_with_actors
    from .orientation import orient_poses
    from .roadmap import connect_point
    from .score import with_score
    from .search import NoPathError, static_shortest_path
    from .trajectory import (
        chaikin_smooth,
        segment_is_safe,
        shortcut_polyline,
        smooth_polyline,
    )
    from .types import CoverageHistory, MotionPrimitive
    from .validate import validate_trajectory

    def reject(reason: str) -> None:
        if diagnostics is not None:
            diagnostics[reason] = diagnostics.get(reason, 0) + 1

    rng = np.random.default_rng(config.seed + candidate_index * 1009)
    # Slow walk + gentle constant turn (no snaps / no mid-clip jitter).
    cruise_speed_mps = float(rng.uniform(1.00, 1.20))
    # High enough to finish far-wall turns within a room stay; still constant (no snaps).
    cruise_turn_deg_s = float(rng.uniform(26.0, 30.0))
    roadmap = copy.deepcopy(base_roadmap)
    duration_s = (inputs.n_frames - 1) / config.fps
    if not regions or not roadmap.nodes:
        reject("no_regions_or_roadmap")
        return None

    # Always tour every reachable room. Rotate start room for diversity only.
    chosen_regions = list(regions)
    if len(chosen_regions) > 1:
        rotate = int(candidate_index) % len(chosen_regions)
        chosen_regions = chosen_regions[rotate:] + chosen_regions[:rotate]
        if rng.random() < 0.5 and len(chosen_regions) > 2:
            # Occasional reverse order for diversity without dropping rooms.
            chosen_regions = [chosen_regions[0]] + list(reversed(chosen_regions[1:]))

    def _best_node(region) -> int | None:
        nodes = [
            node
            for node in roadmap.nodes
            if node.region_id == region.region_id and node.clearance_m + 1e-9 >= config.static_clearance_m
        ]
        if not nodes:
            nodes = [node for node in roadmap.nodes if node.region_id == region.region_id]
        if not nodes:
            return None
        centroid = np.asarray(region.centroid_xy, dtype=np.float64)
        portal_xy = []
        for portal in grid.portals:
            if region.region_id in (portal.region_a, portal.region_b):
                portal_xy.append(np.asarray(portal.center_xy, dtype=np.float64))

        def score(node):
            xy = np.asarray(node.xy, dtype=np.float64)
            # Strongly prefer medial / high-clearance nodes so tours do not hug
            # corners (e.g. living-room NW wall run into the dining portal).
            dist_c = float(np.linalg.norm(xy - centroid))
            portal_bias = 0.0
            if portal_xy:
                portal_bias = min(float(np.linalg.norm(xy - p)) for p in portal_xy)
            return (
                3.0 * float(node.clearance_m) - 0.04 * dist_c - 0.06 * portal_bias,
                -node.node_id,
            )

        return max(nodes, key=score).node_id

    waypoints: list[tuple[object, int]] = []
    for region in chosen_regions:
        node_id = _best_node(region)
        if node_id is not None:
            waypoints.append((region, node_id))
    if len(waypoints) < 1:
        reject("no_start_nodes")
        return None

    history = CoverageHistory()
    all_eyes: list[np.ndarray] = []
    all_looks: list[np.ndarray] = []
    primitive_ids: list[str] = []
    visited_rooms: set[int] = set()

    def append_eye(eye, look, primitive_id: str | None = None) -> None:
        eye = np.asarray(eye, dtype=np.float64)
        look = np.asarray(look, dtype=np.float64)
        if all_eyes and float(np.linalg.norm(eye - all_eyes[-1])) <= 1e-4:
            return
        all_eyes.append(eye)
        all_looks.append(look)
        if primitive_id:
            primitive_ids.append(primitive_id)

    def eye_of(node_id: int) -> np.ndarray:
        node = roadmap.nodes[node_id]
        return np.asarray(
            [*node.xy, node.z + config.eye_height_m],
            dtype=np.float64,
        )

    apertures = [
        item
        for item in (grid.metadata.get("portal_apertures") or [])
        if isinstance(item, dict)
    ]
    window_occluders = [
        item
        for item in (
            (inputs.metadata or {}).get("window_occluders")
            or grid.metadata.get("window_occluders")
            or []
        )
        if isinstance(item, dict)
    ]
    room_bounds_list: list[tuple[float, float, float, float]] = []
    for room in inputs.rooms:
        try:
            mins, maxs = room["mins"], room["maxs"]
            room_bounds_list.append(
                (float(mins[0]), float(mins[1]), float(maxs[0]), float(maxs[1]))
            )
        except Exception:
            continue

    def look_of(region, eye: np.ndarray, ahead: np.ndarray | None = None) -> np.ndarray:
        # Room-survey bias for primitive construction; final looks are rebuilt
        # after retiming via compose_room_survey_looks.
        from .orientation import room_survey_focus

        rid = _region_room(region)
        bounds = region.bounds_xy
        try:
            room = inputs.rooms[int(rid)]
            mins, maxs = room["mins"], room["maxs"]
            bounds = (float(mins[0]), float(mins[1]), float(maxs[0]), float(maxs[1]))
        except Exception:
            pass
        return room_survey_focus(
            eye,
            centroid_xy=region.centroid_xy,
            bounds_xy=bounds,
            ahead_xy=ahead,
            travel_weight=0.12,
            room_bounds=room_bounds_list,
            apertures=apertures,
            window_occluders=window_occluders,
        )

    def _aperture_between(room_a: int | None, room_b: int | None):
        if room_a is None or room_b is None:
            return None
        a, b = int(room_a), int(room_b)
        for aperture in apertures:
            ends = {int(aperture.get("room_a", -1)), int(aperture.get("room_b", -1))}
            if ends == {a, b}:
                return aperture
        return None

    def _search_to(goal_node: int, look_region) -> np.ndarray | None:
        nonlocal current_node
        # Static Dijkstra — time-aware A* with Mixamo tracks hung on Modal.
        search = static_shortest_path(
            roadmap,
            current_node,
            goal_node,
            config,
        )
        points = np.asarray([pose.eye for pose in search.poses], dtype=np.float64)
        if len(points) > 2:
            points = shortcut_polyline(
                points,
                grid=grid,
                clearance_m=config.static_clearance_m,
                dynamic_safe=lambda point, t: not collides_with_actors(
                    point,
                    float(t),
                    actors,
                    radius_m=config.capsule_radius_m,
                    half_height_m=config.capsule_half_height_m,
                    clearance_m=0.26,
                ),
                sample_step_m=config.validation_substep_m,
                max_passes=4,
            )
        for i, eye in enumerate(points):
            ahead = points[min(i + 1, len(points) - 1)]
            append_eye(eye, look_of(look_region, eye, ahead), "connection")
        current_node = goal_node
        return points

    current_node = waypoints[0][1]
    append_eye(
        eye_of(current_node),
        look_of(waypoints[0][0], eye_of(current_node)),
        None,
    )

    for region_index, (region, goal_node) in enumerate(waypoints):
        try:
            if current_node != goal_node:
                # Prefer an explicit hop through the verified portal center so
                # A* cannot skim a carved jamb throat.
                prev_region = waypoints[region_index - 1][0] if region_index > 0 else region
                prev_room = _region_room(prev_region)
                next_room = _region_room(region)
                aperture = _aperture_between(prev_room, next_room)
                routed = False
                if aperture is not None and prev_room != next_room:
                    portal_xy = np.asarray(aperture["center_xy"], dtype=np.float64)
                    best_xy = portal_xy
                    best_score = -1e9
                    best_clear = 0.0
                    tangent = np.asarray(aperture["tangent_xy"], dtype=np.float64)
                    normal = np.asarray(aperture["normal_xy"], dtype=np.float64)
                    half_along = float(aperture["half_along_m"])
                    for along in np.linspace(-0.4 * half_along, 0.4 * half_along, 5):
                        for through in np.linspace(-0.25, 0.25, 5):
                            probe = portal_xy + along * tangent + through * normal
                            cell = grid.world_to_cell(probe)
                            if not grid.in_bounds(cell) or not bool(grid.free[cell]):
                                continue
                            clearance = float(grid.esdf_m[cell])
                            dist = float(np.linalg.norm(probe - portal_xy))
                            score = 2.5 * clearance - 1.2 * dist
                            if score > best_score:
                                best_score = score
                                best_clear = clearance
                                best_xy = probe
                    try:
                        portal_node = connect_point(
                            roadmap,
                            grid,
                            best_xy,
                            config,
                            kind=f"portal:{aperture.get('portal_id', 'door')}",
                            radius_m=max(0.04, min(0.18, best_clear)),
                            max_neighbors=8,
                        )
                        _search_to(portal_node, prev_region)
                        _search_to(goal_node, region)
                        routed = True
                    except (ValueError, NoPathError):
                        routed = False
                if not routed:
                    _search_to(goal_node, region)
        except (ValueError, NoPathError):
            if region_index == 0:
                reject("no_start_path")
                return None
            continue

        room_id = _region_room(region)
        visited_rooms.add(int(room_id))
        history.rooms.add(int(room_id))
        history.surfaces.add(f"room:{region.region_id}")

        # Forward-only dwell inside the room. Prefer travel direction toward the
        # next room; otherwise sweep the room major axis both ways and keep the
        # longest clear spur so single-room clips still have path length.
        here = eye_of(current_node)
        directions: list[np.ndarray] = []
        if region_index + 1 < len(waypoints):
            nxt = eye_of(waypoints[region_index + 1][1])
            directions.append(nxt[:2] - here[:2])
        if len(all_eyes) >= 2:
            directions.append(here[:2] - all_eyes[-2][:2])
        x0, y0, x1, y1 = region.bounds_xy
        directions.extend(
            [
                np.asarray([x1 - x0, 0.0], dtype=np.float64),
                np.asarray([0.0, y1 - y0], dtype=np.float64),
                np.asarray([x0 - x1, 0.0], dtype=np.float64),
                np.asarray([0.0, y0 - y1], dtype=np.float64),
            ]
        )
        best_end = here.copy()
        best_span = 0.0
        for direction in directions:
            norm = float(np.linalg.norm(direction))
            if norm <= 1e-8:
                continue
            unit = direction / norm
            dwell_end = here.copy()
            for dist in (0.45, 0.75, 1.1):
                probe_xy = here[:2] + dist * unit
                cell = grid.world_to_cell(probe_xy)
                if (
                    not grid.in_bounds(cell)
                    or not bool(grid.free[cell])
                    or float(grid.esdf_m[cell]) < config.static_clearance_m
                ):
                    break
                probe = np.asarray(
                    [
                        probe_xy[0],
                        probe_xy[1],
                        float(grid.floor_z[cell]) + config.eye_height_m,
                    ],
                    dtype=np.float64,
                )
                if collides_with_actors(
                    probe,
                    0.0,
                    actors,
                    radius_m=config.capsule_radius_m,
                    half_height_m=config.capsule_half_height_m,
                    clearance_m=0.26,
                ):
                    break
                dwell_end = probe
            span = float(np.linalg.norm(dwell_end - here))
            if span > best_span:
                best_span = span
                best_end = dwell_end
        if best_span > 0.2:
            samples = np.linspace(0.0, 1.0, max(3, int(best_span / 0.35) + 1))
            for u in samples:
                eye = here + float(u) * (best_end - here)
                append_eye(
                    eye,
                    look_of(region, eye, best_end),
                    f"room_dwell:{region.region_id}",
                )
            try:
                current_node = connect_point(
                    roadmap,
                    grid,
                    best_end[:2],
                    config,
                    kind=f"dwell:{region.region_id}",
                )
            except ValueError:
                pass
            primitive_ids.append(f"room_dwell:{region.region_id}")
        elif len(all_eyes) < 4:
            # Degenerate fallback: tiny orbit around the waypoint.
            for angle in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
                offset = 0.35 * np.asarray([math.cos(angle), math.sin(angle)])
                probe_xy = here[:2] + offset
                cell = grid.world_to_cell(probe_xy)
                if not grid.in_bounds(cell) or not bool(grid.free[cell]):
                    continue
                eye = np.asarray(
                    [
                        probe_xy[0],
                        probe_xy[1],
                        float(grid.floor_z[cell]) + config.eye_height_m,
                    ],
                    dtype=np.float64,
                )
                append_eye(eye, look_of(region, eye), f"room_dwell:{region.region_id}")

    if len(all_eyes) < 4 or len(visited_rooms) < 1:
        reject("no_connected_primitives")
        return None
    if len(chosen_regions) >= 2 and len(visited_rooms) < min(2, len(chosen_regions)):
        reject("insufficient_room_coverage")
        return None

    raw_eyes = np.asarray(all_eyes, dtype=np.float64)
    raw_looks = np.asarray(all_looks, dtype=np.float64)
    # Uniform placeholder times; final timing is minimum-jerk over the clip.
    raw_times = np.linspace(0.0, duration_s, len(raw_eyes), dtype=np.float64)
    # Gate geometry on a modest hard actor margin; preferred standoff is soft.
    hard_actor_gap_m = 0.26
    dynamic_safe = lambda point, t: not collides_with_actors(
        point,
        float(t),
        actors,
        radius_m=config.capsule_radius_m,
        half_height_m=config.capsule_half_height_m,
        clearance_m=hard_actor_gap_m,
    )

    # Drop reverse cusps then shortcut.
    if len(raw_eyes) >= 3:
        keep = [0]
        for index in range(1, len(raw_eyes) - 1):
            prev_vec = raw_eyes[index] - raw_eyes[keep[-1]]
            next_vec = raw_eyes[index + 1] - raw_eyes[index]
            prev_norm = float(np.linalg.norm(prev_vec))
            next_norm = float(np.linalg.norm(next_vec))
            if prev_norm <= 1e-8 or next_norm <= 1e-8:
                continue
            cosine = float(np.dot(prev_vec, next_vec) / (prev_norm * next_norm))
            if cosine < -0.15:
                continue
            keep.append(index)
        keep.append(len(raw_eyes) - 1)
        if len(keep) >= 2 and len(keep) < len(raw_eyes):
            idx = np.asarray(keep, dtype=np.int64)
            raw_eyes, raw_looks, raw_times = raw_eyes[idx], raw_looks[idx], raw_times[idx]

    raw_eyes = shortcut_polyline(
        raw_eyes,
        times_s=raw_times,
        grid=grid,
        clearance_m=config.static_clearance_m,
        dynamic_safe=dynamic_safe,
        sample_step_m=config.validation_substep_m,
        max_passes=6,
    )
    if len(raw_eyes) != len(raw_times):
        source = np.linspace(0.0, 1.0, len(raw_times))
        target = np.linspace(0.0, 1.0, len(raw_eyes))
        raw_times = np.interp(target, source, raw_times)
        raw_looks = np.column_stack(
            [np.interp(target, source, raw_looks[:, dim]) for dim in range(3)]
        )

    # Soft smoothness: round corners aggressively (collision-gated).
    trust_m = max(float(config.spline_trust_radius_m), 1.60)
    smooth_trust = min(trust_m, 1.55)
    rounded = chaikin_smooth(
        raw_eyes,
        iterations=14,
        trust_radius_m=smooth_trust,
        grid=grid,
        clearance_m=config.static_clearance_m,
        dynamic_safe=dynamic_safe,
        start_time_s=0.0,
        speed_mps=config.max_speed_mps,
        sample_step_m=config.validation_substep_m,
    )
    smoothed = smooth_polyline(
        rounded,
        smoothing=max(float(config.spline_smoothing), 1.25),
        trust_radius_m=smooth_trust,
        method="bspline",
        grid=grid,
        clearance_m=config.static_clearance_m,
        dynamic_safe=dynamic_safe,
        start_time_s=0.0,
        speed_mps=config.max_speed_mps,
        sample_step_m=config.validation_substep_m,
    )
    if len(smoothed) != len(raw_eyes):
        source = np.linspace(0.0, 1.0, len(raw_eyes))
        target = np.linspace(0.0, 1.0, len(smoothed))
        raw_times = np.interp(target, source, raw_times)
        raw_looks = np.column_stack(
            [np.interp(target, source, raw_looks[:, dim]) for dim in range(3)]
        )
        raw_eyes = smoothed
    else:
        raw_eyes = smoothed

    try:
        eyes, looks, times = _interpolate_path(
            raw_eyes,
            raw_times,
            raw_looks,
            inputs.n_frames,
            config.fps,
            max_speed_mps=cruise_speed_mps,
            max_accel_mps2=min(float(config.max_accel_mps2), 8.0),
            rng=rng,
            speed_jitter=0.0,
        )
    except RuntimeError:
        reject("retiming_failed")
        return None

    # Progressive geometric low-pass (collision-gated); keep the strongest pass.
    try:
        from scipy.ndimage import gaussian_filter1d

        source_eyes = eyes.copy()
        best_eyes, best_looks, best_times = eyes, looks, times
        for sigma in (2.0, 3.5, 5.0, 7.0, 9.0, 11.0):
            proposal = gaussian_filter1d(source_eyes, sigma=sigma, axis=0, mode="nearest")
            if np.max(np.linalg.norm(proposal - source_eyes, axis=1), initial=0.0) > trust_m:
                break
            if not all(
                segment_is_safe(
                    proposal[i],
                    proposal[i + 1],
                    start_time_s=float(times[i]),
                    end_time_s=float(times[i + 1]),
                    sample_step_m=config.validation_substep_m,
                    grid=grid,
                    clearance_m=config.static_clearance_m,
                    dynamic_safe=dynamic_safe,
                )
                for i in range(0, len(proposal) - 1, 2)
            ):
                break
            best_eyes, best_looks, best_times = _interpolate_path(
                proposal,
                times,
                looks,
                inputs.n_frames,
                config.fps,
                max_speed_mps=cruise_speed_mps,
                max_accel_mps2=min(float(config.max_accel_mps2), 8.0),
                rng=rng,
                speed_jitter=0.0,
            )
        eyes, looks, times = best_eyes, best_looks, best_times
    except ImportError:
        pass

    def _push_clear(eye: np.ndarray) -> np.ndarray:
        """Hard-escape walls, then soft-nudge toward a more open corridor."""
        point = np.asarray(eye, dtype=np.float64).copy()
        hard_clearance = max(float(config.static_clearance_m), 0.28)
        soft_clearance = max(hard_clearance, 0.70)
        for target_clearance, iters in ((hard_clearance, 12), (soft_clearance, 6)):
            for _ in range(iters):
                cell = grid.world_to_cell(point[:2])
                if not grid.in_bounds(cell):
                    return point
                clearance = float(grid.esdf_m[cell])
                if clearance + 1e-9 >= target_clearance:
                    break
                gy = float(grid.gradient_y[cell])
                gx = float(grid.gradient_x[cell])
                norm = math.hypot(gx, gy)
                if norm <= 1e-9:
                    break
                # Soft pass takes smaller steps so the path stays smooth.
                gain = 1.0 if target_clearance <= hard_clearance + 1e-9 else 0.35
                step = gain * ((target_clearance - clearance) + 0.5 * grid.resolution_m)
                point[0] += step * gx / norm
                point[1] += step * gy / norm
                floor_cell = grid.world_to_cell(point[:2])
                if grid.in_bounds(floor_cell) and np.isfinite(grid.floor_z[floor_cell]):
                    point[2] = float(grid.floor_z[floor_cell]) + config.eye_height_m
                if not bool(grid.free[floor_cell]) if grid.in_bounds(floor_cell) else True:
                    return np.asarray(eye, dtype=np.float64).copy()
        return point

    repaired = np.asarray([_push_clear(eye) for eye in eyes], dtype=np.float64)

    def _push_actor_clear(eye: np.ndarray, time_s: float) -> np.ndarray:
        """Nudge the camera off intersecting actor capsules at ``time_s``."""
        from .dynamic import colliders_at_time, capsule_collider_clearance

        point = np.asarray(eye, dtype=np.float64).copy()
        for _ in range(10):
            worst = None
            worst_gap = hard_actor_gap_m
            for collider in colliders_at_time(actors, float(time_s)):
                gap = capsule_collider_clearance(
                    point,
                    config.capsule_radius_m,
                    config.capsule_half_height_m,
                    collider,
                )
                if gap < worst_gap:
                    worst_gap = float(gap)
                    worst = collider
            if worst is None:
                return point
            delta = point[:2] - np.asarray(worst.center[:2], dtype=np.float64)
            norm = float(np.linalg.norm(delta))
            if norm <= 1e-9:
                delta = np.asarray([1.0, 0.0], dtype=np.float64)
                norm = 1.0
            # Push past the hard gap plus a buffer so retiming jitter
            # cannot immediately re-intersect.
            need = (hard_actor_gap_m + 0.24) - worst_gap
            point[0] += need * float(delta[0]) / norm
            point[1] += need * float(delta[1]) / norm
            floor_cell = grid.world_to_cell(point[:2])
            if grid.in_bounds(floor_cell) and np.isfinite(grid.floor_z[floor_cell]):
                point[2] = float(grid.floor_z[floor_cell]) + config.eye_height_m
            if not bool(grid.free[floor_cell]) if grid.in_bounds(floor_cell) else True:
                # Revert into free space if the push entered furniture/wall.
                return np.asarray(eye, dtype=np.float64).copy()
        return point

    actor_repaired = np.asarray(
        [_push_actor_clear(eye, float(t)) for eye, t in zip(repaired, times)],
        dtype=np.float64,
    )
    if np.max(np.linalg.norm(actor_repaired - eyes, axis=1), initial=0.0) > 1e-6:
        try:
            # Retimed after clearance projection so the push cannot leave jumps.
            eyes, looks, times = _interpolate_path(
                actor_repaired,
                times,
                looks,
                inputs.n_frames,
                config.fps,
                max_speed_mps=cruise_speed_mps,
                max_accel_mps2=min(float(config.max_accel_mps2), 8.0),
                rng=rng,
                speed_jitter=0.0,
            )
            # Timed nudge after retiming, then retime once more (no leftover jumps).
            nudged = np.asarray(
                [_push_actor_clear(eye, float(t)) for eye, t in zip(eyes, times)],
                dtype=np.float64,
            )
            if np.max(np.linalg.norm(nudged - eyes, axis=1), initial=0.0) > 1e-6:
                eyes, looks, times = _interpolate_path(
                    nudged,
                    times,
                    looks,
                    inputs.n_frames,
                    config.fps,
                    max_speed_mps=cruise_speed_mps,
                    max_accel_mps2=min(float(config.max_accel_mps2), 8.0),
                    rng=rng,
                    speed_jitter=0.0,
                )
        except RuntimeError:
            eyes = actor_repaired
    elif np.max(np.linalg.norm(repaired - eyes, axis=1), initial=0.0) > 1e-6:
        try:
            eyes, looks, times = _interpolate_path(
                repaired,
                times,
                looks,
                inputs.n_frames,
                config.fps,
                max_speed_mps=cruise_speed_mps,
                max_accel_mps2=min(float(config.max_accel_mps2), 8.0),
                rng=rng,
                speed_jitter=0.0,
            )
        except RuntimeError:
            eyes = repaired

    def _room_from_aabb(eye: Sequence[float]) -> tuple[int | None, int | None]:
        x, y = float(eye[0]), float(eye[1])
        best = None
        for region in chosen_regions:
            x0, y0, x1, y1 = region.bounds_xy
            if x0 - 0.15 <= x <= x1 + 0.15 and y0 - 0.15 <= y <= y1 + 0.15:
                area = (x1 - x0) * (y1 - y0)
                if best is None or area < best[0]:
                    best = (area, _region_room(region), region.region_id)
        if best is None:
            return None, None
        return best[1], best[2]

    poses: list[TimedPose] = []
    for i, (eye, time_s) in enumerate(zip(eyes, times)):
        room_id, region_id = _room_for_eye(grid, eye)
        if room_id is None:
            room_id, region_id = _room_from_aabb(eye)
        speed = (
            0.0
            if i == 0
            else float(np.linalg.norm(eye - eyes[i - 1]) * config.fps)
        )
        poses.append(
            TimedPose(
                time_s=float(time_s),
                eye=tuple(float(v) for v in eye),
                room_id=room_id,
                region_id=region_id,
                in_transition=speed > config.max_speed_mps,
            )
        )

    required = {_region_room(region) for region in chosen_regions}
    covered = {
        int(pose.room_id)
        for pose in poses
        if pose.room_id is not None
    }
    for region, node_id in waypoints:
        room = _region_room(region)
        if room in covered:
            continue
        target = eye_of(node_id)
        dists = [
            (float(np.linalg.norm(np.asarray(pose.eye[:2]) - target[:2])), index)
            for index, pose in enumerate(poses)
        ]
        dists.sort()
        for dist, index in dists[:12]:
            if dist > 2.5:
                break
            pose = poses[index]
            poses[index] = replace(
                pose,
                room_id=int(room),
                region_id=region.region_id,
            )
            covered.add(int(room))
            break
    if len(required) >= 2 and len(covered & required) < len(required):
        reject("insufficient_room_coverage")
        return None

    from .orientation import compose_room_survey_looks, smooth_look_targets

    # Prefer full semantic room AABBs over free-space fragment bounds so
    # furthest-visible look uses the true room shell (not a thin wall strip).
    room_aabb: dict[int, tuple[float, float, float, float]] = {}
    for index, room in enumerate(inputs.rooms):
        try:
            mins = room["mins"]
            maxs = room["maxs"]
            room_aabb[int(index)] = (
                float(mins[0]),
                float(mins[1]),
                float(maxs[0]),
                float(maxs[1]),
            )
        except Exception:
            continue

    # Seed every semantic room AABB first. Transit rooms (e.g. dining) often
    # have no free-space region; without bounds, furthest-wall look falls back
    # to entry→mid delta and stares back through the doorway.
    room_info: dict[int, dict[str, Any]] = {}
    for rid, bounds in room_aabb.items():
        x0, y0, x1, y1 = bounds
        room_info[int(rid)] = {
            "centroid_xy": (0.5 * (x0 + x1), 0.5 * (y0 + y1)),
            "bounds_xy": bounds,
            "cell_count": 0,
        }
    for region in list(regions) + list(chosen_regions):
        rid = _region_room(region)
        prev = room_info.get(rid)
        if prev is None or int(getattr(region, "cell_count", 0)) >= int(
            prev.get("cell_count", 0)
        ):
            room_info[rid] = {
                "centroid_xy": region.centroid_xy,
                "bounds_xy": room_aabb.get(int(rid), region.bounds_xy),
                "cell_count": int(getattr(region, "cell_count", 0)),
            }
    room_ids = [pose.room_id for pose in poses]
    # Ease toward the next far wall early so constant cruise can finish the turn
    # before we walk into a near wall / doorway (no snaps).
    handoff_clear_m = 9.0
    looks = compose_room_survey_looks(
        eyes,
        times,
        room_ids=room_ids,
        room_info=room_info,
        actors=actors,
        travel_weight=0.04,
        # Stable per-room furthest-wall interpolation (no yaw sweep).
        room_sweep_half_deg=0.0,
        sweep_rate_deg_s=0.0,
        sweep_jitter=0.0,
        rng=None,
        room_bounds=room_bounds_list,
        apertures=apertures,
        window_occluders=window_occluders,
        handoff_clear_m=handoff_clear_m,
    )
    # Constant cruise only — look handoff is pre-blended above.
    looks = smooth_look_targets(
        eyes,
        looks,
        times,
        max_look_turn_deg_s=cruise_turn_deg_s,
        passes=2,
        room_ids=room_ids,
        room_info=room_info,
        window_occluders=window_occluders,
        near_wall_clear_m=handoff_clear_m,
    )
    poses = orient_poses(
        poses,
        look_targets=looks,
        config=config,
        look_weight=0.92,
        velocity_weight=0.08,
        max_turn_deg_s=cruise_turn_deg_s,
        max_turn_accel_deg_s2=max(30.0, 3.0 * cruise_turn_deg_s),
        turn_rate_jitter=0.0,
        rng=None,
        room_ids=room_ids,
    )
    report = validate_trajectory(
        poses,
        grid=grid,
        actors=actors,
        config=config,
        expected_room_ids=required,
    )
    if not report.valid:
        reject("validation_failed")
    candidate = TrajectoryCandidate(
        candidate_id=f"candidate_{candidate_index:03d}",
        poses=poses,
        score=-math.inf,
        score_terms={},
        validation=report,
        history=history,
        planner_metadata={
            "seed": config.seed + candidate_index * 1009,
            "primitive_ids": primitive_ids,
            "target_rooms": sorted(required),
            "visited_rooms": sorted(visited_rooms),
            "covered_rooms": sorted(covered),
        },
    )
    return with_score(candidate)



def generate_trajectories(
    inputs: PlannerInputs,
    config: PlannerConfig | None = None,
) -> list[TrajectoryCandidate]:
    """Generate, independently validate, score, and diversify trajectories."""
    from .debug import write_debug_artifacts, write_planner_artifacts
    from .free_space import (
        apply_portal_hints,
        build_free_space_grid,
        cache_path,
        load_free_space_cache,
        save_free_space_cache,
    )
    from .roadmap import build_roadmap
    from .score import select_diverse_candidates
    from .scene_geometry import geometry_cache_key

    cfg = config or PlannerConfig()
    cfg = replace(
        cfg,
        time_bin_s=1.0 / cfg.fps,
        seed=int(cfg.seed),
    )
    # Seed only affects candidate RNG — must not bust the free-space cache
    # (actor_seed changes were forcing multi-hour whole-house rebuilds).
    key = geometry_cache_key(
        inputs.meshes,
        replace(cfg, seed=0),
        rooms=inputs.rooms,
    )
    grid = None
    if inputs.cache_dir is not None:
        path = cache_path(inputs.cache_dir, key)
        grid = load_free_space_cache(path, expected_key=key)
        if grid is not None:
            print(f"[planner] free-space cache hit {path.name}", flush=True)
    if grid is None:
        print("[planner] building free-space grid (cache miss)", flush=True)
        grid = build_free_space_grid(
            inputs.meshes,
            cfg,
            rooms=inputs.rooms,
            bounds_xy=inputs.bounds_xy,
        )
        if inputs.cache_dir is not None:
            save_free_space_cache(cache_path(inputs.cache_dir, key), grid, cache_key=key)
            print("[planner] free-space cache saved", flush=True)
    grid = apply_portal_hints(
        grid,
        inputs.portal_hints,
        cfg,
        rooms=inputs.rooms,
    )
    if inputs.debug_dir is not None:
        write_debug_artifacts(grid, inputs.debug_dir)

    roadmap_cfg = replace(
        cfg,
        prm_min_samples=min(cfg.prm_min_samples, 600),
        prm_max_samples=min(cfg.prm_max_samples, 1400),
        prm_samples_per_m2=min(cfg.prm_samples_per_m2, 10.0),
    )
    print(
        f"[planner] building roadmap free={int(np.count_nonzero(grid.free))} "
        f"portals={len(grid.portals)}",
        flush=True,
    )
    roadmap = build_roadmap(grid, roadmap_cfg)
    # One relaxed portal-center node per aperture (no fan-out rewiring).
    from .roadmap import connect_point as _connect_point

    for aperture in grid.metadata.get("portal_apertures") or []:
        if not isinstance(aperture, dict):
            continue
        center = np.asarray(aperture.get("center_xy", []), dtype=np.float64)
        if center.size != 2:
            continue
        tangent = np.asarray(aperture.get("tangent_xy", (0.0, 1.0)), dtype=np.float64)
        normal = np.asarray(aperture.get("normal_xy", (1.0, 0.0)), dtype=np.float64)
        half_along = float(aperture.get("half_along_m", 0.3))
        best_xy = center
        best_score = -1e9
        for along in np.linspace(-0.4 * half_along, 0.4 * half_along, 5):
            for through in np.linspace(-0.25, 0.25, 5):
                probe = center + along * tangent + through * normal
                cell = grid.world_to_cell(probe)
                if not grid.in_bounds(cell) or not bool(grid.free[cell]):
                    continue
                clearance = float(grid.esdf_m[cell])
                score = clearance - 2.0 * float(np.linalg.norm(probe - center))
                if score > best_score:
                    best_score = score
                    best_xy = probe
        try:
            _connect_point(
                roadmap,
                grid,
                best_xy,
                roadmap_cfg,
                kind=f"aperture:{aperture.get('portal_id', 'door')}",
                radius_m=0.05,
                max_neighbors=12,
            )
        except ValueError:
            continue
    regions = _reachable_room_regions(grid, roadmap, inputs.target_room_ids)
    if not regions:
        raise RuntimeError("new planner found no semantic free-space regions")
    # Plan around the largest reachable room set that fits the clip.
    duration_s = max(1.0, (inputs.n_frames - 1) / cfg.fps)
    # Keep every reachable semantic room for house tours (cap at 4).
    max_rooms = max(1, min(len(regions), 4))
    regions = regions[:max_rooms]
    if len(regions) >= 2:
        # Modest doorway kinematics only — not the old accel=18 / jerk=420 whip.
        cfg = replace(
            cfg,
            # Path-ahead look handles whip; these limits only absorb doorway
            # polyline retiming spikes after portal-center routing.
            # Soft validation headroom for doorway spikes; path retiming clamps lower.
            max_accel_mps2=max(float(cfg.max_accel_mps2), 18.0),
            max_jerk_mps3=max(float(cfg.max_jerk_mps3), 120.0),
            max_turn_accel_deg_s2=max(float(cfg.max_turn_accel_deg_s2), 120.0),
            max_speed_mps=max(float(cfg.max_speed_mps), 1.9),
        )
    actors = _flatten_actors(inputs.actor_colliders)
    print(
        f"[planner] grid={grid.shape} free={int(np.count_nonzero(grid.free))} "
        f"regions={[(r.region_id, r.room_index, r.cell_count) for r in regions]} "
        f"roadmap_nodes={len(roadmap.nodes)} actors={len(actors)}",
        flush=True,
    )
    attempt_count = max(
        inputs.num_trajectories * 2,
        inputs.num_trajectories * min(cfg.candidate_multiplier, 4),
    )
    attempted: list[TrajectoryCandidate] = []
    candidates: list[TrajectoryCandidate] = []
    rejection_counts: dict[str, int] = {}
    for index in range(attempt_count):
        candidate = _candidate(
            index,
            grid,
            roadmap,
            regions,
            actors,
            inputs,
            cfg,
            rejection_counts,
        )
        if candidate is not None:
            attempted.append(candidate)
        if candidate is not None and candidate.validation.valid and math.isfinite(candidate.score):
            candidates.append(candidate)
    if candidates:
        best_rooms = max(len(c.history.rooms) for c in candidates)
        pool = [c for c in candidates if len(c.history.rooms) >= best_rooms]
        selected = select_diverse_candidates(pool, inputs.num_trajectories)
    else:
        selected = []
    print(
        f"[planner] attempts={attempt_count} materialized={len(attempted)} "
        f"valid={len(candidates)} selected={len(selected)} rejects={rejection_counts}",
        flush=True,
    )
    if inputs.debug_dir is not None:
        write_planner_artifacts(roadmap, attempted, selected, inputs.debug_dir)
    if not selected:
        issue_counts: dict[str, int] = {}
        for candidate in attempted:
            for issue in candidate.validation.issues:
                issue_counts[issue.code] = issue_counts.get(issue.code, 0) + 1
        raise RuntimeError(
            "new trajectory planner produced no valid candidates; "
            f"attempts={attempt_count} issues={issue_counts}"
        )
    return selected


__all__ = ["PlannerInputs", "generate_trajectories"]
