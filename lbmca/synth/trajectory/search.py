"""Time-aware deterministic search over a trajectory roadmap."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import heapq
import math
from typing import Iterable, Mapping, Sequence

import numpy as np

from .types import ActorCollider, PlannerConfig, Roadmap, RoadmapEdge, TimedPose


@dataclass(frozen=True)
class SearchStep:
    """One reconstructed roadmap state."""

    node_id: int
    time_bin: int
    time_s: float
    waited: bool = False


@dataclass(frozen=True)
class SearchResult:
    """Result of a time-aware roadmap search."""

    steps: tuple[SearchStep, ...]
    poses: tuple[TimedPose, ...]
    arrival_time_s: float
    expanded_states: int

    @property
    def node_ids(self) -> tuple[int, ...]:
        return tuple(step.node_id for step in self.steps)

    @property
    def times_s(self) -> tuple[float, ...]:
        return tuple(step.time_s for step in self.steps)


class NoPathError(RuntimeError):
    """Raised when no collision-free path exists within the time horizon."""


def _actor_tracks(
    colliders: Iterable[ActorCollider] | Mapping[str, Sequence[ActorCollider]],
) -> dict[str, tuple[ActorCollider, ...]]:
    tracks: dict[str, list[ActorCollider]] = defaultdict(list)
    if isinstance(colliders, Mapping):
        source = (item for values in colliders.values() for item in values)
    else:
        source = iter(colliders)
    for collider in source:
        tracks[collider.actor_id].append(collider)
    return {
        actor_id: tuple(sorted(items, key=lambda item: (item.time_s, item.frame)))
        for actor_id, items in sorted(tracks.items())
    }


def interpolate_actor(
    track: Sequence[ActorCollider], time_s: float
) -> ActorCollider | None:
    """Linearly interpolate one actor track at ``time_s``.

    Endpoints are held outside the sampled interval.  This is conservative for
    actors whose animation data does not quite span the requested path.
    """
    if not track:
        return None
    if time_s <= track[0].time_s:
        return track[0]
    if time_s >= track[-1].time_s:
        return track[-1]
    lo, hi = 0, len(track) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if track[mid].time_s <= time_s:
            lo = mid
        else:
            hi = mid
    a, b = track[lo], track[hi]
    span = b.time_s - a.time_s
    alpha = 0.0 if span <= 0.0 else (time_s - a.time_s) / span

    def lerp(x: float, y: float) -> float:
        return float(x + (y - x) * alpha)

    center = tuple(lerp(a.center[i], b.center[i]) for i in range(3))
    aabb_min = tuple(lerp(a.aabb_min[i], b.aabb_min[i]) for i in range(3))
    aabb_max = tuple(lerp(a.aabb_max[i], b.aabb_max[i]) for i in range(3))
    return ActorCollider(
        actor_id=a.actor_id,
        frame=int(round(lerp(a.frame, b.frame))),
        time_s=float(time_s),
        center=center,
        radius_m=max(a.radius_m, b.radius_m),
        z_min=lerp(a.z_min, b.z_min),
        z_max=lerp(a.z_max, b.z_max),
        aabb_min=aabb_min,
        aabb_max=aabb_max,
        yaw=lerp(a.yaw, b.yaw),
        mode=a.mode if alpha < 0.5 else b.mode,
    )


def capsule_collides_actor(
    eye: Sequence[float],
    actor: ActorCollider,
    config: PlannerConfig = PlannerConfig(),
) -> bool:
    """Test the planner's vertical camera capsule against an actor capsule."""
    eye_x, eye_y, eye_z = map(float, eye[:3])
    dx = eye_x - float(actor.center[0])
    dy = eye_y - float(actor.center[1])
    # actor_clearance_m is the desired clearance of the camera centerline;
    # retain the physical camera capsule radius if configured larger.
    camera_buffer = max(config.capsule_radius_m, config.actor_clearance_m)
    horizontal_limit = float(actor.radius_m) + camera_buffer
    if dx * dx + dy * dy >= horizontal_limit * horizontal_limit:
        return False
    camera_min = eye_z - config.capsule_half_height_m - config.capsule_radius_m
    camera_max = eye_z + config.capsule_half_height_m + config.capsule_radius_m
    actor_min = float(actor.z_min) - camera_buffer
    actor_max = float(actor.z_max) + camera_buffer
    return camera_max >= actor_min and actor_max >= camera_min


def position_is_dynamic_free(
    eye: Sequence[float],
    time_s: float,
    tracks: Mapping[str, Sequence[ActorCollider]],
    config: PlannerConfig = PlannerConfig(),
) -> bool:
    """Check a camera capsule against all interpolated actor capsules."""
    for actor_id in sorted(tracks):
        actor = interpolate_actor(tracks[actor_id], time_s)
        if actor is not None and capsule_collides_actor(eye, actor, config):
            return False
    return True


def edge_is_dynamic_free(
    start_eye: Sequence[float],
    end_eye: Sequence[float],
    start_time_s: float,
    end_time_s: float,
    tracks: Mapping[str, Sequence[ActorCollider]],
    config: PlannerConfig = PlannerConfig(),
) -> bool:
    """Continuously sample a moving camera capsule and interpolated actors."""
    start = np.asarray(start_eye, dtype=np.float64)
    end = np.asarray(end_eye, dtype=np.float64)
    duration = max(0.0, float(end_time_s) - float(start_time_s))
    length = float(np.linalg.norm(end - start))
    spatial_n = int(math.ceil(length / max(config.edge_sample_m, 1e-6)))
    temporal_n = int(math.ceil(duration / max(config.time_bin_s * 0.5, 1e-6)))
    count = max(1, spatial_n, temporal_n)
    for index in range(count + 1):
        alpha = index / count
        eye = start + (end - start) * alpha
        time_s = start_time_s + duration * alpha
        if not position_is_dynamic_free(eye, time_s, tracks, config):
            return False
    return True


def _node_eye(roadmap: Roadmap, node_id: int, config: PlannerConfig) -> np.ndarray:
    node = roadmap.nodes[node_id]
    return np.array(
        [node.xy[0], node.xy[1], node.z + config.eye_height_m],
        dtype=np.float64,
    )


def _static_edge_valid(
    roadmap: Roadmap,
    edge: RoadmapEdge,
    radius_m: float,
) -> bool:
    # Portal stitching intentionally admits a small clearance shortfall at
    # carved door throats. Keep those edges searchable or multi-room A* dies.
    min_clearance = float(radius_m)
    if edge.region_transition is not None:
        min_clearance = max(0.0, float(radius_m) - 0.12)
    else:
        # Same-region island bridges use the same doorway tolerance.
        min_clearance = max(0.0, float(radius_m) - 0.10)
    if edge.min_clearance_m + 1e-9 < min_clearance:
        return False
    # Adjacency is authoritative: force-stitched portal/island edges may exist
    # even when the initial PRM edge_cache marked the chord invalid.
    return True


def _reconstruct(
    roadmap: Roadmap,
    goal_state: tuple[int, int],
    parents: Mapping[tuple[int, int], tuple[tuple[int, int], bool] | None],
    start_time_s: float,
    config: PlannerConfig,
    expanded: int,
) -> SearchResult:
    states: list[tuple[tuple[int, int], bool]] = []
    current = goal_state
    while True:
        parent = parents[current]
        if parent is None:
            states.append((current, False))
            break
        previous, waited = parent
        states.append((current, waited))
        current = previous
    states.reverse()
    steps: list[SearchStep] = []
    poses: list[TimedPose] = []
    for (node_id, time_bin), waited in states:
        time_s = start_time_s + time_bin * config.time_bin_s
        node = roadmap.nodes[node_id]
        steps.append(SearchStep(node_id, time_bin, time_s, waited))
        poses.append(
            TimedPose(
                time_s=time_s,
                eye=(node.xy[0], node.xy[1], node.z + config.eye_height_m),
                region_id=node.region_id,
                in_transition=False,
            )
        )
    return SearchResult(
        steps=tuple(steps),
        poses=tuple(poses),
        arrival_time_s=steps[-1].time_s,
        expanded_states=expanded,
    )


def time_aware_astar(
    roadmap: Roadmap,
    start_node: int,
    goal_node: int,
    colliders: Iterable[ActorCollider] | Mapping[str, Sequence[ActorCollider]] = (),
    config: PlannerConfig = PlannerConfig(),
    *,
    start_time_s: float = 0.0,
    max_time_s: float | None = None,
    radius_m: float | None = None,
) -> SearchResult:
    """Run deterministic A* over ``(roadmap node, time bin)`` states.

    Traversals are quantized upward to time bins, preserving the configured
    speed limit.  A one-bin wait action permits moving actors to clear edges.
    """
    if not (0 <= start_node < len(roadmap.nodes)):
        raise IndexError("start_node is outside the roadmap")
    if not (0 <= goal_node < len(roadmap.nodes)):
        raise IndexError("goal_node is outside the roadmap")
    if config.time_bin_s <= 0.0 or config.max_speed_mps <= 0.0:
        raise ValueError("time_bin_s and max_speed_mps must be positive")
    radius = (
        float(roadmap.metadata.get("radius_m", config.static_clearance_m))
        if radius_m is None
        else float(radius_m)
    )
    tracks = _actor_tracks(colliders)
    start_eye = _node_eye(roadmap, start_node, config)
    if not position_is_dynamic_free(start_eye, start_time_s, tracks, config):
        raise NoPathError("start is occupied by a dynamic actor")

    direct = float(
        np.linalg.norm(_node_eye(roadmap, goal_node, config)[:2] - start_eye[:2])
    )
    if max_time_s is None:
        # A generous geometric allowance plus the configured waiting budget.
        max_time_s = start_time_s + max(
            30.0, 4.0 * direct / config.max_speed_mps + config.max_wait_s
        )
    max_bin = int(math.floor((max_time_s - start_time_s) / config.time_bin_s))
    if max_bin < 0:
        raise NoPathError("time horizon ends before the start time")
    wait_limit_bins = max(0, int(math.ceil(config.max_wait_s / config.time_bin_s)))

    def heuristic(node_id: int) -> float:
        a = roadmap.nodes[node_id].xy
        b = roadmap.nodes[goal_node].xy
        return math.dist(a, b) / config.max_speed_mps

    start_state = (start_node, 0)
    parents: dict[
        tuple[int, int], tuple[tuple[int, int], bool] | None
    ] = {start_state: None}
    wait_counts: dict[tuple[int, int], int] = {start_state: 0}
    queue: list[tuple[float, float, int, int]] = [
        (heuristic(start_node), 0.0, 0, start_node)
    ]
    expanded = 0

    while queue:
        _, elapsed, time_bin, node_id = heapq.heappop(queue)
        state = (node_id, time_bin)
        if state not in parents or abs(elapsed - time_bin * config.time_bin_s) > 1e-9:
            continue
        expanded += 1
        if node_id == goal_node:
            return _reconstruct(
                roadmap, state, parents, start_time_s, config, expanded
            )
        if time_bin >= max_bin:
            continue
        source_eye = _node_eye(roadmap, node_id, config)
        source_time = start_time_s + time_bin * config.time_bin_s

        # Edges are sorted explicitly so the heap's node/time tie-break remains
        # deterministic even if a caller supplied an unordered adjacency list.
        edges = sorted(
            roadmap.adjacency.get(node_id, ()),
            key=lambda edge: (edge.node_b, edge.length_m),
        )
        for edge in edges:
            if not _static_edge_valid(roadmap, edge, radius):
                continue
            speed = (
                config.transition_speed_mps
                if edge.region_transition is not None
                else config.max_speed_mps
            )
            speed = max(1e-9, speed)
            minimum_duration = max(edge.travel_time_s, edge.length_m / speed)
            bins = max(1, int(math.ceil(minimum_duration / config.time_bin_s)))
            next_bin = time_bin + bins
            if next_bin > max_bin:
                continue
            target_eye = _node_eye(roadmap, edge.node_b, config)
            target_time = start_time_s + next_bin * config.time_bin_s
            if not edge_is_dynamic_free(
                source_eye,
                target_eye,
                source_time,
                target_time,
                tracks,
                config,
            ):
                continue
            next_state = (edge.node_b, next_bin)
            if next_state in parents:
                continue
            parents[next_state] = (state, False)
            wait_counts[next_state] = 0
            next_elapsed = next_bin * config.time_bin_s
            heapq.heappush(
                queue,
                (
                    next_elapsed + heuristic(edge.node_b),
                    next_elapsed,
                    next_bin,
                    edge.node_b,
                ),
            )

        # Safe-interval-style waiting: only create a state if the capsule is
        # safe for the entire bin, and cap consecutive waits.
        consecutive_waits = wait_counts[state]
        next_bin = time_bin + 1
        if consecutive_waits < wait_limit_bins and next_bin <= max_bin:
            next_time = start_time_s + next_bin * config.time_bin_s
            next_state = (node_id, next_bin)
            if next_state not in parents and edge_is_dynamic_free(
                source_eye,
                source_eye,
                source_time,
                next_time,
                tracks,
                config,
            ):
                parents[next_state] = (state, True)
                wait_counts[next_state] = consecutive_waits + 1
                next_elapsed = next_bin * config.time_bin_s
                heapq.heappush(
                    queue,
                    (
                        next_elapsed + heuristic(node_id),
                        next_elapsed,
                        next_bin,
                        node_id,
                    ),
                )

    raise NoPathError(
        f"no collision-free path from {start_node} to {goal_node} "
        f"within {max_time_s:.3f}s"
    )


def static_shortest_path(
    roadmap: Roadmap,
    start_node: int,
    goal_node: int,
    config: PlannerConfig = PlannerConfig(),
    *,
    radius_m: float | None = None,
) -> SearchResult:
    """Deterministic Dijkstra over roadmap nodes only (no time dimension)."""
    if not (0 <= start_node < len(roadmap.nodes)):
        raise IndexError("start_node is outside the roadmap")
    if not (0 <= goal_node < len(roadmap.nodes)):
        raise IndexError("goal_node is outside the roadmap")
    radius = (
        float(roadmap.metadata.get("radius_m", config.static_clearance_m))
        if radius_m is None
        else float(radius_m)
    )
    if start_node == goal_node:
        eye = _node_eye(roadmap, start_node, config)
        pose = TimedPose(
            time_s=0.0,
            eye=tuple(float(v) for v in eye),
            room_id=None,
            region_id=roadmap.nodes[start_node].region_id,
        )
        step = SearchStep(start_node, 0, 0.0, False)
        return SearchResult((step,), (pose,), 0.0, 1)

    parents: dict[int, int | None] = {start_node: None}
    best: dict[int, float] = {start_node: 0.0}
    queue: list[tuple[float, int]] = [(0.0, start_node)]
    expanded = 0
    while queue:
        cost, node_id = heapq.heappop(queue)
        if cost > best.get(node_id, math.inf) + 1e-12:
            continue
        expanded += 1
        if node_id == goal_node:
            chain = [node_id]
            while parents[chain[-1]] is not None:
                chain.append(parents[chain[-1]])  # type: ignore[arg-type]
            chain.reverse()
            steps: list[SearchStep] = []
            poses: list[TimedPose] = []
            elapsed = 0.0
            for index, current in enumerate(chain):
                if index > 0:
                    prev = chain[index - 1]
                    length = math.dist(
                        roadmap.nodes[prev].xy, roadmap.nodes[current].xy
                    )
                    elapsed += length / max(1e-9, config.max_speed_mps)
                eye = _node_eye(roadmap, current, config)
                steps.append(SearchStep(current, index, elapsed, False))
                poses.append(
                    TimedPose(
                        time_s=elapsed,
                        eye=tuple(float(v) for v in eye),
                        room_id=None,
                        region_id=roadmap.nodes[current].region_id,
                    )
                )
            return SearchResult(
                tuple(steps), tuple(poses), elapsed, expanded
            )
        edges = sorted(
            roadmap.adjacency.get(node_id, ()),
            key=lambda edge: (edge.node_b, edge.length_m),
        )
        for edge in edges:
            if not _static_edge_valid(roadmap, edge, radius):
                continue
            nxt = edge.node_b
            # Prefer open corridors over wall-hugging shortcuts.
            edge_clear = float(getattr(edge, "min_clearance_m", radius) or radius)
            length = float(edge.length_m)
            candidate = cost + length * (1.0 + 1.05 / max(edge_clear, 0.25))
            if candidate + 1e-12 < best.get(nxt, math.inf):
                best[nxt] = candidate
                parents[nxt] = node_id
                heapq.heappush(queue, (candidate, nxt))
    raise NoPathError(
        f"no static path from {start_node} to {goal_node}"
    )


def search_roadmap(*args: object, **kwargs: object) -> SearchResult:
    """Compatibility wrapper for :func:`time_aware_astar`."""
    return time_aware_astar(*args, **kwargs)


def plan_path(*args: object, **kwargs: object) -> list[TimedPose]:
    """Return only poses for callers that do not need search diagnostics."""
    return list(time_aware_astar(*args, **kwargs).poses)


__all__ = [
    "NoPathError",
    "SearchResult",
    "SearchStep",
    "capsule_collides_actor",
    "edge_is_dynamic_free",
    "interpolate_actor",
    "plan_path",
    "position_is_dynamic_free",
    "search_roadmap",
    "static_shortest_path",
    "time_aware_astar",
]
