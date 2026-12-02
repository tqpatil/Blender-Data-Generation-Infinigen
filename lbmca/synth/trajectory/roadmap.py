"""Deterministic, clearance-biased probabilistic roadmaps.

The implementation operates directly on :class:`FreeSpaceGrid` and is usable
without Blender.  Static collision checks use the ESDF rather than only the
binary occupancy grid, so callers may choose the radius of the moving body.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Iterable, Sequence

import numpy as np

from .types import FreeSpaceGrid, PlannerConfig, Roadmap, RoadmapEdge, RoadmapNode

try:  # SciPy is an optional acceleration, never a functional dependency.
    from scipy.spatial import cKDTree as _KDTree
except (ImportError, ModuleNotFoundError):  # pragma: no cover - environment dependent
    _KDTree = None


def _esdf_at(grid: FreeSpaceGrid, xy: Sequence[float]) -> float:
    """Conservative bilinear ESDF sample (zero outside the grid)."""
    fx = (float(xy[0]) - float(grid.origin_xy[0])) / grid.resolution_m - 0.5
    fy = (float(xy[1]) - float(grid.origin_xy[1])) / grid.resolution_m - 0.5
    x0, y0 = math.floor(fx), math.floor(fy)
    tx, ty = fx - x0, fy - y0
    values: list[float] = []
    weights: list[float] = []
    for dy, wy in ((0, 1.0 - ty), (1, ty)):
        for dx, wx in ((0, 1.0 - tx), (1, tx)):
            weight = wx * wy
            if weight <= 1e-12:
                continue
            cell = (y0 + dy, x0 + dx)
            if not grid.in_bounds(cell):
                return 0.0
            values.append(float(grid.esdf_m[cell]))
            weights.append(weight)
    # Subtract half a cell to avoid bilinear interpolation hiding a thin wall.
    return max(0.0, float(np.dot(values, weights)) - 0.5 * grid.resolution_m)


def segment_clearance(
    grid: FreeSpaceGrid,
    start_xy: Sequence[float],
    end_xy: Sequence[float],
    *,
    sample_step_m: float | None = None,
) -> float:
    """Return the minimum conservatively sampled ESDF along a 2-D segment."""
    a = np.asarray(start_xy, dtype=np.float64)[:2]
    b = np.asarray(end_xy, dtype=np.float64)[:2]
    length = float(np.linalg.norm(b - a))
    step = sample_step_m or min(grid.resolution_m * 0.5, 0.05)
    if step <= 0.0:
        raise ValueError("sample_step_m must be positive")
    count = max(1, int(math.ceil(length / step)))
    return min(_esdf_at(grid, a + (b - a) * (i / count)) for i in range(count + 1))


def segment_is_free(
    grid: FreeSpaceGrid,
    start_xy: Sequence[float],
    end_xy: Sequence[float],
    radius_m: float,
    *,
    sample_step_m: float | None = None,
) -> bool:
    """Check a segment against the ESDF for a disc of ``radius_m``."""
    return segment_clearance(
        grid, start_xy, end_xy, sample_step_m=sample_step_m
    ) + 1e-9 >= float(radius_m)


def _cell_node(
    grid: FreeSpaceGrid,
    node_id: int,
    xy: Sequence[float],
    kind: str,
) -> RoadmapNode | None:
    cell = grid.world_to_cell(xy)
    if not grid.in_bounds(cell) or not bool(grid.free[cell]):
        return None
    z = float(grid.floor_z[cell])
    if not np.isfinite(z):
        return None
    region = int(grid.labels[cell])
    return RoadmapNode(
        node_id=node_id,
        xy=(float(xy[0]), float(xy[1])),
        z=z,
        region_id=region,
        clearance_m=_esdf_at(grid, xy),
        kind=kind,
    )


def _nearest_indices(points: np.ndarray, k: int) -> list[list[int]]:
    n = len(points)
    if not n:
        return []
    q = min(n, k + 1)
    if _KDTree is not None:
        _, indices = _KDTree(points).query(points, k=q)
        indices = np.asarray(indices)
        if indices.ndim == 1:
            indices = indices[:, None]
        return [
            [int(j) for j in row if int(j) != i][:k]
            for i, row in enumerate(indices)
        ]
    result: list[list[int]] = []
    for i, point in enumerate(points):
        dist2 = np.sum((points - point) ** 2, axis=1)
        order = np.lexsort((np.arange(n), dist2))
        result.append([int(j) for j in order if int(j) != i][:k])
    return result


def _make_edge(
    a: RoadmapNode,
    b: RoadmapNode,
    min_clearance: float,
    config: PlannerConfig,
) -> RoadmapEdge:
    length = math.dist(a.xy, b.xy)
    transition = None
    speed = config.max_speed_mps
    if a.region_id != b.region_id:
        transition = (a.region_id, b.region_id)
        speed = config.transition_speed_mps
    return RoadmapEdge(
        node_a=a.node_id,
        node_b=b.node_id,
        length_m=length,
        min_clearance_m=min_clearance,
        travel_time_s=length / max(speed, 1e-9),
        region_transition=transition,
    )


def build_roadmap(
    grid: FreeSpaceGrid,
    config: PlannerConfig = PlannerConfig(),
    *,
    radius_m: float | None = None,
    seed: int | None = None,
) -> Roadmap:
    """Build a deterministic adaptive PRM with free, portal and clear samples."""
    radius = config.static_clearance_m if radius_m is None else float(radius_m)
    free_cells = np.argwhere(np.asarray(grid.free, dtype=bool))
    usable = [
        tuple(map(int, cell))
        for cell in free_cells
        if np.isfinite(grid.floor_z[tuple(cell)])
        and float(grid.esdf_m[tuple(cell)]) >= radius
    ]
    free_area = len(usable) * grid.resolution_m**2
    target = int(round(free_area * config.prm_samples_per_m2))
    target = min(config.prm_max_samples, max(config.prm_min_samples, target))
    target = min(target, max(0, len(usable) * 4))
    rng = np.random.default_rng(config.seed if seed is None else seed)

    nodes: list[RoadmapNode] = []
    seen: set[tuple[int, int]] = set()
    portal_chains: list[list[int]] = []

    def add_xy(xy: Sequence[float], kind: str, *, min_clearance: float | None = None) -> int | None:
        cell = grid.world_to_cell(xy)
        if cell in seen:
            return next(
                (node.node_id for node in nodes if grid.world_to_cell(node.xy) == cell),
                None,
            )
        node = _cell_node(grid, len(nodes), xy, kind)
        required = radius if min_clearance is None else float(min_clearance)
        if node is not None and node.clearance_m + 1e-9 >= required:
            seen.add(cell)
            nodes.append(node)
            return node.node_id
        return None

    # Portals are structural bottlenecks and are always attempted first.
    for portal in sorted(grid.portals, key=lambda p: p.portal_id):
        chain: list[int] = []
        for region_id in (portal.region_a, portal.region_b):
            cells = np.argwhere(grid.labels == region_id)
            if len(cells):
                points = np.asarray([grid.cell_to_world(cell) for cell in cells])
                distance = np.linalg.norm(
                    points - np.asarray(portal.center_xy, dtype=np.float64),
                    axis=1,
                )
                clearance = np.asarray(
                    [grid.esdf_m[tuple(cell)] for cell in cells],
                    dtype=np.float64,
                )
                valid = np.flatnonzero(clearance >= radius)
                if len(valid):
                    best = valid[np.argmin(distance[valid] - 0.05 * clearance[valid])]
                    node_id = add_xy(
                        points[best],
                        f"portal_side:{portal.portal_id}",
                        min_clearance=max(0.0, radius - grid.resolution_m),
                    )
                    if node_id is not None:
                        chain.append(node_id)
        # Carved portals can sit near walls, so permit a one-cell ESDF shortfall.
        center_id = add_xy(
            portal.center_xy,
            "portal",
            min_clearance=max(0.0, radius - grid.resolution_m),
        )
        if center_id is not None:
            chain.insert(1 if chain else 0, center_id)
        if len(chain) >= 2:
            portal_chains.append(chain)

    if usable and target > len(nodes):
        cells = np.asarray(usable, dtype=np.int64)
        clearances = np.asarray([grid.esdf_m[tuple(c)] for c in cells], dtype=float)
        high_order = np.lexsort((cells[:, 1], cells[:, 0], -clearances))
        # Reserve most cells for broad free-space coverage even in small maps.
        high_count = min(max(1, len(cells) // 4), max(1, target // 4))
        for index in high_order[:high_count]:
            if len(nodes) >= target:
                break
            add_xy(grid.cell_to_world(cells[index]), "high_clearance")

        # A seeded permutation gives broad free-space coverage.  If more than
        # one sample per cell is requested, later rounds are jittered.
        rounds = max(1, int(math.ceil(target / len(cells))))
        for round_index in range(rounds):
            for index in rng.permutation(len(cells)):
                if len(nodes) >= target:
                    break
                base = grid.cell_to_world(cells[index])
                if round_index:
                    jitter = rng.uniform(-0.4, 0.4, size=2) * grid.resolution_m
                    xy = base + jitter
                else:
                    xy = base
                add_xy(xy, "free")
            if len(nodes) >= target:
                break

    adjacency: dict[int, list[RoadmapEdge]] = {n.node_id: [] for n in nodes}
    edge_cache: dict[tuple[int, int], dict[str, float | bool]] = {}
    if nodes:
        points = np.asarray([n.xy for n in nodes], dtype=np.float64)
        for i, neighbors in enumerate(_nearest_indices(points, config.prm_neighbors)):
            for j in neighbors:
                key = (min(i, j), max(i, j))
                if key in edge_cache:
                    continue
                length = float(np.linalg.norm(points[i] - points[j]))
                if length > config.prm_edge_max_m:
                    edge_cache[key] = {"valid": False, "length_m": length}
                    continue
                clearance = segment_clearance(
                    grid, points[i], points[j], sample_step_m=config.edge_sample_m
                )
                valid = clearance + 1e-9 >= radius
                edge_cache[key] = {
                    "valid": valid,
                    "length_m": length,
                    "min_clearance_m": clearance,
                }
                if valid:
                    forward = _make_edge(nodes[i], nodes[j], clearance, config)
                    reverse = replace(
                        forward,
                        node_a=nodes[j].node_id,
                        node_b=nodes[i].node_id,
                        region_transition=(
                            None
                            if forward.region_transition is None
                            else tuple(reversed(forward.region_transition))
                        ),
                    )
                    adjacency[i].append(forward)
                    adjacency[j].append(reverse)
        def force_edge(i: int, j: int, *, allow_radius: float) -> bool:
            if i == j or any(edge.node_b == j for edge in adjacency[i]):
                return False
            clearance = segment_clearance(
                grid,
                nodes[i].xy,
                nodes[j].xy,
                sample_step_m=config.edge_sample_m,
            )
            if clearance + 1e-9 < allow_radius:
                return False
            forward = _make_edge(nodes[i], nodes[j], clearance, config)
            reverse = replace(
                forward,
                node_a=nodes[j].node_id,
                node_b=nodes[i].node_id,
                region_transition=(
                    None
                    if forward.region_transition is None
                    else tuple(reversed(forward.region_transition))
                ),
            )
            adjacency[i].append(forward)
            adjacency[j].append(reverse)
            return True

        # Portal corridors are independently verified. Always stitch the carved
        # chain, then attach each portal-side node into its regional PRM so the
        # doorway does not remain an isolated two-node island.
        for chain in portal_chains:
            for i, j in zip(chain[:-1], chain[1:]):
                force_edge(i, j, allow_radius=max(0.0, radius - grid.resolution_m))
            for side in chain:
                same_region = [
                    node.node_id
                    for node in nodes
                    if node.region_id == nodes[side].region_id and node.node_id != side
                ]
                if not same_region:
                    continue
                same_region.sort(
                    key=lambda node_id: (
                        math.dist(nodes[side].xy, nodes[node_id].xy),
                        -nodes[node_id].clearance_m,
                        node_id,
                    )
                )
                for candidate in same_region[:48]:
                    if math.dist(nodes[side].xy, nodes[candidate].xy) > config.prm_edge_max_m:
                        continue
                    if force_edge(
                        side,
                        candidate,
                        allow_radius=max(0.0, radius - 2.0 * grid.resolution_m),
                    ):
                        break

        # Narrow door throats can leave multiple PRM islands inside one free
        # region. Bridge those islands with relaxed clearance so room bodies and
        # doorway pockets become one searchable component.
        def component_ids() -> list[list[int]]:
            seen_local: set[int] = set()
            comps: list[list[int]] = []
            for node in nodes:
                if node.node_id in seen_local:
                    continue
                stack = [node.node_id]
                seen_local.add(node.node_id)
                comp: list[int] = []
                while stack:
                    current = stack.pop()
                    comp.append(current)
                    for edge in adjacency[current]:
                        if edge.node_b not in seen_local:
                            seen_local.add(edge.node_b)
                            stack.append(edge.node_b)
                comps.append(comp)
            return comps

        relaxed = max(0.0, radius - 2.0 * grid.resolution_m)
        for _ in range(4):
            comps = component_ids()
            if len(comps) <= 1:
                break
            merged = False
            by_region: dict[int, list[list[int]]] = {}
            for comp in comps:
                regions = {nodes[node_id].region_id for node_id in comp}
                for region_id in regions:
                    by_region.setdefault(region_id, []).append(comp)
            for region_id, region_comps in by_region.items():
                if len(region_comps) < 2:
                    continue
                region_comps = sorted(region_comps, key=len, reverse=True)
                primary = region_comps[0]
                primary_nodes = [
                    node_id
                    for node_id in primary
                    if nodes[node_id].region_id == region_id
                ]
                for secondary in region_comps[1:]:
                    secondary_nodes = [
                        node_id
                        for node_id in secondary
                        if nodes[node_id].region_id == region_id
                    ]
                    if not primary_nodes or not secondary_nodes:
                        continue
                    # Cap the search set so island stitching stays O(n log n).
                    sec = sorted(
                        secondary_nodes,
                        key=lambda node_id: (-nodes[node_id].clearance_m, node_id),
                    )[:48]
                    pri = sorted(
                        primary_nodes,
                        key=lambda node_id: (-nodes[node_id].clearance_m, node_id),
                    )[:128]
                    pairs = []
                    max_dist = config.prm_edge_max_m * 1.5
                    for a in sec:
                        for b in pri:
                            dist = math.dist(nodes[a].xy, nodes[b].xy)
                            if dist <= max_dist:
                                pairs.append(
                                    (
                                        dist,
                                        -min(nodes[a].clearance_m, nodes[b].clearance_m),
                                        a,
                                        b,
                                    )
                                )
                    pairs.sort()
                    for _, _, a, b in pairs[:64]:
                        if force_edge(a, b, allow_radius=relaxed):
                            merged = True
                            break
                    if merged:
                        break
                if merged:
                    break
            if not merged:
                break
    for edges in adjacency.values():
        edges.sort(key=lambda e: (e.node_b, e.length_m))
    return Roadmap(
        nodes=nodes,
        adjacency=adjacency,
        metadata={
            "seed": config.seed if seed is None else seed,
            "radius_m": radius,
            "target_samples": target,
            "free_area_m2": free_area,
            "edge_cache": edge_cache,
            "k_neighbors": config.prm_neighbors,
        },
    )


def connect_point(
    roadmap: Roadmap,
    grid: FreeSpaceGrid,
    xy: Sequence[float],
    config: PlannerConfig = PlannerConfig(),
    *,
    kind: str = "query",
    radius_m: float | None = None,
    max_neighbors: int | None = None,
) -> int:
    """Add and connect an arbitrary query point, returning its node id.

    The roadmap is intentionally modified in place; this makes connecting a
    start and goal cheap and leaves all generated edge metadata available to
    the search.
    """
    radius = (
        float(roadmap.metadata.get("radius_m", config.static_clearance_m))
        if radius_m is None
        else float(radius_m)
    )
    node = _cell_node(grid, len(roadmap.nodes), xy, kind)
    if node is None or node.clearance_m + 1e-9 < radius:
        raise ValueError(f"{kind} point is not in radius-clear free space")
    roadmap.nodes.append(node)
    roadmap.adjacency[node.node_id] = []
    k = config.prm_neighbors if max_neighbors is None else int(max_neighbors)
    candidates = sorted(
        roadmap.nodes[:-1],
        key=lambda other: (math.dist(node.xy, other.xy), other.node_id),
    )
    cache = roadmap.metadata.setdefault("edge_cache", {})
    connected = 0
    for other in candidates:
        length = math.dist(node.xy, other.xy)
        if length > config.prm_edge_max_m:
            break
        clearance = segment_clearance(
            grid, node.xy, other.xy, sample_step_m=config.edge_sample_m
        )
        valid = clearance + 1e-9 >= radius
        cache[(min(node.node_id, other.node_id), max(node.node_id, other.node_id))] = {
            "valid": valid,
            "length_m": length,
            "min_clearance_m": clearance,
        }
        if not valid:
            continue
        edge = _make_edge(node, other, clearance, config)
        reverse = replace(
            edge,
            node_a=other.node_id,
            node_b=node.node_id,
            region_transition=(
                None
                if edge.region_transition is None
                else tuple(reversed(edge.region_transition))
            ),
        )
        roadmap.adjacency[node.node_id].append(edge)
        roadmap.adjacency[other.node_id].append(reverse)
        connected += 1
        if connected >= k:
            break
    roadmap.adjacency[node.node_id].sort(key=lambda edge: edge.node_b)
    for other in candidates:
        roadmap.adjacency[other.node_id].sort(key=lambda edge: edge.node_b)
    if not connected and len(roadmap.nodes) > 1:
        roadmap.nodes.pop()
        roadmap.adjacency.pop(node.node_id)
        raise ValueError(f"{kind} point cannot be connected to the roadmap")
    return node.node_id


def connect_start_goal(
    roadmap: Roadmap,
    grid: FreeSpaceGrid,
    start_xy: Sequence[float],
    goal_xy: Sequence[float],
    config: PlannerConfig = PlannerConfig(),
    *,
    radius_m: float | None = None,
) -> tuple[int, int]:
    """Connect arbitrary start and goal positions to ``roadmap``."""
    start = connect_point(
        roadmap, grid, start_xy, config, kind="start", radius_m=radius_m
    )
    try:
        goal = connect_point(
            roadmap, grid, goal_xy, config, kind="goal", radius_m=radius_m
        )
    except Exception:
        # Preserve the useful invariant that this helper is atomic.
        for edge in roadmap.adjacency.pop(start):
            roadmap.adjacency[edge.node_b] = [
                candidate
                for candidate in roadmap.adjacency[edge.node_b]
                if candidate.node_b != start
            ]
        roadmap.nodes.pop()
        raise
    return start, goal


# Concise aliases used by callers that treat this module as a PRM utility.
create_roadmap = build_roadmap
is_segment_free = segment_is_free


__all__ = [
    "build_roadmap",
    "connect_point",
    "connect_start_goal",
    "create_roadmap",
    "is_segment_free",
    "segment_clearance",
    "segment_is_free",
]
