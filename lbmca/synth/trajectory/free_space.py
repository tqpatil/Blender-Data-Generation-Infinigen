"""Rasterized 2.5-D free-space construction for indoor trajectory planning."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict
import heapq
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .scene_geometry import SyntheticAABB, geometry_cache_key, mesh_layer_from_aabb
from .types import FreeSpaceGrid, MeshLayer, PlannerConfig, Portal, Region, jsonable


_CACHE_VERSION = 3


def _portal_polyline(portal: Mapping[str, Any]) -> list[np.ndarray]:
    points = [
        np.asarray([portal[key_x], portal[key_y]], dtype=np.float64)
        for key_x, key_y in (("ax", "ay"), ("cx", "cy"), ("bx", "by"))
        if key_x in portal and key_y in portal
    ]
    if len(points) >= 2:
        return points
    if "cx" in portal and "cy" in portal:
        center = np.asarray([portal["cx"], portal["cy"]], dtype=np.float64)
        return [center, center]
    return []


def _portal_span_width(points: Sequence[np.ndarray]) -> float:
    if len(points) < 2:
        return 0.0
    return float(
        max(np.linalg.norm(points[i] - points[0]) for i in range(1, len(points)))
    )


def portal_aperture_from_hint(
    portal: Mapping[str, Any],
    *,
    jamb_margin_m: float = 0.18,
    corridor_half_width_m: float = 0.16,
    door_half_width_m: float = 0.45,
) -> dict[str, Any] | None:
    """Build a doorway aperture from a verified portal hint.

    Portal hints store ``a → c → b`` as *approach points through the wall*
    along ``(nx, ny)``, not the door span. The opening width is perpendicular
    to that normal. Seed-411 wall clips came from treating a–b as the span.
    """
    if "cx" not in portal or "cy" not in portal:
        return None
    center = np.asarray([portal["cx"], portal["cy"]], dtype=np.float64)
    if "nx" in portal and "ny" in portal:
        normal = np.asarray([portal["nx"], portal["ny"]], dtype=np.float64)
    else:
        points = _portal_polyline(portal)
        if len(points) < 2:
            return None
        normal = points[-1] - points[0]
    norm = float(np.linalg.norm(normal))
    if norm <= 1e-9:
        return None
    normal = normal / norm
    # Along-door axis is perpendicular to the wall normal.
    tangent = np.asarray([-normal[1], normal[0]], dtype=np.float64)
    # Through-wall band must clear inflated wall thickness and reach free cells
    # on both sides, but stay far smaller than the a/b approach distance (~1m)
    # that previously created a high-clearance jamb tunnel.
    half_through = max(float(corridor_half_width_m), 0.40)
    # Usable door half-width, inset from jambs.
    half_along = max(0.15, float(door_half_width_m) - float(jamb_margin_m))
    width = 2.0 * (half_along + float(jamb_margin_m))
    half_through_validate = half_through
    points = _portal_polyline(portal)
    return {
        "portal_id": str(portal.get("id", portal.get("portal_id", "portal"))),
        "room_a": int(portal.get("room_a", -1)),
        "room_b": int(portal.get("room_b", -1)),
        "center_xy": (float(center[0]), float(center[1])),
        "tangent_xy": (float(tangent[0]), float(tangent[1])),
        "normal_xy": (float(normal[0]), float(normal[1])),
        "half_along_m": float(half_along),
        "half_through_m": float(half_through),
        "half_through_validate_m": float(half_through_validate),
        "width_m": float(width),
        "points_xy": [p.tolist() for p in points] if points else [center.tolist()],
        "door": portal.get("door"),
        "is_window": bool(portal.get("is_window", False)),
        "kind": str(portal.get("kind", "room_room")),
    }


def point_in_portal_aperture(
    xy: Sequence[float],
    aperture: Mapping[str, Any],
    *,
    expand_m: float = 0.0,
    for_validation: bool = False,
) -> bool:
    """Whether ``xy`` lies inside a portal aperture strip.

    Validation mode uses a ball around the door center (radius ≈ door
    half-width). That admits the true throat while rejecting the far jamb
    approach that seed-411 clipped through.
    """
    center = np.asarray(aperture["center_xy"], dtype=np.float64)
    delta = np.asarray(xy[:2], dtype=np.float64) - center
    half_along = float(aperture["half_along_m"]) + expand_m
    if for_validation:
        return float(np.linalg.norm(delta)) <= half_along + 1e-9
    tangent = np.asarray(aperture["tangent_xy"], dtype=np.float64)
    normal = np.asarray(aperture["normal_xy"], dtype=np.float64)
    along = abs(float(np.dot(delta, tangent)))
    through = abs(float(np.dot(delta, normal)))
    half_through = float(aperture["half_through_m"]) + expand_m
    return along <= half_along + 1e-9 and through <= half_through + 1e-9


def any_portal_aperture_contains(
    xy: Sequence[float],
    apertures: Sequence[Mapping[str, Any]],
    *,
    expand_m: float = 0.0,
    for_validation: bool = False,
) -> bool:
    return any(
        point_in_portal_aperture(
            xy, aperture, expand_m=expand_m, for_validation=for_validation
        )
        for aperture in apertures
    )


def _room_bounds(room: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    if "mins" in room and "maxs" in room:
        lower = np.asarray(room["mins"], dtype=np.float64)
        upper = np.asarray(room["maxs"], dtype=np.float64)
    elif "minimum" in room and "maximum" in room:
        lower = np.asarray(room["minimum"], dtype=np.float64)
        upper = np.asarray(room["maximum"], dtype=np.float64)
    elif "min" in room and "max" in room:
        lower = np.asarray(room["min"], dtype=np.float64)
        upper = np.asarray(room["max"], dtype=np.float64)
    elif all(key in room for key in ("x0", "x1", "y0", "y1")):
        lower = np.asarray(
            [room["x0"], room["y0"], room.get("z0", -np.inf)], dtype=np.float64
        )
        upper = np.asarray(
            [room["x1"], room["y1"], room.get("z1", np.inf)], dtype=np.float64
        )
    else:
        raise ValueError("room AABB requires mins/maxs or x0/x1/y0/y1")
    if lower.size < 2 or upper.size < 2:
        raise ValueError("room bounds must contain x and y")
    return lower, upper


def _aabb_parts(
    item: SyntheticAABB | Mapping[str, Any] | Sequence[Any],
) -> tuple[np.ndarray, np.ndarray, str, str]:
    if isinstance(item, SyntheticAABB):
        return (
            np.asarray(item.minimum, dtype=np.float64),
            np.asarray(item.maximum, dtype=np.float64),
            item.layer,
            item.name,
        )
    if isinstance(item, Mapping):
        lower, upper = _room_bounds(item)
        return (
            lower,
            upper,
            str(item.get("layer", "obstacle")),
            str(item.get("name", "aabb")),
        )
    return (
        np.asarray(item[0], dtype=np.float64),
        np.asarray(item[1], dtype=np.float64),
        "obstacle",
        "aabb",
    )


def _grid_bounds(
    meshes: Sequence[MeshLayer],
    rooms: Sequence[Mapping[str, Any]],
    bounds_xy: Sequence[float] | None,
    padding_m: float,
    resolution_m: float,
) -> tuple[np.ndarray, tuple[int, int]]:
    if bounds_xy is not None:
        values = np.asarray(bounds_xy, dtype=np.float64)
        if values.shape != (4,):
            raise ValueError("bounds_xy must be (x_min, y_min, x_max, y_max)")
        lower, upper = values[:2], values[2:]
    else:
        lowers = [np.asarray(mesh.bounds_min[:2], dtype=np.float64) for mesh in meshes]
        uppers = [np.asarray(mesh.bounds_max[:2], dtype=np.float64) for mesh in meshes]
        for room in rooms:
            room_lower, room_upper = _room_bounds(room)
            lowers.append(room_lower[:2])
            uppers.append(room_upper[:2])
        if not lowers:
            raise ValueError("cannot infer grid bounds without geometry or rooms")
        lower = np.min(np.stack(lowers), axis=0) - float(padding_m)
        upper = np.max(np.stack(uppers), axis=0) + float(padding_m)
    if np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper)):
        raise ValueError("grid bounds must be finite")
    if np.any(upper <= lower):
        raise ValueError("grid upper bounds must exceed lower bounds")
    origin = np.floor(lower / resolution_m) * resolution_m
    shape_xy = np.maximum(1, np.ceil((upper - origin) / resolution_m).astype(int))
    return origin, (int(shape_xy[1]), int(shape_xy[0]))


def _point_in_triangle(point: np.ndarray, triangle: np.ndarray) -> bool:
    a, b, c = triangle
    v0, v1, v2 = c - a, b - a, point - a
    dot00, dot01 = float(v0 @ v0), float(v0 @ v1)
    dot02, dot11 = float(v0 @ v2), float(v1 @ v1)
    dot12 = float(v1 @ v2)
    denominator = dot00 * dot11 - dot01 * dot01
    if abs(denominator) < 1e-18:
        return False
    u = (dot11 * dot02 - dot01 * dot12) / denominator
    v = (dot00 * dot12 - dot01 * dot02) / denominator
    return u >= -1e-9 and v >= -1e-9 and u + v <= 1.0 + 1e-9


def _segments_intersect(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    def orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        u, v = q - p, r - p
        return float(u[0] * v[1] - u[1] * v[0])

    o1, o2 = orient(a, b, c), orient(a, b, d)
    o3, o4 = orient(c, d, a), orient(c, d, b)
    epsilon = 1e-12
    if (
        max(abs(o1), abs(o2), abs(o3), abs(o4)) <= epsilon
        and max(min(a[0], b[0]), min(c[0], d[0]))
        <= min(max(a[0], b[0]), max(c[0], d[0])) + epsilon
        and max(min(a[1], b[1]), min(c[1], d[1]))
        <= min(max(a[1], b[1]), max(c[1], d[1])) + epsilon
    ):
        return True
    return o1 * o2 <= epsilon and o3 * o4 <= epsilon


def _triangle_intersects_cell(triangle: np.ndarray, x: int, y: int) -> bool:
    lower = np.asarray([x, y], dtype=np.float64)
    upper = lower + 1.0
    if np.any(triangle.max(axis=0) < lower) or np.any(triangle.min(axis=0) > upper):
        return False
    center = lower + 0.5
    if _point_in_triangle(center, triangle):
        return True
    if np.any(
        (triangle[:, 0] >= lower[0])
        & (triangle[:, 0] <= upper[0])
        & (triangle[:, 1] >= lower[1])
        & (triangle[:, 1] <= upper[1])
    ):
        return True
    corners = np.asarray(
        [lower, [upper[0], lower[1]], upper, [lower[0], upper[1]]],
        dtype=np.float64,
    )
    if any(_point_in_triangle(corner, triangle) for corner in corners):
        return True
    tri_edges = ((0, 1), (1, 2), (2, 0))
    box_edges = ((0, 1), (1, 2), (2, 3), (3, 0))
    return any(
        _segments_intersect(triangle[i], triangle[j], corners[k], corners[l])
        for i, j in tri_edges
        for k, l in box_edges
    )


def rasterize_triangles(
    vertices: np.ndarray,
    faces: np.ndarray,
    origin_xy: Sequence[float],
    resolution_m: float,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize triangles into per-cell minimum/maximum touched Z.

    Rasterization is conservative: any projected triangle/cell intersection is
    included, including edge-on vertical triangles.
    """

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices must have shape (N, 3)")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("faces must have shape (M, 3)")
    height, width = shape
    minimum = np.full(shape, np.inf, dtype=np.float64)
    maximum = np.full(shape, -np.inf, dtype=np.float64)
    origin = np.asarray(origin_xy, dtype=np.float64)

    for face in faces:
        triangle_3d = vertices[face]
        triangle = (triangle_3d[:, :2] - origin) / resolution_m
        low = np.floor(triangle.min(axis=0)).astype(int)
        high = np.floor(triangle.max(axis=0)).astype(int)
        x0, x1 = max(0, low[0]), min(width - 1, high[0])
        y0, y1 = max(0, low[1]), min(height - 1, high[1])
        if x1 < x0 or y1 < y0:
            continue
        z_min, z_max = float(triangle_3d[:, 2].min()), float(triangle_3d[:, 2].max())
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                if _triangle_intersects_cell(triangle, x, y):
                    minimum[y, x] = min(minimum[y, x], z_min)
                    maximum[y, x] = max(maximum[y, x], z_max)
    return minimum, maximum


def rasterize_surface_occupancy(
    vertices: np.ndarray,
    faces: np.ndarray,
    origin_xy: Sequence[float],
    resolution_m: float,
    sample_z: np.ndarray,
) -> np.ndarray:
    """Rasterize mesh surfaces independently at each per-cell sample height.

    Keeping height layers separate avoids treating the empty volume between a
    floor triangle and a ceiling triangle in the same object as solid.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if sample_z.ndim != 3:
        raise ValueError("sample_z must have shape (K, H, W)")
    _, height, width = sample_z.shape
    occupied = np.zeros(sample_z.shape, dtype=bool)
    origin = np.asarray(origin_xy, dtype=np.float64)
    tolerance = 0.5 * float(resolution_m)
    for face in faces:
        triangle_3d = vertices[face]
        triangle = (triangle_3d[:, :2] - origin) / resolution_m
        low = np.floor(triangle.min(axis=0)).astype(int)
        high = np.floor(triangle.max(axis=0)).astype(int)
        x0, x1 = max(0, low[0]), min(width - 1, high[0])
        y0, y1 = max(0, low[1]), min(height - 1, high[1])
        if x1 < x0 or y1 < y0:
            continue
        z_min = float(triangle_3d[:, 2].min()) - tolerance
        z_max = float(triangle_3d[:, 2].max()) + tolerance
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                if not _triangle_intersects_cell(triangle, x, y):
                    continue
                values = sample_z[:, y, x]
                occupied[:, y, x] |= np.isfinite(values) & (values >= z_min) & (values <= z_max)
    return occupied


def rasterize_aabbs(
    aabbs: Iterable[SyntheticAABB | Mapping[str, Any] | Sequence[Any]],
    origin_xy: Sequence[float],
    resolution_m: float,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize synthetic AABBs into per-cell vertical intervals."""

    minimum = np.full(shape, np.inf, dtype=np.float64)
    maximum = np.full(shape, -np.inf, dtype=np.float64)
    origin = np.asarray(origin_xy, dtype=np.float64)
    height, width = shape
    for item in aabbs:
        lower, upper, _, _ = _aabb_parts(item)
        if lower.shape != (3,) or upper.shape != (3,):
            raise ValueError("synthetic AABB bounds must be three-vectors")
        if np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper)):
            raise ValueError("synthetic AABB bounds must be finite")
        if np.any(upper < lower):
            raise ValueError("synthetic AABB upper bound must not be below lower bound")
        start = np.floor((lower[:2] - origin) / resolution_m).astype(int)
        stop = np.ceil((upper[:2] - origin) / resolution_m).astype(int) - 1
        x0, y0 = max(0, start[0]), max(0, start[1])
        x1, y1 = min(width - 1, stop[0]), min(height - 1, stop[1])
        if x1 >= x0 and y1 >= y0:
            minimum[y0 : y1 + 1, x0 : x1 + 1] = np.minimum(
                minimum[y0 : y1 + 1, x0 : x1 + 1], float(lower[2])
            )
            maximum[y0 : y1 + 1, x0 : x1 + 1] = np.maximum(
                maximum[y0 : y1 + 1, x0 : x1 + 1], float(upper[2])
            )
    return minimum, maximum


def inflate_obstacles(occupied: np.ndarray, radius_m: float, resolution_m: float) -> np.ndarray:
    """Dilate a binary obstacle map by a metric disk."""

    occupied = np.asarray(occupied, dtype=bool)
    radius_cells = int(math.ceil(max(0.0, radius_m) / resolution_m))
    if radius_cells == 0:
        return occupied.copy()
    result = np.zeros_like(occupied)
    for dy in range(-radius_cells, radius_cells + 1):
        dx_limit = int(math.floor(math.sqrt(max(0, radius_cells**2 - dy**2))))
        source_y0, source_y1 = max(0, -dy), min(occupied.shape[0], occupied.shape[0] - dy)
        target_y0, target_y1 = source_y0 + dy, source_y1 + dy
        for dx in range(-dx_limit, dx_limit + 1):
            source_x0 = max(0, -dx)
            source_x1 = min(occupied.shape[1], occupied.shape[1] - dx)
            if source_y1 > source_y0 and source_x1 > source_x0:
                result[target_y0:target_y1, source_x0 + dx : source_x1 + dx] |= (
                    occupied[source_y0:source_y1, source_x0:source_x1]
                )
    return result


def _fallback_distance_transform(free: np.ndarray, resolution_m: float) -> np.ndarray:
    """Eight-neighbor Dijkstra fallback when SciPy is unavailable."""

    height, width = free.shape
    distance = np.full((height, width), np.inf, dtype=np.float64)
    queue: list[tuple[float, int, int]] = []
    obstacles = np.argwhere(~free)
    if len(obstacles) == 0:
        return distance
    for y, x in obstacles:
        distance[y, x] = 0.0
        heapq.heappush(queue, (0.0, int(y), int(x)))
    neighbors = (
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)), (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)), (1, 1, math.sqrt(2.0)),
    )
    while queue:
        current, y, x = heapq.heappop(queue)
        if current != distance[y, x]:
            continue
        for dy, dx, cost in neighbors:
            ny, nx = y + dy, x + dx
            candidate = current + cost
            if 0 <= ny < height and 0 <= nx < width and candidate < distance[ny, nx]:
                distance[ny, nx] = candidate
                heapq.heappush(queue, (candidate, ny, nx))
    return distance * resolution_m


def compute_esdf(free: np.ndarray, resolution_m: float) -> np.ndarray:
    """Compute positive free-space clearance using SciPy, with a fallback."""

    free = np.asarray(free, dtype=bool)
    try:
        from scipy.ndimage import distance_transform_edt

        return distance_transform_edt(free, sampling=resolution_m)
    except (ImportError, ModuleNotFoundError):
        return _fallback_distance_transform(free, resolution_m)


def connected_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label four-connected true cells; labels are ``-1`` outside the mask."""

    mask = np.asarray(mask, dtype=bool)
    labels = np.full(mask.shape, -1, dtype=np.int32)
    count = 0
    for start_y, start_x in np.argwhere(mask):
        if labels[start_y, start_x] >= 0:
            continue
        labels[start_y, start_x] = count
        queue = deque([(int(start_y), int(start_x))])
        while queue:
            y, x = queue.popleft()
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if (
                    0 <= ny < mask.shape[0]
                    and 0 <= nx < mask.shape[1]
                    and mask[ny, nx]
                    and labels[ny, nx] < 0
                ):
                    labels[ny, nx] = count
                    queue.append((ny, nx))
        count += 1
    return labels, count


def semantic_room_labels(
    origin_xy: Sequence[float],
    resolution_m: float,
    shape: tuple[int, int],
    rooms: Sequence[Mapping[str, Any]],
    *,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    """Label cell centers by room AABB index, preferring the smallest overlap."""

    height, width = shape
    xs = float(origin_xy[0]) + (np.arange(width) + 0.5) * resolution_m
    ys = float(origin_xy[1]) + (np.arange(height) + 0.5) * resolution_m
    labels = np.full(shape, -1, dtype=np.int32)
    area = np.full(shape, np.inf, dtype=np.float64)
    for index, room in enumerate(rooms):
        lower, upper = _room_bounds(room)
        inside = (
            (xs[None, :] >= lower[0])
            & (xs[None, :] <= upper[0])
            & (ys[:, None] >= lower[1])
            & (ys[:, None] <= upper[1])
        )
        room_area = float((upper[0] - lower[0]) * (upper[1] - lower[1]))
        update = inside & (room_area < area)
        labels[update] = index
        area[update] = room_area
    if valid is not None:
        labels[~np.asarray(valid, dtype=bool)] = -1
    return labels


def _partition_regions(free: np.ndarray, room_labels: np.ndarray) -> np.ndarray:
    """Split free space into connected semantic-room regions."""

    labels = np.full(free.shape, -1, dtype=np.int32)
    next_id = 0
    room_ids = sorted(int(value) for value in np.unique(room_labels) if value >= 0)
    for room_id in room_ids:
        local, count = connected_components(free & (room_labels == room_id))
        for component in range(count):
            labels[local == component] = next_id
            next_id += 1
    local, count = connected_components(free & (room_labels < 0))
    for component in range(count):
        labels[local == component] = next_id
        next_id += 1
    return labels


def _regions_from_labels(
    labels: np.ndarray,
    room_labels: np.ndarray,
    origin_xy: np.ndarray,
    resolution_m: float,
    rooms: Sequence[Mapping[str, Any]],
) -> list[Region]:
    regions: list[Region] = []
    for region_id in sorted(int(value) for value in np.unique(labels) if value >= 0):
        cells = np.argwhere(labels == region_id)
        world_x = origin_xy[0] + (cells[:, 1] + 0.5) * resolution_m
        world_y = origin_xy[1] + (cells[:, 0] + 0.5) * resolution_m
        room_values = room_labels[labels == region_id]
        room_values = room_values[room_values >= 0]
        room_index = None
        if len(room_values):
            room_index = int(np.bincount(room_values).argmax())
        room_name = (
            str(rooms[room_index].get("name", f"room_{room_index}"))
            if room_index is not None
            else f"component_{region_id}"
        )
        regions.append(
            Region(
                region_id=region_id,
                name=room_name,
                cell_count=len(cells),
                centroid_xy=(float(world_x.mean()), float(world_y.mean())),
                bounds_xy=(
                    float(world_x.min() - 0.5 * resolution_m),
                    float(world_y.min() - 0.5 * resolution_m),
                    float(world_x.max() + 0.5 * resolution_m),
                    float(world_y.max() + 0.5 * resolution_m),
                ),
                room_index=room_index,
            )
        )
    return regions


def extract_portals(
    labels: np.ndarray,
    free: np.ndarray,
    esdf_m: np.ndarray,
    floor_z: np.ndarray,
    occupied_by_height: np.ndarray,
    heights_m: Sequence[float],
    origin_xy: Sequence[float],
    resolution_m: float,
) -> list[Portal]:
    """Extract connected inter-region boundaries and their clearance width."""

    interfaces: dict[tuple[int, int], set[tuple[int, int]]] = {}
    for y, x in np.argwhere(free):
        a = int(labels[y, x])
        if a < 0:
            continue
        for ny, nx in ((y + 1, x), (y, x + 1)):
            if ny >= labels.shape[0] or nx >= labels.shape[1] or not free[ny, nx]:
                continue
            b = int(labels[ny, nx])
            if b >= 0 and b != a:
                interfaces.setdefault(tuple(sorted((a, b))), set()).update(
                    ((int(y), int(x)), (int(ny), int(nx)))
                )

    portals: list[Portal] = []
    for pair, cells_set in sorted(interfaces.items()):
        remaining = set(cells_set)
        groups: list[list[tuple[int, int]]] = []
        while remaining:
            seed = remaining.pop()
            group = [seed]
            queue = deque([seed])
            while queue:
                y, x = queue.popleft()
                for neighbor in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        group.append(neighbor)
                        queue.append(neighbor)
            groups.append(group)
        for group_index, cells in enumerate(groups):
            values = np.asarray([esdf_m[cell] for cell in cells], dtype=np.float64)
            best = cells[int(np.argmax(values))]
            clearance = float(values.max())
            width = max(resolution_m, min(len(cells) * resolution_m, 2.0 * clearance))
            center = np.mean(
                [
                    (
                        float(origin_xy[0]) + (x + 0.5) * resolution_m,
                        float(origin_xy[1]) + (y + 0.5) * resolution_m,
                    )
                    for y, x in cells
                ],
                axis=0,
            )
            height = 0.0
            for index, sample_height in enumerate(heights_m):
                if not occupied_by_height[index, best[0], best[1]]:
                    height = float(sample_height)
            portals.append(
                Portal(
                    portal_id=f"portal_{pair[0]}_{pair[1]}_{group_index}",
                    region_a=pair[0],
                    region_b=pair[1],
                    center_xy=(float(center[0]), float(center[1])),
                    width_m=width,
                    height_m=height,
                    clearance_m=clearance,
                    cells=tuple(sorted(cells)),
                )
            )
    return portals


def build_free_space_grid(
    meshes: Iterable[MeshLayer],
    config: PlannerConfig,
    *,
    rooms: Sequence[Mapping[str, Any]] = (),
    aabbs: Iterable[SyntheticAABB | Mapping[str, Any] | Sequence[Any]] = (),
    bounds_xy: Sequence[float] | None = None,
    padding_m: float = 0.25,
    inflation_m: float | None = None,
) -> FreeSpaceGrid:
    """Build floor support, multi-height occupancy, ESDF, regions, and portals."""

    meshes = list(meshes)
    aabbs = list(aabbs)
    synthetic_meshes = [
        mesh_layer_from_aabb(lower, upper, layer=layer, name=name)
        for lower, upper, layer, name in (_aabb_parts(item) for item in aabbs)
    ]
    all_bounds_meshes = meshes + synthetic_meshes
    origin, shape = _grid_bounds(
        all_bounds_meshes, rooms, bounds_xy, padding_m, config.resolution_m
    )
    floor_z = np.full(shape, np.nan, dtype=np.float64)

    # First establish walkable support. Collision layers are sampled only
    # after floor-relative body heights are known.
    for mesh in meshes:
        if mesh.layer != "floor":
            continue
        column_min, column_max = rasterize_triangles(
            mesh.vertices, mesh.faces, origin, config.resolution_m, shape
        )
        touched = np.isfinite(column_min)
        previous = np.where(np.isfinite(floor_z), floor_z, -np.inf)
        floor_z[touched] = np.maximum(previous[touched], column_max[touched])

    for item in aabbs:
        _, _, layer, _ = _aabb_parts(item)
        if layer == "floor":
            box_min, box_max = rasterize_aabbs(
                [item], origin, config.resolution_m, shape
            )
            touched = np.isfinite(box_min)
            previous = np.where(np.isfinite(floor_z), floor_z, -np.inf)
            floor_z[touched] = np.maximum(previous[touched], box_max[touched])

    support = np.isfinite(floor_z)
    heights = np.asarray(config.height_samples_m, dtype=np.float64)
    occupied_by_height = np.zeros((len(heights), *shape), dtype=bool)
    sample_z = floor_z[None, :, :] + heights[:, None, None]
    for mesh in meshes:
        if mesh.layer in {"obstacle", "ceiling"}:
            occupied_by_height |= rasterize_surface_occupancy(
                mesh.vertices,
                mesh.faces,
                origin,
                config.resolution_m,
                sample_z,
            )
    # Synthetic obstacle boxes are explicitly solid volumes.
    for item in aabbs:
        lower, upper, layer, _ = _aabb_parts(item)
        if layer == "floor":
            continue
        box_min, box_max = rasterize_aabbs(
            [item], origin, config.resolution_m, shape
        )
        touched = np.isfinite(box_min)
        for index in range(len(heights)):
            occupied_by_height[index] |= (
                touched
                & support
                & (box_min <= sample_z[index])
                & (box_max >= sample_z[index])
            )

    # A traversable camera capsule must be clear at every sampled body height.
    occupied = np.any(occupied_by_height, axis=0) | ~support
    raw_occupied = occupied.copy()
    inflation = config.capsule_radius_m if inflation_m is None else float(inflation_m)
    inflated = inflate_obstacles(occupied, inflation, config.resolution_m)
    free = support & ~inflated
    esdf = compute_esdf(free, config.resolution_m)
    gradient_y, gradient_x = np.gradient(esdf, config.resolution_m)
    room_labels = semantic_room_labels(
        origin, config.resolution_m, shape, rooms, valid=free
    )
    labels = _partition_regions(free, room_labels)
    regions = _regions_from_labels(
        labels, room_labels, origin, config.resolution_m, rooms
    )
    portals = extract_portals(
        labels,
        free,
        esdf,
        floor_z,
        occupied_by_height,
        heights,
        origin,
        config.resolution_m,
    )
    key_config = {
        "planner": config.as_dict(),
        "bounds_xy": list(bounds_xy) if bounds_xy is not None else None,
        "padding_m": padding_m,
        "inflation_m": inflation,
    }
    key = geometry_cache_key(meshes + synthetic_meshes, key_config, rooms=rooms)
    metadata: dict[str, Any] = {
        "cache_version": _CACHE_VERSION,
        "cache_key": key,
        "height_samples_m": heights.tolist(),
        "inflation_m": inflation,
        "bounds_xy": [
            float(origin[0]),
            float(origin[1]),
            float(origin[0] + shape[1] * config.resolution_m),
            float(origin[1] + shape[0] * config.resolution_m),
        ],
        "semantic_room_labels": room_labels,
        "room_names": [
            str(room.get("name", f"room_{index}")) for index, room in enumerate(rooms)
        ],
        "portal_apertures": [],
    }
    return FreeSpaceGrid(
        origin_xy=origin,
        resolution_m=config.resolution_m,
        floor_z=floor_z,
        support=support,
        occupied_by_height=occupied_by_height,
        occupied=occupied,
        inflated_occupied=inflated,
        free=free,
        esdf_m=esdf,
        gradient_y=gradient_y,
        gradient_x=gradient_x,
        labels=labels,
        regions=regions,
        portals=portals,
        metadata=metadata,
        raw_occupied=raw_occupied,
    )


def _carve_disk(
    inflated: np.ndarray,
    support: np.ndarray,
    grid: FreeSpaceGrid,
    center_xy: Sequence[float],
    radius_m: float,
) -> int:
    """Clear inflated occupancy in a disk around ``center_xy`` on supported cells."""
    center = np.asarray(center_xy, dtype=np.float64)
    cell = grid.world_to_cell(center)
    cells = int(math.ceil(radius_m / grid.resolution_m))
    carved = 0
    for dy in range(-cells, cells + 1):
        for dx in range(-cells, cells + 1):
            target = (cell[0] + dy, cell[1] + dx)
            if not grid.in_bounds(target) or not bool(support[target]):
                continue
            world = grid.cell_to_world(target)
            if float(np.linalg.norm(world - center)) <= radius_m:
                if inflated[target]:
                    carved += 1
                inflated[target] = False
    return carved


def _carve_aperture(
    inflated: np.ndarray,
    support: np.ndarray,
    grid: FreeSpaceGrid,
    aperture: Mapping[str, Any],
) -> int:
    """Carve only cells inside a verified doorway aperture strip."""
    center = np.asarray(aperture["center_xy"], dtype=np.float64)
    tangent = np.asarray(aperture["tangent_xy"], dtype=np.float64)
    normal = np.asarray(aperture["normal_xy"], dtype=np.float64)
    half_along = float(aperture["half_along_m"])
    half_through = float(aperture["half_through_m"])
    # Expand the raster search box slightly beyond the aperture.
    pad = half_along + half_through + grid.resolution_m
    cell = grid.world_to_cell(center)
    cells = int(math.ceil(pad / grid.resolution_m)) + 1
    carved = 0
    for dy in range(-cells, cells + 1):
        for dx in range(-cells, cells + 1):
            target = (cell[0] + dy, cell[1] + dx)
            if not grid.in_bounds(target) or not bool(support[target]):
                continue
            world = grid.cell_to_world(target)
            delta = world - center
            along = abs(float(np.dot(delta, tangent)))
            through = abs(float(np.dot(delta, normal)))
            if along <= half_along + 1e-9 and through <= half_through + 1e-9:
                if inflated[target]:
                    carved += 1
                inflated[target] = False
    return carved


def _aperture_connects_rooms(
    free: np.ndarray,
    labels: np.ndarray,
    regions: Sequence[Region],
    aperture: Mapping[str, Any],
    grid: FreeSpaceGrid,
) -> bool:
    """True when both semantic rooms already touch free cells inside the aperture."""
    room_a = int(aperture.get("room_a", -1))
    room_b = int(aperture.get("room_b", -1))
    if room_a < 0 or room_b < 0:
        return False
    region_ids = {
        int(region.room_index): int(region.region_id)
        for region in regions
        if region.room_index is not None
    }
    # Prefer the largest region per room index.
    best: dict[int, Region] = {}
    for region in regions:
        if region.room_index is None:
            continue
        previous = best.get(int(region.room_index))
        if previous is None or region.cell_count > previous.cell_count:
            best[int(region.room_index)] = region
    if room_a not in best or room_b not in best:
        return False
    id_a = best[room_a].region_id
    id_b = best[room_b].region_id
    center = np.asarray(aperture["center_xy"], dtype=np.float64)
    tangent = np.asarray(aperture["tangent_xy"], dtype=np.float64)
    normal = np.asarray(aperture["normal_xy"], dtype=np.float64)
    half_along = float(aperture["half_along_m"])
    half_through = float(aperture["half_through_m"]) + grid.resolution_m
    cell = grid.world_to_cell(center)
    cells = int(math.ceil((half_along + half_through) / grid.resolution_m)) + 1
    seen_a = False
    seen_b = False
    for dy in range(-cells, cells + 1):
        for dx in range(-cells, cells + 1):
            target = (cell[0] + dy, cell[1] + dx)
            if not grid.in_bounds(target) or not bool(free[target]):
                continue
            world = grid.cell_to_world(target)
            delta = world - center
            along = abs(float(np.dot(delta, tangent)))
            through = abs(float(np.dot(delta, normal)))
            if along > half_along + 1e-9 or through > half_through + 1e-9:
                continue
            label = int(labels[target])
            seen_a = seen_a or label == id_a
            seen_b = seen_b or label == id_b
            if seen_a and seen_b:
                return True
    return False


def _sides_free_across_aperture(
    free: np.ndarray,
    grid: FreeSpaceGrid,
    aperture: Mapping[str, Any],
) -> bool:
    """True when free cells exist on both sides of the door along its normal."""
    center = np.asarray(aperture["center_xy"], dtype=np.float64)
    normal = np.asarray(aperture["normal_xy"], dtype=np.float64)
    half_through = float(aperture["half_through_m"])
    probe = half_through + 2.0 * grid.resolution_m
    sides = [False, False]
    for index, sign in enumerate((-1.0, 1.0)):
        for dist in (probe, probe + 0.15, probe + 0.30):
            point = center + sign * float(dist) * normal
            cell = grid.world_to_cell(point)
            if grid.in_bounds(cell) and bool(free[cell]):
                sides[index] = True
                break
    return bool(sides[0] and sides[1])


def _nearest_room_free_xy(
    free: np.ndarray,
    labels: np.ndarray,
    regions: Sequence[Region],
    grid: FreeSpaceGrid,
    room_index: int,
    portal_xy: np.ndarray,
) -> np.ndarray | None:
    """Nearest free cell of a semantic room to the portal center."""
    candidates = [
        region
        for region in regions
        if region.room_index is not None and int(region.room_index) == int(room_index)
    ]
    if not candidates:
        return None
    best = max(candidates, key=lambda region: (region.cell_count, -region.region_id))
    cells = np.argwhere(labels == best.region_id)
    if len(cells) == 0:
        return None
    if len(cells) > 5000:
        cells = cells[:: max(1, len(cells) // 5000)]
    points = (
        grid.origin_xy[None, :]
        + (cells[:, ::-1].astype(np.float64) + 0.5) * grid.resolution_m
    )
    # Keep only free cells.
    keep = []
    for cell, point in zip(cells, points):
        if bool(free[tuple(cell)]):
            keep.append(point)
    if not keep:
        return None
    keep_arr = np.asarray(keep, dtype=np.float64)
    index = int(np.argmin(np.linalg.norm(keep_arr - portal_xy, axis=1)))
    return keep_arr[index]


def _bridge_within_aperture(
    inflated: np.ndarray,
    support: np.ndarray,
    free: np.ndarray,
    labels: np.ndarray,
    regions: Sequence[Region],
    grid: FreeSpaceGrid,
    aperture: Mapping[str, Any],
) -> int:
    """Connect both rooms with a jamb-inset corridor through the door center."""
    carved = 0
    center = np.asarray(aperture["center_xy"], dtype=np.float64)
    normal = np.asarray(aperture["normal_xy"], dtype=np.float64)
    tangent = np.asarray(aperture["tangent_xy"], dtype=np.float64)
    half_along = float(aperture["half_along_m"])
    thickened = dict(aperture)
    thickened["half_through_m"] = float(aperture["half_through_m"]) + 4.0 * grid.resolution_m
    carved += _carve_aperture(inflated, support, grid, thickened)

    def _slot_point(point: np.ndarray) -> np.ndarray:
        """Clamp a target so the corridor cannot drift into a door jamb."""
        delta = point - center
        along = float(np.dot(delta, tangent))
        along = float(np.clip(along, -0.55 * half_along, 0.55 * half_along))
        through = float(np.dot(delta, normal))
        return center + along * tangent + through * normal

    disk_r = max(2.0 * grid.resolution_m, 0.14)
    room_a = int(aperture.get("room_a", -1))
    room_b = int(aperture.get("room_b", -1))
    free_now = support & ~inflated
    anchors = [center]
    for room_index in (room_a, room_b):
        if room_index < 0:
            continue
        target = _nearest_room_free_xy(
            free_now, labels, regions, grid, room_index, center
        )
        if target is None:
            # Fall back to a normal-direction probe into the room.
            for sign in (-1.0, 1.0):
                probe = center + sign * 1.2 * normal
                cell = grid.world_to_cell(probe)
                if grid.in_bounds(cell) and bool(free_now[cell]):
                    target = probe
                    break
        if target is None:
            continue
        anchors.append(_slot_point(np.asarray(target, dtype=np.float64)))

    # Polyline through the door center, clamped away from jambs.
    for start, end in zip(anchors[:-1], anchors[1:]):
        start = _slot_point(np.asarray(start, dtype=np.float64))
        end = _slot_point(np.asarray(end, dtype=np.float64))
        # Force the segment to pass through the door center.
        for a, b in ((start, center), (center, end)):
            length = float(np.linalg.norm(b - a))
            count = max(1, int(math.ceil(length / (0.5 * grid.resolution_m))))
            for u in np.linspace(0.0, 1.0, count + 1):
                point = a + float(u) * (b - a)
                point = _slot_point(point)
                carved += _carve_disk(inflated, support, grid, point, disk_r)
    return carved


def apply_portal_hints(
    grid: FreeSpaceGrid,
    portal_hints: Sequence[Mapping[str, Any]],
    config: PlannerConfig,
    *,
    rooms: Sequence[Mapping[str, Any]] = (),
) -> FreeSpaceGrid:
    """Carve narrow verified doorway apertures (not room-spanning wall tunnels)."""
    if not portal_hints:
        return grid
    inflated = grid.inflated_occupied.copy()
    raw_occupied = (
        grid.raw_occupied.copy()
        if grid.raw_occupied is not None
        else grid.occupied.copy()
    )
    # Through-wall half-width must clear capsule inflation at the door slab,
    # but carving stays confined to the jamb-inset aperture (no room bridges).
    corridor_half = float(config.capsule_radius_m) + grid.resolution_m
    carved = 0
    apertures: list[dict[str, Any]] = []
    verified = [
        portal
        for portal in portal_hints
        if portal.get("kind") == "room_room" and portal.get("verified", True)
    ]
    for portal in verified:
        aperture = portal_aperture_from_hint(
            portal,
            jamb_margin_m=0.12,
            corridor_half_width_m=corridor_half,
            door_half_width_m=0.50,
        )
        if aperture is None:
            continue
        apertures.append(aperture)
        carved += _carve_aperture(inflated, grid.support, grid, aperture)
        # Carve the verified a→c→b BVH corridor for connectivity, but only with
        # a disk radius of the door half-width so we do not open a second throat.
        points = _portal_polyline(portal)
        if len(points) >= 2:
            disk_r = float(aperture["half_along_m"]) + grid.resolution_m
            for start, end in zip(points[:-1], points[1:]):
                length = float(np.linalg.norm(end - start))
                count = max(1, int(math.ceil(length / (0.5 * grid.resolution_m))))
                for u in np.linspace(0.0, 1.0, count + 1):
                    sample = start + float(u) * (end - start)
                    carved += _carve_disk(
                        inflated, grid.support, grid, sample, disk_r
                    )

    def rebuild(current_inflated: np.ndarray, carved_cells: int) -> FreeSpaceGrid:
        free = grid.support & ~current_inflated
        esdf = compute_esdf(free, grid.resolution_m)
        gradient_y, gradient_x = np.gradient(esdf, grid.resolution_m)
        room_labels = semantic_room_labels(
            grid.origin_xy,
            grid.resolution_m,
            grid.shape,
            rooms,
            valid=free,
        )
        labels = _partition_regions(free, room_labels)
        regions = _regions_from_labels(
            labels,
            room_labels,
            grid.origin_xy,
            grid.resolution_m,
            rooms,
        )
        portals = extract_portals(
            labels,
            free,
            esdf,
            grid.floor_z,
            grid.occupied_by_height,
            np.asarray(config.height_samples_m, dtype=np.float64),
            grid.origin_xy,
            grid.resolution_m,
        )
        metadata = dict(grid.metadata)
        metadata["semantic_room_labels"] = room_labels
        metadata["verified_portal_hint_count"] = len(verified)
        metadata["portal_carved_cells"] = carved_cells
        metadata["portal_apertures"] = list(apertures)
        return FreeSpaceGrid(
            origin_xy=grid.origin_xy,
            resolution_m=grid.resolution_m,
            floor_z=grid.floor_z,
            support=grid.support,
            occupied_by_height=grid.occupied_by_height,
            occupied=grid.occupied,
            inflated_occupied=current_inflated,
            free=free,
            esdf_m=esdf,
            gradient_y=gradient_y,
            gradient_x=gradient_x,
            labels=labels,
            regions=regions,
            portals=portals,
            metadata=metadata,
            raw_occupied=raw_occupied,
        )

    rebuilt = rebuild(inflated, carved)
    print(
        f"[free_space] portal_hints carved={carved} apertures={len(apertures)} "
        f"free={int(rebuilt.free.sum())} regions={len(rebuilt.regions)} "
        f"portals={len(rebuilt.portals)}",
        flush=True,
    )
    # Second pass: only thicken the aperture strip if rooms are still split.
    for aperture in apertures:
        carved += _bridge_within_aperture(
            inflated,
            grid.support,
            rebuilt.free,
            rebuilt.labels,
            rebuilt.regions,
            grid,
            aperture,
        )
    bridged = rebuild(inflated, carved)
    print(
        f"[free_space] portal_bridge carved={carved} free={int(bridged.free.sum())} "
        f"regions={len(bridged.regions)} portals={len(bridged.portals)}",
        flush=True,
    )
    return bridged


def save_free_space_cache(
    path: str | Path, grid: FreeSpaceGrid, *, cache_key: str | None = None
) -> Path:
    """Serialize a grid to a compressed, non-pickle NPZ cache."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(grid.metadata)
    room_labels = np.asarray(
        metadata.pop("semantic_room_labels", np.full(grid.shape, -1, dtype=np.int32))
    )
    metadata["cache_key"] = cache_key or metadata.get("cache_key", "")
    raw_occupied = (
        grid.raw_occupied if grid.raw_occupied is not None else grid.occupied
    )
    payload = {
        "format_version": np.asarray(_CACHE_VERSION, dtype=np.int32),
        "origin_xy": grid.origin_xy,
        "resolution_m": np.asarray(grid.resolution_m),
        "floor_z": grid.floor_z,
        "support": grid.support,
        "occupied_by_height": grid.occupied_by_height,
        "occupied": grid.occupied,
        "raw_occupied": raw_occupied,
        "inflated_occupied": grid.inflated_occupied,
        "free": grid.free,
        "esdf_m": grid.esdf_m,
        "gradient_y": grid.gradient_y,
        "gradient_x": grid.gradient_x,
        "labels": grid.labels,
        "semantic_room_labels": room_labels,
        "regions_json": np.asarray(json.dumps([asdict(item) for item in grid.regions])),
        "portals_json": np.asarray(json.dumps([asdict(item) for item in grid.portals])),
        "metadata_json": np.asarray(json.dumps(jsonable(metadata), sort_keys=True)),
    }
    with target.open("wb") as stream:
        np.savez_compressed(stream, **payload)
    return target


def load_free_space_cache(
    path: str | Path, *, expected_key: str | None = None
) -> FreeSpaceGrid | None:
    """Load a cache, returning ``None`` for a version/key mismatch."""

    source = Path(path)
    if not source.is_file():
        return None
    try:
        with np.load(source, allow_pickle=False) as data:
            if int(data["format_version"]) != _CACHE_VERSION:
                return None
            metadata = json.loads(str(data["metadata_json"]))
            if expected_key is not None and metadata.get("cache_key") != expected_key:
                return None
            metadata["semantic_room_labels"] = data["semantic_room_labels"].copy()
            regions = [Region(**item) for item in json.loads(str(data["regions_json"]))]
            portals = [
                Portal(
                    **{
                        **item,
                        "cells": tuple(tuple(cell) for cell in item.get("cells", ())),
                    }
                )
                for item in json.loads(str(data["portals_json"]))
            ]
            occupied = data["occupied"].copy()
            raw_occupied = (
                data["raw_occupied"].copy()
                if "raw_occupied" in data.files
                else occupied.copy()
            )
            return FreeSpaceGrid(
                origin_xy=data["origin_xy"].copy(),
                resolution_m=float(data["resolution_m"]),
                floor_z=data["floor_z"].copy(),
                support=data["support"].copy(),
                occupied_by_height=data["occupied_by_height"].copy(),
                occupied=occupied,
                inflated_occupied=data["inflated_occupied"].copy(),
                free=data["free"].copy(),
                esdf_m=data["esdf_m"].copy(),
                gradient_y=data["gradient_y"].copy(),
                gradient_x=data["gradient_x"].copy(),
                labels=data["labels"].copy(),
                regions=regions,
                portals=portals,
                metadata=metadata,
                raw_occupied=raw_occupied,
            )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def cache_path(cache_dir: str | Path, cache_key: str) -> Path:
    """Return the conventional cache filename for a geometry/config key."""

    if not cache_key or any(character not in "0123456789abcdef" for character in cache_key):
        raise ValueError("cache_key must be a lowercase hexadecimal digest")
    return Path(cache_dir) / f"free_space_{cache_key}.npz"


__all__ = [
    "any_portal_aperture_contains",
    "apply_portal_hints",
    "build_free_space_grid",
    "cache_path",
    "compute_esdf",
    "connected_components",
    "extract_portals",
    "inflate_obstacles",
    "load_free_space_cache",
    "point_in_portal_aperture",
    "portal_aperture_from_hint",
    "rasterize_aabbs",
    "rasterize_triangles",
    "save_free_space_cache",
    "semantic_room_labels",
]
