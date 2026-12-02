"""Scene mesh extraction and geometry classification.

The module is safe to import in ordinary Python environments.  Blender is
only accessed by :func:`extract_evaluated_meshes`, and callers may instead
construct :class:`~lbmca.synth.trajectory.types.MeshLayer` records directly
for tests or offline processing.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .types import MeshLayer


_IGNORE_WORDS = frozenset(
    {
        "camera",
        "light",
        "sky",
        "cloud",
        "terrain",
        "landscape",
        "ocean",
        "tree",
        "vegetation",
        "particle",
    }
)
_FLOOR_WORDS = frozenset(
    {"floor", "ground", "slab", "walkable", "carpet", "rug", "stair", "step"}
)
_CEILING_WORDS = frozenset({"ceiling", "roof", "soffit"})
_OBSTACLE_WORDS = frozenset(
    {
        "wall",
        "column",
        "pillar",
        "door",
        "window",
        "furniture",
        "chair",
        "table",
        "sofa",
        "couch",
        "bed",
        "cabinet",
        "shelf",
        "counter",
        "appliance",
        "fixture",
    }
)


@dataclass(frozen=True)
class SyntheticAABB:
    """Axis-aligned synthetic primitive used by the free-space rasterizer."""

    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]
    layer: str = "obstacle"
    name: str = "aabb"


def classify_object(
    obj: Any,
    *,
    world_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    floor_z_hint: float | None = None,
) -> str:
    """Classify a Blender-like object as floor, obstacle, ceiling, or ignore.

    Explicit ``["lbmca_geometry_layer"]`` or ``["trajectory_layer"]`` custom
    properties take precedence.  The remaining rules deliberately rely only
    on Blender's public object attributes, which also makes simple test doubles
    usable.
    """

    obj_type = str(getattr(obj, "type", "MESH")).upper()
    if obj_type != "MESH":
        return "ignore"
    if bool(getattr(obj, "hide_render", False)):
        return "ignore"

    for key in ("lbmca_geometry_layer", "trajectory_layer"):
        try:
            explicit = obj.get(key)
        except (AttributeError, TypeError):
            explicit = None
        if explicit is not None:
            value = str(explicit).strip().lower()
            if value in {"floor", "obstacle", "ceiling", "ignore"}:
                return value

    text = " ".join(
        str(value).lower()
        for value in (
            getattr(obj, "name", ""),
            getattr(getattr(obj, "data", None), "name", ""),
        )
    )
    if any(word in text for word in _IGNORE_WORDS):
        return "ignore"
    extent = None if world_bounds is None else world_bounds[1] - world_bounds[0]
    thin_horizontal = (
        extent is not None
        and extent[2] <= max(0.18, 0.08 * max(extent[0], extent[1]))
    )
    if any(word in text for word in _CEILING_WORDS):
        return "ceiling" if thin_horizontal or world_bounds is None else "obstacle"
    if any(word in text for word in _FLOOR_WORDS):
        return "floor" if thin_horizontal or world_bounds is None else "obstacle"
    if any(word in text for word in _OBSTACLE_WORDS):
        return "obstacle"

    if world_bounds is not None:
        lower, upper = world_bounds
        extent = upper - lower
        thin_horizontal = extent[2] <= max(0.18, 0.08 * max(extent[0], extent[1]))
        if thin_horizontal:
            if floor_z_hint is None or abs(float(upper[2]) - floor_z_hint) <= 0.35:
                return "floor"
            return "ceiling"
    return "obstacle"


def _matrix4(matrix: Any) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float64)
    if values.shape != (4, 4):
        values = np.asarray([list(row) for row in matrix], dtype=np.float64)
    if values.shape != (4, 4):
        raise ValueError(f"expected a 4x4 world matrix, got {values.shape}")
    return values


def _triangulated_faces(mesh: Any) -> np.ndarray:
    """Return triangle vertex indices from a Blender mesh."""

    mesh.calc_loop_triangles()
    triangles = [
        tuple(int(index) for index in triangle.vertices)
        for triangle in mesh.loop_triangles
    ]
    if not triangles:
        return np.empty((0, 3), dtype=np.int32)
    return np.asarray(triangles, dtype=np.int32)


def _world_vertices(mesh: Any, matrix_world: Any) -> np.ndarray:
    local = np.asarray(
        [tuple(float(component) for component in vertex.co) for vertex in mesh.vertices],
        dtype=np.float64,
    )
    if local.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    transform = _matrix4(matrix_world)
    homogeneous = np.column_stack((local, np.ones(len(local), dtype=np.float64)))
    transformed = homogeneous @ transform.T
    w = transformed[:, 3:4]
    np.divide(transformed[:, :3], w, out=transformed[:, :3], where=np.abs(w) > 1e-12)
    return np.ascontiguousarray(transformed[:, :3])


def extract_evaluated_meshes(
    scene: Any | None = None,
    depsgraph: Any | None = None,
    *,
    objects: Iterable[Any] | None = None,
    floor_z_hint: float | None = None,
    include_layers: Sequence[str] = ("floor", "obstacle", "ceiling"),
) -> list[MeshLayer]:
    """Extract triangulated world-space meshes after Blender evaluation.

    Modifiers, geometry nodes, and object transforms are reflected in the
    returned geometry.  ``bpy`` is imported here, never at module import time.
    Evaluated temporary meshes are always released.
    """

    import bpy  # type: ignore  # pylint: disable=import-outside-toplevel

    if depsgraph is None:
        depsgraph = bpy.context.evaluated_depsgraph_get()
    if scene is None:
        scene = bpy.context.scene
    source_objects = list(objects) if objects is not None else list(scene.objects)
    selected_layers = frozenset(str(layer).lower() for layer in include_layers)
    result: list[MeshLayer] = []

    for obj in source_objects:
        if str(getattr(obj, "type", "")).upper() != "MESH":
            continue
        try:
            evaluated = obj.evaluated_get(depsgraph)
            mesh = evaluated.to_mesh(
                preserve_all_data_layers=False, depsgraph=depsgraph
            )
        except (ReferenceError, RuntimeError, TypeError, ValueError):
            continue
        if mesh is None:
            continue
        try:
            vertices = _world_vertices(mesh, evaluated.matrix_world)
            if len(vertices) == 0:
                continue
            bounds = (vertices.min(axis=0), vertices.max(axis=0))
            layer = classify_object(
                obj, world_bounds=bounds, floor_z_hint=floor_z_hint
            )
            if layer not in selected_layers:
                continue
            faces = _triangulated_faces(mesh)
            if len(faces) == 0:
                continue
            result.append(
                MeshLayer(
                    object_name=str(getattr(obj, "name", "mesh")),
                    layer=layer,
                    vertices=vertices,
                    faces=faces,
                    bounds_min=bounds[0],
                    bounds_max=bounds[1],
                )
            )
        finally:
            evaluated.to_mesh_clear()
    return result


def mesh_layer_from_triangles(
    triangles: Any,
    *,
    layer: str = "obstacle",
    name: str = "synthetic",
) -> MeshLayer:
    """Create a :class:`MeshLayer` from an ``(N, 3, 3)`` triangle array."""

    array = np.asarray(triangles, dtype=np.float64)
    if array.ndim != 3 or array.shape[1:] != (3, 3):
        raise ValueError("triangles must have shape (N, 3, 3)")
    vertices = np.ascontiguousarray(array.reshape(-1, 3))
    faces = np.arange(len(vertices), dtype=np.int32).reshape(-1, 3)
    if len(vertices):
        bounds_min, bounds_max = vertices.min(axis=0), vertices.max(axis=0)
    else:
        bounds_min = bounds_max = np.zeros(3, dtype=np.float64)
    return MeshLayer(name, layer, vertices, faces, bounds_min, bounds_max)


def aabb_triangles(
    minimum: Sequence[float], maximum: Sequence[float]
) -> np.ndarray:
    """Return the twelve outward-facing triangles of an axis-aligned box."""

    lo = np.asarray(minimum, dtype=np.float64)
    hi = np.asarray(maximum, dtype=np.float64)
    if lo.shape != (3,) or hi.shape != (3,) or np.any(hi < lo):
        raise ValueError("AABB bounds must be ordered three-vectors")
    vertices = np.asarray(
        [
            [lo[0], lo[1], lo[2]],
            [hi[0], lo[1], lo[2]],
            [hi[0], hi[1], lo[2]],
            [lo[0], hi[1], lo[2]],
            [lo[0], lo[1], hi[2]],
            [hi[0], lo[1], hi[2]],
            [hi[0], hi[1], hi[2]],
            [lo[0], hi[1], hi[2]],
        ]
    )
    indices = np.asarray(
        [
            (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
            (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
            (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7),
        ],
        dtype=np.int32,
    )
    return vertices[indices]


def mesh_layer_from_aabb(
    minimum: Sequence[float],
    maximum: Sequence[float],
    *,
    layer: str = "obstacle",
    name: str = "aabb",
) -> MeshLayer:
    """Create synthetic box geometry suitable for rasterization tests."""

    return mesh_layer_from_triangles(
        aabb_triangles(minimum, maximum), layer=layer, name=name
    )


def geometry_cache_key(
    meshes: Iterable[MeshLayer],
    config: Any | None = None,
    *,
    rooms: Sequence[Mapping[str, Any]] = (),
    version: str = "geometry-v1",
) -> str:
    """Return a deterministic SHA-256 key for geometry and planner settings."""

    digest = hashlib.sha256(version.encode("utf8"))
    for mesh in sorted(meshes, key=lambda item: (item.object_name, item.layer)):
        digest.update(mesh.object_name.encode("utf8", errors="replace"))
        digest.update(mesh.layer.encode("ascii", errors="replace"))
        for array in (mesh.vertices, mesh.faces):
            contiguous = np.ascontiguousarray(array)
            digest.update(str(contiguous.dtype).encode("ascii"))
            digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
            digest.update(contiguous.tobytes())
    if config is not None:
        payload = config.as_dict() if hasattr(config, "as_dict") else config
        digest.update(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
        )
    digest.update(
        json.dumps(list(rooms), sort_keys=True, separators=(",", ":"), default=str).encode()
    )
    return digest.hexdigest()


__all__ = [
    "SyntheticAABB",
    "aabb_triangles",
    "classify_object",
    "extract_evaluated_meshes",
    "geometry_cache_key",
    "mesh_layer_from_aabb",
    "mesh_layer_from_triangles",
]
