"""Time-varying actor colliders.

All planner-facing functions in this module are pure.  The sole exception is
``extract_blender_actor_tracks``, whose Blender imports are deliberately local
so this module remains importable in ordinary Python processes.
"""

from __future__ import annotations

from dataclasses import asdict
import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .types import ActorCollider, jsonable


ActorTracks = Mapping[str, Sequence[ActorCollider]]


def _sorted(track: Sequence[ActorCollider]) -> tuple[ActorCollider, ...]:
    return tuple(sorted(track, key=lambda item: (item.time_s, item.frame)))


def _lerp_tuple(a: Sequence[float], b: Sequence[float], u: float) -> tuple[float, ...]:
    av = np.asarray(a, dtype=np.float64)
    bv = np.asarray(b, dtype=np.float64)
    return tuple(float(x) for x in av + float(u) * (bv - av))


def _lerp_angle(a: float, b: float, u: float) -> float:
    delta = (float(b) - float(a) + math.pi) % (2.0 * math.pi) - math.pi
    return float(a) + float(u) * delta


def interpolate_collider(
    track: Sequence[ActorCollider],
    time_s: float,
    *,
    clamp: bool = True,
) -> ActorCollider | None:
    """Interpolate one actor track at ``time_s``.

    Continuous geometry is linearly interpolated, yaw follows the shortest
    angular arc, and categorical mode comes from the nearest keyframe.
    """
    samples = _sorted(track)
    if not samples:
        return None
    t = float(time_s)
    if t <= samples[0].time_s:
        if not clamp and t < samples[0].time_s:
            return None
        left = right = samples[0]
    elif t >= samples[-1].time_s:
        if not clamp and t > samples[-1].time_s:
            return None
        left = right = samples[-1]
    else:
        lo, hi = 0, len(samples) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if samples[mid].time_s <= t:
                lo = mid
            else:
                hi = mid
        left, right = samples[lo], samples[hi]

    span = float(right.time_s - left.time_s)
    u = 0.0 if span <= 0.0 else (t - float(left.time_s)) / span
    nearest = left if u <= 0.5 else right
    return ActorCollider(
        actor_id=left.actor_id,
        frame=int(round(float(left.frame) + u * (float(right.frame) - float(left.frame)))),
        time_s=t,
        center=_lerp_tuple(left.center, right.center, u),  # type: ignore[arg-type]
        radius_m=float(left.radius_m + u * (right.radius_m - left.radius_m)),
        z_min=float(left.z_min + u * (right.z_min - left.z_min)),
        z_max=float(left.z_max + u * (right.z_max - left.z_max)),
        aabb_min=_lerp_tuple(left.aabb_min, right.aabb_min, u),  # type: ignore[arg-type]
        aabb_max=_lerp_tuple(left.aabb_max, right.aabb_max, u),  # type: ignore[arg-type]
        yaw=_lerp_angle(left.yaw, right.yaw, u),
        mode=nearest.mode,
    )


def colliders_at_time(
    tracks: ActorTracks | Sequence[ActorCollider],
    time_s: float,
    *,
    clamp: bool = True,
) -> tuple[ActorCollider, ...]:
    """Return one interpolated collider per actor, sorted by actor id."""
    if isinstance(tracks, Mapping):
        grouped = tracks
    else:
        mutable: dict[str, list[ActorCollider]] = {}
        for item in tracks:
            mutable.setdefault(item.actor_id, []).append(item)
        grouped = mutable
    result = (
        interpolate_collider(grouped[actor_id], time_s, clamp=clamp)
        for actor_id in sorted(grouped)
    )
    return tuple(item for item in result if item is not None)


def interpolate_actor_tracks(
    tracks: ActorTracks | Sequence[ActorCollider],
    times_s: Iterable[float],
    *,
    clamp: bool = True,
) -> dict[float, tuple[ActorCollider, ...]]:
    """Sample all tracks at each requested time."""
    return {
        float(time_s): colliders_at_time(tracks, float(time_s), clamp=clamp)
        for time_s in times_s
    }


def point_collider_clearance(
    point: Sequence[float],
    collider: ActorCollider,
    *,
    point_radius_m: float = 0.0,
) -> float:
    """Signed distance from a sphere center to a vertical actor capsule."""
    p = np.asarray(point, dtype=np.float64)
    if p.shape != (3,):
        raise ValueError("point must contain exactly three coordinates")
    dz = max(float(collider.z_min) - p[2], 0.0, p[2] - float(collider.z_max))
    radial = float(np.linalg.norm(p[:2] - np.asarray(collider.center[:2], dtype=np.float64)))
    outside_radial = radial - float(collider.radius_m) - float(point_radius_m)
    if dz == 0.0:
        return outside_radial
    if outside_radial <= 0.0:
        return dz
    return float(math.hypot(outside_radial, dz))


def capsule_collider_clearance(
    center: Sequence[float],
    capsule_radius_m: float,
    capsule_half_height_m: float,
    collider: ActorCollider,
) -> float:
    """Conservative signed clearance between two upright capsules."""
    c = np.asarray(center, dtype=np.float64)
    if c.shape != (3,):
        raise ValueError("center must contain exactly three coordinates")
    camera_min = float(c[2] - capsule_half_height_m)
    camera_max = float(c[2] + capsule_half_height_m)
    dz = max(float(collider.z_min) - camera_max, 0.0, camera_min - float(collider.z_max))
    radial = float(np.linalg.norm(c[:2] - np.asarray(collider.center[:2], dtype=np.float64)))
    radial_gap = radial - float(capsule_radius_m) - float(collider.radius_m)
    if dz == 0.0:
        return radial_gap
    if radial_gap <= 0.0:
        return dz
    return float(math.hypot(radial_gap, dz))


def dynamic_clearance(
    point: Sequence[float],
    time_s: float,
    tracks: ActorTracks | Sequence[ActorCollider],
    *,
    radius_m: float = 0.0,
    half_height_m: float = 0.0,
    clamp: bool = True,
) -> float:
    """Minimum signed actor clearance, or infinity if no actor exists."""
    colliders = colliders_at_time(tracks, time_s, clamp=clamp)
    if not colliders:
        return math.inf
    return min(
        capsule_collider_clearance(point, radius_m, half_height_m, collider)
        for collider in colliders
    )


def collides_with_actors(
    point: Sequence[float],
    time_s: float,
    tracks: ActorTracks | Sequence[ActorCollider],
    *,
    radius_m: float = 0.0,
    half_height_m: float = 0.0,
    clearance_m: float = 0.0,
    ignore_actor_ids: Iterable[str] = (),
) -> bool:
    """Whether an upright camera capsule violates actor clearance."""
    ignored = frozenset(ignore_actor_ids)
    for collider in colliders_at_time(tracks, time_s):
        if collider.actor_id in ignored:
            continue
        if capsule_collider_clearance(
            point, radius_m, half_height_m, collider
        ) < float(clearance_m):
            return True
    return False


def segment_collides_with_actors(
    start: Sequence[float],
    end: Sequence[float],
    start_time_s: float,
    end_time_s: float,
    tracks: ActorTracks | Sequence[ActorCollider],
    *,
    radius_m: float = 0.0,
    half_height_m: float = 0.0,
    clearance_m: float = 0.0,
    sample_step_m: float = 0.05,
    time_step_s: float = 1.0 / 30.0,
    ignore_actor_ids: Iterable[str] = (),
) -> bool:
    """Sample a time-parameterized segment for dynamic collisions."""
    a = np.asarray(start, dtype=np.float64)
    b = np.asarray(end, dtype=np.float64)
    distance = float(np.linalg.norm(b - a))
    duration = abs(float(end_time_s) - float(start_time_s))
    count = max(
        1,
        int(math.ceil(distance / max(float(sample_step_m), 1e-9))),
        int(math.ceil(duration / max(float(time_step_s), 1e-9))),
    )
    for u in np.linspace(0.0, 1.0, count + 1):
        point = a + float(u) * (b - a)
        time_s = float(start_time_s) + float(u) * (float(end_time_s) - float(start_time_s))
        if collides_with_actors(
            point,
            time_s,
            tracks,
            radius_m=radius_m,
            half_height_m=half_height_m,
            clearance_m=clearance_m,
            ignore_actor_ids=ignore_actor_ids,
        ):
            return True
    return False


def tracks_to_dict(tracks: ActorTracks | Sequence[ActorCollider]) -> dict[str, list[dict[str, Any]]]:
    """Serialize tracks into deterministic JSON-compatible dictionaries."""
    grouped = (
        tracks
        if isinstance(tracks, Mapping)
        else {
            actor_id: [c for c in tracks if c.actor_id == actor_id]
            for actor_id in sorted({c.actor_id for c in tracks})
        }
    )
    return {
        actor_id: [jsonable(asdict(collider)) for collider in _sorted(grouped[actor_id])]
        for actor_id in sorted(grouped)
    }


def tracks_from_dict(payload: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, tuple[ActorCollider, ...]]:
    """Deserialize data produced by :func:`tracks_to_dict`."""
    result: dict[str, tuple[ActorCollider, ...]] = {}
    for actor_id in sorted(payload):
        samples: list[ActorCollider] = []
        for raw in payload[actor_id]:
            values = dict(raw)
            values["actor_id"] = str(values.get("actor_id", actor_id))
            for key in ("center", "aabb_min", "aabb_max"):
                values[key] = tuple(float(v) for v in values[key])
            samples.append(ActorCollider(**values))
        result[actor_id] = _sorted(samples)
    return result


def extract_blender_actor_tracks(
    actor_objects: Mapping[str, Any] | Sequence[Any],
    frames: Iterable[int],
    *,
    scene: Any | None = None,
    fps: float | None = None,
    mode_by_actor: Mapping[str, str] | None = None,
    radius_padding_m: float = 0.0,
) -> dict[str, tuple[ActorCollider, ...]]:
    """Evaluate animated Blender mesh bounds and build actor tracks.

    Mapping values may be one object or a sequence of objects.  Armature and
    empty roots include their recursive mesh children.  The current scene
    frame is restored before returning.
    """
    import bpy  # type: ignore  # Local by design.
    from mathutils import Vector  # type: ignore

    active_scene = scene if scene is not None else bpy.context.scene
    if fps is None:
        fps = float(active_scene.render.fps) / float(active_scene.render.fps_base)
    if fps <= 0.0:
        raise ValueError("fps must be positive")

    if isinstance(actor_objects, Mapping):
        actor_map = dict(actor_objects)
    else:
        actor_map = {
            str(getattr(obj, "name", f"actor_{index}")): obj
            for index, obj in enumerate(actor_objects)
        }

    def meshes_for(value: Any) -> list[Any]:
        roots = list(value) if isinstance(value, (tuple, list, set)) else [value]
        found: list[Any] = []
        seen: set[int] = set()
        stack = list(roots)
        while stack:
            obj = stack.pop()
            pointer = int(obj.as_pointer()) if hasattr(obj, "as_pointer") else id(obj)
            if pointer in seen:
                continue
            seen.add(pointer)
            if getattr(obj, "type", None) == "MESH":
                found.append(obj)
            stack.extend(list(getattr(obj, "children", ())))
        return found

    previous_frame = int(active_scene.frame_current)
    output: dict[str, list[ActorCollider]] = {str(key): [] for key in actor_map}
    try:
        for frame in sorted({int(value) for value in frames}):
            active_scene.frame_set(frame)
            depsgraph = bpy.context.evaluated_depsgraph_get()
            for actor_id in sorted(actor_map):
                points: list[tuple[float, float, float]] = []
                for obj in meshes_for(actor_map[actor_id]):
                    evaluated = obj.evaluated_get(depsgraph)
                    mesh = None
                    try:
                        mesh = evaluated.to_mesh()
                        if mesh is not None and len(mesh.vertices):
                            points.extend(
                                tuple(float(v) for v in evaluated.matrix_world @ vertex.co)
                                for vertex in mesh.vertices
                            )
                        else:
                            points.extend(
                                tuple(float(v) for v in evaluated.matrix_world @ Vector(corner))
                                for corner in evaluated.bound_box
                            )
                    finally:
                        if mesh is not None:
                            evaluated.to_mesh_clear()
                if not points:
                    continue
                xyz = np.asarray(points, dtype=np.float64)
                bounds_min = xyz.min(axis=0)
                bounds_max = xyz.max(axis=0)
                center = 0.5 * (bounds_min + bounds_max)
                radius = 0.5 * float(np.linalg.norm(bounds_max[:2] - bounds_min[:2]))
                root = actor_map[actor_id]
                if isinstance(root, (tuple, list, set)):
                    root = next(iter(root), None)
                yaw = float(getattr(getattr(root, "rotation_euler", None), "z", 0.0))
                output[str(actor_id)].append(
                    ActorCollider(
                        actor_id=str(actor_id),
                        frame=frame,
                        time_s=float(frame) / float(fps),
                        center=tuple(float(v) for v in center),
                        radius_m=radius + float(radius_padding_m),
                        z_min=float(bounds_min[2]),
                        z_max=float(bounds_max[2]),
                        aabb_min=tuple(float(v) for v in bounds_min),
                        aabb_max=tuple(float(v) for v in bounds_max),
                        yaw=yaw,
                        mode=str((mode_by_actor or {}).get(str(actor_id), "emote")),
                    )
                )
    finally:
        active_scene.frame_set(previous_frame)
    return {actor_id: _sorted(samples) for actor_id, samples in output.items()}


# Concise compatibility names for callers that prefer singular terminology.
collider_at_time = interpolate_collider
interpolate_track = interpolate_collider
sample_actor_tracks = interpolate_actor_tracks
query_collision = collides_with_actors
serialize_tracks = tracks_to_dict
deserialize_tracks = tracks_from_dict
extract_actor_colliders = extract_blender_actor_tracks
