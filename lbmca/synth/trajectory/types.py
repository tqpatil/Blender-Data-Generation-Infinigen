"""Shared immutable records for the trajectory planner.

This module intentionally has no Blender dependency so planner tests and
artifact validation can run outside Blender.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np


Array = np.ndarray


@dataclass(frozen=True)
class PlannerConfig:
    # 10cm cells: ~4× fewer than 5cm; still tight vs capsule_radius 0.23m.
    resolution_m: float = 0.10
    eye_height_m: float = 1.55
    capsule_radius_m: float = 0.23
    capsule_half_height_m: float = 0.32
    static_clearance_m: float = 0.28
    # Indoor tours with walking Mixamos: 0.90 blocked many new seeds (actor_clearance).
    actor_clearance_m: float = 0.55
    floor_tolerance_m: float = 0.16
    min_headroom_m: float = 1.85
    height_samples_m: tuple[float, ...] = (0.90, 1.45, 1.85)
    prm_min_samples: int = 400
    prm_max_samples: int = 2500
    prm_samples_per_m2: float = 22.0
    prm_neighbors: int = 12
    prm_edge_max_m: float = 3.2
    edge_sample_m: float = 0.10
    time_bin_s: float = 1.0 / 15.0
    fps: float = 15.0
    max_speed_mps: float = 1.6
    transition_speed_mps: float = 2.8
    max_accel_mps2: float = 2.2
    max_jerk_mps3: float = 8.0
    max_turn_deg_s: float = 90.0
    max_turn_accel_deg_s2: float = 300.0
    max_wait_s: float = 2.0
    primitive_retry_limit: int = 24
    candidate_multiplier: int = 8
    spline_smoothing: float = 0.15
    spline_trust_radius_m: float = 0.45
    validation_substep_m: float = 0.05
    seed: int = 0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MeshLayer:
    object_name: str
    layer: str
    vertices: Array
    faces: Array
    bounds_min: Array
    bounds_max: Array


@dataclass(frozen=True)
class Region:
    region_id: int
    name: str
    cell_count: int
    centroid_xy: tuple[float, float]
    bounds_xy: tuple[float, float, float, float]
    room_index: int | None = None


@dataclass(frozen=True)
class Portal:
    portal_id: str
    region_a: int
    region_b: int
    center_xy: tuple[float, float]
    width_m: float
    height_m: float
    clearance_m: float
    cells: tuple[tuple[int, int], ...] = ()


@dataclass
class FreeSpaceGrid:
    origin_xy: Array
    resolution_m: float
    floor_z: Array
    support: Array
    occupied_by_height: Array
    occupied: Array
    inflated_occupied: Array
    free: Array
    esdf_m: Array
    gradient_y: Array
    gradient_x: Array
    labels: Array
    regions: list[Region]
    portals: list[Portal]
    metadata: dict[str, Any] = field(default_factory=dict)
    # Pre-carve solid geometry. Portal carving clears inflated free space but
    # must not erase this mask — validators reject travel through raw solids
    # unless the sample sits inside a verified portal aperture.
    raw_occupied: Array | None = None

    def solid_occupied(self) -> Array:
        """Return the authoritative solid mask (raw if present, else occupied)."""
        if self.raw_occupied is not None:
            return self.raw_occupied
        return self.occupied

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.free.shape[0]), int(self.free.shape[1])

    def world_to_cell(self, xy: Sequence[float]) -> tuple[int, int]:
        x = int(np.floor((float(xy[0]) - float(self.origin_xy[0])) / self.resolution_m))
        y = int(np.floor((float(xy[1]) - float(self.origin_xy[1])) / self.resolution_m))
        return y, x

    def cell_to_world(self, cell: Sequence[int]) -> Array:
        y, x = int(cell[0]), int(cell[1])
        return np.array(
            [
                float(self.origin_xy[0]) + (x + 0.5) * self.resolution_m,
                float(self.origin_xy[1]) + (y + 0.5) * self.resolution_m,
            ],
            dtype=np.float64,
        )

    def in_bounds(self, cell: Sequence[int]) -> bool:
        y, x = int(cell[0]), int(cell[1])
        h, w = self.shape
        return 0 <= y < h and 0 <= x < w

    def clearance_at(self, xy: Sequence[float]) -> float:
        cell = self.world_to_cell(xy)
        if not self.in_bounds(cell):
            return 0.0
        return float(self.esdf_m[cell])


@dataclass(frozen=True)
class RoadmapNode:
    node_id: int
    xy: tuple[float, float]
    z: float
    region_id: int
    clearance_m: float
    kind: str = "sample"


@dataclass(frozen=True)
class RoadmapEdge:
    node_a: int
    node_b: int
    length_m: float
    min_clearance_m: float
    travel_time_s: float
    region_transition: tuple[int, int] | None = None


@dataclass
class Roadmap:
    nodes: list[RoadmapNode]
    adjacency: dict[int, list[RoadmapEdge]]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ActorCollider:
    actor_id: str
    frame: int
    time_s: float
    center: tuple[float, float, float]
    radius_m: float
    z_min: float
    z_max: float
    aabb_min: tuple[float, float, float]
    aabb_max: tuple[float, float, float]
    yaw: float = 0.0
    mode: str = "emote"


@dataclass(frozen=True)
class TimedPose:
    time_s: float
    eye: tuple[float, float, float]
    forward: tuple[float, float, float] = (0.0, 1.0, 0.0)
    room_id: int | None = None
    region_id: int | None = None
    in_transition: bool = False
    primitive_id: str | None = None


@dataclass(frozen=True)
class MotionPrimitive:
    primitive_id: str
    kind: str
    target_id: str
    points: tuple[tuple[float, float, float], ...]
    look_targets: tuple[tuple[float, float, float], ...]
    nominal_duration_s: float
    room_id: int | None
    coverage_keys: tuple[str, ...] = ()

    @property
    def start_eye(self) -> tuple[float, float, float]:
        return self.points[0]

    @property
    def end_eye(self) -> tuple[float, float, float]:
        return self.points[-1]


@dataclass
class CoverageHistory:
    rooms: set[int] = field(default_factory=set)
    actors: set[str] = field(default_factory=set)
    surfaces: set[str] = field(default_factory=set)
    primitive_kinds: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    frame: int
    message: str
    value: float | None = None
    limit: float | None = None


@dataclass
class ValidationReport:
    valid: bool
    issues: list[ValidationIssue] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    per_frame: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class TrajectoryCandidate:
    candidate_id: str
    poses: list[TimedPose]
    score: float
    score_terms: dict[str, float]
    validation: ValidationReport
    history: CoverageHistory = field(default_factory=CoverageHistory)
    planner_metadata: dict[str, Any] = field(default_factory=dict)


def jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, "__dataclass_fields__"):
        return {k: jsonable(v) for k, v in asdict(value).items()}
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, set)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value
