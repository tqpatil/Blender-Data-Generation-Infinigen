"""Doorway portals for Inf2 house_tour: serialize, project masks, overlay."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DOORWAY_PASS_INDEX_BASE = 100
THROAT_CLEARANCE_M = 0.01
# Stop the visibility cast just in front of the overlay plane, so the wall
# face itself cannot self-occlude a pixel at the measured boundary.
APERTURE_DEPTH_EPS_M = 0.0005


@dataclass(frozen=True)
class DoorwayFaces:
    """Verified interior connection, expressed in the portal's local axes.

    The face rows are (signed wall depth, left, right, bottom Z, top Z),
    ordered along the horizontal normal. Tangent offsets are relative to xy.
    """

    id: str
    rooms: tuple[int, int]
    xy: tuple[float, float]
    normal_xy: tuple[float, float]
    faces: tuple[tuple[float, ...], tuple[float, ...]]

    def __post_init__(self):
        bounds = np.asarray(self.faces, dtype=float)
        if (
            self.rooms[0] == self.rooms[1]
            or not np.isfinite(self.xy).all()
            or not np.isclose(np.linalg.norm(self.normal_xy), 1.0)
            or bounds.shape != (2, 5)
            or not np.isfinite(bounds).all()
            or bounds[0, 0] >= bounds[1, 0]
            or np.any(bounds[:, 1] >= bounds[:, 2])
            or np.any(bounds[:, 3] >= bounds[:, 4])
        ):
            raise ValueError(f"unverified or degenerate doorway {self.id}")

    def corners(self) -> np.ndarray:
        n = np.asarray(self.normal_xy)
        u = np.array([-n[1], n[0]])
        quads = []
        for depth, left, right, bottom, top in self.faces:
            base = np.asarray(self.xy) + depth * n
            quads.append([(*tuple(base + x * u), z) for x, z in
                          ((left, bottom), (right, bottom), (right, top), (left, top))])
        return np.asarray(quads)


def doorway_exit_distances(
    portal: DoorwayFaces,
    origin: np.ndarray,
    directions: np.ndarray,
    clip_start: np.ndarray,
    clip_end: np.ndarray,
) -> np.ndarray:
    """Return ray distances to the verified exit, before occlusion, or NaN.

    Directions are unit world-space rays sharing a perspective camera origin.
    Clip distances are per-ray distances, not camera-axis depths.
    """
    normal = np.asarray(portal.normal_xy)
    tangent = np.array([-normal[1], normal[0]])
    local = origin[:2] - portal.xy
    s0, u0 = local @ normal, local @ tangent
    ds, du = directions[:, :2] @ normal, directions[:, :2] @ tangent
    dz = directions[:, 2]
    faces = np.asarray(portal.faces)
    positive = ds > 0.0
    enter = faces[np.where(positive, 0, 1)]
    leave = faces[np.where(positive, 1, 0)]
    crosses = np.abs(ds) > 1e-10
    denom = np.where(crosses, ds, 1.0)
    t_in = (enter[:, 0] - s0) / denom
    t_out = (leave[:, 0] - s0) / denom
    transit = t_in < 0.0
    # Inside the wall slab, the start of the visible segment must be inside
    # the interpolated aperture, not adjacent wall on the same side.
    t_check = np.where(transit, clip_start, t_in)
    frac = np.where(transit, (t_check - t_in) / (t_out - t_in), 0.0)
    limits = enter[:, 1:] + frac[:, None] * (leave[:, 1:] - enter[:, 1:])
    u_in, z_in = u0 + t_check * du, origin[2] + t_check * dz
    u_out, z_out = u0 + t_out * du, origin[2] + t_out * dz
    eps = 1e-6
    valid = (
        crosses & (t_out > clip_start) & (t_out + THROAT_CLEARANCE_M <= clip_end)
        & (u_in > limits[:, 0] + eps) & (u_in < limits[:, 1] - eps)
        & (z_in > limits[:, 2] + eps) & (z_in < limits[:, 3] - eps)
        & (u_out > leave[:, 1] + eps) & (u_out < leave[:, 2] - eps)
        & (z_out > leave[:, 3] + eps) & (z_out < leave[:, 4] - eps)
    )
    return np.where(valid, t_out, np.nan)


def doorway_opening_distances(
    portal: DoorwayFaces,
    origin: np.ndarray,
    directions: np.ndarray,
    clip_start: np.ndarray,
    clip_end: np.ndarray,
) -> np.ndarray:
    """Depth of the visible mouth, without clipping it against the far jamb."""
    normal = np.asarray(portal.normal_xy)
    tangent = np.array([-normal[1], normal[0]])
    local = origin[:2] - portal.xy
    s0, u0 = local @ normal, local @ tangent
    ds, du = directions[:, :2] @ normal, directions[:, :2] @ tangent
    faces = np.asarray(portal.faces)
    near, far = faces[np.where(ds > 0, 0, 1)], faces[np.where(ds > 0, 1, 0)]
    crosses = np.abs(ds) > 1e-10
    denom = np.where(crosses, ds, 1.0)
    t_near, t_far = (near[:, 0] - s0) / denom, (far[:, 0] - s0) / denom
    transit = t_near < clip_start
    t_face = np.where(transit, t_far, t_near)
    face = np.where(transit[:, None], far, near)
    u_face = u0 + t_face * du
    z_face = origin[2] + t_face * directions[:, 2]
    valid = (
        crosses & (t_face >= clip_start) & (t_face <= clip_end)
        & (u_face > face[:, 1]) & (u_face < face[:, 2])
        & (z_face > face[:, 3]) & (z_face < face[:, 4])
    )
    # When the entry is clipped off, expose the exit only to rays whose first
    # visible point is in the throat; do not make a hole in nearby solid wall.
    frac = np.clip((clip_start - t_near) / (t_far - t_near), 0, 1)[:, None]
    aperture_at_clip = (1 - frac) * near[:, 1:] + frac * far[:, 1:]
    u_clip = u0 + clip_start * du
    z_clip = origin[2] + clip_start * directions[:, 2]
    in_throat = (
        (u_clip > aperture_at_clip[:, 0]) & (u_clip < aperture_at_clip[:, 1])
        & (z_clip > aperture_at_clip[:, 2]) & (z_clip < aperture_at_clip[:, 3])
    )
    return np.where(valid & (~transit | in_throat), t_face, np.nan)


def doorway_pixel_bounds(corners, world_to_clip, width, height):
    """Conservative half-open pixel bounds of the two frustum-clipped faces."""
    hom = np.concatenate((corners, np.ones((*corners.shape[:2], 1))), axis=-1)
    visible = []
    for polygon in hom @ np.asarray(world_to_clip).T:
        points = list(polygon)
        for axis in range(3):
            for sign in (-1, 1):
                if not points:
                    break
                clipped = []
                prev = points[-1]
                prev_d = prev[3] + sign * prev[axis]
                for cur in points:
                    cur_d = cur[3] + sign * cur[axis]
                    if (prev_d >= 0) != (cur_d >= 0):
                        clipped.append(prev + (cur - prev) * (prev_d / (prev_d - cur_d)))
                    if cur_d >= 0:
                        clipped.append(cur)
                    prev, prev_d = cur, cur_d
                points = clipped
        visible.extend(p[:2] / p[3] for p in points if p[3] > 0)
    if not visible:
        return None
    pixels = (np.asarray(visible) * [1, -1] + 1) * [width / 2, height / 2]
    lo = np.maximum(0, np.floor(pixels.min(axis=0)).astype(int))
    hi = np.minimum([width, height], np.ceil(pixels.max(axis=0)).astype(int))
    return int(lo[0]), int(lo[1]), int(hi[0]), int(hi[1])


def room_records_from_rooms(rooms) -> list[dict]:
    """Serialize stable room bounds used by camera and actor planning."""
    import procfunc as pf

    records: list[dict] = []
    selected = {int(room.room_index) for room in rooms}
    for visit_index, room in enumerate(rooms):
        lo, hi = pf.ops.attr.bbox_min_max(room.floor, global_coords=True)
        room_id = int(room.room_index)
        records.append(
            {
                "id": room_id,
                "visit_index": int(visit_index),
                "bounds_xy": [
                    [float(lo[0]), float(lo[1])],
                    [float(hi[0]), float(hi[1])],
                ],
                "center": [
                    0.5 * (float(lo[0]) + float(hi[0])),
                    0.5 * (float(lo[1]) + float(hi[1])),
                    float(lo[2]),
                ],
                "neighbors": sorted(
                    int(i)
                    for i in set((room.neighbors or {}).values())
                    if int(i) in selected
                ),
            }
        )
    return records


def snap_doorway_normal(
    cx: float,
    cy: float,
    room_a_bounds: tuple[tuple[float, float], tuple[float, float]] | None,
    room_b_bounds: tuple[tuple[float, float], tuple[float, float]] | None,
    room_a_center: tuple[float, float],
    room_b_center: tuple[float, float],
) -> tuple[float, float]:
    """Return axis-aligned doorway normal flush with the shared Inf2 wall.

    Uses the doorway center's proximity to room X vs Y boundary edges rather
    than room-center deltas alone (which can be rotated 90 deg for L-shaped or
    nested rooms).
    """
    dx = float(room_b_center[0]) - float(room_a_center[0])
    dy = float(room_b_center[1]) - float(room_a_center[1])

    def _edge_axis(bounds) -> str | None:
        if bounds is None:
            return None
        (lx, ly), (hx, hy) = bounds
        dist_x = min(abs(float(cx) - float(lx)), abs(float(cx) - float(hx)))
        dist_y = min(abs(float(cy) - float(ly)), abs(float(cy) - float(hy)))
        if dist_x < dist_y - 0.05:
            return "x"
        if dist_y < dist_x - 0.05:
            return "y"
        return None

    axis = _edge_axis(room_a_bounds) or _edge_axis(room_b_bounds)
    if axis == "x":
        return (1.0 if dx >= 0.0 else -1.0), 0.0
    if axis == "y":
        return 0.0, (1.0 if dy >= 0.0 else -1.0)
    if abs(dx) >= abs(dy):
        return (1.0 if dx >= 0.0 else -1.0), 0.0
    return 0.0, (1.0 if dy >= 0.0 else -1.0)


def clamp_portal_to_shared_wall(
    portal: dict,
    rooms_by_id: dict[int, dict] | None,
    *,
    edge_margin_m: float = 0.02,
    max_wall_height_m: float = 2.70,
    only_if_exceeds_by_m: float = 0.15,
) -> dict:
    """Soft-clamp portal width if it clearly overruns the shared wall segment.

    Only shrinks width when it exceeds the shared tangent span by
    ``only_if_exceeds_by_m`` (avoids undoing modest enlarge). Height is left
    alone (floor-AABB height shrink was too aggressive).
    """
    out = dict(portal)
    if not rooms_by_id:
        return out
    try:
        ra = rooms_by_id.get(int(out.get("a", -1)))
        rb = rooms_by_id.get(int(out.get("b", -1)))
    except Exception:
        return out
    if ra is None or rb is None:
        return out
    ab = ra.get("bounds_xy")
    bb = rb.get("bounds_xy")
    if not ab or not bb:
        return out

    cx, cy = float(out["center"][0]), float(out["center"][1])
    nx, ny = float(out["normal"][0]), float(out["normal"][1])
    nlen = math.hypot(nx, ny) or 1.0
    nx, ny = nx / nlen, ny / nlen
    margin = max(0.0, float(edge_margin_m))

    (ax0, ay0), (ax1, ay1) = ab
    (bx0, by0), (bx1, by1) = bb
    if abs(nx) >= abs(ny):
        y0 = max(float(ay0), float(by0)) + margin
        y1 = min(float(ay1), float(by1)) - margin
        half_max = max(0.0, min(abs(cy - y0), abs(cy - y1)))
    else:
        x0 = max(float(ax0), float(bx0)) + margin
        x1 = min(float(ax1), float(bx1)) - margin
        half_max = max(0.0, min(abs(cx - x0), abs(cx - x1)))

    max_w = 2.0 * half_max
    cur_w = float(out.get("width") or 0.95)
    # Only clamp when clearly past the wall ends (keeps +25% enlarge intact).
    if half_max > 0.25 and cur_w > max_w + float(only_if_exceeds_by_m):
        out["width"] = float(max_w)
    return out


def camera_facing_portal_face(
    portal: dict,
    cam_pos: np.ndarray,
    *,
    half_t: float | None = None,
    pullback_m: float = 0.03,
) -> dict:
    """Return a copy of ``portal`` snapped toward the camera-facing wall face.

    Offset from midplane toward the camera by ``half_t - pullback_m`` so the
    plane sits slightly *into* the wall (not floating in the room). ``half_t``
    defaults to ``portal['wall_half_t']`` or 0.08 m.
    """
    out = dict(portal)
    center = np.asarray(out["center"], dtype=np.float64)
    normal = np.asarray(out["normal"], dtype=np.float64)
    nlen = float(np.linalg.norm(normal[:2])) or 1.0
    n = np.array([float(normal[0]) / nlen, float(normal[1]) / nlen, 0.0], dtype=np.float64)
    ht = float(half_t) if half_t is not None else float(out.get("wall_half_t") or 0.08)
    ht = float(min(0.16, max(0.04, ht)))
    pull = float(max(0.0, min(ht - 0.015, pullback_m)))
    offset = max(0.015, ht - pull)
    cam = np.asarray(cam_pos, dtype=np.float64).reshape(3)
    # Offset from midplane toward the camera, then pull slightly into the wall.
    side = -1.0 if float(np.dot(n, center - cam)) > 0.0 else 1.0
    out["center"] = (center + side * offset * n).tolist()
    out["wall_half_t"] = ht
    out["face_side"] = float(side)
    out["face_offset_m"] = float(offset)
    return out


def snap_portal_face_from_cam_ray(
    portal: dict,
    cam_pos: np.ndarray,
    *,
    hit_xyz: np.ndarray | None,
    pullback_m: float = 0.03,
    half_t: float | None = None,
) -> dict:
    """Place portal on the visible wall using a camera→opening ray hit when valid.

    ``hit_xyz`` should be the first scene hit along cam→midplane-center. If that
    hit lies near the portal wall slab, use it (pulled slightly into the wall
    along the normal). Otherwise fall back to ``camera_facing_portal_face``.
    """
    mid = np.asarray(portal["center"], dtype=np.float64)
    normal = np.asarray(portal["normal"], dtype=np.float64)
    nlen = float(np.linalg.norm(normal[:2])) or 1.0
    n = np.array([float(normal[0]) / nlen, float(normal[1]) / nlen, 0.0], dtype=np.float64)
    ht = float(half_t) if half_t is not None else float(portal.get("wall_half_t") or 0.08)
    ht = float(min(0.16, max(0.04, ht)))
    cam = np.asarray(cam_pos, dtype=np.float64).reshape(3)
    side = -1.0 if float(np.dot(n, mid - cam)) > 0.0 else 1.0

    if hit_xyz is not None:
        hit = np.asarray(hit_xyz, dtype=np.float64).reshape(3)
        # Signed distance of hit from midplane along normal.
        s = float(np.dot(hit - mid, n))
        # Accept hits on the camera-facing half of the wall slab (with slack).
        if abs(s) <= ht + 0.06 and s * side >= -0.02:
            pull = float(max(0.0, min(0.05, pullback_m)))
            # Pull from the hit toward midplane (into the wall).
            face_c = hit - side * pull * n
            out = dict(portal)
            out["center"] = face_c.tolist()
            out["wall_half_t"] = ht
            out["face_side"] = float(side)
            out["face_offset_m"] = float(abs(np.dot(face_c - mid, n)))
            out["snap_mode"] = "cam_ray_hit"
            return out

    out = camera_facing_portal_face(portal, cam, half_t=ht, pullback_m=pullback_m)
    out["snap_mode"] = "half_t_pullback"
    return out


def portal_opening_line_of_sight(
    portal: dict,
    cam_pos: np.ndarray,
    *,
    first_hit_dist: float | None,
    half_t: float | None = None,
    slack_m: float = 0.10,
    min_facing: float = 0.12,
) -> bool:
    """True if the camera can see through the opening (not just the adjacent wall).

    Requires a minimum facing angle and that nothing solid blocks the ray to the
    portal midplane before the near-face depth.
    """
    mid = np.asarray(portal["center"], dtype=np.float64)
    cam = np.asarray(cam_pos, dtype=np.float64).reshape(3)
    normal = np.asarray(portal["normal"], dtype=np.float64)
    nlen = float(np.linalg.norm(normal[:2])) or 1.0
    n = np.array([float(normal[0]) / nlen, float(normal[1]) / nlen, 0.0], dtype=np.float64)
    to_mid = mid - cam
    dist = float(np.linalg.norm(to_mid))
    if dist < 0.15 or dist > 25.0:
        return False
    # Facing: camera should not be looking edge-on along the wall.
    facing = abs(float(np.dot(to_mid / dist, n)))
    if facing < float(min_facing):
        return False
    ht = float(half_t) if half_t is not None else float(portal.get("wall_half_t") or 0.08)
    # Allow hits at/after the near face; block if solid is clearly in front of the opening.
    near_face_dist = max(0.05, dist - ht - float(slack_m))
    if first_hit_dist is not None and float(first_hit_dist) < near_face_dist:
        return False
    return True


def portals_from_rooms(rooms, *, mid_z: float | None = None, width: float = 0.95, height: float = 2.05) -> list[dict]:
    """Build unique room-room doorway records from Inf2 HouseRoomResult-like objects."""
    by_idx = {int(r.room_index): r for r in rooms}
    out: list[dict] = []
    seen: set[tuple[int, int]] = set()
    for room in rooms:
        # Room floor bbox for floor_z and wall-normal snapping.
        room_a_bounds = None
        try:
            import procfunc as pf

            lo, hi = pf.ops.attr.bbox_min_max(room.floor, global_coords=True)
            room_a_bounds = ((float(lo[0]), float(lo[1])), (float(hi[0]), float(hi[1])))
            rcx = 0.5 * (float(lo[0]) + float(hi[0]))
            rcy = 0.5 * (float(lo[1]) + float(hi[1]))
            floor_z = float(lo[2])
        except Exception:
            rcx = rcy = 0.0
            floor_z = 0.0
        for wall, ni in (room.neighbors or {}).items():
            a, b = int(room.room_index), int(ni)
            key = (min(a, b), max(a, b))
            if key in seen or b not in by_idx:
                continue
            seen.add(key)
            centers = getattr(room, "doorway_centers", None) or {}
            if wall not in centers:
                continue
            cx, cy = centers[wall]
            cx, cy = float(cx), float(cy)
            nb = by_idx[b]
            room_b_bounds = None
            try:
                import procfunc as pf

                nlo, nhi = pf.ops.attr.bbox_min_max(nb.floor, global_coords=True)
                room_b_bounds = ((float(nlo[0]), float(nlo[1])), (float(nhi[0]), float(nhi[1])))
                ncx = 0.5 * (float(nlo[0]) + float(nhi[0]))
                ncy = 0.5 * (float(nlo[1]) + float(nhi[1]))
                nfloor_z = float(nlo[2])
            except Exception:
                ncx, ncy = cx + 1.0, cy
                nfloor_z = floor_z
            nx, ny = snap_doorway_normal(
                cx,
                cy,
                room_a_bounds,
                room_b_bounds,
                (rcx, rcy),
                (ncx, ncy),
            )
            cz = float(mid_z) if mid_z is not None else float(min(floor_z, nfloor_z) + 0.5 * float(height))
            pid = len(out)
            out.append(
                {
                    "id": f"{key[0]}-{key[1]}",
                    "a": key[0],
                    "b": key[1],
                    "center": [cx, cy, cz],
                    "normal": [nx, ny, 0.0],
                    "width": float(width),
                    "height": float(height),
                    "pass_index": int(DOORWAY_PASS_INDEX_BASE + pid),
                    "proxy_name": f"LB_doorway_{pid}",
                    "kind": "door",
                }
            )
    return out


def write_doorways_json(
    path: Path,
    portals: list[dict],
    *,
    allowed_rooms: list[int] | None = None,
    rooms: list[dict] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "lbmca_house_tour_layout_v2",
        "allowed_rooms": list(allowed_rooms or []),
        "rooms": list(rooms or []),
        "doorways": portals,
    }
    path.write_text(json.dumps(payload, indent=2))


def inject_doorway_proxies(portals: list[dict]) -> int:
    """Create invisible camera-hidden planes stamped with pass_index for IndexOB."""
    import bpy
    from mathutils import Vector

    n = 0
    for p in portals:
        name = str(p.get("proxy_name") or f"LB_doorway_{n}")
        if name in bpy.data.objects:
            continue
        mesh = bpy.data.meshes.new(name + "_mesh")
        # Unit plane in XY; scale to width x height, then rotate to face normal.
        w = float(p.get("width") or 1.0)
        h = float(p.get("height") or 2.1)
        verts = [
            (-0.5 * w, 0.0, -0.5 * h),
            (0.5 * w, 0.0, -0.5 * h),
            (0.5 * w, 0.0, 0.5 * h),
            (-0.5 * w, 0.0, 0.5 * h),
        ]
        mesh.from_pydata(verts, [], [(0, 1, 2, 3)])
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        cx, cy, cz = [float(v) for v in p["center"]]
        obj.location = (cx, cy, cz)
        nx, ny, _nz = [float(v) for v in p["normal"]]
        # Align local +Y with normal in XY.
        yaw = math.atan2(nx, -ny) if abs(nx) + abs(ny) > 1e-8 else 0.0
        obj.rotation_euler = (0.0, 0.0, yaw)
        obj.pass_index = int(p.get("pass_index") or DOORWAY_PASS_INDEX_BASE)
        # Hide from beauty; keep for index passes when supported.
        obj.hide_render = False
        obj.visible_camera = False
        obj.visible_shadow = False
        obj.visible_diffuse = False
        obj.visible_glossy = False
        obj.visible_transmission = False
        obj.visible_volume_scatter = False
        n += 1
    return n


def _project_point(K: np.ndarray, c2w: np.ndarray, xyz: np.ndarray) -> tuple[float, float, float] | None:
    """Project world point with OpenCV-style c2w (x right, y down, z forward) or Blender cam.

    Accepts 4x4 camera-to-world. Returns (u, v, depth) or None if behind camera.
    """
    c2w = np.asarray(c2w, dtype=np.float64)
    w2c = np.linalg.inv(c2w)
    x = np.asarray(xyz, dtype=np.float64).reshape(4)
    if x.shape[0] == 3:
        x = np.array([x[0], x[1], x[2], 1.0], dtype=np.float64)
    cam = w2c @ x
    # Blender camera looks down -Z; OpenCV looks +Z. Detect via convention flag in caller.
    return float(cam[0]), float(cam[1]), float(cam[2])


def _infer_blender_cam(c2w: np.ndarray) -> bool:
    """Heuristic: OpenCV c2w has camera Y ≈ world-down; Blender has Y ≈ world-up."""
    y_axis = np.asarray(c2w, dtype=np.float64)[:3, 1]
    # More negative world-Z on Y → OpenCV (Y down).
    return float(y_axis[2]) > 0.0


def _clip_polygon_near_plane(
    pts_cam: list[np.ndarray],
    *,
    near: float = 0.05,
    blender_cam: bool = True,
) -> list[np.ndarray]:
    """Sutherland-Hodgman clip a 3D camera-space polygon against the near plane."""
    if not pts_cam:
        return []

    def _inside(p: np.ndarray) -> bool:
        return float(p[2]) <= -near if blender_cam else float(p[2]) >= near

    def _intersect(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        z_target = -near if blender_cam else near
        dz = float(b[2] - a[2])
        t = 0.0 if abs(dz) < 1e-12 else (z_target - float(a[2])) / dz
        t = max(0.0, min(1.0, t))
        return a + t * (b - a)

    out: list[np.ndarray] = []
    n = len(pts_cam)
    for i in range(n):
        cur = pts_cam[i]
        nxt = pts_cam[(i + 1) % n]
        cur_in = _inside(cur)
        nxt_in = _inside(nxt)
        if cur_in:
            out.append(cur)
            if not nxt_in:
                out.append(_intersect(cur, nxt))
        elif nxt_in:
            out.append(_intersect(cur, nxt))
    return out


def project_doorway_quad(
    portal: dict,
    *,
    c2w: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
    blender_cam: bool | None = None,
    min_depth: float = 0.05,
    max_depth: float = 14.0,
) -> list[tuple[float, float]] | None:
    """Return clipped 2D pixel polygon for a doorway quad, or None if not in frame."""
    center = np.asarray(portal["center"], dtype=np.float64)
    normal = np.asarray(portal["normal"], dtype=np.float64)
    nlen = float(np.linalg.norm(normal)) or 1.0
    normal = normal / nlen
    w = float(portal.get("width") or 0.95)
    h = float(portal.get("height") or 2.05)
    # Tangent in XY perpendicular to normal.
    tx, ty = -float(normal[1]), float(normal[0])
    tlen = math.hypot(tx, ty) or 1.0
    tx, ty = tx / tlen, ty / tlen
    corners = []
    for s in (-0.5, 0.5):
        for vz in (-0.5, 0.5):
            p = center + np.array([s * w * tx, s * w * ty, vz * h], dtype=np.float64)
            corners.append(p)
    # Reorder to polygon: bl, br, tr, tl
    bl, br, tl, tr = corners[0], corners[1], corners[2], corners[3]
    ordered = [bl, br, tr, tl]

    c2w = np.asarray(c2w, dtype=np.float64)
    if blender_cam is None:
        blender_cam = _infer_blender_cam(c2w)
    forward = -c2w[:3, 2] if blender_cam else c2w[:3, 2]
    cam_pos = c2w[:3, 3]
    to_door = center - cam_pos
    dist = float(np.linalg.norm(to_door))
    if dist < 1e-6 or dist > max_depth + max(w, h):
        return None
    # Keep near-edge-on views: OBB ray tests still resolve the opening.
    _ = forward  # retained for API/clarity; no edge-on reject

    w2c = np.linalg.inv(c2w)
    pts_cam = []
    for p in ordered:
        cam = w2c @ np.array([p[0], p[1], p[2], 1.0], dtype=np.float64)
        pts_cam.append(cam[:3])

    clipped = _clip_polygon_near_plane(pts_cam, near=max(0.05, float(min_depth)), blender_cam=blender_cam)
    if len(clipped) < 3:
        return None

    pix: list[tuple[float, float]] = []
    depths: list[float] = []
    for cam in clipped:
        x, y, z = float(cam[0]), float(cam[1]), float(cam[2])
        if blender_cam:
            d = -z
            u = fx * (x / d) + cx
            v = fy * (-y / d) + cy
        else:
            d = z
            u = fx * (x / d) + cx
            v = fy * (y / d) + cy
        depths.append(d)
        pix.append((u, v))

    if float(min(depths)) > max_depth:
        return None
    us = [p[0] for p in pix]
    vs = [p[1] for p in pix]
    if max(us) < 0.0 or min(us) > float(width - 1) or max(vs) < 0.0 or min(vs) > float(height - 1):
        return None
    return pix


def _convex_hull_2d(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Andrew's monotone chain convex hull. Returns CCW hull without repeating first point."""
    pts = sorted({(float(x), float(y)) for x, y in points})
    if len(pts) <= 2:
        return pts

    def cross(o, a, b) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def project_doorway_slab_hull(
    portal: dict,
    *,
    c2w: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
    blender_cam: bool | None = None,
    min_depth: float = 0.05,
    max_depth: float = 14.0,
    thickness: float = 0.30,
) -> list[tuple[float, float]] | None:
    """Screen convex hull of both portal faces at ±thickness/2 along the normal.

    Covers parallax of the thick OBB better than a zero-thickness mid-plane quad.
    Falls back to ``project_doorway_quad`` if the hull cannot be formed.
    """
    center = np.asarray(portal["center"], dtype=np.float64)
    normal = np.asarray(portal["normal"], dtype=np.float64)
    nlen = float(np.linalg.norm(normal)) or 1.0
    normal = normal / nlen
    half_t = 0.5 * float(thickness)
    pix_all: list[tuple[float, float]] = []
    for sign in (-1.0, 1.0):
        face = dict(portal)
        face["center"] = (center + sign * half_t * normal).tolist()
        poly = project_doorway_quad(
            face,
            c2w=c2w,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            width=width,
            height=height,
            blender_cam=blender_cam,
            min_depth=min_depth,
            max_depth=max_depth,
        )
        if poly:
            pix_all.extend(poly)
    if len(pix_all) < 3:
        return project_doorway_quad(
            portal,
            c2w=c2w,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            width=width,
            height=height,
            blender_cam=blender_cam,
            min_depth=min_depth,
            max_depth=max_depth,
        )
    hull = _convex_hull_2d(pix_all)
    if len(hull) < 3:
        return project_doorway_quad(
            portal,
            c2w=c2w,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            width=width,
            height=height,
            blender_cam=blender_cam,
            min_depth=min_depth,
            max_depth=max_depth,
        )
    us = [p[0] for p in hull]
    vs = [p[1] for p in hull]
    if max(us) < 0.0 or min(us) > float(width - 1) or max(vs) < 0.0 or min(vs) > float(height - 1):
        return None
    return hull


def _load_camera_arrays(camera_npz: Path) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Load (T_or_c2w [N,4,4], K [N,3,3] or [3,3]) from Inf2/packed camera.npz."""
    cam = np.load(camera_npz, allow_pickle=True)
    mats = None
    for key in ("T", "matrix", "c2w", "cam2world", "w2c"):
        if key in cam.files:
            mats = np.asarray(cam[key], dtype=np.float64)
            if key == "w2c":
                if mats.ndim == 2:
                    mats = np.linalg.inv(mats)[None, ...]
                else:
                    mats = np.linalg.inv(mats)
            break
    K = None
    if "K" in cam.files:
        K = np.asarray(cam["K"], dtype=np.float64)
    return mats, K


def rasterize_polygon(mask: np.ndarray, poly: list[tuple[float, float]], value: int = 255) -> None:
    """Fill convex polygon into uint8 mask (scanline)."""
    h, w = mask.shape[:2]
    if len(poly) < 3:
        return
    pts = np.asarray(poly, dtype=np.float64)
    ymin = max(0, int(math.floor(pts[:, 1].min())))
    ymax = min(h - 1, int(math.ceil(pts[:, 1].max())))
    for y in range(ymin, ymax + 1):
        xs = []
        for i in range(len(pts)):
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % len(pts)]
            if (y0 <= y < y1) or (y1 <= y < y0):
                t = (y - y0) / (y1 - y0 + 1e-12)
                xs.append(x0 + t * (x1 - x0))
        if len(xs) < 2:
            continue
        xs.sort()
        for i in range(0, len(xs) - 1, 2):
            x_a = max(0, int(math.floor(xs[i])))
            x_b = min(w - 1, int(math.ceil(xs[i + 1])))
            if x_b >= x_a:
                mask[y, x_a : x_b + 1] = value


def doorway_frame(portal: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (center, tangent, up, normal, half_extents) for an oriented doorway slab."""
    center = np.asarray(portal["center"], dtype=np.float64)
    normal = np.asarray(portal["normal"], dtype=np.float64)
    nlen = float(np.linalg.norm(normal)) or 1.0
    normal = normal / nlen
    tx, ty = -float(normal[1]), float(normal[0])
    tlen = math.hypot(tx, ty) or 1.0
    tangent = np.array([tx / tlen, ty / tlen, 0.0], dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    half = np.array(
        [
            0.5 * float(portal.get("width") or 0.95),
            0.5 * float(portal.get("height") or 2.05),
            0.15,  # default ±0.15m along portal normal; overridden by thickness args
        ],
        dtype=np.float64,
    )
    return center, tangent, up, normal, half


def doorway_slab_bounds(portal: dict, *, thickness: float = 0.30) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned world AABB around the oriented doorway slab (debug/fallback)."""
    center, tangent, up, normal, half = doorway_frame(portal)
    half_t = 0.5 * float(thickness)
    corners = []
    for s in (-1.0, 1.0):
        for vz in (-1.0, 1.0):
            for st in (-1.0, 1.0):
                corners.append(center + s * half[0] * tangent + vz * half[1] * up + st * half_t * normal)
    arr = np.asarray(corners, dtype=np.float64)
    return arr.min(axis=0), arr.max(axis=0)


def ray_aabb_t(
    origin: np.ndarray,
    direction: np.ndarray,
    aabb_min: np.ndarray,
    aabb_max: np.ndarray,
) -> float | None:
    """Nearest positive ray-AABB intersection distance, or None."""
    tmin = -1e30
    tmax = 1e30
    for i in range(3):
        o = float(origin[i])
        d = float(direction[i])
        lo = float(aabb_min[i])
        hi = float(aabb_max[i])
        if abs(d) < 1e-12:
            if o < lo or o > hi:
                return None
            continue
        inv = 1.0 / d
        t1 = (lo - o) * inv
        t2 = (hi - o) * inv
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return None
    if tmax < 0.05:
        return None
    hit = tmin if tmin > 0.05 else tmax
    return float(hit) if hit > 0.05 else None


def ray_obb_doorway_t(
    origin: np.ndarray,
    direction: np.ndarray,
    portal: dict,
    *,
    thickness: float = 0.30,
) -> float | None:
    """Nearest positive ray hit against an oriented doorway rectangle extruded ±thickness/2."""
    center, tangent, up, normal, _half = doorway_frame(portal)
    half = np.array(
        [
            0.5 * float(portal.get("width") or 0.95),
            0.5 * float(portal.get("height") or 2.05),
            0.5 * float(thickness),
        ],
        dtype=np.float64,
    )
    # Transform ray into OBB local frame (axes = tangent, up, normal).
    axes = np.stack([tangent, up, normal], axis=0)  # 3x3
    o_local = axes @ (np.asarray(origin, dtype=np.float64) - center)
    d_local = axes @ np.asarray(direction, dtype=np.float64)
    return ray_aabb_t(o_local, d_local, -half, half)


def doorway_fallback_screen_poly(
    portal: dict,
    *,
    c2w: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
    blender_cam: bool = True,
    min_depth: float = 0.25,
    max_depth: float = 25.0,
    pad_px: float = 28.0,
) -> list[tuple[float, float]] | None:
    """Small screen bbox around projected doorway center/corners when clipped poly is empty."""
    c2w = np.asarray(c2w, dtype=np.float64)
    w2c = np.linalg.inv(c2w)
    center = np.asarray(portal["center"], dtype=np.float64)
    cam_c = w2c @ np.array([center[0], center[1], center[2], 1.0], dtype=np.float64)
    if blender_cam:
        d = -float(cam_c[2])
    else:
        d = float(cam_c[2])
    if d < float(min_depth) or d > float(max_depth):
        return None
    if blender_cam:
        u0 = fx * (float(cam_c[0]) / d) + cx
        v0 = fy * (-float(cam_c[1]) / d) + cy
    else:
        u0 = fx * (float(cam_c[0]) / d) + cx
        v0 = fy * (float(cam_c[1]) / d) + cy
    if u0 < -pad_px or u0 > width - 1 + pad_px or v0 < -pad_px or v0 > height - 1 + pad_px:
        return None
    # Project corners for a tighter bbox when available.
    us = [u0]
    vs = [v0]
    normal = np.asarray(portal["normal"], dtype=np.float64)
    nlen = float(np.linalg.norm(normal)) or 1.0
    normal = normal / nlen
    tx, ty = -float(normal[1]), float(normal[0])
    tlen = math.hypot(tx, ty) or 1.0
    tx, ty = tx / tlen, ty / tlen
    ww = float(portal.get("width") or 0.95)
    hh = float(portal.get("height") or 2.05)
    for s in (-0.5, 0.5):
        for vz in (-0.5, 0.5):
            p = center + np.array([s * ww * tx, s * ww * ty, vz * hh], dtype=np.float64)
            cam = w2c @ np.array([p[0], p[1], p[2], 1.0], dtype=np.float64)
            if blender_cam:
                dd = -float(cam[2])
            else:
                dd = float(cam[2])
            if dd < 0.05:
                continue
            if blender_cam:
                us.append(fx * (float(cam[0]) / dd) + cx)
                vs.append(fy * (-float(cam[1]) / dd) + cy)
            else:
                us.append(fx * (float(cam[0]) / dd) + cx)
                vs.append(fy * (float(cam[1]) / dd) + cy)
    u_lo = max(0.0, min(us) - pad_px)
    u_hi = min(float(width - 1), max(us) + pad_px)
    v_lo = max(0.0, min(vs) - pad_px)
    v_hi = min(float(height - 1), max(vs) + pad_px)
    if u_hi <= u_lo or v_hi <= v_lo:
        return None
    return [(u_lo, v_lo), (u_hi, v_lo), (u_hi, v_hi), (u_lo, v_hi)]


def apply_temporal_hysteresis(masks_thw: np.ndarray, *, min_neighbor_px: int = 8) -> np.ndarray:
    """Fill single-frame flicker via neighbor consensus without growing onto new actors.

    For empty/sparse frame t, if both neighbors have doorway pixels, OR the
    neighbor AND consensus into t. This restores dropouts without inventing
    geometry that neither neighbor agrees on.
    """
    arr = (np.asarray(masks_thw) > 0).astype(np.uint8)
    if arr.ndim != 3 or arr.shape[0] < 3:
        return arr
    out = arr.copy()
    t_count = int(arr.shape[0])
    for t in range(1, t_count - 1):
        cur = out[t]
        n_cur = int(np.count_nonzero(cur))
        prev = arr[t - 1]
        nxt = arr[t + 1]
        n_prev = int(np.count_nonzero(prev))
        n_nxt = int(np.count_nonzero(nxt))
        if n_prev < int(min_neighbor_px) or n_nxt < int(min_neighbor_px):
            continue
        consensus = (prev > 0) & (nxt > 0)
        if not np.any(consensus):
            continue
        # Sparse/empty: fill with neighbor AND; if empty, OR consensus region.
        if n_cur == 0:
            out[t] = np.maximum(out[t], consensus.astype(np.uint8))
        elif n_cur < max(int(min_neighbor_px), int(0.35 * min(n_prev, n_nxt))):
            out[t] = np.maximum(out[t], consensus.astype(np.uint8))
    return out


def dilate_mask(mask: np.ndarray, px: int = 2) -> np.ndarray:
    """Binary dilate a 2D uint8 mask by ``px`` pixels (square kernel)."""
    if px <= 0:
        return mask
    h, w = mask.shape[:2]
    src = (mask > 0).astype(np.uint8)
    out = src.copy()
    for dy in range(-px, px + 1):
        for dx in range(-px, px + 1):
            if dx == 0 and dy == 0:
                continue
            y0 = max(0, dy)
            y1 = min(h, h + dy)
            x0 = max(0, dx)
            x1 = min(w, w + dx)
            sy0 = max(0, -dy)
            sy1 = sy0 + (y1 - y0)
            sx0 = max(0, -dx)
            sx1 = sx0 + (x1 - x0)
            out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], src[sy0:sy1, sx0:sx1])
    return out


def _portal_far_side_ok(
    portal: dict,
    cam_pos: np.ndarray,
    probe_xyz: np.ndarray,
    *,
    wall_half_t: float,
    rooms: list[dict] | None = None,
    cam_room_id: int | None = None,
) -> bool:
    """True if probe is past wall thickness on the opposite side of the portal from the camera."""
    mid = np.asarray(portal["center"], dtype=np.float64)
    normal = np.asarray(portal["normal"], dtype=np.float64)
    nlen = float(np.linalg.norm(normal[:2])) or 1.0
    n = np.array([float(normal[0]) / nlen, float(normal[1]) / nlen, 0.0], dtype=np.float64)
    cam = np.asarray(cam_pos, dtype=np.float64).reshape(3)
    probe = np.asarray(probe_xyz, dtype=np.float64).reshape(3)
    s_cam = float(np.dot(cam - mid, n))
    s_probe = float(np.dot(probe - mid, n))
    ht = max(0.04, float(wall_half_t))
    # Must cross the midplane and clear ~half-wall into the far room.
    # Use 0.5*ht (not full ht): probe at t0+2*ht lands near the far face (~ht
    # past midplane), and float error would reject abs(s_probe) < ht.
    if s_cam * s_probe >= 0.0:
        return False
    if abs(s_probe) < 0.5 * ht:
        return False
    if rooms is not None:
        from lbmca.synth.house_tour_layout import assign_room_id

        a = portal.get("a")
        b = portal.get("b")
        allowed = {int(x) for x in (a, b) if x is not None}
        rooms_by_id = {int(r["id"]): r for r in rooms if r.get("id") is not None}

        def _side_of_room(rid: int) -> float:
            rc = rooms_by_id.get(int(rid), {}).get("center") or mid
            return float(np.dot(np.asarray(rc, dtype=np.float64).reshape(3) - mid, n))

        # Prefer portal endpoint whose center lies on the probe side (handles nested
        # Inf2 AABBs where assign_room_id(probe) can still return the near room).
        far_by_side = None
        for rid in allowed:
            if _side_of_room(rid) * s_probe > 0.0:
                far_by_side = int(rid)
                break
        if far_by_side is not None:
            if cam_room_id is not None and int(far_by_side) == int(cam_room_id):
                return False
            return True

        rid = assign_room_id(float(probe[0]), float(probe[1]), rooms)
        if rid is None:
            # Outside all AABBs but still past the wall — accept geometric cross.
            return True
        if allowed and rid not in allowed:
            return False
        if cam_room_id is not None and int(rid) == int(cam_room_id):
            return False
    return True


def ray_enters_other_room(
    origin: np.ndarray,
    direction: np.ndarray,
    portal: dict,
    *,
    wall_half_t: float | None = None,
    ray_first_hit_dist=None,
    rooms: list[dict] | None = None,
    cam_room_id: int | None = None,
    depth_eps: float = 0.02,
    probe_wall_mult: float = 2.0,
) -> bool:
    """Criterion: ray hits portal slab, clear to opening, probe past wall into other room."""
    ht = float(wall_half_t) if wall_half_t is not None else float(portal.get("wall_half_t") or 0.10)
    ht = float(min(0.20, max(0.04, ht)))
    slab_t = 2.0 * ht
    t0 = ray_obb_doorway_t(origin, direction, portal, thickness=slab_t)
    if t0 is None or float(t0) < 0.15:
        return False
    # t0 is near-face of the portal slab; +2*ht reaches ~far face. Tiny margin
    # keeps the probe clearly past wall half-thickness under float error.
    probe_t = float(t0) + float(probe_wall_mult) * ht + 1e-3
    origin = np.asarray(origin, dtype=np.float64).reshape(3)
    direction = np.asarray(direction, dtype=np.float64).reshape(3)
    dlen = float(np.linalg.norm(direction)) or 1.0
    direction = direction / dlen
    probe = origin + probe_t * direction
    if not _portal_far_side_ok(
        portal,
        origin,
        probe,
        wall_half_t=ht,
        rooms=rooms,
        cam_room_id=cam_room_id,
    ):
        return False
    # Occlusion last: scene.ray_cast is expensive; skip when geometry already rejects.
    if ray_first_hit_dist is not None:
        d_hit = ray_first_hit_dist(origin, direction, float(t0) + 0.05)
        if d_hit is not None and float(d_hit) < float(t0) - float(depth_eps):
            return False
    return True


def rasterize_room_entry_mask(
    mask: np.ndarray,
    portal: dict,
    poly: list[tuple[float, float]],
    *,
    c2w: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    blender_cam: bool = True,
    ray_first_hit_dist=None,
    rooms: list[dict] | None = None,
    cam_room_id: int | None = None,
    depth_eps: float = 0.02,
    stride: int = 2,
    value: int = 1,
    probe_wall_mult: float = 2.0,
    gate_dilate_px: int = 0,
) -> int:
    """Mask pixels whose rays enter another room through this doorway (portal-gated).

    Candidates come from the projected opening polygon. Acceptance uses
    ``ray_enters_other_room`` (portal slab hit + clear LOS + far probe past wall
    thickness). Stride>1 samples a grid then fills a stride×stride block; positives
    are refined at stride 1 in a 1-ring neighborhood for clean edges.
    """
    h, w = mask.shape[:2]
    if len(poly) < 3:
        return 0
    cand = np.zeros((h, w), dtype=np.uint8)
    rasterize_polygon(cand, poly, value=1)
    # Modest screen-space pad so oblique rays that still hit the OBB are tested.
    dilate_px = max(0, int(gate_dilate_px))
    if dilate_px > 0:
        cand = dilate_mask(cand, px=dilate_px)
    ys, xs = np.nonzero(cand)
    if len(ys) == 0:
        return 0

    c2w = np.asarray(c2w, dtype=np.float64)
    cam_pos = c2w[:3, 3]
    R = c2w[:3, :3]
    ht = float(portal.get("wall_half_t") or 0.10)
    step = max(1, int(stride))

    def _dir_at(xk: int, yk: int) -> np.ndarray:
        u = float(xk) + 0.5
        v = float(yk) + 0.5
        if blender_cam:
            dcam = np.array([(u - cx) / fx, -(v - cy) / fy, -1.0], dtype=np.float64)
        else:
            dcam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
        dw = dcam @ R.T
        nrm = float(np.linalg.norm(dw)) or 1.0
        return dw / nrm

    out = np.zeros((h, w), dtype=np.uint8)
    # Coarse pass.
    for k in range(len(xs)):
        yk, xk = int(ys[k]), int(xs[k])
        if step > 1 and ((yk % step) != 0 or (xk % step) != 0):
            continue
        direction = _dir_at(xk, yk)
        if ray_enters_other_room(
            cam_pos,
            direction,
            portal,
            wall_half_t=ht,
            ray_first_hit_dist=ray_first_hit_dist,
            rooms=rooms,
            cam_room_id=cam_room_id,
            depth_eps=depth_eps,
            probe_wall_mult=probe_wall_mult,
        ):
            if step == 1:
                out[yk, xk] = 1
            else:
                out[yk : min(h, yk + step), xk : min(w, xk + step)] = 1

    if step > 1:
        out = ((out > 0) & (cand > 0)).astype(np.uint8)
        # Refine edges: re-test candidates in a stride-ring around positives.
        refine = dilate_mask(out, px=max(1, step))
        refine = ((refine > 0) & (cand > 0) & (out == 0)).astype(np.uint8)
        rys, rxs = np.nonzero(refine)
        for k in range(len(rxs)):
            yk, xk = int(rys[k]), int(rxs[k])
            direction = _dir_at(xk, yk)
            if ray_enters_other_room(
                cam_pos,
                direction,
                portal,
                wall_half_t=ht,
                ray_first_hit_dist=ray_first_hit_dist,
                rooms=rooms,
                cam_room_id=cam_room_id,
                depth_eps=depth_eps,
                probe_wall_mult=probe_wall_mult,
            ):
                out[yk, xk] = 1

    written = 0
    vis = out > 0
    if np.any(vis):
        mask[vis] = value
        written = int(np.count_nonzero(vis))
    return written


def score_room_entry_agreement(
    mask: np.ndarray,
    portals: list[dict],
    *,
    c2w: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    blender_cam: bool = True,
    ray_first_hit_dist=None,
    rooms: list[dict] | None = None,
    cam_room_id: int | None = None,
    sample_stride: int = 8,
    probe_wall_mult: float = 2.0,
    depth_eps: float = 0.02,
) -> dict:
    """Estimate FN/FP rates vs room-entry criterion on a pixel grid sample."""
    h, w = mask.shape[:2]
    c2w = np.asarray(c2w, dtype=np.float64)
    cam_pos = c2w[:3, 3]
    R = c2w[:3, :3]
    step = max(1, int(sample_stride))
    tp = fp = fn = tn = 0

    def _dir_at(xk: int, yk: int) -> np.ndarray:
        u = float(xk) + 0.5
        v = float(yk) + 0.5
        if blender_cam:
            dcam = np.array([(u - cx) / fx, -(v - cy) / fy, -1.0], dtype=np.float64)
        else:
            dcam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
        dw = dcam @ R.T
        nrm = float(np.linalg.norm(dw)) or 1.0
        return dw / nrm

    for yk in range(0, h, step):
        for xk in range(0, w, step):
            direction = _dir_at(xk, yk)
            should = False
            for portal in portals:
                if ray_enters_other_room(
                    cam_pos,
                    direction,
                    portal,
                    wall_half_t=float(portal.get("wall_half_t") or 0.10),
                    ray_first_hit_dist=ray_first_hit_dist,
                    rooms=rooms,
                    cam_room_id=cam_room_id,
                    depth_eps=depth_eps,
                    probe_wall_mult=probe_wall_mult,
                ):
                    should = True
                    break
            got = bool(mask[yk, xk] > 0)
            if should and got:
                tp += 1
            elif should and not got:
                fn += 1
            elif (not should) and got:
                fp += 1
            else:
                tn += 1
    n = tp + fp + fn + tn
    pos = tp + fn
    neg = tn + fp
    return {
        "n_checked": int(n),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "fn_rate": float(fn / pos) if pos else 0.0,
        "fp_rate": float(fp / neg) if neg else 0.0,
        "precision": float(tp / (tp + fp)) if (tp + fp) else 1.0,
        "recall": float(tp / pos) if pos else 1.0,
    }


def rasterize_polygon_with_occlusion(
    mask: np.ndarray,
    portal: dict,
    poly: list[tuple[float, float]],
    *,
    c2w: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    blender_cam: bool = True,
    depth_map: np.ndarray | None = None,
    ray_blocked_fn=None,
    depth_eps: float = 0.08,
    stride: int = 1,
    value: int = 1,
    slab_thickness: float = 0.30,
    dilate_px: int = 0,
) -> int:
    """Fill visible doorway pixels into a 2D mask via frustum poly + camera rays.

    1. Rasterize the projected 2D doorway polygon (frustum gate already applied).
    2. For each candidate pixel, intersect the camera ray with an oriented
       doorway OBB slab; mark visible iff the ray hits the OBB and nothing
       blocks it before ``t_hit - depth_eps`` (Mixamo/furniture occlude).
    3. Optionally dilate the binary result by ``dilate_px`` pixels.
    """
    h, w = mask.shape[:2]
    if len(poly) < 3:
        return 0
    cand = np.zeros((h, w), dtype=np.uint8)
    rasterize_polygon(cand, poly, value=1)
    ys, xs = np.nonzero(cand)
    if len(ys) == 0:
        return 0

    c2w = np.asarray(c2w, dtype=np.float64)
    cam_pos = c2w[:3, 3]
    R = c2w[:3, :3]

    u = xs.astype(np.float64) + 0.5
    v = ys.astype(np.float64) + 0.5
    if blender_cam:
        dirs_cam = np.stack([(u - cx) / fx, -(v - cy) / fy, -np.ones_like(u)], axis=-1)
    else:
        dirs_cam = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)
    dirs_world = dirs_cam @ R.T
    norms = np.linalg.norm(dirs_world, axis=-1, keepdims=True)
    dirs_world = dirs_world / np.maximum(norms, 1e-12)

    t_hit = np.full(len(xs), -1.0, dtype=np.float64)
    for k in range(len(xs)):
        hit = ray_obb_doorway_t(cam_pos, dirs_world[k], portal, thickness=float(slab_thickness))
        if hit is not None:
            t_hit[k] = float(hit)
    valid = t_hit > 0.15
    if not np.any(valid):
        return 0

    out = np.zeros((h, w), dtype=np.uint8)
    written = 0
    # Prefer a tight occlusion epsilon so actors in front never light up.
    occ_eps = min(float(depth_eps), 0.02)
    if depth_map is not None:
        z_cam = np.abs(dirs_cam[:, 2]) / np.maximum(norms[:, 0], 1e-12)
        d_portal = t_hit * z_cam
        d_scene = depth_map[ys, xs]
        vis = valid & (d_scene >= (d_portal - float(occ_eps)))
        if np.any(vis):
            out[ys[vis], xs[vis]] = 1
    elif ray_blocked_fn is not None:
        step = max(1, int(stride))
        for k in np.nonzero(valid)[0]:
            yk, xk = int(ys[k]), int(xs[k])
            if step > 1 and ((yk % step) != 0 or (xk % step) != 0):
                continue
            dist_check = float(t_hit[k]) - float(occ_eps)
            if dist_check <= 0.05 or not ray_blocked_fn(cam_pos, dirs_world[k], dist_check):
                if step == 1:
                    out[yk, xk] = 1
                else:
                    out[yk : min(h, yk + step), xk : min(w, xk + step)] = 1
        if step > 1:
            out = ((out > 0) & (cand > 0)).astype(np.uint8)
    else:
        out[ys[valid], xs[valid]] = 1

    if dilate_px > 0:
        out = dilate_mask(out, px=int(dilate_px))
    vis = out > 0
    if np.any(vis):
        mask[vis] = value
        written = int(np.count_nonzero(vis))
    return written


def save_doorway_masks_tensor(masks_thw: np.ndarray, out_path: Path) -> dict[str, Any]:
    """Save stacked binary doorway masks [T, H, W] (uint8, values {0, 1}) as a .pt tensor."""
    arr = np.asarray(masks_thw)
    if arr.dtype == np.bool_:
        arr = arr.view(np.uint8)
    elif arr.dtype != np.uint8 or arr.max(initial=0) > 1:
        arr = (arr > 0).astype(np.uint8)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import torch

        tensor = torch.from_numpy(arr)
        torch.save(tensor, out_path)
        backend = "torch"
    except Exception:
        # Fallback: save .npy alongside if torch is unavailable in a minimal env.
        np.save(out_path.with_suffix(".npy"), arr)
        backend = "numpy_fallback"
    return {
        "path": str(out_path),
        "shape": list(arr.shape),
        "dtype": "uint8",
        "backend": backend,
        "nonzero_frames": int(np.count_nonzero(arr.any(axis=(1, 2)))) if arr.ndim == 3 else 0,
    }


def annotate_sequence(
    *,
    doorways_json: Path,
    rgb_dir: Path,
    out_mask_dir: Path,
    out_overlay_dir: Path,
    camera_npz: Path | None = None,
    fps: int = 24,
    overlay_rgb=(0, 220, 255),
    alpha: float = 0.35,
) -> dict[str, Any]:
    """Project doorways into each RGB frame → masks + overlays.

    If camera.npz is missing, tries to load per-frame camera from sibling shards
    or falls back to empty masks (still writes files).
    """
    from PIL import Image, ImageDraw

    doorways_json = Path(doorways_json)
    rgb_dir = Path(rgb_dir)
    out_mask_dir = Path(out_mask_dir)
    out_overlay_dir = Path(out_overlay_dir)
    out_mask_dir.mkdir(parents=True, exist_ok=True)
    out_overlay_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads(doorways_json.read_text())
    portals = list(data.get("doorways") or [])
    frames = sorted(rgb_dir.glob("*.png"))
    if not frames:
        raise RuntimeError(f"no RGB frames in {rgb_dir}")

    mats = None
    K_all = None
    if camera_npz and Path(camera_npz).is_file():
        mats, K_all = _load_camera_arrays(Path(camera_npz))

    meta_frames = []
    n_nonempty = 0
    for fp in frames:
        im = Image.open(fp).convert("RGB")
        w, h = im.size
        mask = np.zeros((h, w), dtype=np.uint8)
        visible = []
        # Intrinsics: approximate from FOV of Inf2 tour (focal_length_mm=8 on 36mm → very wide).
        # Prefer camera.npz if it stores K.
        fx = fy = 0.5 * w / math.tan(math.radians(60.0))  # ~120° HFOV-ish fallback
        cx_i, cy_i = 0.5 * w, 0.5 * h
        c2w = None
        idx = int(fp.stem) - 1
        if mats is not None:
            if mats.ndim == 2 and mats.shape == (4, 4):
                c2w = mats
            elif mats.ndim == 3 and 0 <= idx < len(mats):
                c2w = np.asarray(mats[idx], dtype=np.float64)
        if K_all is not None:
            if K_all.ndim == 2:
                Ki = K_all
            elif K_all.ndim == 3:
                ki = min(max(idx, 0), len(K_all) - 1)
                Ki = K_all[ki]
            else:
                Ki = None
            if Ki is not None:
                fx, fy, cx_i, cy_i = float(Ki[0, 0]), float(Ki[1, 1]), float(Ki[0, 2]), float(Ki[1, 2])

        if c2w is not None and c2w.shape == (4, 4):
            blender = _infer_blender_cam(c2w)
            for p in portals:
                poly = project_doorway_quad(
                    p,
                    c2w=c2w,
                    fx=fx,
                    fy=fy,
                    cx=cx_i,
                    cy=cy_i,
                    width=w,
                    height=h,
                    blender_cam=blender,
                )
                if poly is None:
                    continue
                rasterize_polygon(mask, poly, value=255)
                visible.append({"id": p.get("id"), "poly": [[float(a), float(b)] for a, b in poly], "kind": p.get("kind", "door")})
        if mask.any():
            n_nonempty += 1
        Image.fromarray(mask, mode="L").save(out_mask_dir / fp.name)

        overlay = im.copy().convert("RGBA")
        if mask.any():
            tint = Image.new("RGBA", im.size, (*overlay_rgb, int(255 * alpha)))
            mask_im = Image.fromarray(mask, mode="L")
            overlay = Image.composite(tint, overlay, mask_im)
            draw = ImageDraw.Draw(overlay)
            for v in visible:
                pts = [(float(u), float(vv)) for u, vv in v["poly"]]
                draw.line(pts + [pts[0]], fill=(*overlay_rgb, 255), width=2)
        overlay.convert("RGB").save(out_overlay_dir / fp.name)
        meta_frames.append({"frame": fp.stem, "visible": visible})

    meta = {
        "ok": True,
        "n_frames": len(frames),
        "n_nonempty_masks": n_nonempty,
        "n_portals": len(portals),
        "mask_dir": str(out_mask_dir),
        "overlay_dir": str(out_overlay_dir),
        "frames": meta_frames,
        "fps": int(fps),
    }
    (out_mask_dir.parent / "doorway_frame_meta.json").write_text(json.dumps(meta, indent=2))
    return meta
