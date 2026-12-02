"""Doorway portals for Inf2 house_tour: serialize, project masks, overlay."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

DOORWAY_PASS_INDEX_BASE = 100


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
    # Skip strictly edge-on planes.
    if abs(float(np.dot(normal, forward))) < 0.04:
        return None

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
) -> int:
    """Fill visible pixels of a doorway quad into ``mask``.

    A pixel inside ``poly`` is marked ``value`` only if nothing occludes the
    doorway plane along that camera ray:
    - If ``depth_map`` (H, W) is given: visible iff ``depth_map[y, x] >= d_portal - depth_eps``.
    - If ``ray_blocked_fn(origin, direction, max_dist) -> bool`` is given:
      visible iff ``not ray_blocked_fn(cam_pos, ray_dir, d_portal - depth_eps)``.
    Returns the number of visible pixels written.
    """
    h, w = mask.shape[:2]
    if len(poly) < 3:
        return 0
    cand = np.zeros((h, w), dtype=np.uint8)
    rasterize_polygon(cand, poly, value=1)
    ys, xs = np.nonzero(cand)
    if len(ys) == 0:
        return 0

    center = np.asarray(portal["center"], dtype=np.float64)
    normal = np.asarray(portal["normal"], dtype=np.float64)
    nlen = float(np.linalg.norm(normal)) or 1.0
    normal = normal / nlen
    c2w = np.asarray(c2w, dtype=np.float64)
    cam_pos = c2w[:3, 3]
    R = c2w[:3, :3]

    # Compute world-space ray directions for candidate pixels.
    u = xs.astype(np.float64) + 0.5
    v = ys.astype(np.float64) + 0.5
    if blender_cam:
        # Blender cam: +X right, +Y up, -Z forward.
        dirs_cam = np.stack([(u - cx) / fx, -(v - cy) / fy, -np.ones_like(u)], axis=-1)
    else:
        # OpenCV cam: +X right, +Y down, +Z forward.
        dirs_cam = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)
    dirs_world = dirs_cam @ R.T
    norms = np.linalg.norm(dirs_world, axis=-1, keepdims=True)
    dirs_world = dirs_world / np.maximum(norms, 1e-12)

    # Ray-plane intersection distance t along unit ray.
    denom = dirs_world @ normal
    numer = float(np.dot(center - cam_pos, normal))
    valid = np.abs(denom) > 1e-6
    t_ray = np.where(valid, numer / np.where(valid, denom, 1.0), -1.0)
    valid = valid & (t_ray > 0.15)
    if not np.any(valid):
        return 0

    written = 0
    if depth_map is not None:
        # Convert ray distance to camera-Z depth if needed: z = t * |z_cam_unit|
        z_cam = np.abs(dirs_cam[:, 2]) / np.maximum(norms[:, 0], 1e-12)
        d_portal = t_ray * z_cam
        d_scene = depth_map[ys, xs]
        vis = valid & (d_scene >= (d_portal - float(depth_eps)))
        if np.any(vis):
            mask[ys[vis], xs[vis]] = value
            written = int(np.count_nonzero(vis))
        return written

    if ray_blocked_fn is not None:
        step = max(1, int(stride))
        if step == 1:
            # Coarse-to-fine 2x2 -> 1x1 adaptive raycasting:
            # avoids skipping narrow oblique doorway strips while keeping exact stride-1 edges.
            valid_idx = np.nonzero(valid)[0]
            if len(valid_idx) == 0:
                return 0
            idx_map = np.full((h, w), -1, dtype=np.int32)
            idx_map[ys[valid_idx], xs[valid_idx]] = valid_idx

            y_min = int(ys[valid_idx].min())
            y_max = int(ys[valid_idx].max())
            x_min = int(xs[valid_idx].min())
            x_max = int(xs[valid_idx].max())

            coarse = 2
            cy0 = (y_min // coarse) * coarse
            cx0 = (x_min // coarse) * coarse
            # Cache coarse corner results: -1 uncomputed, 0 blocked, 1 visible.
            gh = (y_max - cy0) // coarse + 2
            gw = (x_max - cx0) // coarse + 2
            grid = np.full((gh, gw), -1, dtype=np.int8)

            def _eval_pixel(py: int, px: int) -> int:
                k = int(idx_map[py, px])
                if k < 0:
                    return -1
                dist_check = float(t_ray[k]) - float(depth_eps)
                if dist_check <= 0.05 or not ray_blocked_fn(cam_pos, dirs_world[k], dist_check):
                    return 1
                return 0

            for gy in range(gh):
                py = cy0 + gy * coarse
                if py >= h:
                    continue
                for gx in range(gw):
                    px = cx0 + gx * coarse
                    if px >= w:
                        continue
                    grid[gy, gx] = _eval_pixel(py, px)

            out_mask = np.zeros((h, w), dtype=np.uint8)
            for gy in range(gh - 1):
                py0 = cy0 + gy * coarse
                py1 = min(h, py0 + coarse)
                if py0 > y_max or py1 <= y_min:
                    continue
                for gx in range(gw - 1):
                    px0 = cx0 + gx * coarse
                    px1 = min(w, px0 + coarse)
                    if px0 > x_max or px1 <= x_min:
                        continue
                    block_idx = idx_map[py0:py1, px0:px1]
                    if not np.any(block_idx >= 0):
                        continue
                    c00 = grid[gy, gx]
                    c01 = grid[gy, gx + 1]
                    c10 = grid[gy + 1, gx]
                    c11 = grid[gy + 1, gx + 1]
                    if c00 == 1 and c01 == 1 and c10 == 1 and c11 == 1:
                        out_mask[py0:py1, px0:px1] = (block_idx >= 0).astype(np.uint8)
                    elif c00 == 0 and c01 == 0 and c10 == 0 and c11 == 0:
                        continue
                    else:
                        for py in range(py0, py1):
                            for px in range(px0, px1):
                                if idx_map[py, px] >= 0 and _eval_pixel(py, px) == 1:
                                    out_mask[py, px] = 1
            vis_mask = out_mask > 0
            if np.any(vis_mask):
                mask[vis_mask] = value
                written = int(np.count_nonzero(vis_mask))
            return written
        else:
            # Evaluate on a stride x stride grid and fill local blocks.
            grid_mask = np.zeros((h, w), dtype=np.uint8)
            for k in np.nonzero(valid)[0]:
                yk, xk = int(ys[k]), int(xs[k])
                if (yk % step) != 0 or (xk % step) != 0:
                    continue
                dist_check = float(t_ray[k]) - float(depth_eps)
                if dist_check <= 0.05 or not ray_blocked_fn(cam_pos, dirs_world[k], dist_check):
                    y1 = min(h, yk + step)
                    x1 = min(w, xk + step)
                    grid_mask[yk:y1, xk:x1] = 1
            vis_mask = (cand > 0) & (grid_mask > 0)
            mask[vis_mask] = value
            written = int(np.count_nonzero(vis_mask))
        return written

    mask[ys[valid], xs[valid]] = value
    return int(np.count_nonzero(valid))


def save_doorway_masks_tensor(masks_thw: np.ndarray, out_path: Path) -> dict[str, Any]:
    """Save stacked binary doorway masks [T, H, W] (uint8, values {0, 1}) as a .pt tensor."""
    arr = (np.asarray(masks_thw) > 0).astype(np.uint8)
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
