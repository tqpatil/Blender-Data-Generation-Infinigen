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


def portals_from_rooms(rooms, *, mid_z: float = 1.5, width: float = 1.0, height: float = 2.1) -> list[dict]:
    """Build unique room-room doorway records from Inf2 HouseRoomResult-like objects."""
    by_idx = {int(r.room_index): r for r in rooms}
    out: list[dict] = []
    seen: set[tuple[int, int]] = set()
    for room in rooms:
        # Approximate room centroid from floor bbox if available.
        try:
            import procfunc as pf

            lo, hi = pf.ops.attr.bbox_min_max(room.floor, global_coords=True)
            rcx = 0.5 * (float(lo[0]) + float(hi[0]))
            rcy = 0.5 * (float(lo[1]) + float(hi[1]))
        except Exception:
            rcx = rcy = 0.0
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
            # Normal roughly toward neighbor centroid.
            nb = by_idx[b]
            try:
                import procfunc as pf

                nlo, nhi = pf.ops.attr.bbox_min_max(nb.floor, global_coords=True)
                ncx = 0.5 * (float(nlo[0]) + float(nhi[0]))
                ncy = 0.5 * (float(nlo[1]) + float(nhi[1]))
            except Exception:
                ncx, ncy = cx + 1.0, cy
            nx, ny = ncx - cx, ncy - cy
            nlen = math.hypot(nx, ny) or 1.0
            nx, ny = nx / nlen, ny / nlen
            pid = len(out)
            out.append(
                {
                    "id": f"{key[0]}-{key[1]}",
                    "a": key[0],
                    "b": key[1],
                    "center": [cx, cy, float(mid_z)],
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
    min_depth: float = 0.35,
    max_depth: float = 8.0,
) -> list[tuple[float, float]] | None:
    """Return 2D pixel polygon for a doorway quad, or None if not facing/visible."""
    center = np.asarray(portal["center"], dtype=np.float64)
    normal = np.asarray(portal["normal"], dtype=np.float64)
    nlen = float(np.linalg.norm(normal)) or 1.0
    normal = normal / nlen
    w = float(portal.get("width") or 1.0)
    h = float(portal.get("height") or 2.1)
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
    # Camera forward.
    if blender_cam:
        forward = -c2w[:3, 2]
    else:
        forward = c2w[:3, 2]
    cam_pos = c2w[:3, 3]
    to_door = center - cam_pos
    dist = float(np.linalg.norm(to_door))
    if dist < 1e-6 or dist > max_depth + w:
        return None
    # Must look roughly toward the portal, and portal plane must face the camera.
    view = float(np.dot(forward, to_door / dist))
    if view < 0.45:
        return None
    # Face-on: doorway normal aligned with view axis (either side of the plane).
    if abs(float(np.dot(normal, forward))) < 0.25:
        return None

    pix = []
    depths = []
    w2c = np.linalg.inv(c2w)
    for p in ordered:
        cam = w2c @ np.array([p[0], p[1], p[2], 1.0], dtype=np.float64)
        if blender_cam:
            x, y, z = float(cam[0]), float(cam[1]), float(cam[2])
            if z >= -1e-4:
                return None
            u = fx * (x / -z) + cx
            v = fy * (-y / -z) + cy  # Blender Y up → image Y down
            depths.append(-z)
        else:
            x, y, z = float(cam[0]), float(cam[1]), float(cam[2])
            if z <= 1e-4:
                return None
            u = fx * (x / z) + cx
            v = fy * (y / z) + cy
            depths.append(z)
        pix.append((u, v))
    # Depth band: ignore portals we are already inside of / far away.
    dmin, dmax = float(min(depths)), float(max(depths))
    if dmax < min_depth or dmin > max_depth:
        return None
    # Require solid overlap: center in-frame and ≥2 corners inside.
    us = [p[0] for p in pix]
    vs = [p[1] for p in pix]
    if max(us) < 0 or min(us) > width - 1 or max(vs) < 0 or min(vs) > height - 1:
        return None
    cu, cv = float(sum(us) / 4.0), float(sum(vs) / 4.0)
    if not (0.05 * width <= cu < 0.95 * width and 0.05 * height <= cv < 0.95 * height):
        return None
    in_corners = sum(1 for u, v in pix if 0 <= u < width and 0 <= v < height)
    if in_corners < 2:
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
