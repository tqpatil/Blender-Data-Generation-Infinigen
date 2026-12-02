"""Render pixel-exact, occlusion-aware doorway masks + overlay + .pt tensor in Blender.

Uses the exact animated camera and scene BVH (walls, furniture, Mixamo actors)
from ``scene_mixamo.blend`` to test visibility of each doorway portal per frame:
- Fully blocked by a wall/object -> 0
- Partially blocked by furniture/actor -> only visible pixels = 1
- Unblocked doorway opening -> 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _parse(argv=None):
    argv = argv if argv is not None else sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--doorways-json", required=True)
    ap.add_argument("--rgb-dir", required=True)
    ap.add_argument("--out-mask-dir", required=True)
    ap.add_argument("--out-overlay-dir", required=True)
    ap.add_argument("--out-tensor", required=True)
    ap.add_argument("--meta-out", default="")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--depth-eps", type=float, default=0.02)
    ap.add_argument("--mask-pad-m", type=float, default=0.06)
    ap.add_argument("--dilate-px", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=0.38)
    return ap.parse_args(argv)


def _measure_portal_opening(scene, depsgraph, portal: dict, rooms_by_id: dict[int, dict] | None = None) -> dict:
    """Verify wall normal from room bounds + Blender geometry, then fit exact Inf2 opening."""
    from mathutils import Vector

    from lbmca.synth.house_tour_doorways import snap_doorway_normal

    out = dict(portal)
    cx, cy, cz = [float(v) for v in portal["center"]]
    nx, ny, _nz = [float(v) for v in portal["normal"]]
    nlen = (nx * nx + ny * ny) ** 0.5 or 1.0
    nx, ny = nx / nlen, ny / nlen

    # First snap normal using room boundary edges if rooms metadata is available.
    if rooms_by_id:
        ra = rooms_by_id.get(int(portal.get("a", -1)))
        rb = rooms_by_id.get(int(portal.get("b", -1)))
        if ra is not None and rb is not None:
            ab = ra.get("bounds_xy")
            bb = rb.get("bounds_xy")
            ac = ra.get("center") or [0.0, 0.0, 0.0]
            bc = rb.get("center") or [0.0, 0.0, 0.0]
            nx, ny = snap_doorway_normal(
                cx,
                cy,
                ((ab[0][0], ab[0][1]), (ab[1][0], ab[1][1])) if ab else None,
                ((bb[0][0], bb[0][1]), (bb[1][0], bb[1][1])) if bb else None,
                (ac[0], ac[1]),
                (bc[0], bc[1]),
            )

    def _cast(origin_xyz, dir_xyz, max_d: float) -> float | None:
        hit, loc, _norm, _fidx, _obj, _mat = scene.ray_cast(
            depsgraph,
            Vector(origin_xyz),
            Vector(dir_xyz),
            distance=float(max_d),
        )
        if not hit:
            return None
        return float((loc - Vector(origin_xyz)).length)

    # Verify wall tangent vs wall normal directly against Blender geometry:
    # the wall tangent has solid jambs on both sides within [0.30, 1.35]m,
    # whereas the wall normal opens into the two rooms.
    probe_z = max(0.8, min(1.3, cz))
    xp = _cast((cx, cy, probe_z), (1.0, 0.0, 0.0), 1.8)
    xn = _cast((cx, cy, probe_z), (-1.0, 0.0, 0.0), 1.8)
    yp = _cast((cx, cy, probe_z), (0.0, 1.0, 0.0), 1.8)
    yn = _cast((cx, cy, probe_z), (0.0, -1.0, 0.0), 1.8)
    x_jamb = (
        xp is not None
        and xn is not None
        and 0.25 <= xp <= 1.35
        and 0.25 <= xn <= 1.35
        and 0.55 <= (xp + xn) <= 2.4
    )
    y_jamb = (
        yp is not None
        and yn is not None
        and 0.25 <= yp <= 1.35
        and 0.25 <= yn <= 1.35
        and 0.55 <= (yp + yn) <= 2.4
    )
    if x_jamb and not y_jamb:
        # Jambs are along X -> wall tangent is X, so wall normal is Y.
        nx, ny = 0.0, (1.0 if ny >= 0.0 else -1.0)
    elif y_jamb and not x_jamb:
        # Jambs are along Y -> wall tangent is Y, so wall normal is X.
        nx, ny = (1.0 if nx >= 0.0 else -1.0), 0.0

    out["normal"] = [float(nx), float(ny), 0.0]
    tx, ty = -ny, nx

    # Multi-height jamb probing (0.6m, 1.1m, 1.6m) to avoid handles/trim underestimating width.
    pos_hits: list[float] = []
    neg_hits: list[float] = []
    for pz in (0.6, 1.1, 1.6):
        dp = _cast((cx, cy, pz), (tx, ty, 0.0), 1.8)
        dn = _cast((cx, cy, pz), (-tx, -ty, 0.0), 1.8)
        if dp is not None and 0.20 <= dp <= 1.50:
            pos_hits.append(dp)
        if dn is not None and 0.20 <= dn <= 1.50:
            neg_hits.append(dn)
    if pos_hits and neg_hits:
        d_pos = max(pos_hits)
        d_neg = max(neg_hits)
        if 0.55 <= (d_pos + d_neg) <= 2.4:
            shift = 0.5 * (d_pos - d_neg)
            cx = cx + shift * tx
            cy = cy + shift * ty
            out["width"] = float(min(2.5, max(0.65, d_pos + d_neg)))

    # Multi-offset floor (-Z) and lintel (+Z) probing from refined XY.
    bot_vals: list[float] = []
    top_vals: list[float] = []
    for off in (-0.20, 0.0, 0.20):
        ox = cx + off * tx
        oy = cy + off * ty
        d_down = _cast((ox, oy, 1.1), (0.0, 0.0, -1.0), 1.8)
        d_up = _cast((ox, oy, 1.1), (0.0, 0.0, 1.0), 2.2)
        if d_down is not None:
            bot_vals.append(1.1 - d_down)
        if d_up is not None:
            top_vals.append(1.1 + d_up)
    z_bot = min(bot_vals) if bot_vals else 0.0
    z_top = max(top_vals) if top_vals else (z_bot + float(out.get("height") or 2.05))
    h_meas = z_top - z_bot
    if 1.6 <= h_meas <= 2.8:
        cz = 0.5 * (z_bot + z_top)
        out["height"] = float(min(2.8, max(1.8, h_meas)))
    out["center"] = [float(cx), float(cy), float(cz)]
    return out


def _blender_intrinsics(cam, width: int, height: int) -> tuple[float, float, float, float]:
    """Exact pinhole intrinsics from Blender camera data."""
    lens = float(getattr(cam.data, "lens", 8.0) or 8.0)
    sensor_w = float(getattr(cam.data, "sensor_width", 36.0) or 36.0)
    sensor_h = float(getattr(cam.data, "sensor_height", 24.0) or 24.0)
    fit = str(getattr(cam.data, "sensor_fit", "AUTO") or "AUTO")
    if fit == "VERTICAL" or (fit == "AUTO" and height > width):
        fy = height * (lens / max(1e-6, sensor_h))
        fx = fy
    else:
        fx = width * (lens / max(1e-6, sensor_w))
        fy = fx
    cx = 0.5 * float(width)
    cy = 0.5 * float(height)
    return float(fx), float(fy), float(cx), float(cy)


def main(argv=None):
    args = _parse(argv)
    import bpy
    from mathutils import Vector
    from PIL import Image

    from lbmca.synth.house_tour_doorways import (
        apply_temporal_hysteresis,
        doorway_fallback_screen_poly,
        project_doorway_quad,
        rasterize_polygon_with_occlusion,
        save_doorway_masks_tensor,
    )

    blend = Path(args.blend)
    doorways_json = Path(args.doorways_json)
    rgb_dir = Path(args.rgb_dir)
    out_mask_dir = Path(args.out_mask_dir)
    out_overlay_dir = Path(args.out_overlay_dir)
    out_tensor = Path(args.out_tensor)
    out_mask_dir.mkdir(parents=True, exist_ok=True)
    out_overlay_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads(doorways_json.read_text())
    portals = list(data.get("doorways") or [])
    rooms_by_id = {int(r["id"]): r for r in (data.get("rooms") or []) if "id" in r}
    frames = sorted(rgb_dir.glob("*.png"))
    if not frames:
        raise SystemExit(f"no RGB frames in {rgb_dir}")

    bpy.ops.wm.open_mainfile(filepath=str(blend))
    scene = bpy.context.scene
    cams = [o for o in bpy.data.objects if o.type == "CAMERA"]
    if not cams:
        raise SystemExit("no camera in blend")
    cam = next((c for c in cams if c.name == "Camera"), cams[0])
    scene.camera = cam

    # Hide any doorway proxy meshes so they don't self-occlude raycasts.
    hidden_actors = []
    for obj in bpy.data.objects:
        if obj.name.startswith("LB_doorway_"):
            obj.hide_viewport = True
            obj.hide_render = True
        elif obj.name.startswith("mixamo_"):
            hidden_actors.append((obj, obj.hide_viewport))
            obj.hide_viewport = True

    # Fit each doorway portal to the exact wall opening before re-enabling Mixamo actors.
    scene.frame_set(1)
    bpy.context.view_layer.update()
    struct_deps = bpy.context.evaluated_depsgraph_get()
    pad_m = float(args.mask_pad_m)
    measured = [
        _measure_portal_opening(scene, struct_deps, raw, rooms_by_id=rooms_by_id)
        for raw in portals
    ]
    portals = []
    for p in measured:
        pp = dict(p)
        pp["width"] = float(min(2.5, max(0.65, float(pp.get("width") or 0.95) + pad_m)))
        pp["height"] = float(min(2.8, max(1.8, float(pp.get("height") or 2.05) + pad_m)))
        portals.append(pp)

    for obj, prev_hide in hidden_actors:
        obj.hide_viewport = prev_hide
    bpy.context.view_layer.update()

    first_im = Image.open(frames[0]).convert("RGB")
    w, h = first_im.size
    stacked = np.zeros((len(frames), h, w), dtype=np.uint8)
    overlay_rgb = (0, 220, 255)
    alpha = float(args.alpha)
    n_nonempty = 0

    for idx, fp in enumerate(frames):
        try:
            fnum = int(fp.stem)
        except Exception:
            fnum = idx + 1
        scene.frame_set(fnum)
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()

        c2w = np.asarray(cam.matrix_world, dtype=np.float64)
        fx, fy, cx_i, cy_i = _blender_intrinsics(cam, w, h)

        def _ray_blocked(origin, direction, max_dist: float) -> bool:
            hit, _loc, _norm, _fidx, _obj, _mat = scene.ray_cast(
                depsgraph,
                Vector((float(origin[0]), float(origin[1]), float(origin[2]))),
                Vector((float(direction[0]), float(direction[1]), float(direction[2]))),
                distance=float(max_dist),
            )
            return bool(hit)

        mask01 = np.zeros((h, w), dtype=np.uint8)
        for p in portals:
            # Frustum gate: project doorway quad; fall back to screen bbox if clipped empty.
            poly = project_doorway_quad(
                p,
                c2w=c2w,
                fx=fx,
                fy=fy,
                cx=cx_i,
                cy=cy_i,
                width=w,
                height=h,
                blender_cam=True,
                min_depth=0.25,
                max_depth=25.0,
            )
            if poly is None:
                poly = doorway_fallback_screen_poly(
                    p,
                    c2w=c2w,
                    fx=fx,
                    fy=fy,
                    cx=cx_i,
                    cy=cy_i,
                    width=w,
                    height=h,
                    blender_cam=True,
                    min_depth=0.25,
                    max_depth=25.0,
                )
            if poly is None:
                continue
            rasterize_polygon_with_occlusion(
                mask01,
                p,
                poly,
                c2w=c2w,
                fx=fx,
                fy=fy,
                cx=cx_i,
                cy=cy_i,
                blender_cam=True,
                ray_blocked_fn=_ray_blocked,
                depth_eps=float(args.depth_eps),
                stride=int(args.stride),
                value=1,
                slab_thickness=0.20,
                dilate_px=int(args.dilate_px),
            )

        stacked[idx] = mask01
        if (idx + 1) % 30 == 0 or idx == 0 or idx + 1 == len(frames):
            print(
                f"[door-masks] raw {idx + 1}/{len(frames)} nonempty={int(mask01.any())}",
                flush=True,
            )

    # Temporal hysteresis after the raw pass (removes single-frame flicker).
    print("[door-masks] applying temporal hysteresis", flush=True)
    stacked = apply_temporal_hysteresis(stacked)
    n_nonempty = int(np.count_nonzero(stacked.any(axis=(1, 2))))
    print(f"[door-masks] writing {len(frames)} masks/overlays nonempty={n_nonempty}", flush=True)

    for idx, fp in enumerate(frames):
        mask01 = stacked[idx]
        mask255 = (mask01 * 255).astype(np.uint8)
        Image.fromarray(mask255, mode="L").save(out_mask_dir / fp.name)

        im = Image.open(fp).convert("RGB")
        if mask01.any():
            arr = np.asarray(im, dtype=np.float32)
            m = mask01.astype(bool)
            for c_i, val in enumerate(overlay_rgb):
                arr[m, c_i] = (1.0 - alpha) * arr[m, c_i] + alpha * float(val)
            Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB").save(
                out_overlay_dir / fp.name
            )
        else:
            im.save(out_overlay_dir / fp.name)

    tensor_meta = save_doorway_masks_tensor(stacked, out_tensor)
    meta = {
        "ok": True,
        "occlusion_aware": True,
        "n_frames": len(frames),
        "n_nonempty_masks": n_nonempty,
        "n_portals": len(portals),
        "tensor": tensor_meta,
        "mask_dir": str(out_mask_dir),
        "overlay_dir": str(out_overlay_dir),
    }
    if args.meta_out:
        Path(args.meta_out).write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
