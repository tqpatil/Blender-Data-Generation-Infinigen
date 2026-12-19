"""Blender geometry and validation for physical doorway masks."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lbmca.synth.house_tour_doorways import (
    APERTURE_DEPTH_EPS_M,
    DoorwayFaces,
    THROAT_CLEARANCE_M,
    doorway_exit_distances,
    doorway_opening_distances,
    doorway_pixel_bounds,
    save_doorway_masks_tensor,
)


def _bvh_objects(depsgraph, prefixes):
    from mathutils.bvhtree import BVHTree

    vertices, faces = [], []
    for obj in depsgraph.objects:
        if obj.type != "MESH" or not obj.name.startswith(prefixes) or obj.hide_render:
            continue
        offset = len(vertices)
        vertices.extend(obj.matrix_world @ v.co for v in obj.data.vertices)
        faces.extend(tuple(offset + i for i in p.vertices) for p in obj.data.polygons)
    if not faces:
        raise ValueError(f"No structural geometry found for {prefixes}")
    return BVHTree.FromPolygons(vertices, faces)


def fit_doorways(depsgraph, layout):
    """Find opposing wall faces by structural rays, then fit each face's opening."""
    from mathutils import Vector

    walls = _bvh_objects(depsgraph, ("mesh_from_corners", "house_wall", "plain_wall", "cutout_trim"))
    floor = _bvh_objects(depsgraph, ("room_floor",))
    rooms = {r["id"]: r for r in layout["rooms"]}
    measured = []
    for raw in layout["doorways"]:
        a, b = raw["a"], raw["b"]
        if a not in rooms or b not in rooms or b not in rooms[a]["neighbors"] or a not in rooms[b]["neighbors"]:
            raise ValueError(f"Doorway {raw['id']} lacks reciprocal interior adjacency")
        center = np.asarray(raw["center"], dtype=float)
        options = []
        for normal in (np.array([1., 0., 0.]), np.array([0., 1., 0.])):
            tangent = np.array([-normal[1], normal[0], 0.])

            def at(s, u, z):
                p = center + s * normal + u * tangent
                p[2] = z
                return Vector(p)

            # Query only a bounded neighborhood about the layout doorway. The
            # room AABBs and original often-misassigned axis are not fit inputs.
            rows = []
            for side in (-1, 1):
                hits = []
                ray = Vector(-side * normal)
                for u in (-0.9, -0.75, -0.65, -0.6, 0.6, 0.65, 0.75, 0.9):
                    for z in center[2] + np.array([-0.65, 0., 0.65]):
                        p, n, _, _ = walls.ray_cast(at(side * .32, u, z), ray, .64)
                        if p is not None and n.dot(-ray) > .95:
                            s = (np.asarray(p) - center) @ normal
                            if side * s > 0.002:
                                hits.append(float(s))
                if len(hits) < 3:
                    break
                groups = sorted(hits)
                cluster = max(([j for j in groups if abs(i - j) < .002] for i in groups), key=len)
                s = float(np.median(cluster))

                def solid(u, z):
                    return walls.ray_cast(at(s + side * .002, u, z), ray, .004)[0] is not None

                z0 = center[2]
                if solid(0, z0):
                    break

                def edge(probe, maximum):
                    free = 0.
                    for blocked in np.linspace(.05, maximum, 36):
                        if probe(blocked):
                            for _ in range(19):
                                mid = (free + blocked) / 2
                                if probe(mid):
                                    blocked = mid
                                else:
                                    free = mid
                            return (free + blocked) / 2
                        free = blocked
                    raise ValueError("unbounded aperture edge")

                try:
                    left = -float(np.median([edge(lambda u: solid(-u, z), 1.15)
                                             for z in z0 + np.array([-.45, 0., .45])]))
                    right = float(np.median([edge(lambda u: solid(u, z), 1.15)
                                             for z in z0 + np.array([-.45, 0., .45])]))
                    mid_u = (left + right) / 2
                    top = z0 + edge(lambda h: solid(mid_u, z0 + h), 1.85)
                except ValueError:
                    break
                sill, _, _, _ = floor.ray_cast(at(s, mid_u, z0), Vector((0, 0, -1)), 2.8)
                if sill is None or not (.45 < right - left < 2.3 and 1.5 < top - sill.z < 3.1):
                    break
                rows.append((s, left, right, float(sill.z), top))
            if len(rows) == 2:
                options.append(DoorwayFaces(raw["id"], (a, b), tuple(center[:2]), tuple(normal[:2]), tuple(rows)))
        if len(options) != 1:
            raise ValueError(f"Doorway {raw['id']} has {len(options)} verified wall axes")
        measured.append(options[0])
    return measured


class BlenderFrame:
    def __init__(self, scene, depsgraph, width, height):
        cam = scene.camera.evaluated_get(depsgraph)
        if cam.data.type != "PERSP":
            raise ValueError("Doorway masks require a perspective render camera")
        self.matrix = np.asarray(cam.matrix_world.normalized(), dtype=float)
        self.origin = self.matrix[:3, 3]
        self.rotation = self.matrix[:3, :3]
        self.camera = cam
        self.width, self.height = width, height
        projection = np.asarray(cam.calc_matrix_camera(
            depsgraph, x=width, y=height,
            scale_x=scene.render.pixel_aspect_x, scale_y=scene.render.pixel_aspect_y,
        ), dtype=float)
        self.project = projection @ np.linalg.inv(self.matrix)
        self.unproject = np.linalg.inv(projection)
        self.clip = cam.data.clip_start, cam.data.clip_end
        self.scene, self.depsgraph = scene, depsgraph
        self.casts = 0

    def rays(self, x, y):
        ndc = np.stack((2 * (x + .5) / self.width - 1, 1 - 2 * (y + .5) / self.height,
                        -np.ones_like(x), np.ones_like(x)), axis=-1)
        local = (ndc @ self.unproject.T)[:, :3]
        local /= np.linalg.norm(local, axis=1, keepdims=True)
        return local @ self.rotation.T, self.clip[0] / -local[:, 2], self.clip[1] / -local[:, 2]

    def clear(self, directions, start, stop):
        from mathutils import Vector

        limits = stop - start
        needs_cast = limits > 0
        self.casts += int(np.count_nonzero(needs_cast))
        starts = self.origin + start[:, None] * directions
        cast, dg = self.scene.ray_cast, self.depsgraph
        clear = np.ones(len(start), dtype=bool)
        clear[needs_cast] = np.fromiter(
            (not cast(dg, Vector(o), Vector(d), distance=float(t))[0]
             for o, d, t in zip(starts[needs_cast], directions[needs_cast], limits[needs_cast])),
            dtype=bool, count=int(np.count_nonzero(needs_cast)),
        )
        return clear


def produce_mask(camera, portals, mode="two-face"):
    mask = np.zeros((camera.height, camera.width), dtype=bool)
    depth = doorway_opening_distances if mode == "flush-opening" else doorway_exit_distances
    occlusion_offset = -APERTURE_DEPTH_EPS_M if mode == "flush-opening" else THROAT_CLEARANCE_M
    for portal, corners in portals:
        box = doorway_pixel_bounds(corners, camera.project, camera.width, camera.height)
        if box is None:
            continue
        x0, y0, x1, y1 = box
        y, x = np.where(~mask[y0:y1, x0:x1])
        y, x = y + y0, x + x0
        directions, start, end = camera.rays(x, y)
        depths = depth(portal, camera.origin, directions, start, end)
        good = np.isfinite(depths)
        selected = np.flatnonzero(good)
        clear = camera.clear(directions[good], start[good], depths[good] + occlusion_offset)
        mask[y[selected[clear]], x[selected[clear]]] = True
    return mask


def _reference_quads(spec):
    quads = []
    for portal in spec["portals"]:
        axis = portal["axis"]
        faces = []
        for s, low, high, floor, lintel in portal["faces"]:
            points = []
            for u, z in ((low, floor), (high, floor), (high, lintel), (low, lintel)):
                xyz = [*portal["center"], z]
                xyz[axis] += s
                xyz[1 - axis] += u
                points.append(xyz)
            faces.append(points)
        quads.append(np.asarray(faces))
    return quads


def _reference_mask(camera, quads, mode="two-face"):
    from lbmca.synth.doorway_mask_validation import reference_exit_depth, reference_opening_depth

    corners = np.asarray([tuple(v) for v in camera.camera.data.view_frame(scene=camera.scene)])
    y, x = np.indices((camera.height, camera.width), dtype=float).reshape(2, -1)
    low, high = corners.min(axis=0), corners.max(axis=0)
    vx = low[0] + (x + .5) / camera.width * (high[0] - low[0])
    vy = high[1] - (y + .5) / camera.height * (high[1] - low[1])
    rays_local = np.stack((vx, vy, np.full_like(vx, low[2])), axis=1)
    rays_local /= np.linalg.norm(rays_local, axis=1, keepdims=True)
    rays = rays_local @ camera.rotation.T
    start = camera.clip[0] / -rays_local[:, 2]
    end = camera.clip[1] / -rays_local[:, 2]
    # Cross-check the independent projection against the renderer's matrix.
    sample = np.linspace(0, len(x) - 1, 21, dtype=int)
    actual, *_ = camera.rays(x[sample], y[sample])
    if not np.allclose(actual, rays[sample], atol=2e-6, rtol=0):
        raise ValueError("Blender frame and render projection matrix disagree")
    depth = reference_opening_depth if mode == "flush-opening" else reference_exit_depth
    occlusion_offset = -APERTURE_DEPTH_EPS_M if mode == "flush-opening" else THROAT_CLEARANCE_M
    mask = np.zeros(len(x), dtype=bool)
    for aperture in quads:
        depths = depth(camera.origin, rays, start, end, aperture)
        indices = np.flatnonzero(np.isfinite(depths) & ~mask)
        clear = camera.clear(rays[indices], start[indices], depths[indices] + occlusion_offset)
        mask[indices[clear]] = True
    return mask.reshape(camera.height, camera.width)


def _write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def _write_chunk(path, masks):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.save(stream, masks, allow_pickle=False)
    tmp.replace(path)


def _load_chunk(path, shape):
    try:
        data = np.load(path, allow_pickle=False, mmap_mode="r")
        if data.shape == shape and data.dtype == np.bool_:
            return data
    except (OSError, ValueError, EOFError):
        pass
    return None


def _frames(args):
    if args.rgb_shards is None:
        rgb = sorted(args.rgb_dir.glob("*.png"))
    else:
        rgb = sorted(args.rgb_shards.glob("f*/Camera/*.png"), key=lambda p: int(p.stem))
    if not rgb or [int(p.stem) for p in rgb] != list(range(1, len(rgb) + 1)):
        raise ValueError("RGB frames must be a complete sequence beginning at frame 1")
    return rgb


def _configure_render_projection(scene, width, height, profile):
    if profile != "infinigen-cycles":
        return
    import procfunc as pf
    from infinigen2.util.camera_projection import adjust_camera_sensor

    # The exporter does this after opening the blend, before writing both RGB
    # and camera calibration. The sensor in the saved blend is pre-render.
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    adjust_camera_sensor(pf.CameraObject(scene.camera))


def _check_render_calibration(camera, calibration, frame):
    """Audit the projection against the renderer's exported camera sidecar."""
    intrinsics, poses = calibration
    sample = np.array([[0, 0], [camera.width - 1, 0], [0, camera.height - 1],
                       [camera.width - 1, camera.height - 1], [camera.width // 2, camera.height // 2]])
    actual, *_ = camera.rays(*sample.T)
    homogeneous = np.column_stack((sample + .5, np.ones(len(sample))))
    expected = homogeneous @ np.linalg.inv(intrinsics[frame - 1]).T @ poses[frame - 1, :3, :3].T
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    if not (np.allclose(camera.origin, poses[frame - 1, :3, 3], atol=2e-6, rtol=0)
            and np.allclose(actual, expected, atol=2e-6, rtol=0)):
        raise ValueError(f"Doorway projection disagrees with exported RGB calibration at frame {frame}")


def _load_render_calibration(root, n_frames, size):
    if root is None:
        return None
    intrinsics = np.empty((n_frames, 3, 3))
    poses = np.empty((n_frames, 4, 4))
    covered = np.zeros(n_frames, dtype=bool)
    for path in sorted(root.glob("f*/Camera/camera.npz")):
        first, last = map(int, path.parent.parent.name[1:].split("_"))
        count = last - first + 1
        sl = slice(first - 1, last)
        with np.load(path, allow_pickle=False) as data:
            if (not 1 <= first <= last <= n_frames or np.any(covered[sl])
                    or data["K"].shape != (count, 3, 3) or data["T"].shape != (count, 4, 4)
                    or data["HW"].shape != (count, 2) or not np.all(data["HW"] == size[::-1])):
                raise ValueError(f"Invalid RGB calibration shard: {path}")
            intrinsics[sl], poses[sl] = data["K"], data["T"]
        covered[sl] = True
    if not covered.all() or not (np.isfinite(intrinsics).all() and np.isfinite(poses).all()):
        raise ValueError(f"Incomplete or invalid RGB calibration from {root}")
    return intrinsics, poses


def _overlay(rgb, mask):
    arr = np.asarray(rgb, dtype=np.uint8).copy()
    arr[mask] = (arr[mask].astype(np.float32) * .62 + np.array([0, 220, 255]) * .38).astype(np.uint8)
    return arr


def _validate(args, bpy, scene, rgb, portals, masks, size, calibration):
    from PIL import Image, ImageDraw
    from lbmca.synth.doorway_mask_validation import compare_masks, compare_rgb_aperture, summarize_frames

    spec = json.loads(args.reference.read_text())
    quads = _reference_quads(spec)
    width, height = size
    frames = spec[args.split]
    rgb_spec = json.loads(args.rgb_reference.read_text()) if args.rgb_reference else None
    if rgb_spec and rgb_spec["size"] != [width, height]:
        raise ValueError("RGB aperture reference matches a different resolution")
    baseline = None
    if args.baseline:
        import torch

        baseline = torch.load(args.baseline, map_location="cpu", weights_only=True).numpy()
        if baseline.shape != (len(rgb), height, width):
            raise ValueError(f"baseline shape mismatch: {baseline.shape}")
    baseline_scores, scores = [], []
    rgb_scores = []
    reference_masks = []
    sheet = Image.new("RGB", (4 * 320, ((len(frames) + 1) // 2) * 203))
    draw = ImageDraw.Draw(sheet)
    casts = 0
    for i, frame in enumerate(frames):
        scene.frame_set(frame)
        dg = bpy.context.evaluated_depsgraph_get()
        camera = BlenderFrame(scene, dg, width, height)
        if calibration is not None:
            _check_render_calibration(camera, calibration, frame)
        expected = _reference_mask(camera, quads, args.mode)
        reference_masks.append(expected)
        actual = produce_mask(camera, portals, args.mode) if masks is None else masks[frame - 1]
        casts += camera.casts
        scores.append({"frame": frame, **compare_masks(actual, expected)})
        if baseline is not None:
            baseline_scores.append({"frame": frame, **compare_masks(baseline[frame - 1], expected)})
        if rgb_spec and str(frame) in rgb_spec["frames"]:
            corners = rgb_spec["frames"][str(frame)]
            tolerance = rgb_spec["tolerance_px"]
            reading = compare_rgb_aperture(actual, corners, tolerance)
            reading["passed"] = (
                reading["core_coverage"] >= rgb_spec["min_core_coverage"]
                and reading["local_spill_rate"] <= rgb_spec["max_local_spill_rate"]
            )
            reading["frame"] = frame
            if baseline is not None:
                reading["baseline"] = compare_rgb_aperture(baseline[frame - 1], corners, tolerance)
            rgb_scores.append(reading)
        im = Image.open(rgb[frame - 1]).convert("RGB")
        # Side-by-side reference and prediction. Mark the exact disagreements.
        predicted = _overlay(im, actual)
        predicted[expected & ~actual] = [255, 54, 60]
        predicted[actual & ~expected] = [255, 210, 0]
        x, y = (i % 2) * 640, (i // 2) * 203
        sheet.paste(Image.fromarray(_overlay(im, expected)).resize((320, 180)), (x, y))
        sheet.paste(Image.fromarray(predicted).resize((320, 180)), (x + 320, y))
        draw.text((x + 4, y + 183), f"{frame}: reference / prediction (red FN, yellow FP)")
    sheet.save(args.out / f"{args.split}_comparison.jpg", quality=92)
    np.savez_compressed(args.out / f"{args.split}_reference.npz",
                        frames=np.asarray(frames), masks=np.stack(reference_masks),
                        reference_version=spec["version"])
    score = {
        "reference_version": spec["version"], "split": args.split, "mode": args.mode, **summarize_frames(scores),
    }
    if rgb_spec:
        if not rgb_scores:
            raise ValueError("No hand-traced RGB apertures in the evaluated split")
        score["rgb_apertures"] = {"reference_version": rgb_spec["version"], "frames": rgb_scores}
        score["passed"] &= all(r["passed"] for r in rgb_scores)
    if baseline_scores:
        score["baseline"] = summarize_frames(baseline_scores)
    _write_json(args.out / f"{args.split}_score.json", score)
    print("SCORE", json.dumps({k: v for k, v in score.items() if k not in ("frames", "baseline")}),
          "validation_casts", casts, flush=True)
    return score


def _finalize(args, rgb, size, masks, score, fits):
    from PIL import Image

    width, height = size
    tmp = args.out / "video_doors.tmp.mp4"
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{width}x{height}", "-framerate", str(args.fps), "-i", "pipe:0",
        "-c:v", "libx264", "-threads", "2", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp),
    ]
    for directory in (args.mask_dir, args.overlay_dir):
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for path, mask in zip(rgb, masks, strict=True):
            with Image.open(path) as im:
                overlay = _overlay(im.convert("RGB"), mask)
            if args.mask_dir:
                Image.fromarray(mask.astype(np.uint8) * 255).save(args.mask_dir / path.name)
            if args.overlay_dir:
                Image.fromarray(overlay).save(args.overlay_dir / path.name)
            encoder.stdin.write(overlay.tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("Doorway overlay encoding failed")
    tensor_tmp = args.out / "doorway_masks.tmp.pt"
    tensor = save_doorway_masks_tensor(masks.view(np.uint8), tensor_tmp)
    tensor_path = args.out / "doorway_masks.pt"
    tensor_tmp.replace(tensor_path)
    if tensor["backend"] == "torch":
        import torch

        exported = torch.load(tensor_path, map_location="cpu", mmap=True, weights_only=True).numpy()
        if exported.shape != masks.shape or exported.dtype != np.uint8 or exported.max(initial=0) > 1:
            raise ValueError(f"Invalid exported mask tensor: {tensor_path}")
        del exported
    tensor["path"] = str(tensor_path)
    tmp.replace(args.out / "video_doors.mp4")
    if score is not None:
        _write_json(args.out / "doorway_mask_score.json", score)
    _write_json(args.out / "doorway_mask_meta.json", {
        "ok": True, "mode": "flush_opening" if args.mode == "flush-opening" else "two_face_room_entry",
        "occlusion_aware": True, "camera_profile": args.camera_profile,
        "checked_exported_camera": args.calibration_shards is not None,
        "portals": [asdict(p) for p in fits], "n_portals": len(fits), "n_frames": len(rgb),
        "n_nonempty_masks": int(np.count_nonzero(masks.any(axis=(1, 2)))), "tensor": tensor,
    })


def _inspect(scene, depsgraph, layout):
    print("CAMERA", scene.camera, "SIZE", scene.render.resolution_x, scene.render.resolution_y, flush=True)
    meshes = {}
    for obj in scene.objects:
        if obj.type != "MESH" or not obj.name.startswith(("mesh_from_corners", "room_floor", "cutout_trim")):
            continue
        evaluated = obj.evaluated_get(depsgraph)
        vertices = np.array([tuple(evaluated.matrix_world @ v.co) for v in evaluated.data.vertices])
        meshes[obj.name] = vertices
    for portal in layout["doorways"]:
        origin = np.asarray(portal["center"], dtype=float)
        print("PORTAL", portal["id"], origin.tolist(), flush=True)
        for axis in (0, 1):
            for name, vertices in meshes.items():
                if not len(vertices):
                    continue
                ds = vertices[:, axis] - origin[axis]
                us = vertices[:, 1 - axis] - origin[1 - axis]
                subset = (np.abs(ds) < 0.15) & (np.abs(us) < 0.71) & (vertices[:, 2] < 2.6)
                coords = np.unique(np.round(np.stack((ds[subset], us[subset], vertices[subset, 2]), axis=1), 6), axis=0)
                if len(coords):
                    print(axis, name, len(coords), coords[:60].tolist(), flush=True)


def _blender_fixture(bpy):
    """Exercise render projection and animated throat visibility on known meshes."""
    from mathutils import Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = 91, 67
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = 1.0, 1.15

    def cube(position, dims):
        bpy.ops.mesh.primitive_cube_add(size=1, location=position)
        obj = bpy.context.object
        obj.scale = dims
        return obj

    cube((3.05, -.85, 1), (.3, .7, 2))
    cube((3.05, .85, 1), (.3, .7, 2))
    cube((3.05, 0, 2.3), (.3, 2.4, .6))
    cube((3.05, 0, -.2), (.3, 2.4, .4))
    blocker = cube((4, 0, 1), (.08, .42, .6))
    for frame, x in ((1, 4), (2, 2), (3, 3.04)):
        blocker.location.x = x
        blocker.keyframe_insert(data_path="location", frame=frame)
    bpy.ops.object.camera_add(location=(0, 0, 1))
    camera = bpy.context.object
    camera.rotation_euler = Vector((1, 0, 0)).to_track_quat("-Z", "Y").to_euler()
    camera.data.shift_x = .026
    camera.data.shift_y = -.018
    scene.camera = camera
    portal = DoorwayFaces("left-right", (0, 1), (3., 0.), (1., 0.),
                          ((-.1, -.5, .5, 0., 2.), (.2, -.5, .5, 0., 2.)))
    corners = portal.corners()
    counts = []
    for frame in (1, 2, 3):
        scene.frame_set(frame)
        sample = BlenderFrame(scene, bpy.context.evaluated_depsgraph_get(), 91, 67)
        actual = produce_mask(sample, [(portal, corners)])
        expected = _reference_mask(sample, [corners])
        np.testing.assert_array_equal(actual, expected)
        counts.append(int(actual.sum()))
    assert 0 < counts[1] < counts[2] < counts[0], counts
    flush_counts = []
    scene.camera.location.y = -.9
    scene.camera.rotation_euler = Vector((3, .9, 0)).to_track_quat("-Z", "Y").to_euler()
    for frame in (1, 2, 3):
        scene.frame_set(frame)
        sample = BlenderFrame(scene, bpy.context.evaluated_depsgraph_get(), 91, 67)
        actual = produce_mask(sample, [(portal, corners)], "flush-opening")
        expected = _reference_mask(sample, [corners], "flush-opening")
        np.testing.assert_array_equal(actual, expected)
        flush_counts.append(int(actual.sum()))
        if frame == 1:
            strict = produce_mask(sample, [(portal, corners)])
            assert (actual & ~strict).sum() > 0
            assert not (strict & ~actual).any()
    assert 0 < flush_counts[1] < flush_counts[0] == flush_counts[2], flush_counts
    print("BLENDER FIXTURE PASSED", counts, flush_counts, flush=True)


def _peak_rss_kib():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak // 1024 if sys.platform == "darwin" else peak


def main(argv=None):
    import bpy
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blend", type=Path)
    parser.add_argument("--layout", type=Path)
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--fixture", action="store_true")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--rgb-dir", type=Path)
    source.add_argument("--rgb-shards", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--action", choices=("tune", "chunk", "finalize", "audit"), default="chunk")
    parser.add_argument("--mode", choices=("two-face", "flush-opening"), default="two-face")
    parser.add_argument("--camera-profile", choices=("saved-blend", "infinigen-cycles"), default="saved-blend")
    parser.add_argument("--calibration-shards", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--rgb-reference", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--split", choices=("tune", "holdout"), default="tune")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--chunk-size", type=int, default=90)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--mask-dir", type=Path)
    parser.add_argument("--overlay-dir", type=Path)
    args = parser.parse_args(argv)
    if args.fixture:
        _blender_fixture(bpy)
        return
    if args.blend is None or args.layout is None:
        parser.error("--blend and --layout are required for scene masks")
    layout = json.loads(args.layout.read_text())
    bpy.ops.wm.open_mainfile(filepath=str(args.blend))
    scene = bpy.context.scene
    for obj in scene.objects:
        if obj.type == "MESH" and (
            obj.name.lower().startswith("lb_doorway_") or obj.hide_render
            or not obj.visible_camera
            or (args.inspect and obj.name.lower().startswith("mixamo_"))
        ):
            obj.hide_viewport = True
    scene.frame_set(1)
    bpy.context.view_layer.update()
    if args.inspect:
        _inspect(scene, bpy.context.evaluated_depsgraph_get(), layout)
        return
    if args.rgb_dir is None and args.rgb_shards is None:
        parser.error("--rgb-dir or --rgb-shards is required")
    started = time.monotonic()
    fits = fit_doorways(bpy.context.evaluated_depsgraph_get(), layout)
    print("FACES", json.dumps([asdict(p) for p in fits]), flush=True)
    portals = [(p, p.corners()) for p in fits]
    rgb = _frames(args)
    with Image.open(rgb[0]) as image:
        width, height = image.size
    _configure_render_projection(scene, width, height, args.camera_profile)
    calibration = _load_render_calibration(args.calibration_shards, len(rgb), (width, height))
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action in ("tune", "audit"):
        if not args.reference:
            parser.error("--reference is required for tune and audit")
        export = None
        if args.action == "audit":
            import torch

            export = torch.load(args.out / "doorway_masks.pt", map_location="cpu", weights_only=True).numpy()
            if export.shape != (len(rgb), height, width) or export.dtype != np.uint8 or export.max() > 1:
                raise ValueError("Invalid exported binary mask tensor")
            export = export.astype(bool)
        score = _validate(args, bpy, scene, rgb, portals, export, (width, height), calibration)
        if not score["passed"]:
            raise SystemExit(f"Doorway {args.action} reference did not pass")
        if args.action == "audit":
            _write_json(args.out / "doorway_mask_score.json", score)
        return

    signature = hashlib.sha256(
        Path(__file__).read_bytes()
        + Path(__file__).with_name("house_tour_doorways.py").read_bytes()
        + args.layout.read_bytes()
        + json.dumps([
            str(args.blend), args.blend.stat().st_size, args.blend.stat().st_mtime_ns,
            [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in rgb],
            width, height, args.mode, args.camera_profile, [asdict(p) for p in fits],
        ]).encode()
        + (b"".join(arr.tobytes() for arr in calibration) if calibration is not None else b"")
    ).hexdigest()[:20]
    cache = args.out / f"raw-{signature}"
    cache.mkdir(exist_ok=True)
    step = args.chunk_size
    if step <= 0:
        raise ValueError("chunk-size must be positive")
    chunks = [(i, min(len(rgb), i + step)) for i in range(0, len(rgb), step)]
    if args.action == "chunk":
        stop = args.stop if args.stop is not None else len(rgb)
        if (args.start, stop) not in chunks:
            raise ValueError("chunk must match exactly one configured frame range")
        path = cache / f"{args.start:04d}-{stop:04d}.npy"
        data = _load_chunk(path, (stop - args.start, height, width))
        if data is not None:
            print("REUSED", str(path), flush=True)
            return
        data = np.zeros((stop - args.start, height, width), dtype=bool)
        casts = 0
        for i in range(args.start, stop):
            scene.frame_set(i + 1)
            camera = BlenderFrame(scene, bpy.context.evaluated_depsgraph_get(), width, height)
            if calibration is not None:
                _check_render_calibration(camera, calibration, i + 1)
            data[i - args.start] = produce_mask(camera, portals, args.mode)
            casts += camera.casts
            if (i - args.start + 1) % 15 == 0:
                print("MASK_PROGRESS", i + 1, stop, casts, round(time.monotonic() - started, 2), flush=True)
        _write_json(path.with_suffix(".json"), {
            "start": args.start, "stop": stop, "seconds": time.monotonic() - started,
            "peak_rss_kib": _peak_rss_kib(),
            "casts": casts,
        })
        _write_chunk(path, data)
        print("CHUNK", args.start, stop, casts, time.monotonic() - started, flush=True)
        return

    stats = []
    # Avoid several private copies of a potentially multi-GB tensor. The
    # temporary mapping can be reclaimed as file-backed pages under pressure.
    with tempfile.TemporaryFile(dir=args.out) as storage:
        data = np.memmap(storage, mode="w+", shape=(len(rgb), height, width), dtype=bool)
        for start, stop in chunks:
            path = cache / f"{start:04d}-{stop:04d}.npy"
            chunk = _load_chunk(path, (stop - start, height, width))
            if chunk is None or not path.with_suffix(".json").is_file():
                raise ValueError(f"Missing or invalid raw mask chunk: {path}")
            data[start:stop] = chunk
            stats.append(json.loads(path.with_suffix(".json").read_text()))
        data.flush()
        score = None
        if args.reference:
            score = _validate(args, bpy, scene, rgb, portals, data, (width, height), calibration)
            if not score["passed"]:
                raise SystemExit("Doorway holdout reference did not pass")
        _finalize(args, rgb, (width, height), data, score, fits)
        del data
    _write_json(args.out / "doorway_mask_runtime.json", {
        "chunks": stats, "mask_worker_seconds": sum(row["seconds"] for row in stats),
        "scene_ray_casts": sum(row["casts"] for row in stats),
        "peak_rss_kib": max(_peak_rss_kib(),
                            *(row["peak_rss_kib"] for row in stats)),
        "finalize_seconds": time.monotonic() - started,
    })


if __name__ == "__main__":
    main()
