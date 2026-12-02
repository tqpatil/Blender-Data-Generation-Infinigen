"""Pack synthetic renders into MultiCamVideo layout + Unreal-style extrinsics."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np


_OPENCV_TO_BLENDER_AXES = np.diag([1.0, -1.0, -1.0, 1.0])


def c2w_opencv_to_blender(c2w: np.ndarray) -> np.ndarray:
    """Convert OpenCV (+Z forward, +Y down) c2w to Blender (-Z forward, +Y up)."""
    m = np.asarray(c2w, dtype=np.float64).reshape(4, 4)
    return m @ _OPENCV_TO_BLENDER_AXES


def c2w_blender_to_opencv(c2w: np.ndarray) -> np.ndarray:
    """Convert Blender camera c2w to the canonical OpenCV planner convention."""
    m = np.asarray(c2w, dtype=np.float64).reshape(4, 4)
    return m @ _OPENCV_TO_BLENDER_AXES


def format_matrix_string(mat4: np.ndarray) -> str:
    """Format a 4x4 as MultiCam `camera_extrinsics.json` string rows."""
    m = np.asarray(mat4, dtype=np.float64).reshape(4, 4)
    parts = []
    for r in range(4):
        row = " ".join(f"{float(m[r, c]):g}" for c in range(4))
        parts.append(f"[{row}]")
    return " ".join(parts) + " "


def c2w_opencv_to_multicam_raw(
    c2w: np.ndarray, translation_scale: float = 100.0
) -> np.ndarray:
    """Inverse of `pose_cosmos.multicam_raw_to_c2w` (+ transpose used by loader).

    Input: OpenCV camera-to-world 4x4 (meters).
    Output: raw matrix that `parse_matrix` + loader reconstructs as c2w.
    """
    m = np.asarray(c2w, dtype=np.float64).copy()
    m[:3, 3] *= float(translation_scale)
    m[:3, 1] *= -1.0
    # Inverse of column reorder [1, 2, 0, 3]
    reordered = m[:, [2, 0, 1, 3]]
    # Loader does mat = raw.T
    return reordered.T


def write_extrinsics_json(
    out_path: Path,
    poses_c2w: dict[str, np.ndarray],
    *,
    translation_scale: float = 100.0,
) -> dict[str, Any]:
    """Write frame0..frameT-1 × cam01..camN extrinsics.

    poses_c2w: cam_id -> (T, 4, 4) OpenCV c2w in meters.
    """
    cam_ids = sorted(poses_c2w.keys(), key=lambda k: int(k.replace("cam", "")))
    T = int(min(poses_c2w[c].shape[0] for c in cam_ids))
    data: dict[str, Any] = {}
    for t in range(T):
        frame: dict[str, str] = {}
        for cam in cam_ids:
            raw = c2w_opencv_to_multicam_raw(
                poses_c2w[cam][t], translation_scale=translation_scale
            )
            frame[cam] = format_matrix_string(raw)
        data[f"frame{t}"] = frame
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2))
    return {"num_frames": T, "cam_ids": cam_ids, "path": str(out_path)}


def look_at_c2w(
    eye: np.ndarray,
    target: np.ndarray,
    up: np.ndarray | None = None,
) -> np.ndarray:
    """OpenCV camera-to-world: +X right, +Y down, +Z forward."""
    eye = np.asarray(eye, dtype=np.float64).reshape(3)
    target = np.asarray(target, dtype=np.float64).reshape(3)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up is None else np.asarray(up, dtype=np.float64)
    forward = target - eye
    n = np.linalg.norm(forward)
    if n < 1e-8:
        forward = np.array([1.0, 0.0, 0.0])
    else:
        forward = forward / n
    # OpenCV: Z forward, Y down → world up is -Y_cam when Z is horizontal...
    # Use right-handed OpenCV: z = forward, x = forward × world_up (then flip), y = z × x
    world_up = up / (np.linalg.norm(up) + 1e-12)
    right = np.cross(forward, world_up)
    rn = np.linalg.norm(right)
    if rn < 1e-8:
        world_up = np.array([0.0, 1.0, 0.0])
        right = np.cross(forward, world_up)
        rn = np.linalg.norm(right)
    right = right / (rn + 1e-12)
    down = np.cross(forward, right)  # OpenCV Y
    R = np.stack([right, down, forward], axis=1)  # columns = cam axes in world
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = R
    c2w[:3, 3] = eye
    return c2w


def pairwise_baselines_frame0(poses_c2w: dict[str, np.ndarray]) -> dict[str, float]:
    cams = sorted(poses_c2w.keys(), key=lambda k: int(k.replace("cam", "")))
    centers = {c: poses_c2w[c][0, :3, 3] for c in cams}
    out: dict[str, float] = {}
    best = ("", 0.0)
    for i, a in enumerate(cams):
        for b in cams[i + 1 :]:
            d = float(np.linalg.norm(centers[a] - centers[b]))
            out[f"{a}-{b}"] = d
            if d > best[1]:
                best = (f"{a}-{b}", d)
    out["max_pair"] = best[1]
    out["max_pair_ids"] = best[0]  # type: ignore[assignment]
    out["mean_pair"] = float(np.mean([v for k, v in out.items() if k.startswith("cam")]))
    return out


def frames_to_mp4(
    frame_dir: Path,
    out_mp4: Path,
    *,
    fps: int = 24,
    pattern: str = "%04d.png",
) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(frame_dir / pattern),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def pack_scene(
    scene_dir: Path,
    poses_c2w: dict[str, np.ndarray],
    frame_roots: dict[str, Path],
    *,
    meta: dict[str, Any] | None = None,
    fps: int = 24,
    translation_scale: float = 100.0,
) -> dict[str, Any]:
    """Write cameras/ + videos/ + meta.json for one scene."""
    scene_dir = Path(scene_dir)
    cams_dir = scene_dir / "cameras"
    vids_dir = scene_dir / "videos"
    if scene_dir.exists():
        shutil.rmtree(scene_dir)
    cams_dir.mkdir(parents=True, exist_ok=True)
    vids_dir.mkdir(parents=True, exist_ok=True)

    ext = write_extrinsics_json(
        cams_dir / "camera_extrinsics.json",
        poses_c2w,
        translation_scale=translation_scale,
    )
    videos = []
    for cam, root in sorted(frame_roots.items(), key=lambda kv: kv[0]):
        dest = vids_dir / f"{cam}.mp4"
        frames_to_mp4(Path(root), dest, fps=fps)
        videos.append({"cam": cam, "path": str(dest), "bytes": dest.stat().st_size})

    baselines = pairwise_baselines_frame0(poses_c2w)
    payload = {
        "scene_dir": str(scene_dir),
        "extrinsics": ext,
        "videos": videos,
        "baselines_m": baselines,
        "meta": meta or {},
    }
    (scene_dir / "meta.json").write_text(json.dumps(payload, indent=2, default=str))
    return payload


def make_lb_ego_exo_poses(
    *,
    num_frames: int = 25,
    room_size: tuple[float, float, float] = (6.0, 8.0, 3.0),
    num_cams: int = 10,
) -> dict[str, np.ndarray]:
    """Scripted large-baseline + ego-exo camera set in a room (meters, OpenCV c2w).

    cam01: ego (head-height walk along +Y)
    cam02-10: exo corner / wall cameras, large baselines at frame0
    """
    W, D, H = room_size
    cx, cy = W / 2.0, D / 2.0
    poses: dict[str, np.ndarray] = {}

    # Ego path: walk along room length
    ego = []
    for t in range(num_frames):
        u = t / max(num_frames - 1, 1)
        eye = np.array([cx + 0.3 * math.sin(2 * math.pi * u), 1.2 + u * (D - 2.4), 1.55])
        tgt = eye + np.array([0.15 * math.sin(2 * math.pi * u), 1.0, -0.05])
        ego.append(look_at_c2w(eye, tgt))
    poses["cam01"] = np.stack(ego, axis=0)

    # Static exo anchors at corners / mid-walls (slight pan over time)
    anchors = [
        (0.4, 0.4, 1.4),
        (W - 0.4, 0.4, 1.6),
        (0.4, D - 0.4, 1.5),
        (W - 0.4, D - 0.4, 1.7),
        (cx, 0.35, 1.8),
        (cx, D - 0.35, 1.3),
        (0.35, cy, 1.6),
        (W - 0.35, cy, 1.55),
        (cx + 1.5, cy - 1.0, 2.2),  # elevated
    ]
    center = np.array([cx, cy, 1.2])
    for i, eye0 in enumerate(anchors[: num_cams - 1]):
        cam = f"cam{i + 2:02d}"
        traj = []
        eye_base = np.asarray(eye0, dtype=np.float64)
        for t in range(num_frames):
            u = t / max(num_frames - 1, 1)
            # small orbit / height sway so videos are not identical stills
            ang = 0.08 * math.sin(2 * math.pi * u + i)
            eye = eye_base + np.array(
                [0.15 * math.sin(ang), 0.15 * math.cos(ang), 0.05 * math.sin(2 * math.pi * u)]
            )
            tgt = center + np.array([0.2 * math.sin(u + i), 0.2 * math.cos(u), 0.0])
            traj.append(look_at_c2w(eye, tgt))
        poses[cam] = np.stack(traj, axis=0)
    return poses
