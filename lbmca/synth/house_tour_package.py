"""Frame-exact RGB shard IO and publication checks for a house-tour package."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np


PACKAGE_FILES = (
    "video.mp4", "video_doors.mp4", "doorway_masks.pt", "camera_trajectory.npz",
    "camera_segments.json", "doorways.json", "doorway_mask_meta.json", "doorway_mask_runtime.json",
)


def atomic_json(path: Path, value) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def validate_render_shard(camera: Path, first: int, last: int, size: tuple[int, int]):
    """Reject missing/extraneous RGB or calibration before allowing downstream work."""
    from PIL import Image

    frames = sorted(camera.glob("*.png"))
    if not 1 <= first <= last or [p.stem for p in frames] != [f"{i:04d}" for i in range(first, last + 1)]:
        raise ValueError(f"{camera}: expected exactly RGB frames {first}–{last}")
    for path in frames:
        with Image.open(path) as im:
            if im.size != size:
                raise ValueError(f"{path}: expected RGB size {size}, got {im.size}")
    with np.load(camera / "camera.npz", allow_pickle=False) as data:
        k, t, hw = data["K"], data["T"], data["HW"]
    n = len(frames)
    if (k.shape != (n, 3, 3) or t.shape != (n, 4, 4) or hw.shape != (n, 2)
            or not np.all(hw == tuple(reversed(size))) or not np.isfinite(k).all()
            or not np.isfinite(t).all() or np.any(k[:, (0, 1), (0, 1)] <= 0)
            or not np.allclose(k[:, 2, :], [0, 0, 1], atol=1e-6, rtol=0)
            or not np.allclose(t[:, 3, :], [0, 0, 0, 1], atol=1e-6, rtol=0)):
        raise ValueError(f"{camera}: missing or invalid render calibration")
    return frames, (k, t, hw)


def render_shard_sequence(root: Path, n_frames: int, size: tuple[int, int]):
    spans = []
    for shard in root.iterdir():
        if match := re.fullmatch(r"f(\d+)_(\d+)", shard.name):
            spans.append((*map(int, match.groups()), shard))
    frames, tables = [], []
    for first, last, shard in sorted(spans):
        if first != len(frames) + 1 or last > n_frames:
            raise ValueError(f"{shard}: gap, overlap, or out-of-range shard")
        images, table = validate_render_shard(shard / "Camera", first, last, size)
        frames.extend(images)
        tables.append(table)
    if len(frames) != n_frames or not frames:
        raise ValueError(f"{root}: expected {n_frames} RGB frames, found {len(frames)}")
    return frames, dict(zip(("K", "T", "HW"), map(np.concatenate, zip(*tables, strict=True))))


def encode_rgb_sequence(frames, output: Path, size: tuple[int, int], fps: int):
    from PIL import Image

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
           "-video_size", f"{size[0]}x{size[1]}", "-framerate", str(fps), "-i", "pipe:0",
           "-c:v", "libx264", "-threads", "2", "-crf", "20", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(output)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for path in frames:
            with Image.open(path) as im:
                if im.size != size:
                    raise ValueError(f"Changed render size: {path}")
                encoder.stdin.write(im.convert("RGB").tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f"RGB video encoding failed: {output}")


def validate_video(path: Path, n_frames: int, size: tuple[int, int], fps: int) -> None:
    output = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,avg_frame_rate,nb_frames", "-of", "json", str(path),
    ])
    stream, = json.loads(output)["streams"]
    if ((stream["width"], stream["height"]) != tuple(size)
            or Fraction(stream["avg_frame_rate"]) != fps or int(stream["nb_frames"]) != n_frames):
        raise ValueError(f"{path}: incorrect encoded frame count, size, or frame rate: {stream}")


def validated_phases(payload, n_frames: int):
    phases = payload.get("segments")
    if not isinstance(phases, list) or not phases:
        raise ValueError("Missing camera segment timeline")
    next_frame = 1
    for phase in phases:
        start, stop = phase.get("start_frame"), phase.get("stop_frame")
        if (type(start) is not int or type(stop) is not int or start != next_frame
                or not start < stop <= n_frames + 1):
            raise ValueError(f"Gap, overlap or invalid camera segment: {phase}")
        next_frame = stop
    if next_frame != n_frames + 1:
        raise ValueError("Camera segments do not cover every rendered frame")
    return phases


def package_inventory(directory: Path, names=PACKAGE_FILES):
    """Manifest checksums use a bounded buffer even for multi-GB masks."""
    inventory = {}
    for name in names:
        path = directory / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing package artifact: {path}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        inventory[name] = {"bytes": path.stat().st_size, "sha256": digest}
    return inventory
