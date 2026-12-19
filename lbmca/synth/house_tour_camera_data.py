"""Read exact, aligned RGB, doorway-mask, and pose slices from a scene package.

Example:
    python -m lbmca.synth.house_tour_camera_data /path/to/dataset \
        --phase phase-001 --out /tmp/phase-001
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import itertools
import json
import math
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from lbmca.synth.house_tour_batch import LEGACY_MASK_NAME, MASK_ARCHIVE_NAME
from lbmca.synth.house_tour_camera_phases import SEGMENTS_NAME, load_camera_segments
from lbmca.synth.house_tour_mask_archive import MaskArchive


TRAJECTORY_NAME = "camera_trajectory.npz"
_CALIBRATION = ("frame_id", "K", "T", "HW")


def _validate_trajectory(frame_id, K, T, HW):
    n = len(frame_id)
    if (frame_id.dtype.kind not in "iu" or not np.array_equal(frame_id, np.arange(1, n + 1))
            or n < 2 or K.shape != (n, 3, 3) or T.shape != (n, 4, 4) or HW.shape != (n, 2)
            or HW.dtype.kind not in "iu" or np.any(HW <= 0) or not np.all(HW == HW[0])
            or K.dtype.kind != "f" or T.dtype.kind != "f"
            or not np.isfinite(K).all() or not np.isfinite(T).all()
            or np.any(K[:, (0, 1), (0, 1)] <= 0)
            or not np.allclose(K[:, 2, :], [0, 0, 1], atol=1e-6, rtol=0)
            or not np.allclose(T[:, 3, :], [0, 0, 0, 1], atol=1e-6, rtol=0)):
        raise ValueError("Invalid global camera trajectory: expected ordered frames 1..N and matching K/T/HW")


def write_camera_trajectory(path, *, frame_id, K, T, HW):
    """Write calibration already merged from the RGB shards actually selected.

    K is in pixels, T is OpenCV camera-to-world (+x right, +y down,
    +z forward), and HW is per-frame (height, width). Rows are passed through
    unchanged from Infinigen's RGB render; never recompute from a saved blend.
    """
    path = Path(path)
    _validate_trajectory(frame_id, K, T, HW)
    tmp = path.with_suffix(".npz.tmp")
    try:
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, frame_id=frame_id, K=K, T=T, HW=HW)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _iter_video(path, *, start, stop, total, hw, fps):
    from imageio_ffmpeg import read_frames

    # Decode in presentation order from video frame zero. No timestamp seeking,
    # target FPS resampling, or keyframe alignment can move the slice boundary.
    decoder = read_frames(str(path), output_params=[
        "-map", "0:v:0", "-fps_mode", "passthrough", "-threads", "1",
    ])
    try:
        metadata = next(decoder)
        if (tuple(metadata["size"]) != hw[::-1]
                or not math.isclose(metadata["fps"], fps, abs_tol=.005, rel_tol=0)):
            raise ValueError(f"{path}: video dimensions or FPS disagree with the camera timeline")
        decoded = 0
        for raw in itertools.islice(decoder, start, stop):
            decoded += 1
            yield np.frombuffer(raw, dtype=np.uint8).reshape(*hw, 3)
        if decoded != stop - start:
            raise ValueError(f"{path}: video ended before requested frame {stop}")
        if stop == total and next(decoder, None) is not None:
            raise ValueError(f"{path}: video has extra frames past the camera timeline")
    finally:
        decoder.close()


@dataclass(frozen=True)
class CameraPhaseSlice:
    phase: dict
    frame_id: np.ndarray
    K: np.ndarray
    T: np.ndarray
    HW: np.ndarray
    masks: Any  # CPU torch.uint8 tensor for just this phase
    _directory: Path
    _total_frames: int
    _fps: float

    @property
    def frame_slice(self):
        return slice(self.phase["start_frame"] - 1, self.phase["stop_frame"] - 1)

    def iter_rgb(self):
        """Yield one decoded uint8 HWC frame per pose/mask row."""
        span = self.frame_slice
        yield from _iter_video(
            self._directory / "video.mp4",
            start=span.start, stop=span.stop, total=self._total_frames,
            hw=tuple(self.HW[0]), fps=self._fps,
        )


class HouseTourReader:
    """Open a published dataset directory and select a phase by its ID."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.timeline = load_camera_segments(self.directory / SEGMENTS_NAME)
        with np.load(self.directory / TRAJECTORY_NAME, allow_pickle=False) as archive:
            self.trajectory = {name: archive[name] for name in _CALIBRATION}
        _validate_trajectory(**self.trajectory)
        n = self.timeline["frame_count"]
        if n != len(self.trajectory["frame_id"]):
            raise ValueError("Camera segments and trajectory have different frame counts")
        self._mask_shape = (n, *self.trajectory["HW"][0])
        archive = self.directory / MASK_ARCHIVE_NAME
        self._archive = MaskArchive(archive, expected_shape=self._mask_shape) if archive.exists() else None
        self._legacy_masks = None
        if self._archive is None:
            import torch

            self._legacy_masks = torch.load(
                self.directory / LEGACY_MASK_NAME, map_location="cpu", weights_only=True, mmap=True,
            )
            if (not isinstance(self._legacy_masks, torch.Tensor) or self._legacy_masks.dtype != torch.uint8
                    or tuple(self._legacy_masks.shape) != self._mask_shape):
                raise ValueError("Doorway masks do not match the global camera dimensions or frame count")

    def read_masks(self, start=0, stop=None):
        """Return uint8 masks for a zero-based half-open range."""
        stop = self._mask_shape[0] if stop is None else stop
        if not 0 <= start <= stop <= self._mask_shape[0]:
            raise ValueError("Invalid doorway mask frame range")
        if self._archive is not None:
            return self._archive.read(start, stop)
        return self._legacy_masks[start:stop].numpy()

    def iter_masks(self):
        """Yield one binary uint8 mask at a time with bounded memory."""
        if self._archive is not None:
            for block in self._archive.iter_blocks():
                yield from block
        else:
            yield from self._legacy_masks.numpy()

    @property
    def masks(self):
        """Return the full torch.uint8 timeline; prefer slices for large tours."""
        import torch

        return self._legacy_masks if self._archive is None else torch.from_numpy(self.read_masks())

    def iter_rgb(self):
        """Decode the complete original RGB timeline in presentation order."""
        n = self.timeline["frame_count"]
        yield from _iter_video(
            self.directory / "video.mp4",
            start=0, stop=n, total=n, hw=tuple(self.trajectory["HW"][0]),
            fps=self.timeline.get("playback_fps", self.timeline["fps"]),
        )

    def read_phase(self, phase_id):
        import torch

        phase = next((p for p in self.timeline["segments"] if p["phase_id"] == phase_id), None)
        if phase is None:
            raise KeyError(f"No camera phase {phase_id!r}")
        span = slice(phase["start_frame"] - 1, phase["stop_frame"] - 1)
        return CameraPhaseSlice(
            phase=dict(phase), **{k: v[span] for k, v in self.trajectory.items()},
            masks=torch.from_numpy(self.read_masks(span.start, span.stop)), _directory=self.directory,
            _total_frames=self.timeline["frame_count"],
            _fps=self.timeline.get("playback_fps", self.timeline["fps"]),
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="published scene dataset directory")
    parser.add_argument("--phase", required=True, help="phase_id in camera_segments.json")
    parser.add_argument("--out", required=True, type=Path, help="new directory for the extracted slice")
    args = parser.parse_args(argv)
    phase = HouseTourReader(args.directory).read_phase(args.phase)
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp) / "slice"
        stage.mkdir()
        rgb = np.lib.format.open_memmap(
            stage / "rgb.npy", mode="w+", dtype=np.uint8,
            shape=(len(phase.frame_id), int(phase.HW[0, 0]), int(phase.HW[0, 1]), 3),
        )
        for i, frame in enumerate(phase.iter_rgb()):
            rgb[i] = frame
        rgb.flush()
        del rgb
        np.save(stage / "doorway_masks.npy", phase.masks.numpy(), allow_pickle=False)
        np.savez_compressed(stage / TRAJECTORY_NAME, **{k: getattr(phase, k) for k in _CALIBRATION})
        (stage / "camera_segment.json").write_text(json.dumps(phase.phase, indent=2) + "\n")
        stage.rename(args.out)


if __name__ == "__main__":
    main()
