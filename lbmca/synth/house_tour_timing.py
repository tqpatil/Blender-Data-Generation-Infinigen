"""Canonical camera pacing for scene identity and Blender retiming."""

import math


DEFAULT_CAMERA_SPEED_SCALE = 0.85


def camera_timing(base_frames: int, speed_scale: float) -> dict:
    if type(base_frames) is not int or base_frames < 2:
        raise ValueError("Camera pacing requires at least two baseline frames")
    if not math.isfinite(speed_scale) or not 0 < speed_scale <= 1:
        raise ValueError("camera speed scale must be in (0, 1]")
    intervals = (base_frames - 1) / speed_scale
    if not math.isfinite(intervals) or intervals > 2**20:
        raise ValueError("Camera pacing exceeds the supported Blender frame range")
    output_frames = 1 + round(intervals)
    return {
        "baseline_frames": base_frames,
        "output_frames": output_frames,
        "requested_speed_scale": float(speed_scale),
        "realized_speed_scale": (base_frames - 1) / (output_frames - 1),
    }


def retimed_frame(frame: float, base_frames: int, output_frames: int) -> float:
    return 1 + (frame - 1) * (output_frames - 1) / (base_frames - 1)
