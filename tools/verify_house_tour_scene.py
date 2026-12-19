#!/usr/bin/env python3
"""Verify an exported scene and optionally score independently traced apertures."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lbmca.synth.doorway_mask_validation import compare_rgb_aperture
from lbmca.synth.house_tour_batch import validate_scene_package
from lbmca.synth.house_tour_camera_data import HouseTourReader
from lbmca.synth.house_tour_timing import camera_timing


def overlay_residual(rgb, doors, mask):
    """Compare decoded overlay to the tint predicted by this frame's binary mask."""
    base, actual = rgb[::4, ::4], doors[::4, ::4]
    binary = mask[::4, ::4].astype(bool)
    tinted = base * .62 + np.array([0, 220, 255]) * .38
    expected = np.where(binary[..., None], tinted, base)
    error = np.abs(actual - expected).mean(axis=-1)
    tint_signal = np.abs(tinted - base).mean(axis=-1)
    strong = binary & (tint_signal >= 24)
    # Tiny or nearly cyan apertures may be indistinguishable after compression.
    # Where the signal is clear, at most half the predicted tint may be missing.
    ratio = (float(error[strong].sum() / tint_signal[strong].sum())
             if np.count_nonzero(strong) >= 128 else None)
    return error, binary, ratio


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--rgb-holdout", type=Path, help="Independently traced 720p openings")
    parser.add_argument("--decode", action="store_true", help="Decode both videos and compare the overlay to masks")
    args = parser.parse_args(argv)
    marker = json.loads((args.dataset / "scene_manifest.json").read_text())
    frame_count = marker["n_frames"]
    validate_scene_package(args.dataset, run_id=marker["run_id"], seed=marker["seed"],
                           frames=frame_count, fps=marker["fps"], resolution=(1280, 720), verify_hashes=True)
    reader = HouseTourReader(args.dataset)
    masks = reader.masks.numpy()
    if masks.shape != (frame_count, 720, 1280) or masks.max() > 1:
        raise ValueError("Expected one native 720p binary mask per encoded RGB frame")
    if reader.timeline.get("playback_fps", reader.timeline["fps"]) != marker["fps"]:
        raise ValueError("Camera phase and scene manifest playback rates disagree")
    timing = marker.get("camera_timing")
    if timing is not None:
        expected = camera_timing(timing["baseline_frames"], timing["requested_speed_scale"])
        if timing != expected or reader.timeline.get("camera_timing") != timing or timing["output_frames"] != frame_count:
            raise ValueError("Camera timing, phase metadata, and encoded frame count disagree")
    meta = json.loads((args.dataset / "doorway_mask_meta.json").read_text())
    if meta["mode"] != "flush_opening" or not meta["checked_exported_camera"]:
        raise ValueError("Expected production flush-opening masks checked against RGB calibration")
    report = {
        "seed": marker["seed"], "frames": frame_count, "size": marker["size"],
        "fps": marker["fps"], "bytes": marker["bytes"],
        "nonempty_frames": sum(bool(m.any()) for m in masks),
    }
    if report["nonempty_frames"] != meta["n_nonempty_masks"]:
        raise ValueError("Doorway metadata and exported binary masks disagree")

    if args.rgb_holdout:
        traces = json.loads(args.rgb_holdout.read_text())
        if (traces["seed"] != marker["seed"] or traces["frame_count"] != frame_count
                or traces["size"] != marker["size"]):
            raise ValueError("The traced holdout belongs to a different RGB timeline")
        report["rgb_holdouts"] = []
        for frame_id, quad in traces["frames"].items():
            frame = int(frame_id)
            if not 1 <= frame <= frame_count:
                raise ValueError(f"Traced frame {frame} is outside the RGB timeline")
            score = compare_rgb_aperture(masks[frame - 1].astype(bool), quad, traces["tolerance_px"])
            score["passed"] = (score["core_coverage"] >= traces["min_core_coverage"]
                               and score["local_spill_rate"] <= traces["max_local_spill_rate"])
            report["rgb_holdouts"].append({"frame": frame, **score})

    if args.decode:
        sums = np.zeros(2)
        counts = np.zeros(2, dtype=np.int64)
        ratios = {}
        for frame, (rgb, overlay, mask) in enumerate(
            zip(reader.iter_rgb(), reader.iter_rgb(overlay=True), masks, strict=True), 1
        ):
            error, binary, ratio = overlay_residual(rgb, overlay, mask)
            for i, selector in enumerate((binary, ~binary)):
                sums[i] += error[selector].sum()
                counts[i] += selector.sum()
            if ratio is not None:
                ratios[frame] = ratio
        report["overlay_rgb_mae"] = {
            label: float(sums[i] / counts[i]) if counts[i] else None
            for i, label in enumerate(("inside_mask", "outside_mask"))
        }
        report["overlay_frames_checked"] = len(ratios)
        report["overlay_misaligned_frames"] = [f for f, ratio in ratios.items() if ratio > .5]

    report["ok"] = (all(trace["passed"] for trace in report.get("rgb_holdouts", ()))
                    and not report.get("overlay_misaligned_frames"))
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
