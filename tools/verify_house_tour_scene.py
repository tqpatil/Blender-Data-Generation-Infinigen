#!/usr/bin/env python3
"""Verify an exported scene and optionally score independently traced apertures."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lbmca.synth.doorway_mask_validation import compare_rgb_aperture
from lbmca.synth.house_tour_batch import validate_scene_package
from lbmca.synth.house_tour_camera_data import HouseTourReader
from lbmca.synth.house_tour_timing import camera_timing


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--rgb-holdout", type=Path, help="Independently traced 720p openings")
    parser.add_argument("--decode", action="store_true", help="Decode the RGB video to verify its frame count, size and FPS")
    args = parser.parse_args(argv)
    marker = json.loads((args.dataset / "scene_manifest.json").read_text())
    frame_count = marker["n_frames"]
    validate_scene_package(args.dataset, run_id=marker["run_id"], seed=marker["seed"],
                           frames=frame_count, fps=marker["fps"], resolution=(1280, 720), verify_hashes=True)
    reader = HouseTourReader(args.dataset)
    if reader.timeline["frame_count"] != frame_count:
        raise ValueError("Camera phase and scene manifest frame counts disagree")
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
        "fps": marker["fps"], "bytes": marker["bytes"], "nonempty_frames": 0,
    }
    mask_count = 0
    for mask in reader.iter_masks():
        if mask.shape != (720, 1280) or mask.max() > 1:
            raise ValueError("Expected native 720p binary doorway masks")
        mask_count += 1
        report["nonempty_frames"] += bool(mask.any())
    if mask_count != frame_count:
        raise ValueError("Expected one mask per camera row")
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
            mask = reader.read_masks(frame - 1, frame)[0].view(bool)
            score = compare_rgb_aperture(mask, quad, traces["tolerance_px"])
            score["passed"] = (score["core_coverage"] >= traces["min_core_coverage"]
                               and score["local_spill_rate"] <= traces["max_local_spill_rate"])
            report["rgb_holdouts"].append({"frame": frame, **score})

    if args.decode:
        report["decoded_rgb_frames"] = sum(1 for _ in reader.iter_rgb())

    report["ok"] = all(trace["passed"] for trace in report.get("rgb_holdouts", ()))
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
