#!/usr/bin/env python3
"""Export an exact-frame RGB/doorway excerpt of a screened stepped turn."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import imageio_ffmpeg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lbmca.synth.house_tour_package import atomic_json, validate_video


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pad-frames", type=int, default=6)
    args = parser.parse_args(argv)
    if args.pad_frames < 0:
        parser.error("--pad-frames must be nonnegative")
    marker = json.loads((args.dataset / "scene_manifest.json").read_text())
    injected = json.loads((args.dataset / "inject_meta.json").read_text())
    gate = injected.get("showcase_acceptance", {})
    selected = gate.get(gate.get("selected_gate"))
    if not selected:
        raise ValueError("No screened stepped turn with visible emote, feet/hips and walk-out")
    actor = injected["actors"][selected["actor_index"]]
    qa = actor["motion"]["motion_qa"]
    if (not actor["validation"]["ok"] or qa["stance_drift_p95_m"] > .02 or qa["stance_drift_max_m"] > .055):
        raise ValueError("Selected turn does not pass evaluated contact and motion checks")
    fps = marker["fps"]
    start = max(1, selected["start_frame"] - args.pad_frames)
    stop = min(marker["n_frames"] + 1, selected["stop_frame"] + args.pad_frames)
    if not start < stop:
        raise ValueError("Empty turn excerpt")
    args.out.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    for source, output in (("video.mp4", "turn.mp4"), ("video_doors.mp4", "turn_doors.mp4")):
        dest = args.out / output
        subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", str(args.dataset / source),
             "-vf", f"trim=start_frame={start - 1}:end_frame={stop - 1},setpts=PTS-STARTPTS",
             "-an", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(dest)], check=True,
        )
        validate_video(dest, stop - start, tuple(marker["size"]), fps)
    metadata = {
        "seed": marker["seed"], "fps": fps, "size": marker["size"],
        "start_frame": start, "stop_frame": stop,
        "start_time_s": (start - 1) / fps, "stop_time_s": (stop - 1) / fps,
        "gate": gate["selected_gate"], "screened_turn": selected,
        "selected_asset_ids": actor.get("selected_asset_ids"),
        "phase_visibility": actor["showcase_visibility"], "evaluated_stance": qa,
        "placement_validation": actor["validation"],
        "notes": "Frame ranges are 1-based half-open. Visibility is screened; review both decoded excerpts.",
    }
    atomic_json(args.out / "turn.json", metadata)
    print(json.dumps({k: metadata[k] for k in ("seed", "start_frame", "stop_frame", "gate")}))


if __name__ == "__main__":
    main()
