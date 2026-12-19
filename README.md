# Infinigen 2 house-tour dataset

Generate procedural furnished houses with Mixamo actors and calibrated **1280×720
Cycles video at 24 fps**. The production pipeline pins `infinigen==2.0.0a5` and
supports **Modal** or **one Linux NVIDIA host**. Use
[`tools/generate_house_tour_dataset.py`](tools/generate_house_tour_dataset.py)
for new datasets.

## Start here

Follow the [production runbook](docs/house_tour_dataset.md) for setup, a
one-scene smoke test, Mixamo asset preparation, and batch launch and resume.
The [Mixamo asset guide](models/mixamo/README.md) explains the catalog and cache.
The Inf1 entry point is retained for old jobs; its instructions are in the
[legacy guide](docs/legacy_inf1.md).

## How a run works

1. Prepare an immutable Mixamo catalog and checksummed FBX cache. Use
   `--full-library` for discovery and `--all-assets` for upfront downloads.
   The token is used only during preparation; render workers do not need it.
2. Pin `batch.json` with `--plan`, `--count`, and the catalog checksum. Scene
   layouts, camera routes, and casts vary by seed and are reproducible. Skin and
   action candidates can repeat, and placement checks can reject them; a
   translating emote is not guaranteed by default. `--room-count` is a batch
   setting, not a random range.
3. Submit first with `--partition-index 0`, then scale with `--all-partitions`
   after verifying a pilot. `--cpu-budget` and `--gpu-budget` bound parallel work
   across scenes and render shards. Infinigen build and actor injection each
   reserve four CPUs per active stage. Reuse the same batch and work paths to
   resume. The runbook gives 10,000-scene commands and measured pilot results.

## What each scene contains

- Clean `video.mp4`, flush-opening `video_doors.mp4`, and aligned binary
  `doorway_masks.pt`.
- `camera_trajectory.npz` with frame IDs, intrinsics, and camera-to-world poses.
- `camera_segments.json` with exact room-orbit and transit frame ranges.
  The tour visits the largest connected room component; tight rooms can get a
  partial orbit or a single viewpoint. Transit can pass through earlier rooms.
- `scene_manifest.json` with artifact checksums and timing. For actor scenes,
  `asset_selection.json` and `inject_meta.json` record sampled assets and
  validated motion.

The camera defaults to **0.85×** its baseline speed; actor playback stays at
native speed. At 24 fps, a 720-frame baseline yields 847 rendered frames.
