# Calibrated house-tour dataset

The production pipeline renders clean RGB and a flush-opening doorway overlay at **1280×720, 24 fps**. A pixel belongs to the overlay when its ray reaches the camera-facing doorway opening without a foreground obstruction. The far jamb does not shrink the opening. The masks use the camera calibration exported during the same Cycles run; saved-blend camera settings are not a substitute.

## Setup

- Install Python 3.11+, Modal, and FFmpeg/FFprobe. Authenticate Modal with `modal setup`. The Modal image installs the pinned Infinigen wheel and house-tour source revision declared in `modal/modal_synth_infinigen_house_tour.py`.
- Use a dedicated Modal Volume for a new dataset. Export `HOUSE_TOUR_VOLUME` with the same value for submission, status, and download. Confirm GPU concurrency and persistent storage for your account before submitting multiple partitions.
- Keep Mixamo credentials in the asset-prep process environment only; do not put them in the command line, repository, scene metadata, or render worker configuration. The pipeline can prepare missing FBXs after sampling; a warm cache does not require credentials.

```bash
modal volume create my-house-tours
export HOUSE_TOUR_VOLUME=my-house-tours
```

## Pin and prepare Mixamo assets

`lbmca/synth/mixamo_house_tour_catalog.json` is a small, pinned pilot catalog.
For a larger dataset, discover more skin and stationary-emote candidates while
retaining the curated locomotion and transition candidates. Keep the resulting
catalog immutable after submission. Motion checks still reject incompatible
rigs, ungrounded poses, and routes that cannot fit.

```bash
# MIXAMO_TOKEN, if necessary, must already be in this process's environment.
python tools/pin_house_tour_catalog.py \
  --version training-v1 --out /tmp/house-assets/catalog.json \
  --skins 48 --emotes 96
```

An immutable scene ID and the catalog fingerprint determine the random skin,
emote, and locomotion candidates. Different scenes sample independently;
individual assets can recur across scenes. Actual selections, unused candidate
slots, and rejections are recorded separately. On a retry, an existing
selection and its checksums are reused. The shared cache validates downloaded
FBXs, locks concurrent requests for the same asset, and keys exports by upstream
product, rig, export settings, and file checksum. Render workers only read it.

A dry selection pass using an expanded catalog produced 128 distinct casts
across 128 scene IDs (52 distinct skins and 99 stationary emotes sampled).
Individual pairings recurred, and retries reproduced the same selection.
These are sampled candidates, not a count of actors that passed placement.

## Submit and resume

Set `ASSETS` to the catalog/cache path inside the render container. First pin
the batch configuration locally with `--plan`. For the full batch, warm the
finite catalog once, then upload it once. `--local-dir` can bootstrap known,
checksum-matching FBXs; add `--offline` to prohibit upstream requests.

```bash
export ASSETS=/mnt/temp-data-volume/LBMCA/mixamo_assets/training-v1
CATALOG_SHA=$(shasum -a 256 /tmp/house-assets/catalog.json | cut -d' ' -f1)
python tools/generate_house_tour_dataset.py --out-dir runs/training-v1 \
  --plan --count 10000 --start-seed 20261206 --partition-size 16 \
  --frames 720 --samples 96 --shards 8 \
  --asset-catalog "$ASSETS/catalog.json" --mixamo-pool "$ASSETS/cache" \
  --catalog-sha256 "$CATALOG_SHA"
python tools/prepare_house_tour_assets.py --catalog /tmp/house-assets/catalog.json \
  --all-assets \
  --cache-dir /tmp/house-assets/cache --local-dir models/mixamo/realistic
modal volume put "$HOUSE_TOUR_VOLUME" /tmp/house-assets/catalog.json LBMCA/mixamo_assets/training-v1/catalog.json
modal volume put "$HOUSE_TOUR_VOLUME" /tmp/house-assets/cache LBMCA/mixamo_assets/training-v1/
python tools/generate_house_tour_dataset.py --out-dir runs/training-v1 --partition-index 0
python tools/generate_house_tour_dataset.py --out-dir runs/training-v1 --partition-index 0 --status
python tools/generate_house_tour_dataset.py --out-dir runs/training-v1 --partition-index 0 --download-only
```

For 10,000 scenes at 16 per partition, there are 625 partitions, indexed
`0`–`624`. Start with partition `0` and verify its packages. Then submit
bounded windows with `--partition-index START --submit-partitions N`;
use the same flags with `--status` and `--download-only` to observe or retrieve
each window. Resubmit an incomplete window with the same options and output
directory; completed packages are reused. Start the next window only when the
current window's resource use and yield are understood. For example, after
the first partition passes:

```bash
python tools/generate_house_tour_dataset.py --out-dir runs/training-v1 \
  --partition-index 1 --submit-partitions 4
python tools/generate_house_tour_dataset.py --out-dir runs/training-v1 \
  --partition-index 1 --submit-partitions 4 --status
python tools/generate_house_tour_dataset.py --out-dir runs/training-v1 \
  --partition-index 1 --submit-partitions 4 --download-only
```

For a quick end-to-end smoke on an empty house:

```bash
python tools/generate_house_tour_dataset.py --out-dir runs/empty-smoke \
  --count 1 --room-count 4 --frames 180 --samples 33 --shards 4 --no-mixamos
```

For an actor smoke, use `--count 1` with the prepared cache and a distinct
output directory. Add `--require-transitions` if you want to reject scenes
that do not show both a translating emote with a return and one that walks
onward. This mode searches for visible joins and requires at least eight
camera-visible frames of the emote and eight of its join for each intent
in the placement validation. Review the rendered actor in the final video:
the placement visibility estimate is based on the camera frustum and static
occlusion, not a guarantee of render-time visibility. Motion accepted into a
scene still has to pass evaluated foot, pose, and collision tests; unqualified
clips are recorded, not silently counted as translating motion.

The same batch config and partition index resume previously submitted work;
do not rerun `--plan` in a different directory without pinning the same base
seed and options. A submission supervises a bounded number of partitions
(`--submit-partitions`, at most eight). Each partition handles one scene at a
time, using up to `--shards` A10 render workers plus a bounded wave of CPU
mask workers. Stage failures and pending items remain visible in status.
For a small pilot, use `--batch-config runs/training-v1/batch.json --partition-index 0`
in place of `--all-assets` to prepare just the selected partition. Prepare
additional partitions before submitting them. Do not repoint an existing
batch to another catalog or overwrite an asset blob.

## Package and camera phases

Each scene is published as one `dataset/` directory, with `scene_manifest.json`
written at publication. The manifest includes artifact sizes, SHA-256 checksums,
and production configuration identity. Downloads verify the manifest before
marking a scene complete.

- `video.mp4`: clean RGB; `video_doors.mp4`: same timeline with a cyan overlay.
- `doorway_masks.pt`: PyTorch `uint8 [N,720,1280]` with values 0 or 1.
- `camera_trajectory.npz`: `frame_id[N]`, intrinsics `K[N,3,3]`, camera-to-world
  `T[N,4,4]`, and `HW[N,2]`. `T` uses OpenCV camera axes (right, down, forward)
  in the Blender world frame. Translation is in scene meters. `K` uses pixels.
- `camera_segments.json`: ordered `orbit` and `transit` segments, room and visit IDs,
  shared RRT anchors, transit doorway hops, and orbit fallbacks. Start and stop
  are **1-based, half-open**. The frame at an exact exit anchor belongs to the
  incoming orbit; the next frame is transit. `orbit_end_frame_inclusive` is
  `stop_frame - 1`. Point-only visits are marked and have no orbit segment.
- `asset_selection.json` and `inject_meta.json` for actor scenes: sampled asset
  candidates, qualified/accepted actor motions, and clearance diagnostics.

For any segment, `i = start_frame - 1` and `j = stop_frame - 1` apply unchanged to
RGB frame indices, masks, and every per-frame pose array. Keep `frame_id[i:j]`
when exporting a segment so it can be joined back to the full trajectory.
Do not use MP4 keyframe seeks as exact segment boundaries: decode and select
frames by index, or use the package reader.

```bash
# Get the available room visits, orbit ranges, and transit ranges.
python -m json.tool runs/training-v1/scenes/scene_00000000/camera_segments.json

# Extract exact decoded RGB, binary masks, intrinsics, and poses for one range.
python -m lbmca.synth.house_tour_camera_data runs/training-v1/scenes/scene_00000000 \
  --phase phase-001 --out /tmp/house-tour-phase-001
```

The slice reader requires NumPy, PyTorch, and `imageio-ffmpeg`. Add `--overlay`
to extract the cyan-overlay frames. The extracted `camera_trajectory.npz`
retains the original frame IDs. The source MP4s and source trajectory remain
the way to consume the full, unsegmented tour (`HouseTourReader.iter_rgb()`
streams that timeline in presentation order).

Run `python tools/verify_house_tour_scene.py path/to/dataset --decode` to verify
downloaded checksums, binary masks, and the two decoded timelines. The decode
check compares each overlay to the tint predicted by its corresponding mask,
allowing for codec noise and skipping apertures too small or too close to the
tint color to measure reliably. On a matching seed and timeline,
`--rgb-holdout path/to/traces.json` also applies
the independent opening coverage/spill criteria.

## Capacity and failure recovery

The masks alone are about **6.64 TB** for 10,000 × 720 frames, or **13.27 TB**
for 1,440 frames, before any storage-layer compression. Add both videos,
sidecars, temporary render shards, Blender files, and mask checkpoints when
budgeting storage. Final packages omit duplicate frame PNG trees. Production
cleans scoped render shards and mask checkpoints after the package is committed;
the acceptance pilot can retain them for diagnosis. For capacity beyond one
volume, assign separate batch partitions and local output indexes to dedicated
volumes, each with a read-only copy of the same prepared cache.

Use the pilot’s GPU shard seconds, CPU mask-worker seconds,
`doorway_mask_runtime.json`, and manifest bytes to estimate a real run at the
chosen frame count and sample budget. GPU shards run concurrently, so sum GPU
worker time for cost and use scene wall time and rejection/retry rate for
throughput. A low-SPP smoke run establishes alignment and recovery, not
production render quality or the cost of a 10,000-scene run.

The 180-frame, 16-sample, five-room smoke without actors used four A10 shards:
1,023 summed GPU worker seconds, with a slowest shard of 261 seconds. The
173.1 MB package used 2,141 summed CPU mask-worker seconds and 1,018 seconds of
pack wall time, excluding build, rendering, and download. The busiest
30-frame chunk took 761 seconds, versus 171 seconds for the lightest.

The [native 720p holdout](../lbmca/synth/doorway_rgb_reference_s819204_native720.json)
uses clean RGB from that smoke, independently tracing two near wall faces.
Frames 39 and 148 covered 100% and 99.62% of the traced openings, respectively.
Both covered 100% of the traced interior after excluding the five-pixel edge
band and had zero measured spill past that band. The 720p holdout is distinct
from the earlier 640×360 calibration reference. The downloaded export also
passed checksum, decode, and timeline alignment checks; all 106 frames with
a measurable tint matched their binary masks.

The interrupted no-actor pilot recovered both scenes (seeds 819990 and
246743162) under their original IDs, on attempts 2 and 1 respectively. The
second worker finished after a legacy controller timed out; resubmission
reconciled its published package without launching another render. Both
packages decoded to 144 frames at 1280×720 and 24 fps and matched their masks
and pose timelines. Together they used 293.6 MB, with 890.6 and 601.6 seconds
of pack wall time, respectively. The first scene used 1,460 summed CPU
mask-worker seconds, and finalization peaked at about 4.0 GiB RSS, including
the Blender scene and pack dependencies. This pilot used larger mask chunks
than the current 30-frame setting; timing varies with visible aperture area
and scene geometry.

A separate 296-frame controlled rig diagnostic verified a 175.4° stepped return
at frames 164–209 and an onward step-turn at frames 164–176, with roughly
4 mm p95 stance-foot drift in each. Both 720p streams decoded. This verifies
motion and a flush doorway in a controlled scene, not placement yield.

An 84-frame native excerpt from furnished seed 819204 showed the accepted
onward motion alongside the flush doorway overlay. Source frames 327–349 are
the translating emote, 350–358 the brake, 359–371 the 37.9° stepped turn, and
372 onward the acceleration into walking. The evaluated stance-foot p95
drift was 3.1 mm. Both clean and overlay videos decoded; every overlay frame
was calibrated against its RGB frame. This excerpt is not a full package.
Use a representative actor-enabled pilot to measure yield and verify that
both intents are visible before reserving resources for the full run.
