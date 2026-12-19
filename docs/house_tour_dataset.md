# Infinigen 2 house-tour production runbook

Use [`tools/generate_house_tour_dataset.py`](../tools/generate_house_tour_dataset.py)
for all new datasets. It runs Infinigen `2.0.0a5` and the upstream `examples/house_tour`
at commit `53033dd55c7191cbc436be6ffbb63c026935a509`. Run these commands from the
repository root. The [Inf1 commands](legacy_inf1.md) are for legacy jobs only.

The production pipeline renders clean RGB and aligned flush-opening doorway masks at **1280×720, 24 fps**. A pixel belongs to the mask when its ray reaches the camera-facing doorway opening without a foreground obstruction. The far jamb does not shrink the opening. The masks use the camera calibration exported during the same Cycles run; saved-blend camera settings are not a substitute.

New batches play only the camera at **0.85×** by default. Give `--frames`
the baseline count: 720 becomes 847 frames (35.29 s at 24 fps), using
`1 + round((baseline_frames - 1) / speed_scale)`. Use `--camera-speed-scale 1`
for the original pace. The camera traverses the same spatial route with the
same facing at corresponding fractional times. Actor animation is baked at
its native speed against the new camera timeline; no video is stretched.
Saved legacy batches still interpret `--frames` as the original output count.

## Setup

- On the machine submitting or inspecting jobs, install Python 3.11 and
  `python -m pip install modal numpy pillow imageio-ffmpeg torch` in a virtual
  environment. Use the appropriate PyTorch wheel for your platform. Install
  `ffmpeg` and `ffprobe` on `PATH` for local packing and excerpt validation.
- For Modal, authenticate with `modal setup`. Its image installs the pinned
  Infinigen and Blender dependencies; the submit machine does not need Blender
  or a GPU. For a fixed host, see [Linux NVIDIA setup](#single-host-launch-and-resume).
- Use a dedicated Modal Volume for a new dataset. Export `HOUSE_TOUR_VOLUME` with the same value for submission, status, and download. Confirm GPU concurrency and persistent storage for your account before submitting multiple partitions.
- Keep Mixamo credentials in the asset-prep process environment only; do not put them in the command line, repository, scene metadata, or render worker configuration. The pipeline can prepare missing FBXs after sampling; a warm cache does not require credentials.

```bash
modal volume create my-house-tours
export HOUSE_TOUR_VOLUME=my-house-tours
```

For a one-scene end-to-end Modal smoke without actors or a Mixamo token:

```bash
python tools/generate_house_tour_dataset.py --out-dir runs/empty-smoke \
  --backend modal --cpu-budget 9 --gpu-budget 2 --count 1 --room-count 4 \
  --frames 180 --samples 16 --shards 2 --no-mixamos
python tools/generate_house_tour_dataset.py --out-dir runs/empty-smoke --download-only
python tools/verify_house_tour_scene.py runs/empty-smoke/scenes/scene_00000000 --decode
```

## Pin and prepare Mixamo assets

`lbmca/synth/mixamo_house_tour_catalog.json` is the small, pinned base catalog.
Use `--full-library` for a new snapshot of every skin, standalone action,
and unique motion-pack member visible through the authenticated Mixamo
product listings. Discovery walks all listing pages and follows pack
members; it does not download the FBXs yet.

```bash
# Supply MIXAMO_TOKEN in this process's environment for discovery.
python tools/pin_house_tour_catalog.py \
  --full-library --version training-v1 --out /tmp/house-assets/catalog.json
```

The `--all-assets` prep command below then downloads every missing FBX in
that snapshot, including library-only actions. You can run it before creating
any batch or setting up Modal. It uses a T-pose FBX per
skin and one motion-only rig/export preset per action, not an export for
every skin/action combination. The cache includes motions that aren't
automatically used in house tours (for example, jumps and fight moves).
New standing-action candidates still have to pass the actor checks; the
curated locomotion, translating emotes, and transition clips remain in
their established roles. Previews and products not exposed to the account
are outside this snapshot.

For a smaller subset, replace `--full-library` with
`--skins 48 --emotes 96 --pages 5`. Keep the resulting catalog immutable after
submission. Use a new catalog version and output path to refresh discovery.

An immutable scene ID and the catalog fingerprint determine the random skin,
emote, and locomotion candidates. Different scenes sample independently;
individual assets can recur across scenes. Actual selections, unused candidate
slots, and rejections are recorded separately. On a retry, an existing
selection and its checksums are reused. The shared cache validates downloaded
FBXs, locks concurrent requests for the same asset, and keys exports by upstream
product, rig, export settings, and file checksum. Render workers only read it.

The token-backed `house-tour-scaled-v1` prep discovered 106 skin and 335 emote
candidates. It pinned and validated 160 assets (144 downloads, 16 cache hits).
The catalog file SHA-256 is
`16b0972a8829aee12679de230dc794c7c2fd885d68810781c68e1e01162839c9`;
the prepared copy is under `LBMCA/mixamo_assets/house-tour-scaled-v1/` in
the `house-tour-pipeline-pilot` volume. A deterministic test sampled 128
distinct casts for 128 scene IDs, including 52 skins, 99 stationary emotes,
five translating emotes, two locomotion and two transition clips. Repeating the
same scene IDs returned the same choices. These are candidate draws, not
placements; use `inject_meta.json` for the actors that survived validation.
Across the six furnished showcase screens, seven actors passed placement:
six distinct skins, five stationary emote assets, and two translating emote
assets. Only one of the two translating actors passed the stricter showcase
visibility gate. This is a bounded acceptance search, not an estimate of
placement yield for the whole dataset.

## Plan the batch and prepare the cache

Set `ASSETS` to the catalog/cache path inside the Modal container. For a
local-only run, use absolute local paths instead, or use the Linux mount
overrides below with the same `batch.json`. `--plan` writes the batch without
starting workers. `--room-count` is one value per batch; if you need a 2–8
mixture, create separate batches with distinct output directories and allocate
counts across them. `--local-dir` optionally bootstraps known, validated FBXs.
Add `--offline` to asset prep to prohibit new downloads and check cache readiness.

```bash
export ASSETS=/mnt/temp-data-volume/LBMCA/mixamo_assets/training-v1
CATALOG_SHA=$(shasum -a 256 /tmp/house-assets/catalog.json | cut -d' ' -f1)
python tools/generate_house_tour_dataset.py --out-dir runs/training-v1 \
  --plan --count 10000 --start-seed 20261206 --partition-size 16 \
  --room-count 5 --frames 720 --samples 96 --shards 8 \
  --asset-catalog "$ASSETS/catalog.json" --mixamo-pool "$ASSETS/cache" \
  --catalog-sha256 "$CATALOG_SHA"
python tools/prepare_house_tour_assets.py --catalog /tmp/house-assets/catalog.json \
  --all-assets --progress-every 25 \
  --cache-dir /tmp/house-assets/cache --local-dir models/mixamo/realistic
```

Full-library prep can take a while. If it is interrupted or the token expires,
refresh the token and rerun **the prep command**, using the same catalog and
cache. It reuses validated files and retries misses. Prep exits nonzero and
identifies unresolved assets if Mixamo can list them but refuses their export;
it does not report them as cached. Add `--offline` to verify the whole cache
without sending any requests.

Reducing `--count` in a separate output directory is useful for a smoke test.
To prepare just the first partition of a pinned batch, replace `--all-assets`
with `--batch-config runs/training-v1/batch.json --partition-index 0`. Prepare
whatever partitions you intend to run. This smaller mode fetches scene draws,
not the entire library. Do not repoint an existing batch to
another catalog or overwrite a cached asset.

## Modal launch and resume

Upload the prepared cache once into the selected volume before submitting.

```bash
modal volume put "$HOUSE_TOUR_VOLUME" /tmp/house-assets/catalog.json LBMCA/mixamo_assets/training-v1/catalog.json
modal volume put "$HOUSE_TOUR_VOLUME" /tmp/house-assets/cache/entries LBMCA/mixamo_assets/training-v1/cache/
modal volume put "$HOUSE_TOUR_VOLUME" /tmp/house-assets/cache/objects LBMCA/mixamo_assets/training-v1/cache/
python tools/generate_house_tour_dataset.py --out-dir runs/training-v1 --partition-index 0 \
  --backend modal --cpu-budget 128 --gpu-budget 8 --max-active-scenes 24 --scratch-budget-gib 256
python tools/generate_house_tour_dataset.py --out-dir runs/training-v1 --partition-index 0 --status
python tools/generate_house_tour_dataset.py --out-dir runs/training-v1 --partition-index 0 --download-only
python tools/verify_house_tour_scene.py runs/training-v1/scenes/scene_00000000 --decode
```

For 10,000 scenes at 16 per partition, there are 625 report partitions, indexed
`0`–`624`. Start with partition `0` and verify its packages before launching the
rest. Select `--all-partitions` for one budgeted controller over the whole batch,
or `--partition-index START --submit-partitions N` for a window. Run the same
command to resume, even if the previous controller exited at its time limit.
Only one budget controller can own a Modal volume/batch at a time; resubmission
reconciles journaled stage tickets and already published packages. Changing
CPU/GPU limits does not change `batch.json`, scene IDs, or asset draws.
`--shards` controls the actual RGB slices and *is* part of the batch.

```bash
python tools/generate_house_tour_dataset.py --out-dir runs/training-v1 --all-partitions \
  --backend modal --cpu-budget 128 --gpu-budget 16 --max-active-scenes 24 --scratch-budget-gib 256
python tools/generate_house_tour_dataset.py --out-dir runs/training-v1 --status
python tools/generate_house_tour_dataset.py --out-dir runs/training-v1 --partition-index 0 --download-only
```

## Single-host launch and resume

On **one Linux NVIDIA host**, install `infinigen==2.0.0a5` and its Blender
Python dependencies in a Python 3.11 environment, along with PyTorch and FFmpeg.
Clone Infinigen at `53033dd55c7191cbc436be6ffbb63c026935a509` and point
`--examples-dir` at its `examples/` folder. Use a CUDA-compatible NVIDIA driver,
check that `nvidia-smi -L` sees the allocated GPUs, and use local scratch storage.
Pin the same `batch.json` for the same logical dataset on either backend.
The local asset paths below override the Modal mount paths from that batch.
Set `--partition-index 0` instead of `--all-partitions` for the first pilot.

```bash
python -m pip install 'infinigen==2.0.0a5'
git clone https://github.com/princeton-vl/infinigen.git /opt/infinigen
git -C /opt/infinigen checkout 53033dd55c7191cbc436be6ffbb63c026935a509

python tools/generate_house_tour_dataset.py --out-dir runs/training-v1 --all-partitions \
  --backend local --cpu-budget 128 --gpu-budget 16 --local-work-root /scratch/house-tours \
  --examples-dir /opt/infinigen/examples --local-asset-catalog /tmp/house-assets/catalog.json \
  --local-mixamo-pool /tmp/house-assets/cache --max-active-scenes 24 --scratch-budget-gib 256
python tools/generate_house_tour_dataset.py --out-dir runs/training-v1 --backend local \
  --local-work-root /scratch/house-tours --status
python tools/generate_house_tour_dataset.py --out-dir runs/training-v1 --backend local \
  --local-work-root /scratch/house-tours --partition-index 0 --download-only
```

The local controller reserves one CPU; generation, injection, and render
workers reserve four each, and mask/pack workers reserve two each. Local
workers get disjoint CPU affinity sets and each RGB shard gets one visible
GPU. A host-wide lock for the rendering user prevents overlapping runs.
After a local controller stops, wait for its detached workers to release
the lock before running the same command again. Use the same `--local-work-root`
on resume. Copy only complete, verified packages across backends; do not copy
live tickets or assume that Blender/checkpoint intermediates are portable.
The final packages already live under `<local-work-root>/runs/`; use that
tree in place to avoid duplicating a dataset on local storage. `--download-only`
materializes verified copies under your indexed `--out-dir/scenes/`.

## Actor acceptance and resource limits

For an actor smoke, use `--count 1` with the prepared cache and a distinct
output directory. Skin/action draws are reproducible; an individual asset can
repeat and a sampled actor may not survive placement. Add `--require-transitions`
to reject scenes that do not show both a translating emote with a return and
one that walks onward. This mode searches for visible joins and requires at least eight
camera-visible frames of the emote and eight of its join for each intent
in the placement validation. Review the rendered actor in the final video:
the placement visibility estimate is based on the camera frustum and static
occlusion, not a guarantee of render-time visibility. Motion accepted into a
scene still has to pass evaluated foot, pose, and collision tests; unqualified
clips are recorded, not silently counted as translating motion.

Do not rerun `--plan` in a different directory without pinning the same base
seed and options. At 128 CPUs, a build-only workload can admit 31 builds
with room for the controller; with 16 RGB shards active, their 64 CPU slots
are also charged. The global GPU budget is independent of shard count and
provider capacity. CPU masks run in waves of at most four chunks per active
scene. `--max-active-scenes`, `--scratch-budget-gib`, and `--min-free-gib`
limit admission. The scratch reservation is an estimate, not a byte quota
for an individual scene, and excludes final packages. Admission uses at least
five CPU slots and one GPU slot. A scene that exhausts its attempts is reported
as failed; `--count` is the number of requested dataset items.

## Package and camera phases

Each scene is published as one `dataset/` directory, with `scene_manifest.json`
written at publication. The manifest includes artifact sizes, SHA-256 checksums,
and production configuration identity. Downloads verify the manifest before
marking a scene complete.

The camera schedules one visit to each room in the largest connected component,
with transit through intermediate rooms as needed. A visit can be a full orbit,
a partial sweep, or a point fallback when furniture or clearance prevents an
orbit. For coverage filtering, use each visit's `status` and
`waypoint_coverage_deg` in `camera_segments.json`.

- `video.mp4`: the full clean RGB timeline.
- `doorway_masks.zip`: losslessly compressed binary masks. Each 30-frame block
  packs eight pixels into a byte, then uses ZIP Deflate. The final block may
  be shorter. `metadata.json` records the shape, format and block size; block
  names are their zero-based starting frame (`00000000.bits`, etc.). Within a
  block, frames and rows are in order; the leftmost pixel of each byte is its
  least significant bit. The reader returns `uint8 [N,720,1280]`, values 0/1,
  and decompresses only the blocks needed for a requested range.
- `camera_trajectory.npz`: `frame_id[N]`, intrinsics `K[N,3,3]`, camera-to-world
  `T[N,4,4]`, and `HW[N,2]`. `T` uses OpenCV camera axes (right, down, forward)
  in the Blender world frame. Translation is in scene meters. `K` uses pixels.
- `camera_segments.json`: ordered `orbit` and `transit` segments, room and visit IDs,
  shared RRT anchors, transit doorway hops, and orbit fallbacks. Start and stop
  are **1-based, half-open**. The frame at an exact exit anchor belongs to the
  incoming orbit; the next frame is transit. `orbit_end_frame_inclusive` is
  `stop_frame - 1`. Point-only visits are marked and have no orbit segment.
- `camera_timing` in the manifest and phase metadata pins baseline/output
  counts and requested/realized camera speed for retimed scenes.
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

The slice exporter requires NumPy, PyTorch, and `imageio-ffmpeg`. The extracted
`camera_trajectory.npz` retains the original frame IDs. Use
`HouseTourReader.iter_rgb()` and `iter_masks()` to stream the full timeline, or
`read_masks(start, stop)` to read a zero-based, half-open mask range into NumPy.
The source video, mask archive, and trajectory are the dataset; extracted
slices are optional derived files. Previously published scenes remain
readable without rewriting them. Finish in-flight scenes with their original
code revision before updating workers, because mask checkpoints are
revision-specific.

Run `python tools/verify_house_tour_scene.py path/to/dataset --decode` to verify
downloaded checksums, binary masks, and the decoded RGB timeline. On a matching seed and timeline,
`--rgb-holdout path/to/traces.json` also applies
the independent opening coverage/spill criteria.

To cut RGB and the aligned masks around a screened stepped turn without an approximate
keyframe seek, run `python tools/export_house_tour_turn.py path/to/dataset
--out /tmp/turn`. The resulting `turn.json` records exact source frame/time
bounds, the camera visibility estimate, signed turn angle and evaluated
foot-contact measurements. Inspect the decoded RGB feet and hips before
treating the cut as a showcase.

## Capacity and failure recovery

For 10,000 tours of 847 frames each, byte-per-pixel masks would take 7.81 TB.
Bit-packing alone reduces that payload to about 0.98 TB before Deflate;
the actual archive size depends on the masks. Two 508- and 528-frame samples
produced 0.50 MB and 0.36 MB mask archives, verified pixel for pixel. Their
complete packages were 9.04 MB and 9.78 MB with unchanged RGB. Measure
manifest bytes on a representative pilot before sizing a full run. Budget
separately for temporary render shards, Blender files, and mask checkpoints.
Final packages contain no duplicate frame PNG trees. Production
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

The dispatch integration tests exercise 128 CPU slots with 8, 16, and 20
simulated GPUs, including a lost launch response, a preempted shard retried
under its original seed, a changed budget on resume, overlapping host
controllers, and a scratch cap. Those are admission tests, not measurements
of real 8/16/20-GPU render throughput.

On the fixed-host backend, a Linux container with one A10 resumed the same
169-frame scene after a one-minute controller cutoff. Four overlapping
submissions were refused while the detached worker held the host lock. It
finished under a five-CPU/one-GPU budget: two serial CUDA shards used 694
summed GPU-worker seconds at four samples per pixel, six mask chunks used
1,638 summed worker seconds, and publishing took 22 seconds including
encoding and validation. The verified package decoded 169 RGB frames at 720p
with matching camera and mask timeline lengths.

The retimed 169-frame Modal smoke resumed after a controller time limit,
rejected an overlapping submit, and finished with four CUDA shards and a
peak reservation of 17 CPU slots. At four samples per pixel the shards used
824 summed GPU-worker seconds (209 seconds for the slowest shard). The six
mask chunks used 1,452 summed worker seconds, and publishing took 97 seconds
including encoding and validation. These
are measurements on one five-room scene, not a forecast of the production
sample or acceptance rate.

The fixed-host CLI was exercised in one Linux container with one A10. With a
budget of five CPUs and one GPU, the controller stopped mid-build, refused
four overlapping retries while the detached worker owned the host lease, and
resumed the original scene. It performed one build and two sequential CUDA
shards (694 summed seconds at four samples per pixel). The six mask chunks
used 1,638 summed worker seconds; packing and validation took 22 seconds.
The recovered package decoded to 169 frames at 1280×720 and 24 fps.
This verifies fixed-host recovery and
single-GPU execution, not local multi-GPU throughput.

On the separate 16-sample retiming smoke, the
[retimed RGB holdout](../lbmca/synth/doorway_rgb_reference_s819204_retimed720.json)
at frame 39 covered 100% of the traced opening with no measured spill beyond
five pixels.
Joining the five orbit ranges and four transit ranges reproduced all 169
decoded RGB frames, every pose/intrinsic row, and every mask exactly.

On the furnished turn showcase, eight A10 shards rendered the 508-frame
tour at 16 samples per pixel. The shards used 2,666 summed GPU-worker
seconds; the slowest shard took 350 seconds (about 1.45 frames per second
across the shard window, excluding startup). This is measured across eight
Modal GPU workers, not eight cards attached to one machine. The Modal
workspace reached its spend limit during mask generation; the finished RGB
shards and calibration were recovered, and the same mask/pack code finished
the package locally. A 30-frame block recomputed on the Mac was bit-identical
to the original Modal masks. The scene used 3,879 summed mask-worker
seconds across both machines; final packing and validation took 79 seconds on
the Mac. Treat this mixed-host run as a cost breakdown, not a production
wall-time benchmark.

The 180-frame, 16-sample, five-room smoke without actors used four A10 shards:
1,023 summed GPU worker seconds, with a slowest shard of 261 seconds. The
scene used 2,141 summed CPU mask-worker seconds and 1,018 seconds of
pack wall time, excluding build, rendering, and download. The busiest
30-frame chunk took 761 seconds, versus 171 seconds for the lightest.

The [native 720p holdout](../lbmca/synth/doorway_rgb_reference_s819204_native720.json)
uses clean RGB from that smoke, independently tracing two near wall faces.
Frames 39 and 148 covered 100% and 99.62% of the traced openings, respectively.
Both covered 100% of the traced interior after excluding the five-pixel edge
band and had zero measured spill past that band. The 720p holdout is distinct
from the earlier 640×360 calibration reference. The downloaded export also
passed checksum, decode, and timeline alignment checks.

The interrupted no-actor pilot recovered both scenes (seeds 819990 and
246743162) under their original IDs, on attempts 2 and 1 respectively. The
second worker finished after a legacy controller timed out; resubmission
reconciled its published package without launching another render. Both
packages decoded to 144 frames at 1280×720 and 24 fps and matched their masks
and pose timelines. Pack wall times were 890.6 and 601.6 seconds,
respectively. The first scene used 1,460 summed CPU
mask-worker seconds, and finalization peaked at about 4.0 GiB RSS, including
the Blender scene and pack dependencies. This pilot used larger mask chunks
than the current 30-frame setting; timing varies with visible aperture area
and scene geometry.

A separate 296-frame controlled rig diagnostic verified a 175.4° stepped return
at frames 164–209 and an onward step-turn at frames 164–176, with roughly
4 mm p95 stance-foot drift in each. The 720p RGB stream decoded. This verifies
motion and a flush doorway in a controlled scene, not placement yield.

The new furnished showcase (geometry seed `819204`, cast seed `411321437`)
includes a randomly sampled Mixamo Peasant Man. None of the six casts cleared
the visible 150° return gate, so the showcase uses the 40.7° onward turn.
It spans frames 273–285 inclusive (11.333 s from the start of the tour);
the exact-frame excerpt is `[235, 326)`, with the turn starting 1.583 s into
it. Across the accepted actor's motion bake, evaluated stance-foot drift was
3.89 mm p95 and 5.30 mm max, with 0.688 m minimum obstacle clearance and a
maximum yaw step of 4.69° per frame.
The [independent RGB trace](../lbmca/synth/doorway_rgb_reference_s819204_turn720.json)
at frame 285 measured 99.80% opening coverage, 100% inside the five-pixel
edge band, and no local spill past it. The 508-frame RGB video and 91-frame
excerpt decoded at 1280×720 and 24 fps. The five orbit and four transit slices reassembled
the decoded RGB, poses, intrinsics, and masks exactly.

An 84-frame native excerpt from furnished seed 819204 showed the accepted
onward motion. Source frames 327–349 are
the translating emote, 350–358 the brake, 359–371 the 37.9° stepped turn, and
372 onward the acceleration into walking. The evaluated stance-foot p95
drift was 3.1 mm. The RGB video decoded and the masks used the corresponding
render calibration. This excerpt is not a full package.
Use a representative actor-enabled pilot to measure yield and verify that
both intents are visible before reserving resources for the full run.
