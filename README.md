# Blender Data Generation — Infinigen (Inf1)

Focused **Inf1 whole-house** synthetic datagen on **Modal**: generate indoor blends, place Mixamo actors with **root-motion–matched** locomotion, plan collision-safe camera tours, render EEVEE/Cycles, log to **WandB**.

## Quick start

```bash
# secrets (never commit)
export WANDB_API_KEY=...   # optional
modal secret create wandb WANDB_API_KEY=$WANDB_API_KEY   # once

# Reuse an existing indoor blend (e.g. seed 530) and render
modal run modal/modal_synth_inf1_house.py \
  --seed 530 --no-with-terrain --skip-generate \
  --frames 180 --res 512 --samples 16 --video-fps 15 \
  --engine EEVEE --actor-locomotion auto --scene-tag rootmotion_v1

# Dual EEVEE → Cycles (sequential; warms planner cache)
modal run modal/modal_synth_inf1_house.py \
  --seed 530 --no-with-terrain --skip-generate \
  --frames 180 --res 512 --samples 16 --video-fps 15 \
  --dual-render --actor-locomotion auto
```

## Scale API

Concurrency model (`configs/concurrency.json`): **4 CPU/scene**, **16 concurrent / 64-CPU instance**, multi-instance above 64; **1 job / GPU**.

```bash
# Gen-only smoke: 32 scenes @ 128 CPUs → 2×16 workers
modal run modal/modal_synth_inf1_house.py \
  --num-scenes 32 --cpus 128 --base-seed 600 --max-rooms 4 \
  --no-with-terrain --gen-only
```

## Mixamo library (actors)

Batch-download (Bearer token — not Adobe password) via vendored [mixamo-downloader](third_party/mixamo-downloader):

```bash
# 1) Log into mixamo.com → DevTools Console → localStorage.access_token
# 2) character_id from Network …/products/...?character_id=<uuid>
cp configs/mixamo_auth.local.env.example configs/mixamo_auth.local.env   # gitignored
# fill MIXAMO_TOKEN + MIXAMO_CHARACTER, then:
python tools/mixamo_download.py --limit 20          # smoke
python tools/mixamo_download.py                     # full dual download
python tools/mixamo_download.py --gui               # Electron login helper
python tools/mixamo_download.py --rebuild-catalog
```

Layout under `models/mixamo/realistic/`:

- `loco_root/*.fbx` — locomotion with **root motion** (`inPlace=false`)
- `emotes/*.fbx` — standing gestures **in place** (`inPlace=true`)
- character skins `Aj.fbx` / `James.fbx` / …

Catalog: [`configs/mixamo_catalog.json`](configs/mixamo_catalog.json). Measure hips travel:

```bash
blender -b -P tools/measure_mixamo_root_motion.py -- \
  --fbx models/mixamo/realistic/Walking.fbx --clip-id walking --write-catalog
```

Validated house-tour actors keep one readable role: a smoothly looping standing
emote, or a full-duration collision-validated walk. Root motion is keyed on a
separate Empty, final NLA poses are grounded and checked frame-by-frame against
the evaluated scene BVH, and unsafe walkers fall back to emoters. Frame-zero NLA
starts at full influence, so actors never fade in from a T-pose.

On `room-orbit-actor-distribution`, the camera still uses the obstacle-aware tour
planner but inserts a per-room orbit (or longest safe arc) before each doorway
handoff. Each visited room independently samples a uniform `0..6` actor quota;
placement remains validation-limited and ranks candidates by camera-frustum
visibility so actors stay on-screen as long as possible.

### Resumable 10k+ house-tour batches

The batch controller processes one scene at a time (maximum **8 A10s**), writes
one JSONL result per item, and resumes completed indexes after interruption:

```bash
modal run --detach modal/modal_synth_infinigen_house_tour.py \
  --batch-count 10000 --batch-start-seed 20261206 \
  --batch-name roomorbit72_10k \
  --room-count 6 --frames 720 --samples 72 --fps 24 \
  --shards 8 --max-actors 36 --max-per-room 6
```

Re-run the same command after a 24-hour controller timeout; successful items are
skipped. Manifests live under
`LBMCA/outputs/infinigen_house_tour/batches/<batch-name>/manifest.jsonl`.
Sync FBXs into the Modal image once—never download them per scene.

**Speed priors (until measured):**

| Gait | Prior m/s | Source |
|------|-----------|--------|
| Walking | 1.15–1.8 | [animsmith](https://github.com/mmannerm/animsmith/blob/main/examples/mixamo.animsmith.toml), [nanoMMO](https://nanommo.nenuadrian.com/ep007-characters/) |
| Jogging | 2.8 | AssetLoom locomotion pack (reference) |
| Running | 3.1 | nanoMMO Mixamo hip measure |

`--actor-locomotion auto` randomly picks an on-disk locomotion FBX and uses its speed.

## Layout

- `modal/modal_synth_inf1_house.py` — generate / render / scale entrypoint
- `lbmca/synth/` — tour planner, Mixamo place/bake, free-space ESDF (camera)
- `configs/` — locomotion, Mixamo catalog, concurrency
- `tools/measure_mixamo_root_motion.py` — hips speed measurement

## WandB

Project: `blender-infinigen-datagen`. Set `WANDB_API_KEY` in env or Modal secret `wandb`. Logging is a no-op when the key is absent.
