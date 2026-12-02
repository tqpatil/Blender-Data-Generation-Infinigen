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

## Mixamo root motion (actors)

For 10k-scale variety we use **all locomotion clips** with displacement:

1. Download from [Mixamo](https://www.mixamo.com): **FBX Binary**, **Without Skin**, **30 fps**, **In Place unchecked** (root motion on).
2. Drop into `models/mixamo/realistic/` as `Walking.fbx`, `Jogging.fbx`, `Running.fbx`, plus `emotes/*.fbx`.
3. Catalog: [`configs/mixamo_catalog.json`](configs/mixamo_catalog.json) — classifies `locomotion` / `stationary` / `transition`.
4. Measure hips travel (Blender):

```bash
blender -b -P tools/measure_mixamo_root_motion.py -- \
  --fbx models/mixamo/realistic/Walking.fbx --clip-id walking --write-catalog
```

5. Pipeline projects that **measured/prior speed** along **collision-safe** chords (ray + BVH + clearance). Bone location fcurves stay muted (Blender Mixamo axis quirk); armature root steers yaw and seats feet. Walk strips **brake into emote** before obstacles (NLA blend).

**Speed priors (until measured):**

| Gait | Prior m/s | Source |
|------|-----------|--------|
| Walking | 1.8 | [animsmith](https://github.com/mmannerm/animsmith/blob/main/examples/mixamo.animsmith.toml), [nanoMMO](https://nanommo.nenuadrian.com/ep007-characters/) |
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
