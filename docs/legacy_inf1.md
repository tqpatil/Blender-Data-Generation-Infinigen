# Legacy Infinigen 1 pipeline

These are historical commands for `modal/modal_synth_inf1_house.py`. For new
datasets, use the [Infinigen 2 house-tour runbook](house_tour_dataset.md)
instead. The Inf1 renderer, Mixamo catalog, and concurrency settings are
separate from the production pipeline.

## Render an existing indoor blend

```bash
modal run modal/modal_synth_inf1_house.py \
  --seed 530 --no-with-terrain --skip-generate \
  --frames 180 --res 512 --samples 16 --video-fps 15 \
  --engine EEVEE --actor-locomotion auto --scene-tag rootmotion_v1
```

Replace `--engine EEVEE` with `--dual-render` to run EEVEE and then Cycles in
sequence. For generation only:

```bash
modal run modal/modal_synth_inf1_house.py \
  --num-scenes 32 --cpus 128 --base-seed 600 --max-rooms 4 \
  --no-with-terrain --gen-only
```

The legacy scale API uses [`configs/concurrency.json`](../configs/concurrency.json).
It targets four CPUs per scene, 16 scenes per 64-CPU instance, and one render
job per GPU. These are not the Infinigen 2 scheduler settings.

## Assets and logging

Use the legacy downloader (`python tools/mixamo_download.py --help`) and
[`configs/mixamo_catalog.json`](../configs/mixamo_catalog.json) for the local
FBX library under [`models/mixamo/realistic/`](../models/mixamo/README.md).
`--actor-locomotion auto` chooses an on-disk locomotion clip and uses its
measured speed. To measure a clip:

```bash
blender -b -P tools/measure_mixamo_root_motion.py -- \
  --fbx models/mixamo/realistic/Walking.fbx --clip-id walking --write-catalog
```

WandB logging is optional. Set `WANDB_API_KEY` in the environment or the
Modal secret `wandb`; the project name is `blender-infinigen-datagen`.
