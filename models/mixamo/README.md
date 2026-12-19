# Mixamo assets for Infinigen 2 house tours

Use the [production asset preparation steps](../../docs/house_tour_dataset.md#pin-and-prepare-mixamo-assets).
`tools/pin_house_tour_catalog.py --full-library` pins all skins, standalone
actions, and unique motion-pack members visible to your Mixamo account;
`tools/prepare_house_tour_assets.py --all-assets` downloads missing FBXs
and reuses validated cache hits. Supply
`MIXAMO_TOKEN` in the prep process environment for discovery and cache misses.
Both backends share the catalog checksum and read the prepared cache without
credentials. Scene seeds select skins and actions from the pinned catalog; the
placement pass can reject a candidate for motion or room constraints. Motions
not assigned a house-tour role are downloaded too, but are not automatically
selected for actors.

This directory is **not** the production cache. The older `realistic/` library
can be supplied to prep with `--local-dir` to seed known assets. Only files that
match the catalog's validation rules are reused. The manual FBX workflow and
`configs/mixamo_catalog.json` belong to the [legacy Infinigen 1 pipeline](../../docs/legacy_inf1.md).
