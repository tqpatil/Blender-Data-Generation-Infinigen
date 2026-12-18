#!/usr/bin/env python3
"""Prepare the finite asset union for planned scene IDs before render submission."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lbmca.synth.house_tour_batch import item_identity, partition_bounds
from lbmca.synth.mixamo_assets import (
    DEFAULT_CATALOG, AssetError, load_catalog, prepare_catalog, resolve_selection, select_scene,
)
from mixamo_download import MixamoFetcher


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--local-dir", type=Path)
    parser.add_argument("--offline", action="store_true")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all-assets", action="store_true", help="Warm every asset in this catalog once")
    mode.add_argument("--batch-config", type=Path, help="Canonical batch JSON from the dataset CLI")
    mode.add_argument("--run-id", help="Pilot run ID, when not preparing batch partitions")
    parser.add_argument("--partition-index", type=int, action="append")
    parser.add_argument("--seed", type=int, action="append", default=[])
    parser.add_argument("--actors", type=int, default=18)
    args = parser.parse_args(argv)
    catalog = load_catalog(args.catalog)
    fetcher = None if args.offline else MixamoFetcher(args.cache_dir)
    if args.all_assets:
        if args.partition_index or args.seed:
            parser.error("--all-assets does not take a seed or partition")
        try:
            stats = prepare_catalog(catalog, args.cache_dir, local_dir=args.local_dir, fetcher=fetcher)
        except AssetError as exc:
            print(f"Asset prep failed: {exc}", file=sys.stderr)
            return 1
        print(json.dumps({"catalog_fingerprint": catalog.fingerprint,
                          "unique_assets_prepared": len(catalog.assets), **stats}, indent=2))
        return 0
    if args.batch_config:
        if args.run_id or args.seed or not args.partition_index:
            parser.error("--batch-config needs --partition-index; it excludes --run-id and --seed")
        batch = json.loads(args.batch_config.read_text())
        config = batch["scene_config"]
        if not config["with_mixamos"]:
            parser.error("this batch does not use Mixamo assets")
        actors = config["max_actors"]
        indices = sorted({i for p in args.partition_index for i in partition_bounds(batch, p)})
        identities = [item_identity(batch, index) for index in indices]
        pairs = [(item["run_id"], seed) for item in identities for seed in item["seed_candidates"]]
    elif args.run_id and args.seed and not args.partition_index:
        pairs, actors = [(args.run_id, seed) for seed in args.seed], args.actors
    else:
        parser.error("provide a batch config and partitions, or a run ID and seed(s)")
    # One representative actor slot per asset is sufficient to warm the cache;
    # preserve the slot's entire combination so compatibility remains auditable.
    seen = set()
    stats = {"hits": 0, "bootstrapped": 0, "downloaded": 0}
    try:
        for run, seed in pairs:
            selection = select_scene(catalog, f"{run}/{seed}", seed, max(actors, 1))
            needed = []
            for actor in selection["actors"]:
                ids = set(actor["assets"].values())
                if ids - seen:
                    needed.append({**actor, "slot": len(needed)})
                    seen.update(ids)
            if needed:
                cached = resolve_selection(catalog, {**selection, "actors": needed}, args.cache_dir,
                                           local_dir=args.local_dir, fetcher=fetcher)
                for key in stats:
                    stats[key] += cached["stats"][key]
            if len(seen) == len(catalog.assets):
                break
    except AssetError as exc:
        print(f"Asset prep failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"catalog_fingerprint": catalog.fingerprint, "scene_candidates": len(pairs),
                      "unique_assets_prepared": len(seen), **stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
