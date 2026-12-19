#!/usr/bin/env python3
"""Warm the full pinned asset cache or the union of draws for planned scenes."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lbmca.synth.house_tour_batch import SEEDS_PER_ITEM, file_sha256, item_identity, json_object, partition_bounds
from lbmca.synth.mixamo_assets import (
    DEFAULT_CATALOG, LIBRARY_MOTION, AssetError, SelectionResolutionError, load_catalog, prepare_catalog, select_scene,
)

if __package__:
    from .mixamo_download import MixamoFetcher
else:
    from mixamo_download import MixamoFetcher


class _PrepFetcher:
    """Keep warming local/cache hits after auth rejection, without more API calls."""

    def __init__(self, cache_dir):
        self.fetch = MixamoFetcher(cache_dir)
        self.auth_error = None

    def __call__(self, asset, dest):
        if self.auth_error is not None:
            raise AssetError(self.auth_error)
        try:
            self.fetch(asset, dest)
        except AssetError as exc:
            reason = str(exc)
            if reason == "cache miss and MIXAMO_TOKEN is unavailable in asset prep":
                self.auth_error = "MIXAMO_TOKEN is required for upstream cache misses; set it and rerun prep"
            elif reason in ("Mixamo API failed (HTTP 401)", "Mixamo API failed (HTTP 403)"):
                self.auth_error = "Mixamo rejected MIXAMO_TOKEN; refresh it and rerun the same prep command"
            else:
                raise
            raise AssetError(self.auth_error) from None


def _scene_asset_union(catalog, pairs, actors):
    seen = set()
    selectable = sum(a.role != LIBRARY_MOTION for a in catalog.assets.values())
    for run, seed in pairs:
        selection = select_scene(catalog, f"{run}/{seed}", seed, max(actors, 1))
        for actor in selection["actors"]:
            seen.update(actor["assets"].values())
        if len(seen) == selectable:
            break
    return {aid: catalog.assets[aid] for aid in sorted(seen)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--local-dir", type=Path)
    parser.add_argument("--offline", action="store_true", help="Never fetch from Mixamo")
    parser.add_argument("--progress-every", type=int, default=0,
                        help="Print cache warmup progress on stderr every N assets (0: quiet)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all-assets", action="store_true", help="Warm every asset in this catalog once")
    mode.add_argument("--batch-config", type=Path, help="Canonical batch JSON from the dataset CLI")
    mode.add_argument("--run-id", help="Pilot run ID, when not preparing batch partitions")
    parser.add_argument("--partition-index", type=int, action="append")
    parser.add_argument("--seed", type=int, action="append", default=[])
    parser.add_argument("--actors", type=int, default=18)
    args = parser.parse_args(argv)
    if args.progress_every < 0:
        parser.error("--progress-every must be nonnegative")
    if args.all_assets:
        if args.partition_index or args.seed:
            parser.error("--all-assets does not take a seed or partition")
    elif args.batch_config:
        if args.seed or not args.partition_index:
            parser.error("--batch-config needs --partition-index and excludes --seed")
    elif not args.run_id or not args.seed or args.partition_index:
        parser.error("provide a batch config and partitions, or a run ID and seed(s)")

    fetcher = None
    try:
        if args.batch_config:
            batch = json_object(args.batch_config)
            config = batch["scene_config"]
            if config["with_mixamos"] is not True:
                raise ValueError("this batch does not use Mixamo assets")
            if file_sha256(args.catalog) != config.get("catalog_sha256"):
                raise ValueError("catalog SHA-256 does not match the catalog pinned by the batch")
            actors = config["max_actors"]
            partitions = [partition_bounds(batch, p) for p in sorted(set(args.partition_index))]
            scene_candidates = SEEDS_PER_ITEM * sum(map(len, partitions))
            identities = (item_identity(batch, index) for partition in partitions for index in partition)
            pairs = ((item["run_id"], seed) for item in identities for seed in item["seed_candidates"])
        elif not args.all_assets:
            pairs = [(args.run_id, seed) for seed in dict.fromkeys(args.seed)]
            scene_candidates = len(pairs)
            actors = args.actors

        catalog = load_catalog(args.catalog)
        summary = {"catalog_fingerprint": catalog.fingerprint}
        if args.all_assets:
            assets = catalog.assets
        else:
            if type(actors) is not int or actors < 0:
                raise ValueError("actor limit must be a nonnegative integer")
            assets = _scene_asset_union(catalog, pairs, actors)
            summary["scene_candidates"] = scene_candidates

        # Selections already enforce roles/compatibility. The cache only needs the
        # selected entries, once each, including assets for any fallback seed.
        fetcher = None if args.offline else _PrepFetcher(args.cache_dir)

        def progress(done, total, stats, failures):
            if done % args.progress_every == 0 or done == total:
                print(f"Mixamo {done}/{total}: {stats['downloaded']} downloaded, {stats['hits']} cached, "
                      f"{stats['bootstrapped']} bootstrapped, {failures} unresolved", file=sys.stderr, flush=True)

        stats = prepare_catalog(replace(catalog, assets=assets), args.cache_dir,
                                local_dir=args.local_dir, fetcher=fetcher,
                                progress=progress if args.progress_every else None)
    except SelectionResolutionError as exc:
        failures = dict(exc.failures)
        auth_error = fetcher.auth_error if fetcher else None
        if auth_error:
            blocked = [aid for aid, reason in failures.items() if reason == auth_error]
            failures = {aid: reason for aid, reason in failures.items() if aid not in blocked}
            print(f"Asset prep failed: {auth_error} ({len(blocked)} unresolved)", file=sys.stderr)
        if failures:
            print(f"Asset prep failed: {SelectionResolutionError(failures, exc.stats)}", file=sys.stderr)
        return 1
    except (AssetError, OSError, ValueError, TypeError, KeyError) as exc:
        print(f"Asset prep failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({**summary, "unique_assets_prepared": len(assets), **stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
