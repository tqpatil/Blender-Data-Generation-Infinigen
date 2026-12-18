#!/usr/bin/env python3
"""Discover and pin a wider Mixamo skin/emote pool before a production batch."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlencode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lbmca.synth.house_tour_package import atomic_json
from lbmca.synth.mixamo_assets import DEFAULT_CATALOG, AssetError, load_catalog, validate_product_id
from mixamo_download import MixamoFetcher


def _products(fetch, token, product_type, queries, pages):
    seen = {}
    for query in queries:
        for page in range(1, pages + 1):
            route = urlencode({"page": page, "limit": 96, "order": "", "type": product_type, "query": query})
            rows = fetch._json(token, f"products?{route}").get("results") or []
            if not isinstance(rows, list):
                raise AssetError("Unexpected product listing")
            for row in rows:
                if row.get("type", product_type) != product_type:
                    continue
                label = str(row.get("name") or row.get("description") or "").strip()
                if label and row.get("id"):
                    seen[validate_product_id(row["id"])] = label
            if len(rows) < 96:
                break
    return seen


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=DEFAULT_CATALOG)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--version", required=True, help="New immutable catalog version")
    ap.add_argument("--skins", type=int, default=48, help="Number of additional skin candidates")
    ap.add_argument("--emotes", type=int, default=96, help="Number of additional stationary-emote candidates")
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--pages", type=int, default=3, choices=range(1, 11))
    args = ap.parse_args(argv)
    token = os.environ.get("MIXAMO_TOKEN")
    if not token:
        ap.error("MIXAMO_TOKEN is required for catalog discovery")
    if args.out.exists() or min(args.skins, args.emotes) < 0:
        ap.error("Use a new catalog path and nonnegative candidate counts")
    base = json.loads(args.base.read_text())
    if args.version == base["version"]:
        ap.error("Discovery requires a new catalog version")
    intro = next(asset for asset in base["assets"] if asset["role"] == "stationary_emote")
    by_id = {asset["id"] for asset in base["assets"]}
    fetch = MixamoFetcher(args.out.parent)
    skin = _products(fetch, token, "Character", [""], args.pages) if args.skins else {}
    emotes = _products(fetch, token, "Motion", ["standing idle", "standing talking", "standing gesture"],
                       args.pages) if args.emotes else {}

    def ordered(products, limit):
        rank = lambda aid: hashlib.sha256(f"{args.seed}/{aid}".encode()).digest()
        return sorted(products.keys() - by_id, key=rank)[:limit]

    for aid in ordered(skin, args.skins):
        base["assets"].append({
            "id": aid, "upstream_id": aid, "name": skin[aid], "role": "skin", "rig": intro["rig"],
            "export": {"format": "fbx7_2019", "mesh": "t-pose"},
        })
        by_id.add(aid)
    for aid in ordered(emotes, args.emotes):
        base["assets"].append({
            "id": aid, "upstream_id": aid, "name": emotes[aid], "role": "stationary_emote", "rig": intro["rig"],
            "export": {**intro["export"], "in_place": True},
            "qualification": "Candidate; the injector must validate pose, floor, and room clearance.",
        })
    base["version"] = args.version
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pending = args.out.with_suffix(".pending.json")
    try:
        atomic_json(pending, base)
        catalog = load_catalog(pending)
        pending.replace(args.out)
    finally:
        pending.unlink(missing_ok=True)
    print(json.dumps({"catalog": str(args.out), "fingerprint": catalog.fingerprint,
                      "assets": len(catalog.assets), "source_skin_candidates": len(skin),
                      "source_emote_candidates": len(emotes)}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except AssetError as exc:
        raise SystemExit(f"Mixamo catalog discovery failed: {exc}") from None
