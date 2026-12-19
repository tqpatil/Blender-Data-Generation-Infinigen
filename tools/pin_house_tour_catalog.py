#!/usr/bin/env python3
"""Discover and pin Mixamo skin/emote candidates using MIXAMO_TOKEN from the environment."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from urllib.parse import urlencode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lbmca.synth.mixamo_assets import (
    DEFAULT_CATALOG, SKIN, STATIONARY_EMOTE, AssetError, load_catalog, validate_product_id,
)

if __package__:
    from .mixamo_download import MixamoFetcher
else:
    from mixamo_download import MixamoFetcher


_EMOTE_QUERIES = (
    "standing idle", "standing talking", "standing gesture", "standing pose",
    "talking", "hand gesture", "waving", "clapping", "listening", "nodding",
)
_NON_STATIONARY = re.compile(
    r"\b(?:walk\w*|run(?:ning)?|jog\w*|sprint\w*|strid\w*|straf\w*|"
    r"jump\w*|fall\w*|land(?:ing)?|sit(?:ting)?|kneel\w*|crouch\w*|"
    r"lay(?:ing)?|lying|crawl\w*|hang(?:ing)?|fight\w*|turn(?:ing)?|"
    r"rifle|pistol|sword|shoot\w*|punch\w*|kick\w*|attack\w*|"
    r"(?:get(?:ting)?|stand(?:ing)?) up|t[- ]pose)\b", re.I,
)


def _products(fetch, token, product_type, queries, pages):
    seen = {}
    for query in queries:
        for page in range(1, pages + 1):
            route = urlencode({"page": page, "limit": 96, "order": "", "type": product_type, "query": query})
            try:
                rows = fetch._json(token, f"products?{route}").get("results")
            except AssetError as exc:
                if str(exc) in ("Mixamo API failed (HTTP 401)", "Mixamo API failed (HTTP 403)"):
                    raise AssetError("Mixamo rejected MIXAMO_TOKEN; refresh it and retry") from None
                raise
            if not isinstance(rows, list):
                raise AssetError(f"unexpected Mixamo {product_type} listing (missing results array)")
            if not rows:
                break
            for row in rows:
                if not isinstance(row, dict) or row.get("type") != product_type:
                    continue
                label = next((value.strip() for value in (row.get("name"), row.get("description"))
                              if isinstance(value, str) and value.strip()), "")
                if not label or token in label or (product_type == "Motion" and _NON_STATIONARY.search(label)):
                    continue
                try:
                    aid = validate_product_id(row.get("id"))
                except AssetError:
                    continue
                # Product IDs, not matching query order or display names, are authoritative.
                seen[aid] = min(seen.get(aid, label), label)
    return seen


def _templates(catalog, add_skins, add_emotes):
    assets = sorted(catalog.assets.values(), key=lambda asset: asset.id)
    needed_roles = set(catalog.required_roles) - {SKIN}
    for skin in (asset for asset in assets if asset.role == SKIN):
        motions = [asset for asset in assets if asset.role != SKIN and asset.rig == skin.rig]
        # A new skin cannot use motions restricted to the base catalog's skins.
        eligible = {a.role for a in motions if not a.compatible_skins}
        if add_skins and needed_roles - eligible - ({STATIONARY_EMOTE} if add_emotes else set()):
            continue
        if not add_emotes:
            return skin, None
        roles = {a.role for a in motions if not a.compatible_skins or skin.id in a.compatible_skins}
        if needed_roles - roles - {STATIONARY_EMOTE}:
            continue
        for motion in motions:
            export = motion.export
            if (motion.role != STATIONARY_EMOTE or export.get("format") not in ("fbx7", "fbx7_2019")
                    or export.get("skin") is not False or export.get("fps") not in (24, 30, 60)
                    or export.get("reducekf") not in (0, 1, 2)):
                continue
            try:
                validate_product_id(export.get("character_id"))
            except AssetError:
                continue
            return skin, motion
    raise AssetError("base catalog has no compatible skin rig and export template for the requested additions")


def _publish(out, data):
    """Validate a private same-directory file, then publish without overwriting."""
    out.parent.mkdir(parents=True, exist_ok=True)
    content = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    pending = None
    try:
        with tempfile.NamedTemporaryFile(dir=out.parent, prefix=f".{out.name}.", delete=False) as fd:
            pending = Path(fd.name)
            fd.write(content)
            fd.flush()
            os.fsync(fd.fileno())
        catalog = load_catalog(pending)
        try:
            os.link(pending, out)
        except FileExistsError:
            raise AssetError("output catalog already exists; choose a new path") from None
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)
    return catalog, hashlib.sha256(content).hexdigest()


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
    if args.out.exists() or args.out.is_symlink():
        ap.error("output catalog already exists; choose a new path")
    if min(args.skins, args.emotes) < 0 or not (args.skins or args.emotes):
        ap.error("candidate counts must be nonnegative and at least one must be positive")
    token = os.environ.get("MIXAMO_TOKEN", "").strip()
    if not token:
        ap.error("MIXAMO_TOKEN is required for catalog discovery")

    try:
        pinned = load_catalog(args.base)
        version = args.version.strip()
        if not version or version == pinned.version:
            ap.error("discovery requires a new, nonempty catalog version")
        base = json.loads(args.base.read_text())
        skin_template, motion_template = _templates(pinned, args.skins, args.emotes)
        by_id = set(pinned.assets)
        for aid in (a.upstream_id for a in pinned.assets.values() if a.upstream_id):
            try:
                by_id.add(validate_product_id(aid))
            except AssetError:
                pass  # Older catalog identifiers can be non-UUID aliases.
        fetch = MixamoFetcher(args.out.parent)
        skin = _products(fetch, token, "Character", ("",), args.pages) if args.skins else {}
        emotes = _products(fetch, token, "Motion", _EMOTE_QUERIES, args.pages) if args.emotes else {}

        def ordered(products, limit, role):
            candidates = products.keys() - by_id
            if len(candidates) < limit:
                raise AssetError(f"only {len(candidates)} new {role} candidates found; "
                                 f"requested {limit}. Increase --pages or lower the requested count")
            def rank(aid):
                return hashlib.sha256(f"{args.seed}/{aid}".encode()).digest(), aid

            return sorted(candidates, key=rank)[:limit]

        for aid in ordered(skin, args.skins, SKIN):
            base["assets"].append({
                "id": aid, "upstream_id": aid, "name": skin[aid], "role": SKIN, "rig": skin_template.rig,
                "export": {"format": "fbx7_2019", "mesh": "t-pose"},
            })
            by_id.add(aid)
        for aid in ordered(emotes, args.emotes, STATIONARY_EMOTE):
            base["assets"].append({
                "id": aid, "upstream_id": aid, "name": emotes[aid], "role": STATIONARY_EMOTE,
                "rig": motion_template.rig, "export": {**motion_template.export, "in_place": True},
                "qualification": "Candidate; the injector must validate pose, floor, and room clearance.",
            })
        base["version"] = version
        base["sources"] = list(dict.fromkeys([
            *base.get("sources", []), "Authenticated Mixamo product listings",
        ]))
        catalog, sha256 = _publish(args.out, base)
    except (AssetError, OSError, ValueError, TypeError, KeyError) as exc:
        print(f"Mixamo catalog discovery failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"catalog": str(args.out), "fingerprint": catalog.fingerprint, "sha256": sha256,
                      "assets": len(catalog.assets), "added_skins": args.skins, "added_emotes": args.emotes,
                      "source_skin_candidates": len(skin), "source_emote_candidates": len(emotes)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
