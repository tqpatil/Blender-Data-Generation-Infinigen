#!/usr/bin/env python3
"""Pin Mixamo candidates or the full accessible FBX library using MIXAMO_TOKEN."""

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
    DEFAULT_CATALOG, LIBRARY_MOTION, SKIN, STATIONARY_EMOTE, AssetError, load_catalog, validate_product_id,
)

if __package__:
    from .mixamo_download import MixamoFetcher, pack_member_key, pack_members
else:
    from mixamo_download import MixamoFetcher, pack_member_key, pack_members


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
_STATIONARY_HINT = re.compile(r"\b(?:standing|idle|talk\w*|gestur\w*|wav\w*|clap\w*|listen\w*|nod\w*)\b", re.I)
_UNSUITABLE = re.compile(r"\b(?:dance|dancing|swim\w*|death|dying|dead|knee\w*|push[- ]?up\w*|sit[- ]?up\w*)\b", re.I)


def _read(fetch, token, route):
    try:
        return fetch._json(token, route)
    except AssetError as exc:
        if str(exc) in ("Mixamo API failed (HTTP 401)", "Mixamo API failed (HTTP 403)"):
            raise AssetError("Mixamo rejected MIXAMO_TOKEN; refresh it and retry") from None
        raise


def _label(row, token, fallback):
    return next((value.strip() for value in (row.get("name"), row.get("description"))
                 if isinstance(value, str) and value.strip() and token not in value), fallback)


def _products(fetch, token, product_type, queries, pages):
    seen = {}
    for query in queries:
        for page in range(1, pages + 1):
            route = urlencode({"page": page, "limit": 96, "order": "", "type": product_type, "query": query})
            rows = _read(fetch, token, f"products?{route}").get("results")
            if not isinstance(rows, list):
                raise AssetError(f"unexpected Mixamo {product_type} listing (missing results array)")
            if not rows:
                break
            for row in rows:
                if not isinstance(row, dict) or row.get("type") != product_type:
                    continue
                label = _label(row, token, "")
                if not label or (product_type == "Motion" and _NON_STATIONARY.search(label)):
                    continue
                try:
                    aid = validate_product_id(row.get("id"))
                except AssetError:
                    continue
                # Product IDs, not matching query order or display names, are authoritative.
                seen[aid] = min(seen.get(aid, label), label)
    return seen


def _full_listing(fetch, token, kinds):
    """Follow all advertised pages, or require an empty terminator if not advertised."""
    seen = {}
    seen_pages = set()
    expected_pages = None
    for page in range(1, 10001):
        route = urlencode({"page": page, "limit": 96, "order": "", "type": ",".join(kinds), "query": ""})
        data = _read(fetch, token, f"products?{route}")
        rows = data.get("results")
        if not isinstance(rows, list):
            raise AssetError("unexpected Mixamo library listing (missing results array)")
        page_info = data.get("pagination")
        if isinstance(page_info, dict) and "num_pages" in page_info:
            pages = page_info["num_pages"]
            if isinstance(pages, str) and pages.isascii() and pages.isdecimal() and len(pages) <= 5:
                pages = int(pages)
            if type(pages) is not int or pages < 0 or (expected_pages is not None and pages != expected_pages):
                raise AssetError("Mixamo library page count changed or was invalid; retry discovery")
            expected_pages = pages
        if not rows:
            if expected_pages is not None and expected_pages >= page:
                raise AssetError("Mixamo library returned an empty page before its advertised end")
            return seen
        if expected_pages is not None and page > expected_pages:
            raise AssetError("Mixamo returned products beyond its advertised page count")
        page_ids = set()
        for row in rows:
            if not isinstance(row, dict) or row.get("type") not in kinds:
                raise AssetError("unexpected product type in full Mixamo library listing")
            aid = validate_product_id(row.get("id"))
            page_ids.add(aid)
            if aid in seen and row["type"] != seen[aid]["type"]:
                raise AssetError("Mixamo returned conflicting product types for one ID")
            if aid not in seen or _label(row, token, aid) < _label(seen[aid], token, aid):
                seen[aid] = row
        signature = frozenset(page_ids)
        if signature in seen_pages:
            raise AssetError("Mixamo repeated a library page; refusing to publish an incomplete catalog")
        seen_pages.add(signature)
        if page == expected_pages:
            return seen
    raise AssetError("Mixamo pagination did not terminate")


def _library_assets(fetch, token, skin_template, motion_template, reserved):
    characters = _full_listing(fetch, token, ("Character",))
    actions = _full_listing(fetch, token, ("Motion", "MotionPack"))
    standalone = {aid for aid, row in actions.items() if row["type"] == "Motion"}
    packs = sorted(actions.keys() - standalone)
    if not characters or not standalone:
        raise AssetError("Mixamo returned no skins or no standalone motions in the full library")

    def skin(aid, row):
        return {"id": aid, "upstream_id": aid, "name": _label(row, token, aid), "role": SKIN,
                "rig": skin_template.rig, "export": {"format": "fbx7_2019", "mesh": "t-pose"}}

    def motion(aid, upstream, name, pack_key=None):
        stationary = (_STATIONARY_HINT.search(name) and not _NON_STATIONARY.search(name)
                      and not _UNSUITABLE.search(name))
        export = {k: v for k, v in motion_template.export.items() if k != "pack_member"}
        export["in_place"] = bool(stationary)
        if pack_key is not None:
            export["pack_member"] = pack_key
        return {"id": aid, "upstream_id": upstream, "name": name, "rig": motion_template.rig,
                "role": STATIONARY_EMOTE if stationary else LIBRARY_MOTION, "export": export}

    skins = [skin(aid, characters[aid]) for aid in sorted(characters.keys() - reserved)]
    motions = [motion(aid, aid, _label(actions[aid], token, aid)) for aid in sorted(standalone - reserved)]
    character_id = validate_product_id(motion_template.export.get("character_id"))
    query = urlencode({"similar": 0, "character_id": character_id})
    seen_keys = {aid.removeprefix("pack-") for aid in reserved if aid.startswith("pack-")}
    seen_links = set(standalone) | reserved
    pack_rows = []
    for pack_id in packs:
        detail = _read(fetch, token, f"products/{pack_id}?{query}")
        if detail.get("id", pack_id) != pack_id or detail.get("type", "MotionPack") != "MotionPack":
            raise AssetError("Mixamo returned the wrong pack during library discovery")
        # Some pack-detail rows omit product_id; the listing can supply it.
        links = {}
        listing = actions[pack_id].get("motions")
        for row in listing if isinstance(listing, list) else ():
            if isinstance(row, dict) and isinstance(row.get("name"), str) and isinstance(row.get("product_id"), str):
                links.setdefault(row["name"], set()).add(row["product_id"])
        members = []
        for member in pack_members(detail):
            name = _label(member, token, _label(actions[pack_id], token, pack_id))
            aliases = links.get(name, ())
            link = member.get("product_id") or (next(iter(aliases)) if len(aliases) == 1 else None)
            if isinstance(link, str):
                try:
                    link = validate_product_id(link)
                except AssetError:
                    link = None
            else:
                link = None
            if link in seen_links:
                continue
            key = pack_member_key(member.get("gms_hash"))
            members.append((key, name, link or ""))
        for key, name, link in sorted(members):
            if key in seen_keys or link in seen_links:
                continue
            seen_keys.add(key)
            if link:
                seen_links.add(link)
            pack_rows.append(motion(f"pack-{key}", pack_id, name, key))
    return [*skins, *motions, *pack_rows], {
        "source_skins": len(characters), "source_standalone_motions": len(standalone),
        "source_packs": len(packs), "added_skins": len(skins), "added_standalone_motions": len(motions),
        "added_pack_motions": len(pack_rows),
        "added_library_only_motions": sum(row["role"] == LIBRARY_MOTION for row in (*motions, *pack_rows)),
    }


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
    ap.add_argument("--full-library", action="store_true", help="Pin all visible skins, actions and pack motions")
    ap.add_argument("--skins", type=int, help="Number of additional skin candidates (default: 48)")
    ap.add_argument("--emotes", type=int, help="Number of additional stationary-emote candidates (default: 96)")
    ap.add_argument("--seed", type=int, help="Candidate ranking seed (default: 20261218)")
    ap.add_argument("--pages", type=int, choices=range(1, 11), help="Pages per query in subset mode (default: 3)")
    args = ap.parse_args(argv)
    if args.out.exists() or args.out.is_symlink():
        ap.error("output catalog already exists; choose a new path")
    if args.full_library and any(n is not None for n in (args.skins, args.emotes, args.seed, args.pages)):
        ap.error("--full-library cannot be combined with --skins, --emotes, --seed or --pages")
    skins = 48 if args.skins is None else args.skins
    emotes = 96 if args.emotes is None else args.emotes
    rank_seed = 20261218 if args.seed is None else args.seed
    pages = 3 if args.pages is None else args.pages
    if min(skins, emotes) < 0 or not (skins or emotes):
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
        skin_template, motion_template = _templates(pinned, skins, emotes)
        by_id = set(pinned.assets)
        for aid in (a.upstream_id for a in pinned.assets.values() if a.upstream_id):
            try:
                by_id.add(validate_product_id(aid))
            except AssetError:
                pass  # Older catalog identifiers can be non-UUID aliases.
        fetch = MixamoFetcher(args.out.parent)
        if args.full_library:
            rows, summary = _library_assets(fetch, token, skin_template, motion_template, by_id)
            base["assets"].extend(rows)
            base["library"] = {"scope": "all_listed_products", **summary}
        else:
            skin = _products(fetch, token, "Character", ("",), pages) if skins else {}
            clips = _products(fetch, token, "Motion", _EMOTE_QUERIES, pages) if emotes else {}

            def ordered(products, limit, role):
                candidates = products.keys() - by_id
                if len(candidates) < limit:
                    raise AssetError(f"only {len(candidates)} new {role} candidates found; "
                                     f"requested {limit}. Increase --pages or lower the requested count")
                return sorted(candidates, key=lambda a: (hashlib.sha256(f"{rank_seed}/{a}".encode()).digest(), a))[:limit]

            for aid in ordered(skin, skins, SKIN):
                base["assets"].append({
                    "id": aid, "upstream_id": aid, "name": skin[aid], "role": SKIN, "rig": skin_template.rig,
                    "export": {"format": "fbx7_2019", "mesh": "t-pose"},
                })
                by_id.add(aid)
            for aid in ordered(clips, emotes, STATIONARY_EMOTE):
                base["assets"].append({
                    "id": aid, "upstream_id": aid, "name": clips[aid], "role": STATIONARY_EMOTE,
                    "rig": motion_template.rig,
                    "export": {**{k: v for k, v in motion_template.export.items() if k != "pack_member"}, "in_place": True},
                    "qualification": "Candidate; the injector must validate pose, floor, and room clearance.",
                })
            summary = {"added_skins": skins, "added_emotes": emotes,
                       "source_skin_candidates": len(skin), "source_emote_candidates": len(clips)}
            base.pop("library", None)
        base["version"] = version
        base["sources"] = list(dict.fromkeys([
            *base.get("sources", []), "Authenticated Mixamo product listings",
        ]))
        catalog, sha256 = _publish(args.out, base)
    except (AssetError, OSError, ValueError, TypeError, KeyError) as exc:
        print(f"Mixamo catalog discovery failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"catalog": str(args.out), "fingerprint": catalog.fingerprint, "sha256": sha256,
                      "assets": len(catalog.assets), **summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
