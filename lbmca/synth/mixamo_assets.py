"""Pinned Mixamo selection and shared cache for house tours (stdlib only).

Controller: ``catalog = load_catalog(path)`` then
``selection = select_scene(catalog, scene_id, scene_seed, actor_count)``.
Persist the selection before preparing assets; it is JSON-safe. Authenticated
prep (or local bootstrap) calls ``resolve_selection(catalog, selection, cache,
local_dir=..., fetcher=...)`` and persists the returned JSON-safe manifest.
Workers call ``read_resolved(cache, manifest)`` to get ordered actor dicts of
``role -> absolute Path``; this is strictly read-only and never uses auth.

Cache writers must share a filesystem with working POSIX advisory locks, or
run in one prep process/container (e.g. on a snapshot-based Modal Volume).
Commit the volume before scheduling workers. Manifests use relative blob
paths and exact checksums so workers can mount the cache at another location.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile
import uuid


DEFAULT_CATALOG = Path(__file__).with_name("mixamo_house_tour_catalog.json")
SKIN = "skin"
LOCOMOTION = "locomotion"
STATIONARY_EMOTE = "stationary_emote"
TRANSLATING_EMOTE = "translating_emote"
TRANSITION = "transition"
# Unqualified library motions are cached, but never drawn as an actor role.
LIBRARY_MOTION = "library_motion"
ROLES = (SKIN, LOCOMOTION, STATIONARY_EMOTE, TRANSLATING_EMOTE, TRANSITION)
_SCHEMA = 1
_SHA = re.compile(r"[0-9a-f]{64}")
_ID = re.compile(r"[a-zA-Z0-9_-]{1,128}")
_FBX_MAGIC = b"Kaydara FBX Binary  \x00\x1a\x00"
_HUMANOID = frozenset(
    ["hips", "spine", "head"]
    + [
        side + part
        for side in ("left", "right")
        for part in ("arm", "forearm", "hand", "upleg", "leg", "foot")
    ]
)


class AssetError(RuntimeError):
    """A missing, invalid, or incompatible asset."""


class SelectionResolutionError(AssetError):
    def __init__(self, failures: dict[str, str], stats: dict[str, int]):
        self.failures = failures
        self.stats = stats
        super().__init__("Mixamo assets unresolved: " + "; ".join(
            f"{asset_id}: {reason}" for asset_id, reason in failures.items()
        ))


def _digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _checksum(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _path(value: str) -> Path:
    if not isinstance(value, str) or "\\" in value:
        raise ValueError("expected a portable relative path")
    path = Path(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError("expected a portable relative path")
    return path


@dataclass(frozen=True)
class Asset:
    id: str
    name: str
    role: str
    rig: str
    upstream_id: str | None
    export: dict
    local_path: str | None = None
    local_sha256: str | None = None
    compatible_skins: tuple[str, ...] = ()
    qualification: str | None = None

    @property
    def identity(self) -> dict:
        return {
            "schema_version": _SCHEMA,
            "kind": "skin" if self.role == SKIN else "motion",
            "source": self.upstream_id or self.id,
            "rig": self.rig,
            "export": self.export,
        }

    @property
    def key(self) -> str:
        return _digest(self.identity)

    @property
    def filename(self) -> str:
        stem = re.sub(r"[^a-zA-Z0-9 ._\-]", "_", self.name).strip(" .")[:140]
        return (stem or self.id) + ".fbx"


@dataclass(frozen=True)
class Catalog:
    version: str
    fingerprint: str
    assets: dict[str, Asset]
    required_roles: tuple[str, ...]


def load_catalog(path: Path | str = DEFAULT_CATALOG) -> Catalog:
    """Load a pinned catalog. Array order and JSON formatting do not affect draws."""
    data = json.loads(Path(path).read_text())
    if data["schema_version"] != _SCHEMA or not data["version"]:
        raise ValueError("unsupported Mixamo catalog schema or empty version")
    required = set(data.get("required_roles", ROLES))
    if SKIN not in required or required.difference(ROLES):
        raise ValueError("Mixamo catalog requires a skin and only known roles")
    assets = {}
    for row in data["assets"]:
        asset = Asset(**{**row, "compatible_skins": tuple(sorted(set(row.get(
            "compatible_skins", ()
        ))))})
        if not _ID.fullmatch(asset.id) or asset.id in assets or not asset.name or not asset.rig:
            raise ValueError(f"invalid or duplicate catalog asset: {asset.id!r}")
        if asset.role not in (*ROLES, LIBRARY_MOTION) or not isinstance(asset.export, dict):
            raise ValueError(f"invalid role/export for {asset.id}")
        if asset.upstream_id is not None and not _ID.fullmatch(asset.upstream_id):
            raise ValueError(f"invalid upstream ID for {asset.id}")
        if asset.local_path:
            if _path(asset.local_path).suffix.lower() != ".fbx":
                raise ValueError(f"expected local FBX for {asset.id}")
            if not _SHA.fullmatch(asset.local_sha256 or ""):
                raise ValueError(f"bootstrap FBX must have a pinned SHA-256: {asset.id}")
        elif asset.local_sha256:
            raise ValueError(f"missing bootstrap path for {asset.id}")
        if not (asset.upstream_id or asset.local_path):
            raise ValueError(f"no source for {asset.id}")
        if not asset.upstream_id and not asset.id.startswith("local-"):
            raise ValueError(f"local-only asset must use local-* ID: {asset.id}")
        if asset.role in (SKIN, STATIONARY_EMOTE) and asset.export.get("in_place") is False:
            raise ValueError(f"unexpected root-motion export for {asset.id}")
        if asset.role in (LOCOMOTION, TRANSLATING_EMOTE) and asset.export.get("in_place") is not False:
            raise ValueError(f"root-motion export must be explicit for {asset.id}")
        if asset.role in (TRANSLATING_EMOTE, TRANSITION) and not asset.qualification:
            raise ValueError(f"motion qualification required for {asset.id}")
        assets[asset.id] = asset
    for asset in assets.values():
        if any(s not in assets or assets[s].role != SKIN for s in asset.compatible_skins):
            raise ValueError(f"unknown compatible skin for {asset.id}")
    roles = tuple(role for role in ROLES if role in required)
    fingerprint = _digest({
        "version": data["version"], "required_roles": roles,
        "assets": [vars(assets[k]) for k in sorted(assets)],
    })
    return Catalog(data["version"], fingerprint, assets, roles)


def _compatible(skin: Asset, motion: Asset) -> bool:
    return skin.rig == motion.rig and (
        not motion.compatible_skins or skin.id in motion.compatible_skins
    )


def _draw(pool, scene_key, role, slot):
    return min(pool, key=lambda a: (_digest([scene_key, slot, role, a.id]), a.id))


def select_scene(
    catalog: Catalog, scene_id: str | int, scene_seed: int, actor_count: int,
) -> dict:
    """Independently draw compatible asset roles for each scene, without disk or auth."""
    if not str(scene_id) or type(scene_seed) is not int or type(actor_count) is not int or actor_count < 1:
        raise ValueError("expected a scene ID, integer seed and positive actor count")
    scene_id = str(scene_id)
    scene_key = [catalog.fingerprint, scene_id, scene_seed]
    by_role = {role: [a for a in catalog.assets.values() if a.role == role] for role in ROLES}
    motion_roles = catalog.required_roles[1:]
    skins = [
        skin for skin in by_role[SKIN]
        if all(any(_compatible(skin, a) for a in by_role[role]) for role in motion_roles)
    ]
    if not skins:
        raise AssetError("catalog has no skins with all required compatible motion roles")
    actors = []
    seen = set()
    for slot in range(actor_count):
        skin = _draw([a for a in skins if a.id not in seen] or skins, scene_key, SKIN, slot)
        seen.add(skin.id)
        assets = {SKIN: skin.id}
        for role in ROLES[1:]:
            candidates = [a for a in by_role[role] if _compatible(skin, a)]
            if candidates:
                assets[role] = _draw(candidates, scene_key, role, slot).id
        actors.append({"slot": slot, "assets": assets})
    return {
        "schema_version": _SCHEMA, "catalog_version": catalog.version,
        "catalog_fingerprint": catalog.fingerprint, "scene_id": scene_id,
        "scene_seed": scene_seed, "actors": actors, "substitutions": [],
    }


def _chosen(catalog: Catalog, selection: dict) -> dict[str, Asset]:
    if (
        selection.get("schema_version") != _SCHEMA
        or selection.get("catalog_version") != catalog.version
        or selection.get("catalog_fingerprint") != catalog.fingerprint
    ):
        raise AssetError("recorded Mixamo selection requires its original pinned catalog")
    unique = {}
    actors = selection["actors"]
    if not actors:
        raise AssetError("empty Mixamo selection")
    for slot, actor in enumerate(actors):
        selected = actor["assets"]
        if actor["slot"] != slot or set(catalog.required_roles).difference(selected):
            raise AssetError(f"invalid or incomplete selection in slot {slot}")
        skin = catalog.assets.get(selected[SKIN])
        for role, asset_id in selected.items():
            asset = catalog.assets.get(asset_id)
            if role not in ROLES or not asset or asset.role != role or not skin or not _compatible(skin, asset):
                raise AssetError(f"invalid or incompatible {role} {asset_id} in slot {slot}")
            unique[asset_id] = asset
    return unique


def substitute_asset(
    catalog: Catalog, selection: dict, slot: int, role: str, replacement: str, reason: str,
) -> dict:
    """Record an explicitly accepted same-role substitution, e.g. after motion QA."""
    _chosen(catalog, selection)
    if not reason.strip() or not 0 <= slot < len(selection["actors"]):
        raise ValueError("substitution requires a valid slot and reason")
    update = deepcopy(selection)
    selected = update["actors"][slot]["assets"]
    old = selected.get(role)
    if old is None or old == replacement:
        raise ValueError("substitution must replace an existing role with a different asset")
    selected[role] = replacement
    _chosen(catalog, update)
    update["substitutions"].append({
        "slot": slot, "role": role, "from": old, "to": replacement, "reason": reason,
    })
    return update


def validate_fbx(path: Path, asset: Asset) -> None:
    """Check binary FBX framing and humanoid/skin/animation structure, without Blender.

    This is ingest validation, not evaluated foot-contact/turn qualification.
    """
    size = path.stat().st_size
    bones = set()
    flags = set()
    with path.open("rb") as f:
        def exact(n):
            value = f.read(n)
            if len(value) != n:
                raise AssetError("truncated binary FBX")
            return value

        if exact(len(_FBX_MAGIC)) != _FBX_MAGIC:
            raise AssetError("not a binary FBX")
        version, = struct.unpack("<I", exact(4))
        if not 7100 <= version <= 7900:
            raise AssetError("unsupported binary FBX version")
        header = struct.Struct("<QQQB" if version >= 7500 else "<IIIB")

        def nodes(limit, depth=0):
            if depth > 64:
                raise AssetError("binary FBX tree is too deep")
            while f.tell() + header.size <= limit:
                end, props, prop_bytes, name_bytes = header.unpack(exact(header.size))
                if end == props == prop_bytes == name_bytes == 0:
                    return True
                first_child = f.tell() + name_bytes + prop_bytes
                if not name_bytes or not first_child <= end <= limit:
                    raise AssetError("invalid binary FBX node bounds")
                name = exact(name_bytes)
                if name in (b"Model", b"Geometry", b"Deformer") and props >= 3:
                    fields = []
                    for _ in range(3):
                        tag = exact(1)
                        if tag in (b"L", b"I"):
                            exact(8 if tag == b"L" else 4)
                            fields.append(b"")
                        elif tag == b"S":
                            length, = struct.unpack("<I", exact(4))
                            if length > min(4096, first_child - f.tell()):
                                raise AssetError("invalid binary FBX object name")
                            fields.append(exact(length))
                        else:
                            break
                    if len(fields) == 3:
                        if name == b"Model" and fields[2] == b"LimbNode":
                            bone = fields[1].split(b"\0", 1)[0].rsplit(b":", 1)[-1]
                            bone = re.sub(rb"^mixamorig\d*_", b"", bone.lower())
                            bones.add(bone.decode("ascii", "ignore"))
                        elif name in (b"Geometry", b"Deformer"):
                            flags.add(fields[2])
                elif name == b"KeyTime" and props == 1 and prop_bytes >= 13:
                    if exact(1) == b"l":
                        count, encoding, length = struct.unpack("<III", exact(12))
                        if (
                            count >= 2 and length == prop_bytes - 13
                            and ((encoding == 0 and length == count * 8) or (encoding == 1 and length))
                        ):
                            flags.add(b"animated")
                if f.tell() > first_child:
                    raise AssetError("invalid binary FBX property bounds")
                f.seek(first_child)
                if first_child < end:
                    if not nodes(end, depth + 1) or f.tell() != end:
                        raise AssetError("unterminated binary FBX child list")
            return False

        if not nodes(size):
            raise AssetError("unterminated binary FBX")
    if not _HUMANOID.issubset(bones):
        raise AssetError("FBX does not contain the required Mixamo humanoid bones")
    if asset.role == SKIN and not {b"Mesh", b"Skin", b"Cluster"}.issubset(flags):
        raise AssetError("skin FBX has no skinned mesh")
    if asset.role != SKIN and b"animated" not in flags:
        raise AssetError("motion FBX has no multi-frame animation curves")


def _write_json(path: Path, value: dict) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            json.dump(value, out, sort_keys=True)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _blob_path(cache: Path, ref: dict) -> Path:
    relative = _path(ref["path"])
    key, sha = ref["key"], ref["sha256"]
    if (
        not _SHA.fullmatch(key) or not _SHA.fullmatch(sha)
        or len(relative.parts) != 4
        or relative.parts[:3] != ("objects", key, sha)
        or relative.suffix != ".fbx"
    ):
        raise AssetError("invalid cache blob reference")
    return cache / relative


def _checked_blob(cache: Path, ref: dict) -> Path:
    try:
        path = _blob_path(cache, ref)
        if path.stat().st_size != ref["size"] or _checksum(path) != ref["sha256"]:
            raise AssetError("cached FBX checksum or size mismatch")
        return path.resolve()
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise AssetError("cached FBX reference missing or invalid") from exc


def _cache_hit(cache: Path, entry: Path, asset: Asset) -> dict | None:
    try:
        ref = json.loads(entry.read_text())
        if ref["key"] != asset.key or ref["identity"] != asset.identity:
            return None
        if ref.get("origin") == "bootstrapped" and ref["sha256"] != asset.local_sha256:
            return None
        _checked_blob(cache, ref)
        return ref
    except (OSError, KeyError, TypeError, ValueError, AssetError):
        return None


def _resolve_asset(cache, asset, local_dir, fetcher, validator, expected_sha=None):
    key = asset.key
    entry = cache / "entries" / f"{key}.json"

    def cached():
        ref = _cache_hit(cache, entry, asset)
        if ref and (expected_sha is None or ref["sha256"] == expected_sha):
            return ref
        if expected_sha:
            for path in (cache / "objects" / key / expected_sha).glob("*.fbx"):
                ref = {"key": key, "identity": asset.identity, "sha256": expected_sha,
                       "path": path.relative_to(cache).as_posix(), "size": path.stat().st_size}
                try:
                    _checked_blob(cache, ref)
                except AssetError:
                    continue
                return ref
        return None

    ref = cached()
    if ref:
        return ref, "hits"
    if local_dir is None and (fetcher is None or not asset.upstream_id):
        raise AssetError("validated cache miss; no eligible bootstrap or authenticated fetcher")
    (cache / "locks").mkdir(parents=True, exist_ok=True)
    with (cache / "locks" / f"{key}.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ref = cached()
        if ref:
            return ref, "hits"
        stage = cache / "staging"
        stage.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=stage) as tmp:
            pending = Path(tmp) / asset.filename
            source = local_dir / _path(asset.local_path) if local_dir and asset.local_path else None
            if source and source.is_file():
                shutil.copyfile(source, pending)
                if _checksum(pending) != asset.local_sha256:
                    raise AssetError(f"bootstrap checksum mismatch for {asset.local_path}")
                origin = "bootstrapped"
            elif fetcher and asset.upstream_id:
                fetcher(asset, pending)
                origin = "downloaded"
            else:
                raise AssetError("validated cache miss; no eligible bootstrap or authenticated fetcher")
            if not pending.is_file():
                raise AssetError("asset preparation did not produce an FBX")
            validator(pending, asset)
            sha = _checksum(pending)
            if expected_sha is not None and sha != expected_sha:
                raise AssetError("prepared FBX does not match the scene's recorded checksum")
            size = pending.stat().st_size
            blob = cache / "objects" / key / sha / asset.filename
            blob.parent.mkdir(parents=True, exist_ok=True)
            with pending.open("rb") as source_file:
                os.fsync(source_file.fileno())
            os.replace(pending, blob)
            ref = {"key": key, "identity": asset.identity, "sha256": sha, "origin": origin,
                   "size": size, "path": blob.relative_to(cache).as_posix()}
            entry.parent.mkdir(parents=True, exist_ok=True)
            _write_json(entry, ref)
            return ref, origin


def _resolve_assets(assets, cache_dir, local_dir, fetcher, validator, recorded=None, progress=None):
    cache = Path(cache_dir)
    source = None if local_dir is None else Path(local_dir)
    stats = {"hits": 0, "bootstrapped": 0, "downloaded": 0}
    failures = {}
    refs = {}
    for done, (asset_id, asset) in enumerate(sorted(assets.items()), 1):
        try:
            expected = None
            if recorded is not None:
                old_ref = recorded["assets"][asset_id]
                _blob_path(cache, old_ref)
                if old_ref["key"] != asset.key:
                    raise AssetError("recorded resolution does not match catalog export settings")
                expected = old_ref["sha256"]
            ref, status = _resolve_asset(cache, asset, source, fetcher, validator, expected)
            refs[asset_id] = ref
            stats[status] += 1
        except (OSError, AssetError) as exc:
            failures[asset_id] = str(exc)
        if progress is not None:
            progress(done, len(assets), stats, len(failures))
    if failures:
        raise SelectionResolutionError(failures, stats)
    return refs, stats


def prepare_catalog(catalog: Catalog, cache_dir: Path | str, *,
                    local_dir: Path | str | None = None, fetcher=None, validator=validate_fbx, progress=None) -> dict:
    """Warm the immutable cache, including stash-only motions if present."""
    _, stats = _resolve_assets(catalog.assets, cache_dir, local_dir, fetcher, validator, progress=progress)
    return stats


def resolve_selection(
    catalog: Catalog, selection: dict, cache_dir: Path | str, *,
    local_dir: Path | str | None = None, fetcher=None, validator=validate_fbx,
    recorded: dict | None = None,
) -> dict:
    """Prepare unique selected assets; ``fetcher(asset, dest)`` runs only on misses.

    Pass the prior ``recorded`` manifest to repair a retry's missing/corrupt
    cache entries without accepting different bytes. Prefer ``read_resolved``
    when all assets are already known to be available.
    """
    if recorded is not None and recorded["selection"] != selection:
        raise AssetError("recorded resolution does not match scene selection")
    refs, stats = _resolve_assets(_chosen(catalog, selection), cache_dir, local_dir, fetcher, validator, recorded)
    return {"schema_version": _SCHEMA, "selection": deepcopy(selection),
            "assets": refs, "stats": stats}


def read_resolved(cache_dir: Path | str, manifest: dict) -> list[dict[str, Path]]:
    """Read/verify exactly the recorded FBXs, without trying to fix misses."""
    if manifest.get("schema_version") != _SCHEMA:
        raise AssetError("unsupported Mixamo resolution schema")
    try:
        paths = {asset_id: _checked_blob(Path(cache_dir), ref)
                 for asset_id, ref in manifest["assets"].items()}
        actors = manifest["selection"]["actors"]
        if not actors or any(actor["slot"] != slot or SKIN not in actor["assets"]
                             for slot, actor in enumerate(actors)):
            raise AssetError("invalid actor slots in Mixamo resolution")
        return [
            {role: paths[asset_id] for role, asset_id in actor["assets"].items()}
            for actor in actors
        ]
    except (AttributeError, KeyError, TypeError) as exc:
        raise AssetError("incomplete actor or asset data in Mixamo resolution") from exc


def batch_metrics(records, *, rejections=()) -> dict:
    """Summarize scene selections/resolutions; cache rates use unique scene requests."""
    counts = {role: Counter() for role in ROLES}
    pairs = Counter()
    cache = Counter()
    substitutions = 0
    for record in records:
        scene = record.get("selection", record)
        cache.update(record.get("stats", {}))
        substitutions += len(scene.get("substitutions", []))
        for actor in scene["actors"]:
            assets = actor["assets"]
            for role, asset_id in assets.items():
                counts[role][asset_id] += 1
            for role in (STATIONARY_EMOTE, TRANSLATING_EMOTE):
                if role in assets:
                    pairs[(assets[SKIN], role, assets[role])] += 1
    requests = sum(cache.values())
    return {
        "role_counts": {role: dict(sorted(counter.items())) for role, counter in counts.items()},
        "repeated_pairings": [
            {"skin": skin, "role": role, "emote": emote, "count": n}
            for (skin, role, emote), n in sorted(pairs.items()) if n > 1
        ],
        "cache": dict(cache), "cache_hit_rate": cache["hits"] / requests if requests else None,
        "substitutions": substitutions, "rejections": list(rejections),
    }


def validate_product_id(value: str) -> str:
    """Normalize character/job UUIDs before using them in transport routes."""
    try:
        return str(uuid.UUID(value))
    except (TypeError, ValueError, AttributeError) as exc:
        raise AssetError("invalid Mixamo character or job UUID") from exc
