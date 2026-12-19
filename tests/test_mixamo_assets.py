import hashlib
import io
import json
import os
import struct
import tempfile
import threading
import unittest
import urllib.error
from urllib.parse import parse_qs, urlsplit
from uuid import UUID
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from lbmca.synth.house_tour_batch import file_sha256, item_identity, make_batch
from lbmca.synth.mixamo_assets import (
    DEFAULT_CATALOG,
    LIBRARY_MOTION,
    LOCOMOTION,
    SKIN,
    STATIONARY_EMOTE,
    AssetError,
    SelectionResolutionError,
    batch_metrics,
    load_catalog,
    read_resolved,
    resolve_selection,
    select_scene,
    substitute_asset,
)
from tools import pin_house_tour_catalog as pin, prepare_house_tour_assets as prep
from tools.mixamo_download import MixamoFetcher, main as download_main, pack_member_key


_CHARACTER_ID = "00000000-0000-0000-0000-000000000001"
_MOTION_ID = "00000000-0000-0000-0000-000000000002"
_JOB_ID = "00000000-0000-0000-0000-000000000003"


def _fbx(kind, version=7400):
    """Make a small structural fixture, with no external FBX or credentials."""
    header = struct.Struct("<QQQB" if version >= 7500 else "<IIIB")
    terminator = bytes(header.size)

    def node(start, name, props=(), children=()):
        raw_props = b"".join(props)
        name = name.encode()
        body = b""
        for child in children:
            body += node(start + header.size + len(name) + len(raw_props) + len(body), *child)
        if children:
            body += terminator
        end = start + header.size + len(name) + len(raw_props) + len(body)
        return header.pack(end, len(props), len(raw_props), len(name)) + name + raw_props + body

    def named(node_name, name, subtype):
        def s(value):
            return b"S" + struct.pack("<I", len(value)) + value.encode()
        return node_name, (b"L" + bytes(8), s(name + "\x00\x01Model"), s(subtype))

    limbs = [
        "Hips", "Spine", "Head", "LeftArm", "LeftForeArm", "LeftHand", "RightArm",
        "RightForeArm", "RightHand", "LeftUpLeg", "LeftLeg", "LeftFoot", "RightUpLeg",
        "RightLeg", "RightFoot",
    ]
    children = [named("Model", f"mixamorig:{name}", "LimbNode") for name in limbs]
    if kind == SKIN:
        children.extend([
            named("Geometry", "mesh", "Mesh"), named("Deformer", "skin", "Skin"),
            named("Deformer", "cluster", "Cluster"),
        ])
    else:
        keys = b"l" + struct.pack("<IIIqq", 2, 0, 16, 0, 123)
        children.append(("AnimationCurve", (), [("KeyTime", (keys,))]))
    magic = b"Kaydara FBX Binary  \x00\x1a\x00" + struct.pack("<I", version)
    return magic + node(len(magic), "Objects", children=children) + terminator


def _row(asset_id, role, **kwargs):
    export = (
        {"format": "fbx7_2019", "mesh": "t-pose"}
        if role == SKIN else
        {"format": "fbx7_2019", "fps": 30, "reducekf": 0, "skin": False,
         "in_place": role != LOCOMOTION, "character_id": _CHARACTER_ID}
    )
    return {
        "id": asset_id, "upstream_id": _CHARACTER_ID if role == SKIN else _MOTION_ID,
        "role": role, "name": asset_id, "rig": "mixamorig-humanoid-v1", "export": export, **kwargs,
    }


class _CatalogFixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "cache"
        self.catalog_path = self.root / "catalog.json"
        self.rows = [_row("test-skin", SKIN), _row("test-motion", LOCOMOTION)]

    def catalog(self, rows=None, version="test"):
        self.catalog_path.write_text(json.dumps({
            "schema_version": 1, "version": version,
            "required_roles": [SKIN, LOCOMOTION], "assets": self.rows if rows is None else rows,
        }))
        return load_catalog(self.catalog_path)


class MixamoAssetsTests(_CatalogFixture):
    def test_scenes_have_independent_casts_and_round_trip(self):
        catalog = load_catalog()
        data = json.loads(DEFAULT_CATALOG.read_text())
        data["assets"].reverse()
        self.catalog_path.write_text(json.dumps(data))
        reordered = load_catalog(self.catalog_path)
        scenes = []
        seen = set()
        for i in range(24):
            selected = select_scene(catalog, f"scene-{i}", 101, 2)
            self.assertEqual(selected, select_scene(reordered, f"scene-{i}", 101, 2))
            self.assertEqual(selected, json.loads(json.dumps(selected)))
            seen.add(tuple(tuple(a["assets"].values()) for a in selected["actors"]))
            self.assertEqual(len({a["assets"][SKIN] for a in selected["actors"]}), 2)
            scenes.append(selected)
        self.assertGreater(len(seen), 20)
        metrics = batch_metrics(scenes)
        self.assertEqual(len(metrics["role_counts"][SKIN]), 4)
        self.assertGreater(len(metrics["repeated_pairings"]), 0)

    def test_compatibility_and_explicit_substitution(self):
        other_skin = _row("other-skin", SKIN, rig="different")
        allowed = _row("allowed", STATIONARY_EMOTE, compatible_skins=["test-skin"])
        replacement = _row("replacement", STATIONARY_EMOTE, compatible_skins=["test-skin"])
        restricted = _row("restricted", STATIONARY_EMOTE, compatible_skins=["other-skin"])
        catalog = self.catalog([*self.rows, other_skin, allowed, replacement, restricted])
        selected = select_scene(catalog, "scene", 22, 1)
        actor = selected["actors"][0]["assets"]
        self.assertEqual(actor[SKIN], "test-skin")
        prior = actor[STATIONARY_EMOTE]
        alternative = "replacement" if prior == "allowed" else "allowed"
        selected2 = substitute_asset(catalog, selected, 0, STATIONARY_EMOTE, alternative, "motion QA")
        self.assertEqual(selected2["substitutions"][0]["to"], alternative)
        self.assertEqual(selected["actors"][0]["assets"][STATIONARY_EMOTE], prior)
        with self.assertRaisesRegex(AssetError, "incompatible"):
            substitute_asset(catalog, selected, 0, STATIONARY_EMOTE, "restricted", "bad rig")
        with self.assertRaisesRegex(AssetError, "original pinned catalog"):
            resolve_selection(self.catalog(version="new"), selected, self.cache)

    def test_concurrent_misses_once_and_hits_do_not_fetch(self):
        catalog = self.catalog()
        selection = select_scene(catalog, "parallel", 10, 4)
        calls = Counter()
        barrier = threading.Barrier(8)

        def fetch(asset, dest):
            calls[asset.role] += 1
            dest.write_bytes(_fbx(asset.role, version=7700))

        def resolve(_):
            barrier.wait(timeout=10)
            return resolve_selection(catalog, selection, self.cache, fetcher=fetch)

        with ThreadPoolExecutor(max_workers=8) as pool:
            manifests = list(pool.map(resolve, range(8)))
        self.assertEqual(calls, {SKIN: 1, LOCOMOTION: 1})
        self.assertEqual(sum(m["stats"]["downloaded"] for m in manifests), 2)
        self.assertEqual(len(list((self.cache / "objects").rglob("*.fbx"))), 2)
        self.assertEqual(read_resolved(self.cache, manifests[0]), read_resolved(self.cache, manifests[-1]))

        def no_fetch(*_):
            self.fail("cache hit called the upstream fetcher")

        selected_again = json.loads(json.dumps(selection))
        final = resolve_selection(catalog, selected_again, self.cache, fetcher=no_fetch)
        self.assertEqual(final["stats"], {"hits": 2, "bootstrapped": 0, "downloaded": 0})

    def test_invalid_fbx_and_offline_misses_never_publish(self):
        catalog = self.catalog()
        selection = select_scene(catalog, "invalid", 1, 1)
        with self.assertRaises(SelectionResolutionError) as miss:
            resolve_selection(catalog, selection, self.cache)
        self.assertFalse(self.cache.exists())
        self.assertEqual(set(miss.exception.failures), {"test-skin", "test-motion"})

        def bad_fetch(asset, dest):
            dest.write_bytes(_fbx(LOCOMOTION) if asset.role == SKIN else _fbx(LOCOMOTION)[:-15])

        with self.assertRaises(SelectionResolutionError) as invalid:
            resolve_selection(catalog, selection, self.cache, fetcher=bad_fetch)
        self.assertIn("no skinned mesh", invalid.exception.failures["test-skin"])
        self.assertRegex(invalid.exception.failures["test-motion"], "FBX node bounds|unterminated")
        self.assertFalse(list(self.cache.rglob("*.json")))
        self.assertFalse(list(self.cache.rglob("*.fbx")))

    def test_retry_rejects_different_bytes_and_restores_exact_record(self):
        catalog = self.catalog()
        selection = select_scene(catalog, "repair", 10, 1)

        def fetch(asset, dest):
            dest.write_bytes(_fbx(asset.role))

        manifest = resolve_selection(catalog, selection, self.cache, fetcher=fetch)
        read_resolved(self.cache, manifest)[0][SKIN].write_bytes(b"corrupt")
        with self.assertRaisesRegex(AssetError, "checksum or size"):
            read_resolved(self.cache, manifest)

        def different(asset, dest):
            dest.write_bytes(_fbx(asset.role, version=7700))

        with self.assertRaisesRegex(SelectionResolutionError, "recorded checksum"):
            resolve_selection(catalog, selection, self.cache, fetcher=different, recorded=manifest)
        restored = resolve_selection(catalog, selection, self.cache, fetcher=fetch, recorded=manifest)
        self.assertEqual(restored["assets"], manifest["assets"])
        self.assertEqual(restored["stats"]["downloaded"], 1)

    def test_cli_local_bootstrap_and_token_free_resume(self):
        for row in self.rows:
            source = self.root / (row["id"] + ".fbx")
            data = _fbx(row["role"])
            source.write_bytes(data)
            row.update(local_path=source.name, local_sha256=hashlib.sha256(data).hexdigest())
        self.catalog()
        selection_out = self.root / "selection.json"
        manifest_out = self.root / "manifest.json"
        common = ["prepare", "--catalog", str(self.catalog_path), "--cache-dir", str(self.cache),
                  "--manifest-out", str(manifest_out), "--offline"]
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(download_main([
                *common, "--scene-id", "100", "--seed", "100", "--actors", "1",
                "--selection-out", str(selection_out), "--local-dir", str(self.root),
            ]), 0)
            original = manifest_out.read_bytes()
            self.assertEqual(download_main([*common, "--selection-in", str(selection_out)]), 0)
        self.assertEqual(manifest_out.read_bytes(), original)
        self.assertEqual(len(read_resolved(self.cache, json.loads(original))), 1)

    def test_bootstrap_rejects_an_unpinned_same_name_file(self):
        source = self.root / "skin.fbx"
        source.write_bytes(_fbx(SKIN))
        self.rows[0].update(local_path=source.name, local_sha256="a" * 64)
        catalog = self.catalog()
        selection = select_scene(catalog, "wrong-bootstrap", 1, 1)
        with self.assertRaises(SelectionResolutionError) as miss:
            resolve_selection(catalog, selection, self.cache, local_dir=self.root)
        self.assertIn("bootstrap checksum mismatch", miss.exception.failures["test-skin"])
        self.assertFalse(list(self.cache.rglob("*.fbx")))


class _Response(io.BytesIO):
    @property
    def headers(self):
        return {"Content-Length": str(len(self.getvalue()))}


class MixamoTransportTests(_CatalogFixture):
    def test_pinned_pack_member_is_not_replaced_when_upstream_changes(self):
        clip = self.catalog().assets["test-motion"]
        gms = {"model-id": "old", "params": []}
        clip = replace(clip, export={**clip.export, "pack_member": pack_member_key(gms)})

        def opener(request, *, timeout):
            self.assertEqual(request.get_method(), "GET")
            return _Response(json.dumps({"type": "MotionPack", "details": {
                "motions": [{"name": "Same name", "gms_hash": {**gms, "model-id": "new"}}],
            }}).encode())

        fetcher = MixamoFetcher(self.cache, opener=opener)
        with patch.dict(os.environ, {"MIXAMO_TOKEN": "fixture"}), self.assertRaisesRegex(
            AssetError, "pack member is no longer available"
        ):
            fetcher(clip, self.root / "no-export.fbx")

    def test_upstream_skin_and_motion_and_transient_get(self):
        catalog = self.catalog()
        selection = select_scene(catalog, "upstream", 1, 1)
        requests = []
        exports = []
        slept = []
        kind = None

        def response(data):
            return _Response(json.dumps(data).encode())

        def open_request(request, *, timeout):
            nonlocal kind
            url = request.full_url
            requests.append(url)
            if "/products/" in url:
                # First request is throttled; the retry must use the same pinned ID.
                if requests.count(url) == 1:
                    raise urllib.error.HTTPError(url, 429, "rate limited", {"Retry-After": "99"}, None)
                self.assertIn(_MOTION_ID, url)
                return response({"details": {"gms_hash": {
                    "model-id": "fake-model", "params": [["speed", 0.0]], "inplace": True,
                }}})
            if url.endswith("/animations/export"):
                payload = json.loads(request.data)
                exports.append(payload)
                kind = SKIN if payload["type"] == "Character" else LOCOMOTION
                self.assertIsNotNone(request.get_header("Authorization"))
                return response({"uuid": _JOB_ID})
            if url.endswith(f"/characters/{_JOB_ID}/monitor"):
                return response({"status": "completed", "job_result": "https://example.invalid/export.fbx"})
            self.assertEqual(url, "https://example.invalid/export.fbx")
            self.assertIsNone(request.get_header("Authorization"))
            return _Response(_fbx(kind))

        fetcher = MixamoFetcher(self.cache, opener=open_request, sleep=slept.append)
        with patch.dict(os.environ, {"MIXAMO_TOKEN": "synthetic-test-value"}, clear=True):
            resolved = resolve_selection(catalog, selection, self.cache, fetcher=fetcher)
        self.assertEqual(resolved["stats"]["downloaded"], 2)
        self.assertEqual(slept, [8])
        requests_before = list(requests)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_selection(catalog, selection, self.cache, fetcher=fetcher)["stats"]["hits"], 2)
        self.assertEqual(requests, requests_before)
        by_type = {p["type"]: p for p in exports}
        self.assertEqual(by_type["Character"]["preferences"]["mesh"], "t-pose")
        self.assertEqual(by_type["Motion"]["gms_hash"][0]["params"], "0")
        self.assertIs(by_type["Motion"]["gms_hash"][0]["inplace"], False)
        self.assertTrue(all(x["character_id"] == _CHARACTER_ID for x in exports))
        self.assertNotIn("synthetic-test-value", json.dumps(resolved))

    def test_ambiguous_submission_is_not_replayed_or_logged(self):
        catalog = self.catalog()
        requests = []

        def disconnected(request, *, timeout):
            requests.append(request)
            raise OSError("synthetic sensitive response detail")

        fetcher = MixamoFetcher(self.cache, opener=disconnected,
                                sleep=lambda _: self.fail("POST should not retry"))
        with patch.dict(os.environ, {"MIXAMO_TOKEN": "synthetic-test-value"}, clear=True):
            with self.assertRaisesRegex(AssetError, "submission may have been accepted") as rejected:
                fetcher(catalog.assets["test-skin"], self.root / "unused.fbx")
        self.assertEqual(len(requests), 1)
        self.assertNotIn("synthetic", str(rejected.exception))


class HouseTourAssetCliTests(_CatalogFixture):
    TOKEN = "synthetic-fixture-token"

    def setUp(self):
        super().setUp()
        self.rows.append(_row("test-emote", STATIONARY_EMOTE, upstream_id=str(UUID(int=4))))
        self.catalog()
        self.output = self.root / "expanded.json"
        self.pin_args = ["--base", str(self.catalog_path), "--out", str(self.output),
                         "--version", "expanded", "--skins", "12", "--emotes", "16", "--pages", "2"]

    def run_cli(self, command, args, *, auth=True):
        stdout, stderr = io.StringIO(), io.StringIO()
        env = {"MIXAMO_TOKEN": self.TOKEN} if auth else {}
        with patch.dict(os.environ, env, clear=True), redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                status = command(args)
            except SystemExit as exc:
                status = exc.code
        self.assertNotIn(self.TOKEN, stdout.getvalue() + stderr.getvalue())
        return status, json.loads(stdout.getvalue()) if stdout.getvalue() else None, stderr.getvalue()

    def test_full_library_traverses_pages_expands_packs_and_warms_all_roles(self):
        requests, exports, pages = [], [], []
        pack_first, pack_second = (str(UUID(int=n)) for n in (600, 601))

        def row(kind, n, name):
            return {"type": kind, "id": str(UUID(int=n)), "name": name}

        def gms(name):
            return {"model-id": name, "params": [["speed", 0.5]], "inplace": True}

        def upstream(request, *, timeout):
            url = urlsplit(request.full_url)
            requests.append(url.path)
            if url.hostname == "assets.example.invalid":
                self.assertIsNone(request.get_header("Authorization"))
                return _Response(_fbx(SKIN if exports[-1]["type"] == "Character" else LIBRARY_MOTION))
            self.assertEqual(request.get_header("Authorization"), f"Bearer {self.TOKEN}")
            if url.path.endswith("/products"):
                query = parse_qs(url.query, keep_blank_values=True)
                self.assertEqual(query["query"], [""])
                page = int(query["page"][0])
                kind = query["type"][0]
                pages.append((kind, page))
                if kind == "Character":
                    rows = [row(kind, 1, "Existing"), row(kind, 101, "New skin")] if page == 1 else []
                    data = {"results": rows}  # Exercise the empty-page terminator.
                else:
                    self.assertEqual(kind, "Motion,MotionPack")
                    rows = [row("Motion", 200 + page, "Standing Gesture" if page == 12 else f"Jump {page}")]
                    if page == 1:
                        rows += [row("MotionPack", 600, "First pack"), row("Motion", 4, "Existing emote")]
                        rows[1]["motions"] = [{"name": "Already listed", "product_id": str(UUID(int=201))}]
                    if page == 12:
                        rows += [row("MotionPack", 601, "Second pack")]
                    data = {"results": rows, "pagination": {"num_pages": 12}}
            elif "/products/" in url.path:
                aid = url.path.rsplit("/", 1)[-1]
                member = {"name": "Flying Kick", "gms_hash": gms("unique-pack")}
                if aid == pack_first:
                    motions = [member, {"name": "Already listed", "gms_hash": gms("must-not-export")}]
                    data = {"id": aid, "type": "MotionPack", "details": {"motions": motions}}
                elif aid == pack_second:
                    data = {"id": aid, "type": "MotionPack", "details": {"motions": [member]}}
                else:
                    data = {"id": aid, "type": "Motion", "details": {"gms_hash": gms(aid)}}
            elif url.path.endswith("/animations/export"):
                exports.append(json.loads(request.data))
                data = {"uuid": _JOB_ID}
            else:
                self.assertTrue(url.path.endswith(f"/characters/{_JOB_ID}/monitor"))
                data = {"status": "completed", "job_result": "https://assets.example.invalid/file.fbx"}
            return _Response(json.dumps(data).encode())

        def factory(cache_dir):
            return MixamoFetcher(cache_dir, opener=upstream, sleep=lambda _: None)

        args = [*self.pin_args[:6], "--full-library"]
        warm = ["--catalog", str(self.output), "--cache-dir", str(self.cache), "--all-assets"]
        with patch.object(pin, "MixamoFetcher", factory):
            status, pinned, error = self.run_cli(pin.main, args)
        self.assertEqual((status, error), (0, ""))
        self.assertEqual((pinned["source_skins"], pinned["source_standalone_motions"], pinned["source_packs"]), (2, 13, 2))
        self.assertEqual(pinned["added_pack_motions"], 1)
        self.assertIn(("Motion,MotionPack", 12), pages)
        self.assertNotIn(("Motion,MotionPack", 13), pages)
        self.assertIn(("Character", 2), pages)
        catalog = load_catalog(self.output)
        archived = {a.id for a in catalog.assets.values() if a.role == LIBRARY_MOTION}
        self.assertEqual(len(archived), 12)
        self.assertTrue(all(not catalog.assets[a].export["in_place"] for a in archived))
        for seed in range(10):
            selection = select_scene(catalog, "full", seed, 3)
            self.assertFalse(any(archived.intersection(a["assets"].values()) for a in selection["actors"]))
        with patch.object(prep, "MixamoFetcher", factory):
            status, stats, error = self.run_cli(prep.main, [*warm, "--progress-every", "10"])
            self.assertEqual(status, 0)
            self.assertIn(f"Mixamo {len(catalog.assets)}/{len(catalog.assets)}", error)
            self.assertEqual(stats["downloaded"], len(catalog.assets))
            self.assertEqual(sum(p["product_name"] == "Flying Kick" for p in exports), 1)
            self.assertFalse(any(p["gms_hash"] and p["gms_hash"][0]["model-id"] == "must-not-export"
                                 for p in exports))
            before = len(requests)
            self.assertEqual(self.run_cli(prep.main, [*warm, "--offline"], auth=False)[1]["hits"], len(catalog.assets))
            self.assertEqual(len(requests), before)

    def test_full_library_does_not_publish_when_pagination_breaks(self):
        args = [*self.pin_args[:6], "--full-library"]
        product = {"type": "Character", "id": _CHARACTER_ID, "name": "Skin"}
        for rows, reason in (([product], "repeated a library page"), ([], "empty page")):
            with self.subTest(reason=reason), patch.object(pin, "MixamoFetcher") as factory:
                factory.return_value._json.side_effect = [
                    {"results": [product], "pagination": {"num_pages": 2}},
                    {"results": rows, "pagination": {"num_pages": 2}},
                ]
                status, _, error = self.run_cli(pin.main, args)
                self.assertEqual(status, 1)
                self.assertIn(reason, error)
                self.assertFalse(self.output.exists())

    def test_seeded_discovery_to_exact_partition_cache_and_offline_rerun(self):
        calls, sleeps, exports = [], [], []
        reverse = False

        def products(kind, number, name):
            return [{"type": kind, "id": str(UUID(int=n)), "name": f"{name} {n}"} for n in number]

        def upstream(request, *, timeout):
            url = urlsplit(request.full_url)
            calls.append(url.path)
            if url.hostname == "assets.example.invalid":
                self.assertIsNone(request.get_header("Authorization"))
                return _Response(_fbx(SKIN if exports[-1]["type"] == "Character" else STATIONARY_EMOTE))
            self.assertEqual(url.hostname, "www.mixamo.com")
            self.assertEqual(request.get_header("Authorization"), f"Bearer {self.TOKEN}")
            self.assertNotIn(self.TOKEN, request.full_url)
            if url.path.endswith("/products"):
                if len(calls) == 1:
                    raise urllib.error.HTTPError(request.full_url, 429, "", {"Retry-After": "1"}, None)
                query = parse_qs(url.query, keep_blank_values=True)
                page = int(query["page"][0])
                kind = query["type"][0]
                if kind == "Character":
                    rows = products(kind, range(100 + (page - 1) * 10, 100 + page * 10), "Skin")
                    rows += products(kind, [1], "Existing skin under a local catalog alias")
                    rows += [{"type": kind, "name": self.TOKEN, "id": str(UUID(int=999))}]
                else:
                    rows = products(kind, range(200 + (page - 1) * 12, 200 + page * 12), "Standing gesture")
                    rows += products(kind, [4], "Existing emote under a local catalog alias")
                    rows += products(kind, [996], "Sitting Idle")
                    rows += products("MotionPack", [998], "Unusable motion pack")
                    rows += [None, {"type": kind, "name": "Bad upstream ID", "id": "bad-id"}]
                return _Response(json.dumps({"results": rows[::-1] if reverse else rows}).encode())
            if "/products/" in url.path:
                return _Response(json.dumps({"id": url.path.rsplit("/", 1)[-1], "type": "Motion",
                                             "details": {"gms_hash": {"model-id": "fixture",
                                                                      "params": []}}}).encode())
            if url.path.endswith("/animations/export"):
                exports.append(json.loads(request.data))
                return _Response(json.dumps({"uuid": _JOB_ID}).encode())
            self.assertTrue(url.path.endswith(f"/characters/{_JOB_ID}/monitor"))
            return _Response(b'{"status":"completed","job_result":"https://assets.example.invalid/file.fbx"}')

        def factory(cache_dir):
            return MixamoFetcher(cache_dir, opener=upstream, sleep=sleeps.append)

        with patch.object(pin, "MixamoFetcher", factory):
            status, pinned, error = self.run_cli(pin.main, self.pin_args)
            self.assertEqual((status, error), (0, ""))
            self.assertEqual(sleeps, [1])
            self.assertEqual(pinned["sha256"], file_sha256(self.output))
            self.assertEqual((pinned["added_skins"], pinned["added_emotes"]), (12, 16))
            self.assertEqual((pinned["source_skin_candidates"], pinned["source_emote_candidates"]), (21, 25))
            reverse = True
            same = self.root / "same.json"
            args = [str(same) if arg == str(self.output) else arg for arg in self.pin_args]
            self.assertEqual(self.run_cli(pin.main, args)[0], 0)
            self.assertEqual(same.read_bytes(), self.output.read_bytes())
            different = self.root / "different.json"
            args = [str(different) if arg == str(self.output) else arg for arg in self.pin_args]
            self.assertEqual(self.run_cli(pin.main, [*args, "--seed", "4"])[0], 0)
            self.assertNotEqual(load_catalog(different).assets.keys(), load_catalog(same).assets.keys())

        catalog = load_catalog(self.output)
        self.assertNotIn(self.TOKEN, self.output.read_text())
        self.assertTrue({row["id"] for row in self.rows} <= catalog.assets.keys())
        self.assertTrue(all(str(UUID(int=n)) not in catalog.assets for n in (1, 4, 996, 998, 999)))
        draws = [select_scene(catalog, "same-scene", seed, 3) for seed in range(24)]
        for seed, draw in enumerate(draws):
            self.assertEqual(draw, select_scene(catalog, "same-scene", seed, 3))
            self.assertEqual(len({a["assets"][SKIN] for a in draw["actors"]}), 3)
        metrics = batch_metrics(draws)
        self.assertGreaterEqual(len(metrics["role_counts"][SKIN]), 10)
        self.assertGreaterEqual(len(metrics["role_counts"][STATIONARY_EMOTE]), 13)
        self.assertGreater(len({tuple(a["assets"].items()) for d in draws for a in d["actors"]}), 50)

        batch = make_batch(name="randomized", count=2, start_seed=771, partition_size=1, max_actors=1,
                           asset_catalog="/catalog.json", mixamo_pool="/cache", catalog_sha256=pinned["sha256"])
        batch_path = self.root / "batch.json"
        batch_path.write_text(json.dumps(batch))
        item = item_identity(batch, 1)
        expected = set()
        for seed in item["seed_candidates"]:
            choice = select_scene(catalog, f"{item['run_id']}/{seed}", seed, 1)
            expected.update(choice["actors"][0]["assets"].values())
        self.assertLess(len(expected), len(catalog.assets))
        self.assertTrue(any(catalog.assets[aid].role == SKIN and aid not in {r["id"] for r in self.rows}
                            for aid in expected))
        self.assertTrue(any(catalog.assets[aid].role == STATIONARY_EMOTE and aid not in {r["id"] for r in self.rows}
                            for aid in expected))
        common = ["--cache-dir", str(self.cache), "--batch-config", str(batch_path),
                  "--partition-index", "1", "--partition-index", "1"]
        args = ["--catalog", str(self.output), *common]
        with patch.object(prep, "MixamoFetcher", factory):
            n_calls = len(calls)
            status, _, error = self.run_cli(prep.main, ["--catalog", str(different), *common])
            self.assertEqual(status, 1)
            self.assertIn("SHA-256", error)
            self.assertEqual(len(calls), n_calls)
            self.assertFalse(self.cache.exists())
            status, warmed, error = self.run_cli(prep.main, args)
            self.assertEqual((status, error), (0, ""))
            self.assertEqual(warmed["scene_candidates"], len(item["seed_candidates"]))
            self.assertEqual(warmed["unique_assets_prepared"], len(expected))
            self.assertEqual(warmed["downloaded"], len(expected))
            self.assertEqual(len(exports), len(expected))
            self.assertEqual(
                {p.stem for p in (self.cache / "entries").glob("*.json")},
                {catalog.assets[aid].key for aid in expected},
            )
            n_calls = len(calls)
            for mode in ([], ["--offline"]):
                status, resumed, error = self.run_cli(prep.main, [*args, *mode], auth=False)
                self.assertEqual((status, error), (0, ""))
                self.assertEqual((resumed["hits"], resumed["downloaded"]), (len(expected), 0))
            self.assertEqual(len(calls), n_calls)

    def test_rejected_auth_and_bad_listings_do_not_publish(self):
        calls = []

        def unauthorized(request, *, timeout):
            calls.append(request)
            raise urllib.error.HTTPError(request.full_url, 403, self.TOKEN, {}, None)

        status, _, error = self.run_cli(pin.main, self.pin_args, auth=False)
        self.assertEqual(status, 2)
        self.assertIn("MIXAMO_TOKEN is required", error)
        fetcher = MixamoFetcher(self.cache, opener=unauthorized, sleep=lambda _: self.fail("retried auth"))
        with patch.object(pin, "MixamoFetcher", return_value=fetcher):
            status, _, error = self.run_cli(pin.main, self.pin_args)
            self.assertEqual(status, 1)
            self.assertIn("refresh", error)
            self.assertEqual(len(calls), 1)
        for body, message in [(b'{"results":{}}', "missing results array"),
                              (b'{"results":[]}', "only 0 new skin candidates")]:
            fetcher = MixamoFetcher(self.cache, opener=lambda *a, **k: _Response(body))
            with patch.object(pin, "MixamoFetcher", return_value=fetcher):
                status, _, error = self.run_cli(pin.main, self.pin_args)
                self.assertEqual(status, 1)
                self.assertIn(message, error)
        self.assertFalse(self.output.exists())

    def test_catalog_publish_never_replaces_concurrent_writer(self):
        original_link = os.link

        def publish_competitor(source, target):
            target.write_bytes(self.catalog_path.read_bytes())
            original_link(source, target)

        original = json.loads(self.catalog_path.read_text())
        with patch.object(pin.os, "link", publish_competitor):
            with self.assertRaisesRegex(AssetError, "already exists"):
                pin._publish(self.output, {**original, "version": "another"})
        self.assertEqual(self.output.read_bytes(), self.catalog_path.read_bytes())
        self.assertEqual(list(self.root.glob(".expanded.json.*")), [])
        status, _, error = self.run_cli(pin.main, self.pin_args)
        self.assertEqual(status, 2)
        self.assertIn("already exists", error)

    def test_auth_failure_preserves_bootstrap_progress_for_retry(self):
        local = self.root / "skin.fbx"
        local.write_bytes(_fbx(SKIN))
        self.rows[0].update(local_path=local.name, local_sha256=file_sha256(local))
        self.catalog()
        calls = []

        def unauthorized(request, *, timeout):
            calls.append(request)
            raise urllib.error.HTTPError(request.full_url, 401, self.TOKEN, {}, None)

        fetcher = MixamoFetcher(self.cache, opener=unauthorized, sleep=lambda _: self.fail("retried auth"))
        args = ["--all-assets", "--catalog", str(self.catalog_path), "--cache-dir", str(self.cache),
                "--local-dir", str(self.root)]
        with patch.object(prep, "MixamoFetcher", return_value=fetcher):
            status, _, error = self.run_cli(prep.main, args)
            self.assertEqual(status, 1)
            self.assertIn("refresh it and rerun", error)
            self.assertIn("2 unresolved", error)
            self.assertEqual(len(calls), 1)
            self.assertEqual(len(list((self.cache / "entries").glob("*.json"))), 1)
            status, _, error = self.run_cli(prep.main, args, auth=False)
            self.assertEqual(status, 1)
            self.assertIn("MIXAMO_TOKEN is required for upstream cache misses", error)
            self.assertIn("2 unresolved", error)
            self.assertEqual(len(calls), 1)

        def fetch(asset, dest):
            calls.append(asset.id)
            dest.write_bytes(_fbx(asset.role))

        with patch.object(prep, "MixamoFetcher", return_value=fetch):
            status, resumed, error = self.run_cli(prep.main, args)
        self.assertEqual((status, error), (0, ""))
        self.assertEqual((resumed["hits"], resumed["downloaded"], resumed["bootstrapped"]), (1, 2, 0))
        self.assertEqual(set(calls[1:]), {"test-motion", "test-emote"})
        status, offline, error = self.run_cli(prep.main, [*args, "--offline"], auth=False)
        self.assertEqual((status, error, offline["hits"]), (0, "", 3))


if __name__ == "__main__":
    unittest.main()
