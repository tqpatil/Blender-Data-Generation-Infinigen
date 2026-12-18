import hashlib
import io
import json
import os
import struct
import tempfile
import threading
import unittest
import urllib.error
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from lbmca.synth.mixamo_assets import (
    DEFAULT_CATALOG,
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
from tools.mixamo_download import MixamoFetcher, main as download_main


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


if __name__ == "__main__":
    unittest.main()
