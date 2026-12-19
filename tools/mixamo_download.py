#!/usr/bin/env python3
"""Prepare pinned per-scene Mixamo assets, or manage the legacy local library.

``prepare`` works offline with validated cache hits or matching local bootstrap
assets. If ``MIXAMO_TOKEN`` is already present in its environment, it may fetch
missing upstream products. It never prompts for or stores credentials.

    python tools/mixamo_download.py prepare --scene-id s123 --seed 123 \\
      --actors 3 --cache-dir /mnt/shared/mixamo --local-dir models/mixamo/realistic \\
      --selection-out s123.assets.json --manifest-out s123.cache.json

    python tools/mixamo_download.py prepare --selection-in s123.assets.json \\
      --cache-dir /mnt/shared/mixamo --manifest-out s123.cache.json

Legacy commands (not used by scene prep)::

  python tools/mixamo_download.py --prompt          # legacy interactive mode
  python tools/mixamo_download.py --limit 20         # smoke test
  python tools/mixamo_download.py --names Jogging,Running --loco-only
  python tools/mixamo_download.py --gui              # Electron login helper
  python tools/mixamo_download.py --rebuild-catalog  # refresh mixamo_catalog.json
"""

from __future__ import annotations

import argparse
import fcntl
import getpass
import hashlib
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_VENDOR = _ROOT / "third_party" / "mixamo-downloader"
_DEFAULT_OUT = _ROOT / "models" / "mixamo" / "realistic"
_CATALOG = _ROOT / "configs" / "mixamo_catalog.json"
_API_URL = "https://www.mixamo.com/api/v1/"

# Direct script invocation leaves only tools/ on sys.path.
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from lbmca.synth.mixamo_assets import (
    DEFAULT_CATALOG,
    SKIN,
    Asset,
    AssetError,
    _write_json,
    load_catalog,
    read_resolved,
    resolve_selection,
    select_scene,
    validate_product_id,
)

_LOCO_RE = re.compile(
    r"\b(walk|walking|jog|jogging|run|running|sprint|strafe|crawl|"
    r"crouch\s*walk|trot|march|limp|sneak)\b",
    re.I,
)
_PRIOR = {
    "walk": 1.15,
    "walking": 1.15,
    "jog": 2.8,
    "jogging": 2.8,
    "run": 3.1,
    "running": 3.1,
    "sprint": 3.5,
}


def _fetch_primary_character(token: str) -> str | None:
    """Resolve MIXAMO_CHARACTER via Mixamo primary-character API."""
    req = urllib.request.Request(
        "https://www.mixamo.com/api/v1/characters/primary",
        headers={
            "Accept": "application/json",
            "Authorization": f"Bearer {token}",
            "X-Api-Key": "mixamo2",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print(f"[mixamo] primary character lookup failed: {exc}", flush=True)
        return None
    for key in ("primary_character_id", "character_id", "id"):
        value = data.get(key) if isinstance(data, dict) else None
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _resolve_auth(prompt: bool) -> tuple[str, str]:
    token = os.environ.get("MIXAMO_TOKEN", "").strip()
    character = os.environ.get("MIXAMO_CHARACTER", "").strip()
    if prompt:
        print(
            "\nMixamo auth (Bearer token — not your Adobe password):\n"
            "  1. Log in at https://www.mixamo.com\n"
            "  2. DevTools (F12) → Console → localStorage.access_token\n"
            "  3. Paste the token below\n"
        )
        token = getpass.getpass("MIXAMO_TOKEN: ").strip().strip('"').strip("'")
    if not character and token:
        character = _fetch_primary_character(token) or ""
        if character:
            print(f"[mixamo] resolved primary character {character[:8]}…", flush=True)
    if prompt and not character:
        print(
            "\nCharacter UUID: open any animation, DevTools → Network,\n"
            "copy character_id from /api/v1/products/...?character_id=<uuid>\n"
        )
        character = input("MIXAMO_CHARACTER: ").strip().strip('"').strip("'")
    if not token or not character:
        raise SystemExit(
            "Missing MIXAMO_TOKEN or MIXAMO_CHARACTER in the environment."
        )
    return token, character


class _HTTPSRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Authorization is unredirected; only credential-free CDN GETs may redirect.
        if req.full_url.startswith(_API_URL) or urllib.parse.urlsplit(newurl).scheme != "https":
            raise AssetError("unexpected Mixamo response redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def normalized_motion_hash(gms: dict) -> dict:
    if not isinstance(gms, dict) or not gms.get("model-id"):
        raise AssetError("Mixamo motion has no exportable gms_hash")
    try:
        params = gms.get("params", [])
        if not isinstance(params, str):
            params = ",".join(format(float(row[1]), ".12g") for row in params)
    except (TypeError, ValueError, IndexError, KeyError):
        raise AssetError("unsupported Mixamo motion parameters") from None
    return {**gms, "params": params}


def pack_member_key(gms: dict) -> str:
    """Pin upstream animation settings independently of member order and display names."""
    data = normalized_motion_hash(gms)
    data.pop("inplace", None)
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def pack_members(product: dict) -> list:
    details = product.get("details")
    if isinstance(details, dict):
        motions = details.get("motions")
        if isinstance(motions, list) and motions and all(isinstance(m, dict) for m in motions):
            return motions
        if not motions and details.get("gms_hash"):
            return [{"name": product.get("name"), "gms_hash": details["gms_hash"]}]
    raise AssetError("Mixamo pack has no exportable motion details")


class MixamoFetcher:
    """Fetch one pinned skin or motion on a cache miss, reading auth only then."""

    def __init__(self, cache_dir: Path | str, *, opener=None, sleep=time.sleep):
        self.lock_path = Path(cache_dir) / "locks" / "upstream-export.lock"
        self._opener = opener or urllib.request.build_opener(_HTTPSRedirect()).open
        self._sleep = sleep

    def _request(self, request, label, read, *, timeout):
        post = request.get_method() == "POST"
        for attempt in range(4):
            try:
                with self._opener(request, timeout=timeout) as response:
                    return read(response)
            except urllib.error.HTTPError as exc:
                status = exc.code
                retry_after = (exc.headers or {}).get("Retry-After", "")
                exc.close()
                # Do not resubmit ambiguous POSTs; the server may have accepted
                # the first job. 429 is an explicit refusal, so it is safe.
                transient = status == 429 or (not post and (status == 408 or 500 <= status < 600))
                if not transient or attempt == 3:
                    suffix = " (submission may have been accepted)" if post and status >= 500 else ""
                    raise AssetError(f"{label} failed (HTTP {status}){suffix}") from None
                delay = min(8, int(retry_after)) if retry_after.isdecimal() and len(retry_after) < 6 else 2 ** attempt
            except (OSError, http.client.HTTPException):
                if post or attempt == 3:
                    suffix = " (submission may have been accepted)" if post else ""
                    raise AssetError(f"{label} could not reach Mixamo{suffix}") from None
                delay = 2 ** attempt
            self._sleep(delay)

    def _json(self, token: str, route: str, *, payload: dict | None = None) -> dict:
        body = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(
            _API_URL + route, data=body,
            headers={"Accept": "application/json", "Content-Type": "application/json",
                     "X-Api-Key": "mixamo2", "X-Requested-With": "XMLHttpRequest"},
        )
        request.add_unredirected_header("Authorization", f"Bearer {token}")
        try:
            data = self._request(request, "Mixamo API", json.load, timeout=30)
        except ValueError:
            raise AssetError("invalid Mixamo JSON response") from None
        if not isinstance(data, dict):
            raise AssetError("unexpected Mixamo API response")
        return data

    def _payload(self, token: str, asset: Asset) -> tuple[str, dict]:
        export = asset.export
        fmt = export.get("format")
        if fmt not in ("fbx7", "fbx7_2019"):
            raise AssetError("catalog must pin a Mixamo binary FBX export format")
        if asset.role == SKIN:
            character_id = validate_product_id(asset.upstream_id)
            if export.get("mesh") != "t-pose":
                raise AssetError("catalog must pin a Mixamo T-pose skin export")
            return character_id, {
                "character_id": character_id, "product_name": asset.name,
                "type": "Character", "gms_hash": None,
                "preferences": {"format": fmt, "mesh": export["mesh"]},
            }
        cid = validate_product_id(export.get("character_id"))
        if export.get("fps") not in (24, 30, 60) or export.get("reducekf") not in (0, 1, 2):
            raise AssetError("catalog must pin valid Mixamo FPS and key reduction")
        if export.get("skin") is not False or type(export.get("in_place")) is not bool:
            raise AssetError("catalog must pin motion-only export and root-motion mode")
        query = urllib.parse.urlencode({"similar": 0, "character_id": cid})
        upstream = validate_product_id(asset.upstream_id)
        product = self._json(token, f"products/{upstream}?{query}")
        if product.get("id", upstream) != upstream:
            raise AssetError("Mixamo did not return the pinned product")
        if "pack_member" in export:
            if product.get("type", "MotionPack") != "MotionPack":
                raise AssetError("Mixamo did not return the pinned motion pack")
            for member in pack_members(product):
                if pack_member_key(member.get("gms_hash")) == export["pack_member"]:
                    gms = normalized_motion_hash(member["gms_hash"])
                    break
            else:
                raise AssetError("pinned Mixamo pack member is no longer available")
            name = asset.name
        else:
            if product.get("type", "Motion") != "Motion":
                raise AssetError("Mixamo did not return the pinned individual motion")
            details = product.get("details")
            gms = normalized_motion_hash(details.get("gms_hash") if isinstance(details, dict) else None)
            name = product.get("name") or asset.name
        return cid, {
            "character_id": cid, "product_name": name,
            "type": "Motion", "gms_hash": [{**gms, "inplace": export["in_place"]}],
            "preferences": {"format": fmt, "skin": "false", "fps": str(export["fps"]),
                            "reducekf": str(export["reducekf"])},
        }

    def __call__(self, asset: Asset, dest: Path) -> None:
        token = os.environ.get("MIXAMO_TOKEN", "").strip()
        if not token:
            raise AssetError("cache miss and MIXAMO_TOKEN is unavailable in asset prep")
        if not asset.upstream_id:
            raise AssetError("catalog asset has no upstream product ID")
        character_id, payload = self._payload(token, asset)
        # Older API responses require monitoring by character ID, where a new
        # export can overwrite an in-flight job. Serialize export+monitor pairs.
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            submission = self._json(token, "animations/export", payload=payload)
            monitor_id = validate_product_id(submission.get("uuid") or character_id)
            url = None
            for attempt in range(60):
                result = self._json(token, f"characters/{monitor_id}/monitor")
                if result.get("status") == "completed":
                    url = result.get("job_result")
                    break
                if result.get("status") == "failed":
                    raise AssetError("Mixamo export job failed")
                if attempt < 59:
                    self._sleep(2)
            location = urllib.parse.urlsplit(url if isinstance(url, str) else "")
            if location.scheme != "https" or not location.hostname or location.username is not None:
                raise AssetError("Mixamo export did not return an HTTPS FBX download")

        def copy_fbx(response):
            with dest.open("wb") as target:
                shutil.copyfileobj(response, target)
                length = response.headers.get("Content-Length", "")
                if length.isdecimal() and target.tell() != int(length):
                    raise http.client.IncompleteRead(b"")

        # Never attach the Bearer token to signed download requests.
        self._request(urllib.request.Request(url), "Mixamo FBX download", copy_fbx, timeout=120)


def _prepare(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Prepare one pinned Mixamo scene selection")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--scene-id")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--actors", type=int, default=3)
    parser.add_argument("--selection-in", type=Path)
    parser.add_argument("--selection-out", type=Path)
    parser.add_argument("--manifest-out", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--local-dir", type=Path)
    parser.add_argument("--offline", action="store_true", help="Never fetch from Mixamo")
    args = parser.parse_args(argv)
    if args.selection_in and (args.scene_id is not None or args.seed is not None):
        parser.error("--selection-in excludes --scene-id and --seed")
    if not args.selection_in and (args.scene_id is None or args.seed is None or not args.selection_out):
        parser.error("new selections need --scene-id, --seed and --selection-out")
    if any(p and p.resolve() == args.manifest_out.resolve() for p in (args.selection_in, args.selection_out)):
        parser.error("selection and resolution manifest must use different files")
    try:
        catalog = load_catalog(args.catalog)
        if args.selection_in:
            selection = json.loads(args.selection_in.read_text())
        else:
            selection = select_scene(catalog, args.scene_id, args.seed, args.actors)
        if args.selection_out:
            if args.selection_out.exists() and json.loads(args.selection_out.read_text()) != selection:
                raise AssetError("selection-out already contains a different selection")
            args.selection_out.parent.mkdir(parents=True, exist_ok=True)
            _write_json(args.selection_out, selection)
        recorded = json.loads(args.manifest_out.read_text()) if args.manifest_out.exists() else None
        fetcher = None if args.offline else MixamoFetcher(args.cache_dir)
        manifest = resolve_selection(
            catalog, selection, args.cache_dir, local_dir=args.local_dir, fetcher=fetcher,
            recorded=recorded,
        )
        read_resolved(args.cache_dir, manifest)
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        _write_json(args.manifest_out, recorded or manifest)
        print(json.dumps(manifest["stats"], sort_keys=True))
    except (OSError, ValueError, AssetError) as exc:
        print(f"[mixamo prep] {exc}", file=sys.stderr)
        return 1
    return 0


def _slug(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return s or "clip"


def rebuild_catalog(mixamo_dir: Path, catalog_path: Path = _CATALOG) -> dict:
    """Scan loco_root/ + emotes/ (+ legacy root Walking.fbx) into mixamo_catalog.json."""
    mixamo_dir = Path(mixamo_dir)
    if catalog_path.is_file():
        data = json.loads(catalog_path.read_text())
    else:
        data = {"clips": [], "speed_sources": {}}
    data["_readme"] = (
        "Mixamo clip catalog for Inf1 actors. Locomotion under loco_root/ "
        "(root motion). Emotes under emotes/ (in-place). Speeds: measured wins."
    )
    kept = [
        c
        for c in (data.get("clips") or [])
        if str(c.get("class")) == "locomotion"
        and not str(c.get("fbx", "")).startswith(
            ("loco_root/", "emotes/", "Walking", "YBot", "Jogging", "Running")
        )
    ]
    clips: list[dict] = []
    seen: set[str] = set()

    def add(clip_id: str, fbx: str, class_name: str, prior: float, source: str) -> None:
        if clip_id in seen:
            return
        seen.add(clip_id)
        clips.append(
            {
                "id": clip_id,
                "fbx": fbx,
                "class": class_name,
                "loopable": True,
                "prior_speed_mps": float(prior),
                "measured_speed_mps": 0.0 if class_name == "stationary" else None,
                "source": source,
            }
        )

    loco_dir = mixamo_dir / "loco_root"
    for p in sorted(loco_dir.glob("*.fbx")) if loco_dir.is_dir() else []:
        stem = p.stem
        prior = 1.8
        for key, spd in _PRIOR.items():
            if key in stem.lower():
                prior = spd
                break
        add(
            _slug(stem),
            f"loco_root/{p.name}",
            "locomotion",
            prior,
            "Mixamo root-motion (dual download)",
        )

    for name, prior, cid in (
        ("Walking.fbx", 1.15, "walking"),
        ("YBot_Walking.fbx", 1.15, "ybot_walking"),
        ("Jogging.fbx", 2.8, "jogging"),
        ("Running.fbx", 3.1, "running"),
        ("Fast Run.fbx", 3.1, "fast_run"),
    ):
        p = mixamo_dir / name
        if p.is_file():
            add(cid, name, "locomotion", prior, "legacy / manual Mixamo download")

    emote_dir = mixamo_dir / "emotes"
    for p in sorted(emote_dir.glob("*.fbx")) if emote_dir.is_dir() else []:
        add(_slug(p.stem), f"emotes/{p.name}", "stationary", 0.0, "Mixamo in-place emote")

    data["clips"] = clips + kept
    catalog_path.write_text(json.dumps(data, indent=2) + "\n")
    n_loco = sum(1 for c in data["clips"] if c["class"] == "locomotion")
    n_emote = sum(1 for c in data["clips"] if c["class"] == "stationary")
    print(f"[catalog] wrote {catalog_path} locomotion={n_loco} stationary={n_emote}")
    return data


def launch_gui() -> int:
    if not (_VENDOR / "package.json").is_file():
        raise SystemExit(f"Missing vendored downloader at {_VENDOR}")
    print(
        "Launching Electron Mixamo downloader.\n"
        "Log in on the left panel; token is captured automatically.\n"
        f"Then prefer: python tools/mixamo_download.py (CLI dual download into {_DEFAULT_OUT})\n"
    )
    if not (_VENDOR / "node_modules").is_dir():
        subprocess.check_call(["npm", "install"], cwd=str(_VENDOR))
    return subprocess.call(["npm", "start"], cwd=str(_VENDOR))


def _api_json(token: str, url: str, *, data: dict | None = None) -> dict:
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
        "X-Api-Key": "mixamo2",
        "X-Requested-With": "XMLHttpRequest",
    }
    body = None if data is None else json.dumps(data).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers=headers, method="GET" if data is None else "POST"
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_named_loco(
    *,
    token: str,
    character: str,
    out_dir: Path,
    names: list[str],
    in_place: bool = False,
) -> int:
    """Pure-Python exact-name Mixamo FBX download into loco_root/ (no Node)."""
    import time

    out_dir = Path(out_dir)
    loco_dir = out_dir / "loco_root"
    loco_dir.mkdir(parents=True, exist_ok=True)
    wanted = {n.strip().lower() for n in names if n.strip()}
    if not wanted:
        print("[mixamo] no names requested", flush=True)
        return 1

    import urllib.parse

    print(f"[mixamo] python download names={sorted(wanted)}", flush=True)
    found: dict[str, dict] = {}
    for want in sorted(wanted):
        q = urllib.parse.quote(want)
        data = _api_json(
            token,
            f"https://www.mixamo.com/api/v1/products?page=1&limit=96"
            f"&order=&type=Motion%2CMotionPack&query={q}",
        )
        for anim in data.get("results") or []:
            label = str(anim.get("name") or anim.get("description") or "").strip()
            key = label.lower()
            if key == want:
                found[want] = anim
                break
        if want not in found:
            # Soft match: exact prefix / contained token
            for anim in data.get("results") or []:
                label = str(anim.get("name") or anim.get("description") or "").strip()
                if label.lower() == want or label.lower().startswith(want + " "):
                    found[want] = anim
                    break
    missing = sorted(wanted - set(found))
    if missing:
        print(f"[mixamo] missing products: {missing}", flush=True)
        if not found:
            return 2
        print(f"[mixamo] continuing with {sorted(found)}", flush=True)

    for key, anim in found.items():
        label = str(anim.get("description") or anim.get("name") or key)
        dest = loco_dir / f"{label}.fbx"
        if dest.is_file() and dest.stat().st_size > 1000:
            print(f"[mixamo] exists {dest.name}", flush=True)
            continue
        product = _api_json(
            token,
            f"https://www.mixamo.com/api/v1/products/{anim['id']}"
            f"?similar=0&character_id={character}",
        )
        gms = (product.get("details") or {}).get("gms_hash")
        if not gms:
            print(f"[mixamo] no gms_hash for {label}", flush=True)
            return 3
        params = ",".join(str(p[1]) for p in gms.get("params") or [])
        processed = dict(gms)
        processed["params"] = params
        _api_json(
            token,
            "https://www.mixamo.com/api/v1/animations/export",
            data={
                "character_id": character,
                "gms_hash": [processed],
                "preferences": {
                    "format": "fbx7",
                    "skin": "false",
                    "fps": "30",
                    "reducekf": "0",
                    "inPlace": "true" if in_place else "false",
                },
                "product_name": label,
                "type": "Motion",
            },
        )
        download_url = None
        for _ in range(60):
            mon = _api_json(
                token, f"https://www.mixamo.com/api/v1/characters/{character}/monitor"
            )
            status = mon.get("status")
            if status == "completed":
                download_url = mon.get("job_result")
                break
            if status == "failed":
                print(f"[mixamo] export failed for {label}: {mon}", flush=True)
                return 4
            time.sleep(2.0)
        if not download_url:
            print(f"[mixamo] export timeout for {label}", flush=True)
            return 5
        req = urllib.request.Request(download_url)
        with urllib.request.urlopen(req, timeout=120) as resp:
            dest.write_bytes(resp.read())
        print(f"[mixamo] saved {dest} ({dest.stat().st_size} bytes)", flush=True)
    return 0


def run_download(
    *,
    token: str,
    character: str,
    out_dir: Path,
    limit: int | None,
    loco_only: bool,
    emote_only: bool,
    names: str | None = None,
) -> int:
    # Exact-name loco downloads prefer the pure-Python path (no Node required).
    if names:
        name_list = [n.strip() for n in str(names).split(",") if n.strip()]
        return download_named_loco(
            token=token,
            character=character,
            out_dir=out_dir,
            names=name_list,
            in_place=False,
        )

    script = _VENDOR / "scripts" / "download_dual.mjs"
    if not script.is_file():
        raise SystemExit(f"Missing {script}")
    env = os.environ.copy()
    env["MIXAMO_TOKEN"] = token
    env["MIXAMO_CHARACTER"] = character
    # Token only via env — never argv (avoids process-list / log leaks).
    cmd = ["node", str(script), "--out", str(out_dir)]
    if limit is not None:
        cmd.extend(["--limit", str(limit)])
    if loco_only:
        cmd.append("--loco-only")
    if emote_only:
        cmd.append("--emote-only")
    print("[mixamo] running node download_dual.mjs --out …", flush=True)
    try:
        return subprocess.call(cmd, cwd=str(_VENDOR), env=env)
    except FileNotFoundError:
        print("[mixamo] node not found; use --names for Python download", flush=True)
        return 127


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "prepare":
        return _prepare(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=_DEFAULT_OUT, help="models/mixamo/realistic")
    ap.add_argument("--limit", type=int, default=None, help="Cap downloads (smoke test)")
    ap.add_argument(
        "--names",
        type=str,
        default=None,
        help="Comma-separated exact Mixamo product names (e.g. Jogging,Running)",
    )
    ap.add_argument("--prompt", action="store_true", help="Prompt for token/character")
    ap.add_argument("--gui", action="store_true", help="Launch Electron login helper")
    ap.add_argument("--loco-only", action="store_true")
    ap.add_argument("--emote-only", action="store_true")
    ap.add_argument(
        "--rebuild-catalog",
        action="store_true",
        help="Only rebuild configs/mixamo_catalog.json from on-disk FBXs",
    )
    ap.add_argument(
        "--write-auth-example",
        action="store_true",
        help="Write configs/mixamo_auth.local.env.example",
    )
    args = ap.parse_args(argv)

    if args.write_auth_example:
        example = _ROOT / "configs" / "mixamo_auth.local.env.example"
        example.write_text(
            "# Environment variable names; provide values in the process environment.\n"
            "MIXAMO_TOKEN=\n"
            "MIXAMO_CHARACTER=\n"
        )
        print(f"wrote {example}")
        return 0

    if args.rebuild_catalog:
        rebuild_catalog(args.out)
        return 0

    if args.gui:
        return launch_gui()

    token, character = _resolve_auth(prompt=args.prompt)

    rc = run_download(
        token=token,
        character=character,
        out_dir=args.out,
        limit=args.limit,
        loco_only=args.loco_only,
        emote_only=args.emote_only,
        names=args.names,
    )
    if rc == 0:
        rebuild_catalog(args.out)
        loco = args.out / "loco_root"
        for src_name, dst_name in (
            ("Walking.fbx", "Walking.fbx"),
            ("Jogging.fbx", "Jogging.fbx"),
            ("Running.fbx", "Running.fbx"),
            ("Fast Run.fbx", "Running.fbx"),
        ):
            src = loco / src_name
            dst = args.out / dst_name
            if src.is_file() and not dst.is_file():
                dst.write_bytes(src.read_bytes())
                print(f"[mixamo] mirrored {src_name} → {dst_name}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
