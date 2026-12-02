#!/usr/bin/env python3
"""LBMCA wrapper around underfusion/mixamo-downloader (dual loco/emote).

Auth is a Mixamo Bearer token — never an Adobe password.

Setup (one-time):
  1. Log into https://www.mixamo.com in a browser
  2. DevTools → Console → localStorage.access_token
  3. Open any animation; copy character_id from a Network request to /api/v1/products/...
  4. Write configs/mixamo_auth.local.env (gitignored)::

        MIXAMO_TOKEN=...
        MIXAMO_CHARACTER=xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx

  Or export those env vars / create a Modal secret named ``mixamo``.

Examples::

  python tools/mixamo_download.py --prompt          # paste token interactively
  python tools/mixamo_download.py --limit 20         # smoke test
  python tools/mixamo_download.py --names Jogging,Running --loco-only
  python tools/mixamo_download.py --gui              # Electron login helper
  python tools/mixamo_download.py --rebuild-catalog  # refresh mixamo_catalog.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_VENDOR = _ROOT / "third_party" / "mixamo-downloader"
_DEFAULT_OUT = _ROOT / "models" / "mixamo" / "realistic"
_AUTH_FILE = _ROOT / "configs" / "mixamo_auth.local.env"
_CATALOG = _ROOT / "configs" / "mixamo_catalog.json"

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


def _load_auth_file(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    out: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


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
    file_auth = _load_auth_file(_AUTH_FILE)
    token = (os.environ.get("MIXAMO_TOKEN") or file_auth.get("MIXAMO_TOKEN") or "").strip()
    character = (
        os.environ.get("MIXAMO_CHARACTER") or file_auth.get("MIXAMO_CHARACTER") or ""
    ).strip()
    if prompt or not token:
        print(
            "\nMixamo auth (Bearer token — not your Adobe password):\n"
            "  1. Log in at https://www.mixamo.com\n"
            "  2. DevTools (F12) → Console → localStorage.access_token\n"
            "  3. Paste the token below\n"
        )
        token = input("MIXAMO_TOKEN: ").strip().strip('"').strip("'")
    if not character and token:
        character = _fetch_primary_character(token) or ""
        if character:
            print(f"[mixamo] resolved primary character {character[:8]}…", flush=True)
    if prompt or not character:
        print(
            "\nCharacter UUID: open any animation, DevTools → Network,\n"
            "copy character_id from /api/v1/products/...?character_id=<uuid>\n"
        )
        character = input("MIXAMO_CHARACTER: ").strip().strip('"').strip("'")
    if not token or not character:
        raise SystemExit(
            "Missing MIXAMO_TOKEN or MIXAMO_CHARACTER. "
            f"Set env vars or write {_AUTH_FILE}"
        )
    return token, character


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
            "# Copy to mixamo_auth.local.env (gitignored)\n"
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
    _AUTH_FILE.write_text(
        f"# gitignored — do not commit\n"
        f"MIXAMO_TOKEN={token}\n"
        f"MIXAMO_CHARACTER={character}\n"
    )
    print(f"[mixamo] saved auth to {_AUTH_FILE}", flush=True)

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
