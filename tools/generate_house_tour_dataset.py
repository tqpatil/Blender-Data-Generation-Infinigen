#!/usr/bin/env python3
"""Scalable 10k+ house-tour dataset generator CLI.

Populates a local dataset directory with:
  - video.mp4           (clean Cycles render)
  - video_doors.mp4     (occlusion-aware doorway mask overlay)
  - doorway_masks.pt    (PyTorch uint8 tensor [T, H, W] with values {0, 1})
  - meta.json           (scene/build/inject/pack metadata)
  - manifest.jsonl      (resumable dataset index)

Supports an Adobe Mixamo Bearer token (--mixamo-token / MIXAMO_TOKEN env /
configs/mixamo_auth.local.env) to pull random Mixamo skins + animations before
spawning Modal jobs.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_AUTH_FILE = _ROOT / "configs" / "mixamo_auth.local.env"
_MODAL_SCRIPT = _ROOT / "modal" / "modal_synth_infinigen_house_tour.py"
_MIXAMO_DL = _ROOT / "tools" / "mixamo_download.py"
_VOLUME_NAME = "temp-data-volume"
_VOL_OUT_ROOT = "LBMCA/outputs/infinigen_house_tour"


def _write_local_token(token: str) -> None:
    """Persist Adobe Mixamo Bearer token to gitignored local env file."""
    char = ""
    if _AUTH_FILE.is_file():
        for ln in _AUTH_FILE.read_text().splitlines():
            if ln.startswith("MIXAMO_CHARACTER="):
                char = ln.split("=", 1)[1].strip()
                break
    _AUTH_FILE.parent.mkdir(parents=True, exist_ok=True)
    _AUTH_FILE.write_text(
        "# gitignored — do not commit\n"
        f"MIXAMO_TOKEN={token.strip()}\n"
        f"MIXAMO_CHARACTER={char}\n"
    )


def _refresh_mixamo_pool(token: str | None, pull_count: int) -> None:
    """Optionally pull random Mixamo animations/skins and rebuild catalog."""
    env = os.environ.copy()
    if token:
        _write_local_token(token)
        env["MIXAMO_TOKEN"] = token.strip()
    if pull_count > 0:
        cmd = [sys.executable, str(_MIXAMO_DL), "--limit", str(int(pull_count))]
        print("[cli] refreshing Mixamo assets:", " ".join(cmd), flush=True)
        subprocess.run(cmd, env=env, cwd=str(_ROOT), check=False)
    cmd_cat = [sys.executable, str(_MIXAMO_DL), "--rebuild-catalog"]
    print("[cli] rebuilding Mixamo catalog:", " ".join(cmd_cat), flush=True)
    subprocess.run(cmd_cat, env=env, cwd=str(_ROOT), check=True)


def _load_done_indices(manifest: Path) -> set[int]:
    done: set[int] = set()
    if not manifest.is_file():
        return done
    for line in manifest.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if rec.get("ok"):
                done.add(int(rec["index"]))
        except Exception:
            continue
    return done


def _download_scene(
    *,
    seed: int,
    room_count: int,
    frames: int,
    with_mixamos: bool,
    dest_dir: Path,
) -> dict:
    """Fetch video.mp4, video_doors.mp4, doorway_masks.pt, and metadata from Modal Volume."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    remote_dir = f"{_VOL_OUT_ROOT}/s{seed}_r{room_count}_f{frames}"
    mp4_name = "house_tour_mixamo.mp4" if with_mixamos else "house_tour.mp4"
    doors_name = mp4_name.replace(".mp4", "_doors.mp4")
    pt_name = "doorway_masks_mixamo.pt" if with_mixamos else "doorway_masks.pt"

    downloads = [
        (mp4_name, dest_dir / "video.mp4"),
        (doors_name, dest_dir / "video_doors.mp4"),
        (pt_name, dest_dir / "doorway_masks.pt"),
        ("pack_meta.json", dest_dir / "pack_meta.json"),
        ("build_meta.json", dest_dir / "build_meta.json"),
        ("inject_meta.json", dest_dir / "inject_meta.json"),
        ("doorways.json", dest_dir / "doorways.json"),
    ]
    fetched: dict[str, str | None] = {}
    for remote_name, local_path in downloads:
        tmp_dir = dest_dir / "_dl"
        tmp_dir.mkdir(exist_ok=True)
        r = subprocess.run(
            [
                "modal",
                "volume",
                "get",
                "--force",
                _VOLUME_NAME,
                f"{remote_dir}/{remote_name}",
                str(tmp_dir) + "/",
            ],
            capture_output=True,
            text=True,
            cwd=str(_ROOT),
        )
        got = tmp_dir / remote_name
        if r.returncode == 0 and got.is_file():
            got.replace(local_path)
            fetched[remote_name] = str(local_path)
        else:
            fetched[remote_name] = None
    # Clean tmp dir if empty
    try:
        (dest_dir / "_dl").rmdir()
    except Exception:
        pass
    return fetched


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Generate 1 to 10,000+ Infinigen + Mixamo house-tour scenes with occlusion-aware doorway masks."
    )
    ap.add_argument("--out-dir", required=True, help="Local dataset directory to populate")
    ap.add_argument("--count", type=int, default=1, help="Number of scenes to generate (1..10000+)")
    ap.add_argument("--start-seed", type=int, default=0, help="Starting seed (0 = random per run)")
    ap.add_argument("--room-count", type=int, default=5, help="Target house rooms")
    ap.add_argument("--frames", type=int, default=1440, help="Frames per scene (1440@24 = 60s)")
    ap.add_argument("--fps", type=int, default=24, help="Video FPS")
    ap.add_argument("--samples", type=int, default=256, help="Cycles SPP")
    ap.add_argument("--shards", type=int, default=8, help="Render shards (capped at 8 A10s)")
    ap.add_argument("--res-x", type=int, default=640)
    ap.add_argument("--res-y", type=int, default=360)
    ap.add_argument("--no-mixamos", action="store_true", help="Empty house without Mixamo actors")
    ap.add_argument("--require-walker", action="store_true", help="Require at least one translating Mixamo walker")
    ap.add_argument("--mixamo-token", default="", help="Adobe Mixamo Bearer token (or set MIXAMO_TOKEN env)")
    ap.add_argument("--refresh-mixamo", action="store_true", help="Refresh Mixamo catalog / pull random assets first")
    ap.add_argument("--mixamo-pull-count", type=int, default=0, help="Number of random Mixamo animations to pull when refreshing")
    ap.add_argument("--batch-mode", action="store_true", help="Spawn resumable Modal batch controller (recommended for 10k+)")
    ap.add_argument("--batch-name", default="", help="Batch name on Modal volume")
    ap.add_argument("--download-only-seed", type=int, default=0, help="Download an already-rendered seed into --out-dir")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "manifest.jsonl"

    token = (args.mixamo_token or os.environ.get("MIXAMO_TOKEN") or "").strip()
    if token:
        _write_local_token(token)
    if args.refresh_mixamo or args.mixamo_pull_count > 0:
        _refresh_mixamo_pool(token or None, int(args.mixamo_pull_count))

    with_mixamos = not bool(args.no_mixamos)
    shards = max(1, min(8, int(args.shards)))

    if int(args.download_only_seed) > 0:
        seed = int(args.download_only_seed)
        scene_dir = out_dir / f"scene_s{seed}"
        fetched = _download_scene(
            seed=seed,
            room_count=args.room_count,
            frames=args.frames,
            with_mixamos=with_mixamos,
            dest_dir=scene_dir,
        )
        print(json.dumps({"ok": bool(fetched.get("house_tour_mixamo.mp4" if with_mixamos else "house_tour.mp4")), "scene_dir": str(scene_dir), "fetched": fetched}, indent=2))
        return 0

    base_seed = int(args.start_seed) if int(args.start_seed) > 0 else int(secrets.randbelow(900_000) + 100_000)

    if args.batch_mode or int(args.count) > 20:
        bname = args.batch_name or out_dir.name
        cmd = [
            "modal",
            "run",
            "--detach",
            str(_MODAL_SCRIPT),
            "--batch-count",
            str(int(args.count)),
            "--batch-start-seed",
            str(base_seed),
            "--batch-name",
            bname,
            "--room-count",
            str(int(args.room_count)),
            "--frames",
            str(int(args.frames)),
            "--samples",
            str(int(args.samples)),
            "--shards",
            str(shards),
            "--fps",
            str(int(args.fps)),
            "--res-x",
            str(int(args.res_x)),
            "--res-y",
            str(int(args.res_y)),
        ]
        print("[cli] spawning resumable Modal batch:", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=str(_ROOT), check=True)
        return 0

    done = _load_done_indices(manifest)
    for idx in range(int(args.count)):
        if idx in done:
            print(f"[cli] skipping completed index={idx}", flush=True)
            continue
        seeds = [base_seed + idx * 17 + k * 3 for k in range(4)]
        seed_str = ",".join(str(s) for s in seeds)
        cmd = [
            "modal",
            "run",
            "--detach",
            str(_MODAL_SCRIPT),
            "--seeds",
            seed_str,
            "--room-count",
            str(int(args.room_count)),
            "--frames",
            str(int(args.frames)),
            "--samples",
            str(int(args.samples)),
            "--shards",
            str(shards),
            "--fps",
            str(int(args.fps)),
            "--res-x",
            str(int(args.res_x)),
            "--res-y",
            str(int(args.res_y)),
            "--max-build-attempts",
            "4",
        ]
        cmd.append("--with-mixamos" if with_mixamos else "--no-with-mixamos")
        if args.require_walker:
            cmd.append("--require-walker")
        print(f"[cli] launching scene {idx + 1}/{args.count} seeds={seed_str}", flush=True)
        subprocess.run(cmd, cwd=str(_ROOT), check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
