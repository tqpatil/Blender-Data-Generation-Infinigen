#!/usr/bin/env python3
"""Submit/resume calibrated house-tour partitions, report status, or download.

Asset preparation is separate: use tools/mixamo_download.py prepare with
MIXAMO_TOKEN in that process's environment when cache misses need authentication.
This CLI neither accepts tokens nor forwards them to Modal.
"""

from __future__ import annotations

import argparse
import contextlib
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from lbmca.synth.house_tour_batch import (  # noqa: E402
    MAX_PARTITIONS_PER_SUBMISSION,
    SCENE_MANIFEST,
    SEED_SPACE,
    atomic_json,
    batch_key,
    item_for_seed,
    item_identity,
    json_object,
    make_batch,
    partition_bounds,
    partition_count,
    partition_report,
    partition_report_path,
    read_partition_report,
    scene_expectation,
    validate_scene_marker,
    validate_scene_package,
)
from lbmca.synth.house_tour_timing import DEFAULT_CAMERA_SPEED_SCALE  # noqa: E402

_MODAL_SCRIPT = _ROOT / "modal" / "modal_synth_infinigen_house_tour.py"
_VOLUME_NAME = os.environ.get("HOUSE_TOUR_VOLUME", "temp-data-volume")
_VOL_OUT_ROOT = PurePosixPath("LBMCA/outputs/infinigen_house_tour")
_SCENE_DEFAULTS = dict(
    room_count=5, frames=1440, fps=24, samples=256, shards=8, with_mixamos=True,
    require_walker=False, require_transitions=False, max_actors=36, max_per_room=6,
    min_cam_dist=1.6, max_cam_dist=2.8, cam_speed_lo=0.0, cam_speed_hi=0.0,
    asset_catalog="", mixamo_pool="", catalog_sha256="",
)


@contextlib.contextmanager
def _lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True, help="Local dataset and pinned batch state")
    ap.add_argument("--backend", choices=("modal", "local"),
                    default=os.environ.get("HOUSE_TOUR_BACKEND", "modal"))
    ap.add_argument("--cpu-budget", type=int, help="Total host CPU slots including one controller slot")
    ap.add_argument("--gpu-budget", type=int, help="Total concurrent GPU renders; independent of shards per scene")
    ap.add_argument("--max-active-scenes", type=int, default=32, help="Cap in-progress scene workspaces")
    ap.add_argument("--scratch-budget-gib", type=float, default=256, help="Cap estimated scratch reserved by active scenes")
    ap.add_argument("--min-free-gib", type=float, default=20, help="Free scratch space required to start a new scene")
    ap.add_argument("--local-work-root", type=Path, help="Single-host workspace (defaults to --out-dir/.local-work)")
    ap.add_argument("--examples-dir", type=Path, help="Local pinned Infinigen examples directory")
    ap.add_argument("--local-asset-catalog", type=Path, help="Local mount override; SHA-256 must match the pinned catalog")
    ap.add_argument("--local-mixamo-pool", type=Path, help="Local mount override for the checksummed Mixamo cache")
    ap.add_argument("--count", type=int, help="Total scenes in the batch (default: 1)")
    ap.add_argument("--start-seed", type=int, help="Positive base seed (0 or omitted: pick once and persist)")
    ap.add_argument("--batch-name", help="Batch label (default: --out-dir basename)")
    ap.add_argument("--batch-mode", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--partition-size", type=int, help="Items per partition (default: 16; max: 64)")
    ap.add_argument("--partition-index", type=int, help="First zero-based partition")
    ap.add_argument("--submit-partitions", type=int, help="Number of consecutive partitions (1–8)")
    ap.add_argument("--all-partitions", action="store_true", help="Submit the whole budgeted batch to one controller")
    ap.add_argument("--partition-time-minutes", type=int, default=720, help="Controller budget (1–1380 minutes)")
    ap.add_argument("--scene-attempts", type=int, default=2, help="Pilot attempts per item per submission (1–4)")
    ap.add_argument("--room-count", type=int)
    ap.add_argument("--frames", type=int, help="Baseline frame count before camera slowdown (default: 1440)")
    ap.add_argument("--camera-speed-scale", type=float, help="Camera-only speed multiplier (new batches: 0.85)")
    ap.add_argument("--fps", type=int, help="Default: 24")
    ap.add_argument("--samples", type=int)
    ap.add_argument("--shards", type=int, help="Render shards per scene (1–8)")
    ap.add_argument("--res-x", type=int, help="Default: 1280")
    ap.add_argument("--res-y", type=int, help="Default: 720")
    mixamo = ap.add_mutually_exclusive_group()
    mixamo.add_argument("--no-mixamos", dest="with_mixamos", action="store_false")
    mixamo.add_argument("--with-mixamos", dest="with_mixamos", action="store_true")
    ap.set_defaults(with_mixamos=None)
    ap.add_argument("--require-walker", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--require-transitions", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--max-actors", type=int)
    ap.add_argument("--max-per-room", type=int)
    ap.add_argument("--min-cam-dist", type=float)
    ap.add_argument("--max-cam-dist", type=float)
    ap.add_argument("--cam-speed-lo", type=float)
    ap.add_argument("--cam-speed-hi", type=float)
    ap.add_argument("--asset-catalog", help="Absolute Modal path to the pinned Mixamo catalog")
    ap.add_argument("--mixamo-pool", help="Absolute Modal path to the shared, prepared asset pool")
    ap.add_argument("--catalog-sha256", help="SHA-256 of the prepared catalog")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Print seed/asset-selection identities without submitting")
    mode.add_argument("--status", action="store_true", help="Report succeeded, failed, running and pending items")
    mode.add_argument("--download-only", action="store_true", help="Download confirmed packages; do not launch jobs")
    mode.add_argument("--download-only-seed", type=int, help="Download the complete package for this exact seed")
    return ap


def _batch_from_args(args: argparse.Namespace, out_dir: Path) -> dict:
    config_path = out_dir / "batch.json"
    read_only = args.status or args.download_only or args.download_only_seed is not None
    with _lock(out_dir / ".batch.lock"):
        previous = json_object(config_path) if config_path.is_file() else {}
        previous_scene = previous.get("scene_config", {})
        if not previous and read_only and args.start_seed in (None, 0):
            raise ValueError("use an existing batch output directory or specify its --start-seed and configuration")
        seed = args.start_seed if args.start_seed not in (0, None) else previous.get("start_seed")
        if seed is None:
            seed = secrets.randbelow(SEED_SPACE) + 1
        resolution = previous_scene.get("resolution", (1280, 720))
        prior_timing = previous_scene.get("camera_timing", {})
        speed_scale = args.camera_speed_scale
        if speed_scale is None:
            speed_scale = prior_timing.get("requested_speed_scale") if previous else DEFAULT_CAMERA_SPEED_SCALE
        batch = make_batch(
            name=args.batch_name if args.batch_name is not None else previous.get("name", out_dir.name),
            count=args.count if args.count is not None else previous.get("count", 1),
            start_seed=seed,
            partition_size=(args.partition_size if args.partition_size is not None
                            else previous.get("partition_size", 16)),
            resolution=(
                args.res_x if args.res_x is not None else resolution[0],
                args.res_y if args.res_y is not None else resolution[1],
            ),
            camera_speed_scale=speed_scale,
            **{
                key: getattr(args, key) if getattr(args, key) is not None else (
                    prior_timing.get("baseline_frames", previous_scene.get(key, default))
                    if key == "frames" else previous_scene.get(key, default)
                )
                for key, default in _SCENE_DEFAULTS.items()
            },
        )
        if previous and batch != previous:
            raise ValueError("configuration differs from this output directory's batch.json; choose a new --out-dir")
        if args.download_only_seed is not None:
            if args.partition_index is not None or args.submit_partitions is not None:
                raise ValueError("--download-only-seed selects its partition automatically")
            item_for_seed(batch, args.download_only_seed)
        else:
            _selected_partitions(args, batch, submit=not read_only)
        # A standalone status probe should not bind a new output directory.
        if not previous and not args.status:
            atomic_json(config_path, batch)
    return batch


def _selected_partitions(args: argparse.Namespace, batch: dict, *, submit: bool) -> range:
    first = args.partition_index if args.partition_index is not None else 0
    width = args.submit_partitions
    if args.all_partitions:
        if args.partition_index is not None or width is not None:
            raise ValueError("--all-partitions cannot be combined with a partition selector")
        if "camera_timing" not in batch["scene_config"] and args.backend == "modal" and submit:
            raise ValueError("Legacy Modal batches use their original partition controller")
        return range(partition_count(batch))
    if width is None:
        width = 1 if submit or args.partition_index is not None else partition_count(batch)
    elif not 1 <= width <= MAX_PARTITIONS_PER_SUBMISSION:
        raise ValueError(f"--submit-partitions must be in [1, {MAX_PARTITIONS_PER_SUBMISSION}]")
    partition_bounds(batch, first)
    partition_bounds(batch, first + width - 1)
    return range(first, first + width)


def _modal_env() -> dict[str, str]:
    # Never give Modal the Mixamo credential, even when it is exported in the shell.
    return {key: value for key, value in os.environ.items() if not key.startswith("MIXAMO_")}


def _submit(batch: dict, args: argparse.Namespace, partitions: range) -> None:
    config = batch["scene_config"]
    cmd = ["modal", "run", "--detach", f"{_MODAL_SCRIPT}::main",
           "--batch-name", batch["name"], "--batch-count", str(batch["count"]),
           "--batch-start-seed", str(batch["start_seed"]), "--partition-size", str(batch["partition_size"]),
           "--partition-index", str(partitions.start), "--submit-partitions", str(len(partitions)),
           "--partition-time-minutes", str(args.partition_time_minutes),
           "--scene-attempts", str(args.scene_attempts),
           "--res-x", str(config["resolution"][0]), "--res-y", str(config["resolution"][1])]
    if "camera_timing" in config:
        cmd += ["--cpu-budget", str(args.cpu_budget or 36), "--gpu-budget", str(args.gpu_budget or 8),
                "--max-active-scenes", str(args.max_active_scenes), "--min-free-gib", str(args.min_free_gib),
                "--scratch-budget-gib", str(args.scratch_budget_gib)]
    elif args.cpu_budget is not None or args.gpu_budget is not None:
        raise ValueError("Legacy Modal batches must resume with their original partition controller")
    for key, value in config.items():
        if key in {"resolution", "camera_timing"} or value == "":
            continue
        if key == "frames" and (timing := config.get("camera_timing")):
            value = timing["baseline_frames"]
            cmd.extend(("--camera-speed-scale", str(timing["requested_speed_scale"])))
        flag = key.replace("_", "-")
        if isinstance(value, bool):
            cmd.append(f"--{flag}" if value else f"--no-{flag}")
        else:
            cmd.extend((f"--{flag}", str(value)))
    print(json.dumps({"batch_key": batch_key(batch), "start_seed": batch["start_seed"],
                      "submitting_partitions": list(partitions)}), flush=True)
    subprocess.run(cmd, check=True, cwd=_ROOT, env=_modal_env())


class _FolderVolume:
    def __init__(self, base: Path):
        self.base = base

    def read_file_into_fileobj(self, name, stream):
        import shutil

        relative = PurePosixPath(name).relative_to(_VOL_OUT_ROOT)
        with (self.base / relative).open("rb") as source:
            shutil.copyfileobj(source, stream, length=1024 * 1024)


def _scene_remote(batch: dict, identity: dict, seed: int) -> PurePosixPath:
    config = batch["scene_config"]
    return (_VOL_OUT_ROOT / "runs" / identity["run_id"]
            / f"s{seed}_r{config['room_count']}_f{config['frames']}" / "dataset")


def _transfer(volume, remote: PurePosixPath, local: Path) -> None:
    with local.open("wb") as stream:
        volume.read_file_into_fileobj(remote.as_posix(), stream)


def _fetch_report(volume, batch: dict, partition: int, staging: Path) -> dict:
    path = partition_report_path(batch, partition)
    remote = _VOL_OUT_ROOT / path
    local = staging / path.name
    try:
        _transfer(volume, remote, local)
    except FileNotFoundError:
        return partition_report(batch, partition, {}, stop_reason="no_report")
    return read_partition_report(local, batch, partition)


def _download_scene(volume, batch: dict, identity: dict, seed: int, out_dir: Path) -> dict:
    expected = scene_expectation(batch, identity, seed)
    remote = _scene_remote(batch, identity, seed)
    dest = out_dir / "scenes" / f"scene_{identity['item_index']:08d}"
    with _lock(out_dir / ".download-locks" / dest.name):
        try:
            validate_scene_package(dest, verify_hashes=True, **expected)
        except (OSError, ValueError):
            pass
        else:
            return {"scene_dir": str(dest), "seed": seed, "reused": True}

        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{dest.name}-", dir=dest.parent) as tmp:
            staging = Path(tmp) / "package"
            staging.mkdir()
            _transfer(volume, remote / SCENE_MANIFEST, staging / SCENE_MANIFEST)
            marker = validate_scene_marker(json_object(staging / SCENE_MANIFEST), **expected)
            for name in marker["artifacts"]:
                _transfer(volume, remote / name, staging / name)
            validate_scene_package(staging, verify_hashes=True, **expected)
            backup = Path(tmp) / "old-package"
            if dest.exists() or dest.is_symlink():
                dest.replace(backup)
            try:
                staging.rename(dest)
            except BaseException:
                if backup.exists() or backup.is_symlink():
                    backup.rename(dest)
                raise
    return {"scene_dir": str(dest), "seed": seed, "reused": False}


def _report_or_download(volume, batch: dict, args: argparse.Namespace, out_dir: Path) -> int:
    exact_seed = args.download_only_seed
    if exact_seed is not None:
        index = item_for_seed(batch, exact_seed)
        with tempfile.TemporaryDirectory(prefix="house-tour-report-") as tmp:
            report = _fetch_report(volume, batch, index // batch["partition_size"], Path(tmp))
        latest = report["items"].get(str(index), {})
        if latest.get("status") == "succeeded" and latest.get("chosen_seed") != exact_seed:
            raise ValueError(f"item {index} completed with seed {latest['chosen_seed']}, not {exact_seed}")
        result = _download_scene(volume, batch, item_identity(batch, index), exact_seed, out_dir)
        print(json.dumps({"ok": True, **result}))
        return 0

    counts = dict(succeeded=0, failed=0, running=0, pending=0)
    downloaded = 0
    incomplete, download_errors = [], []
    partitions = _selected_partitions(args, batch, submit=False)
    with tempfile.TemporaryDirectory(prefix="house-tour-reports-") as tmp, ThreadPoolExecutor(max_workers=8) as pool:
        def reports():
            if args.download_only:
                for partition in partitions:
                    yield _fetch_report(volume, batch, partition, Path(tmp))
            else:
                # Bound network fan-out and buffered reports even for all 10k items.
                for start in range(partitions.start, partitions.stop, 8):
                    yield from pool.map(
                        lambda p: _fetch_report(volume, batch, p, Path(tmp)),
                        range(start, min(start + 8, partitions.stop)),
                    )

        for report in reports():
            partition = report["partition"]
            for key, n in report["counts"].items():
                counts[key] += n
            if not report["ok"]:
                incomplete.append(partition)
            for row in report["items"].values():
                if row["status"] == "failed":
                    print(json.dumps({"partition": partition, "item_index": row["item_index"],
                                      "status": "failed", "error": row.get("error"),
                                      "stage_attempts": row.get("stage_attempts", [])}), file=sys.stderr)
                if not args.download_only or row["status"] != "succeeded":
                    continue
                try:
                    seed = row.get("chosen_seed")
                    if seed not in row["seed_candidates"]:
                        raise ValueError("completed item has no valid chosen seed")
                    if row.get("volume_path") != str(_scene_remote(batch, row, seed)):
                        raise ValueError("completed item has an inconsistent package path")
                    _download_scene(volume, batch, row, seed, out_dir)
                    downloaded += 1
                except (OSError, ValueError) as exc:
                    download_errors.append(row["item_index"])
                    print(f"[dataset] item {row['item_index']}: {exc}", file=sys.stderr)
    ok = not incomplete and not download_errors
    print(json.dumps({
        "ok": ok, "batch_key": batch_key(batch), "start_seed": batch["start_seed"],
        "checked_partitions": [partitions.start, partitions.stop], "counts": counts,
        "incomplete_partitions": incomplete, "downloaded": downloaded, "download_errors": download_errors,
    }))
    return 0 if ok else 1


def _show_plan(batch: dict, partitions: range) -> None:
    config = batch["scene_config"]
    for partition in partitions:
        for index in partition_bounds(batch, partition):
            item = item_identity(batch, index)
            print(json.dumps({
                **item, "batch_key": batch_key(batch), "partition": partition,
                "asset_selections": [
                    {"scene_id": f"{item['run_id']}/{seed}", "seed": seed,
                     "actors": max(config["max_actors"], 1)}
                    for seed in item["seed_candidates"]
                ] if config["with_mixamos"] else [],
            }))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    out_dir = args.out_dir.resolve()
    if not 1 <= args.partition_time_minutes <= 23 * 60 or not 1 <= args.scene_attempts <= 4:
        parser.error("use 1–1380 partition minutes and 1–4 scene attempts")
    if ((args.cpu_budget is not None and args.cpu_budget < 5)
            or (args.gpu_budget is not None and args.gpu_budget < 1)
            or args.max_active_scenes < 1 or not 0 <= args.min_free_gib < float("inf")
            or not 0 < args.scratch_budget_gib < float("inf")):
        parser.error("set at least 5 CPUs, one GPU, one active scene and a finite nonnegative scratch reserve")
    try:
        batch = _batch_from_args(args, out_dir)
        if args.plan:
            _show_plan(batch, _selected_partitions(args, batch, submit=True))
            return 0
        if args.backend == "local":
            base = (args.local_work_root or out_dir / ".local-work").resolve()
            volume = _FolderVolume(base)
            if args.status or args.download_only or args.download_only_seed is not None:
                return _report_or_download(volume, batch, args, out_dir)
            from lbmca.synth.house_tour_stage_dispatch import run_local

            partitions = _selected_partitions(args, batch, submit=True)
            return run_local(batch, partitions, base, _ROOT, args)
        if args.status or args.download_only or args.download_only_seed is not None:
            import modal

            volume = modal.Volume.from_name(_VOLUME_NAME)
            try:
                return _report_or_download(volume, batch, args, out_dir)
            except modal.exception.Error as exc:
                print(f"[dataset] Modal volume error: {exc}", file=sys.stderr)
                return 1
        _submit(batch, args, _selected_partitions(args, batch, submit=True))
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"[dataset] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
