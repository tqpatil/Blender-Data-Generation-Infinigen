"""Shared controller and stage entrypoints for local and Modal house tours."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import time
from uuid import uuid4

from .house_tour_batch import (
    VOLUME_OUTPUT_ROOT, atomic_json, batch_key, file_sha256, item_identity, partition_bounds, partition_report,
    partition_report_path, read_partition_report, scene_expectation, scene_package_path, validate_scene_package,
)
from .house_tour_workflow import evaluate_item


@dataclass(frozen=True)
class Limits:
    cpu: int
    gpu: int
    active_scenes: int
    scratch_bytes: int
    controller_cpu: int = 1

    def __post_init__(self):
        if self.cpu < self.controller_cpu + 4 or self.controller_cpu < 1:
            raise ValueError("CPU budget must leave four worker CPUs after the controller reservation")
        if min(self.gpu, self.active_scenes, self.scratch_bytes) < 1:
            raise ValueError("GPU, active-scene and scratch budgets must be positive")


def execute_stage(stage, args, runtime):
    from . import house_tour_stages as stages

    if isinstance(runtime, dict):
        runtime = stages.StageRuntime(**runtime)
    worker = {
        "build": stages.build_house_tour, "inject": stages.inject_mixamos,
        "render": stages.render_house_tour_shard, "mask": stages.render_scene_mask_chunk,
        "pack": stages.finalize_package,
    }[stage]
    return worker(runtime, **args) or {"ok": True}


class DirectoryJournal:
    def __init__(self, path):
        self.path = path

    def get(self, key, default=None):
        path = self.path / f"{key}.json"
        return json.loads(path.read_text()) if path.is_file() else default

    def put(self, key, value):
        atomic_json(self.path / f"{key}.json", value)


def check_assets(config, catalog=None, pool=None):
    if not config["with_mixamos"]:
        return
    catalog = Path(catalog or config["asset_catalog"])
    pool = Path(pool or config["mixamo_pool"])
    if file_sha256(catalog) != config["catalog_sha256"]:
        raise ValueError(f"Mixamo catalog SHA-256 does not match the pinned batch: {catalog}")
    if not (pool / "entries").is_dir() or not (pool / "objects").is_dir():
        raise ValueError(f"Mixamo cache is missing entries/ or objects/: {pool}")


def run_budgeted(batch, partitions, *, output_root, limits, controller, journal,
                 backend, scene_attempts=2, timeout=3600, poll_interval=3,
                 min_free_bytes=0, reload=lambda: None, flush=lambda: None):
    """Run a bounded dynamic DAG. Caller holds the scheduling-scope lease.

    A journaled ticket reserves CPU/GPU until its worker is confirmed gone.
    Reconcile inherited work even when this invocation selects other partitions.
    `controller.poll(ticket, handle)` returns None until the worker is terminal.
    """
    root = Path(output_root)
    config = batch["scene_config"]
    root.mkdir(parents=True, exist_ok=True)
    fps, frames = config["fps"], config["frames"]
    width, height = config["resolution"]
    # Lossless RGB PNGs, masks/encodes and two furnished blend checkpoints.
    scratch_per_scene = (2 << 30) + frames * width * height * 5
    if scratch_per_scene > limits.scratch_bytes:
        raise ValueError("Scratch budget is smaller than one estimated scene workspace")
    deadline = time.monotonic() + timeout
    selection = sorted(set(partitions))
    pending = dict.fromkeys(i for p in selection for i in partition_bounds(batch, p))
    active_ids = list(journal.get("active", []))
    active = {i: journal.get(str(i), {"results": {}, "live": {}, "backend": backend,
                                       "scene_attempts": scene_attempts}) for i in active_ids}
    recovering = set(active)
    if any(state["backend"] != backend for state in active.values()):
        raise ValueError("Resume active stages on the original backend before switching")
    rows = {}
    dirty = set()
    peaks = {"cpu": limits.controller_cpu, "gpu": 0, "active_scenes": 0}
    reload()

    def partition_rows(p):
        if p not in rows:
            path = root / partition_report_path(batch, p)
            rows[p] = read_partition_report(path, batch, p)["items"] if path.is_file() else {}
        return rows[p]

    def record(identity, stage_status):
        i = identity["item_index"]
        p = i // batch["partition_size"]
        if stage_status["status"] == "succeeded":
            path = scene_package_path(batch, identity, stage_status["chosen_seed"])
            stage_status = {**stage_status, "volume_path": str(VOLUME_OUTPUT_ROOT / path)}
        partition_rows(p)[str(i)] = {**identity, **stage_status, "updated_at": time.time()}
        dirty.add(p)

    def publish(reason):
        for p in sorted(dirty):
            atomic_json(root / partition_report_path(batch, p),
                        partition_report(batch, p, partition_rows(p), stop_reason=reason))
        if dirty:
            flush()
            dirty.clear()

    def destination(identity, seed):
        return root / scene_package_path(batch, identity, seed).parent

    def recover(identity, seeds=None):
        for seed in identity["seed_candidates"] if seeds is None else seeds:
            path = destination(identity, seed) / "dataset"
            if (path / "scene_manifest.json").is_file():
                validate_scene_package(path, **scene_expectation(batch, identity, seed))
                return {"status": "succeeded", "chosen_seed": seed, "recovered_package": True}
        return None

    def discard_failed(identity, seed):
        scene = destination(identity, seed)
        if (scene / "dataset" / "scene_manifest.json").is_file():
            return
        for name in ("build", "shards", "shards_mixamo", ".pack-flush", ".publish"):
            shutil.rmtree(scene / name, ignore_errors=True)
        for blend in scene.glob("*.blend*"):
            blend.unlink(missing_ok=True)

    def finish(i, identity, terminal):
        # No worker for this item can still write. Keep diagnostics and
        # published packages; remove large incomplete work from rejected seeds.
        for seed in identity["seed_candidates"]:
            discard_failed(identity, seed)
        record(identity, terminal)
        publish("running")
        del active[i]
        journal.put("active", list(active))

    for i in active:
        pending.pop(i, None)
    for i in list(pending):
        report = partition_rows(i // batch["partition_size"]).get(str(i), {})
        if report.get("status") == "succeeded":
            # Use the same strict marker check as the downloader, not a row alone.
            if recover(item_identity(batch, i), [report["chosen_seed"]]) is not None:
                pending.pop(i)
        elif report.get("pilot_call_id") or report.get("last_pilot_call_id"):
            raise ValueError(f"Item {i} has a legacy pilot checkpoint; resume it through the legacy Modal path")

    last_publish = time.monotonic()
    while True:
        progress = False
        ready = []
        for i, state in list(active.items()):
            identity = item_identity(batch, i)
            results, live = state["results"], state["live"]
            state_changed = False
            pack_settled = False
            for key, job in list(live.items()):
                result = controller.poll(job["ticket"], job["handle"])
                if result is None:
                    continue
                del live[key]
                state_changed = progress = True
                pack_settled |= key.endswith("/pack")
                if not result.get("ok") and result.get("retryable"):
                    retries = state.setdefault("stage_retries", {})
                    retries[key] = retries.get(key, 0) + 1
                    if retries[key] < state["scene_attempts"]:
                        continue
                # Persist only state needed to evaluate stage dependencies;
                # full logs/metadata stay with their scene.
                results[key] = {"ok": bool(result.get("ok")),
                                "error": (result.get("error") or result.get("log_tail", "")[-1000:])}
                if key.endswith("/inject") and result.get("ok"):
                    from .house_tour_workflow import cast_rejection

                    error = cast_rejection(result.get("inject") or {}, config)
                    if error:
                        results[key] = {"ok": False, "error": error}
                    else:
                        results[key]["cast_verified"] = True
            if state_changed:
                journal.put(str(i), state)
            requests, terminal = evaluate_item(config, identity, results, live,
                                              scene_attempts=state["scene_attempts"])
            if not live and (terminal or pack_settled or i in recovering):
                recovering.discard(i)
                reload()
                found = recover(identity)
                if found is not None and not live:
                    if terminal is not None and terminal["status"] == "succeeded":
                        found = terminal
                    finish(i, identity, found)
                    progress = True
                    continue
                if terminal:
                    if terminal["status"] == "succeeded":
                        raise RuntimeError(f"No valid published package for {identity['run_id']}")
                    finish(i, identity, terminal)
                    progress = True
                    continue
            ready.extend((i, request) for request in requests)

        used_cpu = limits.controller_cpu + sum(j["cpu"] for s in active.values() for j in s["live"].values())
        used_gpu = sum(j["gpu"] for s in active.values() for j in s["live"].values())

        def launch(i, request):
            nonlocal used_cpu, used_gpu, progress
            state = active[i]
            old_seed = state.get("active_seed")
            seed = request.args["seed"]
            if old_seed is not None and old_seed != seed:
                if state["live"]:
                    raise RuntimeError("Cannot replace a seed with stages still running")
                reload()
                discard_failed(item_identity(batch, i), old_seed)
                flush()
            state["active_seed"] = seed
            ticket = uuid4().hex
            slot = {"ticket": ticket, "handle": None, "cpu": request.cpu, "gpu": request.gpu}
            state["live"][request.key] = slot
            journal.put(str(i), state)
            # If launch throws after acceptance, leave the durable intent intact.
            slot["handle"] = controller.launch(request, ticket)
            journal.put(str(i), state)
            used_cpu += request.cpu
            used_gpu += request.gpu
            progress = True

        if time.monotonic() < deadline:
            # Drain ready GPU work and downstream jobs before starting new builds.
            priority = {"render": 0, "pack": 1, "mask": 2, "inject": 3, "build": 4}
            for i, request in sorted(ready, key=lambda pair: (priority[pair[1].stage], pair[0])):
                if used_gpu + request.gpu <= limits.gpu and used_cpu + request.cpu <= limits.cpu:
                    launch(i, request)
            while (pending and len(active) < limits.active_scenes and used_cpu + 4 <= limits.cpu
                   and (len(active) + 1) * scratch_per_scene <= limits.scratch_bytes
                   and shutil.disk_usage(root).free >= min_free_bytes + (len(active) + 1) * scratch_per_scene):
                i = next(iter(pending))
                pending.pop(i)
                identity = item_identity(batch, i)
                found = recover(identity)
                if found is not None:
                    record(identity, found)
                    progress = True
                    continue
                state = {"results": {}, "live": {}, "backend": backend, "scene_attempts": scene_attempts}
                active[i] = state
                journal.put(str(i), state)
                journal.put("active", list(active))
                record(identity, {"status": "running"})
                requests, _ = evaluate_item(config, identity, {}, {})
                launch(i, requests[0])

        peaks["cpu"] = max(peaks["cpu"], used_cpu)
        peaks["gpu"] = max(peaks["gpu"], used_gpu)
        peaks["active_scenes"] = max(peaks["active_scenes"], len(active))
        if time.monotonic() - last_publish >= 30:
            publish("running")
            last_publish = time.monotonic()
        if not pending and not active:
            reason = "finished"
            break
        if time.monotonic() >= deadline:
            reason = "time_budget"
            break
        if not progress and not active:
            reason = "scratch_blocked"
            break
        if not progress:
            time.sleep(poll_interval)

    dirty.update(selection)
    publish(reason)
    failed = sum(row["status"] == "failed" for p in selection for row in partition_rows(p).values())
    return {"ok": reason == "finished" and not failed, "stop_reason": reason, "failed": failed,
            "active": len(active), "unstarted": len(pending), "peak_reservations": peaks,
            "camera_fps": fps}


def run_local(batch, partitions, root, checkout, args):
    from .house_tour_local import LocalStages, available_gpus, local_host_lock, usable_cpu_count

    if not hasattr(os, "sched_setaffinity"):
        raise ValueError("The fixed-host backend requires Linux CPU affinity and NVIDIA CUDA")
    examples = args.examples_dir or os.environ.get("HOUSE_TOUR_EXAMPLES")
    if not examples or not (Path(examples) / "house_tour" / "render.py").is_file():
        raise ValueError("Pass --examples-dir with the pinned Infinigen examples/ directory")
    config = batch["scene_config"]
    check_assets(config, args.local_asset_catalog, args.local_mixamo_pool)
    cpu_budget = args.cpu_budget or usable_cpu_count()
    gpu_budget = args.gpu_budget or len(available_gpus())
    reserve = int(args.min_free_gib * (1 << 30))
    root.mkdir(parents=True, exist_ok=True)
    # Use one host-wide lock for the selected UID, not one lock per output folder.
    lock_root = Path(os.environ.get("HOUSE_TOUR_HOST_LOCK_DIR", f"/tmp/lbmca-house-tour-{os.getuid()}"))
    with local_host_lock(lock_root) as lease:
        controller = LocalStages(
            work=root / ".workers", runtime=dict(checkout_root=str(checkout), examples_root=str(Path(examples).resolve()),
                                                 output_root=str(root)),
            lease=lease, cpu_budget=cpu_budget, gpu_budget=gpu_budget,
            asset_catalog=str(args.local_asset_catalog.resolve()) if args.local_asset_catalog else "",
            mixamo_pool=str(args.local_mixamo_pool.resolve()) if args.local_mixamo_pool else "",
        )
        result = run_budgeted(
            batch, partitions, output_root=root, limits=Limits(cpu_budget, gpu_budget, args.max_active_scenes,
                                                               int(args.scratch_budget_gib * (1 << 30)), 1),
            controller=controller, journal=DirectoryJournal(root / "batches" / batch_key(batch) / "scheduler"),
            backend="local", scene_attempts=args.scene_attempts, timeout=args.partition_time_minutes * 60,
            poll_interval=1, min_free_bytes=reserve,
        )
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0 if result["ok"] else 1
