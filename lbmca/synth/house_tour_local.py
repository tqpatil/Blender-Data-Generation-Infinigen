"""Single-host stage launcher. One child process owns one resource reservation."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from .house_tour_batch import atomic_json


@contextmanager
def local_host_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".house-tour-host.lock").open("a") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"A batch or one of its workers still owns {root}") from None
        # A child inherits this file description. Closing (not explicitly
        # unlocking) allows those children to keep the lease after a crash.
        yield lease.fileno()


def available_cpus():
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    return list(range(os.cpu_count() or 1))


def usable_cpu_count() -> int:
    """Respect finite Linux cgroup quotas as well as cpuset affinity."""
    capacity = len(available_cpus())
    cgroup_root = Path("/sys/fs/cgroup")
    try:
        entry = next(line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines()
                     if line.startswith("0::"))
        path = cgroup_root / entry.lstrip("/")
        for directory in (path, *path.parents):
            if not directory.is_relative_to(cgroup_root):
                break
            maximum = directory / "cpu.max"
            if maximum.is_file():
                quota, period = maximum.read_text().split()
                if quota != "max":
                    capacity = min(capacity, int(quota) // int(period))
    except (OSError, StopIteration, ValueError):
        pass
    return capacity


def available_gpus():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        return list(dict.fromkeys(v.strip() for v in visible.split(",") if v.strip() and v.strip() != "-1"))
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("No accessible NVIDIA GPU; verify the CUDA runtime and device allocation") from exc
    return [v.strip() for v in result.stdout.splitlines() if v.strip()]


class LocalStages:
    def __init__(self, *, work: Path, runtime: dict, lease: int, cpu_budget: int, gpu_budget: int,
                 asset_catalog: str = "", mixamo_pool: str = ""):
        self.work = work
        self.runtime = runtime
        self.lease = lease
        self.asset_catalog = asset_catalog
        self.mixamo_pool = mixamo_pool
        self.cpus = available_cpus()
        self.gpus = available_gpus()
        cpu_capacity = usable_cpu_count()
        if cpu_budget > cpu_capacity or gpu_budget > len(self.gpus):
            raise ValueError(f"Budget exceeds available host resources: {cpu_capacity} CPUs, {len(self.gpus)} GPUs")
        # Reserve one controller CPU. Other logical IDs are assigned to jobs.
        self.cpus = self.cpus[1:cpu_budget]
        self.gpus = self.gpus[:gpu_budget]
        self.live = {}

    def launch(self, request, ticket: str):
        used_cpu = {cpu for _, cpus, _ in self.live.values() for cpu in cpus}
        used_gpu = {gpu for _, _, gpus in self.live.values() for gpu in gpus}
        cpus = [c for c in self.cpus if c not in used_cpu][:request.cpu]
        gpus = [g for g in self.gpus if g not in used_gpu][:request.gpu]
        if len(cpus) != request.cpu or len(gpus) != request.gpu:
            raise RuntimeError("Stage resource assignment exceeds the local allocation")
        job_dir = self.work / ticket
        spec = job_dir / "request.json"
        args = dict(request.args)
        if request.stage == "inject":
            args["asset_catalog"] = self.asset_catalog or args["asset_catalog"]
            args["mixamo_pool"] = self.mixamo_pool or args["mixamo_pool"]
        atomic_json(spec, {"stage": request.stage, "args": args, "runtime": self.runtime, "cpus": cpus})
        env = {k: v for k, v in os.environ.items() if not k.startswith("MIXAMO_")}
        env.update({key: str(request.cpu) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
        env["CUDA_VISIBLE_DEVICES"] = ",".join(gpus)
        env["HOUSE_TOUR_HOST_LEASE_FD"] = str(self.lease)
        with (job_dir / "stage.log").open("ab") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "lbmca.synth.house_tour_local", str(spec)],
                env=env, stdout=log, stderr=subprocess.STDOUT, pass_fds=(self.lease,),
                cwd=self.runtime["checkout_root"],
                start_new_session=True,
            )
        self.live[ticket] = (process, cpus, gpus)
        return ticket

    def poll(self, ticket, handle):
        handle = handle or ticket
        result = self.work / handle / "result.json"
        child = self.live.get(handle)
        if child:
            if child[0].poll() is None:
                return None
            try:
                os.killpg(child[0].pid, 0)
            except ProcessLookupError:
                pass
            else:
                return None
        self.live.pop(handle, None)
        if result.is_file():
            return json.loads(result.read_text())
        # Recovery holds the matching host lease, so a detached local worker
        # that could still write this result cannot be running.
        return {"ok": False, "retryable": True,
                "error": f"stage process did not publish a result; see {result.parent / 'stage.log'}"}


def _worker(spec: Path):
    from .house_tour_stage_dispatch import execute_stage

    job = json.loads(spec.read_text())
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, job["cpus"])
    try:
        result = execute_stage(job["stage"], job["args"], job["runtime"])
    except Exception as exc:
        import traceback

        traceback.print_exc()
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[-2000:]}
    atomic_json(spec.parent / "result.json", result)


if __name__ == "__main__":
    _worker(Path(sys.argv[1]))
