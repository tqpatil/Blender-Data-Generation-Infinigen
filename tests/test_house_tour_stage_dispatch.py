from pathlib import Path

import pytest

from lbmca.synth.house_tour_batch import (
    SCENE_ARTIFACTS, SCENE_SCHEMA_VERSION, atomic_json, file_sha256, item_identity, json_object, make_batch, partition_report_path,
    scene_expectation,
)
from lbmca.synth.house_tour_local import local_host_lock
from lbmca.synth.house_tour_stage_dispatch import DirectoryJournal, Limits, run_budgeted


def _batch(count=40):
    return make_batch(name="test-budgeted", count=count, start_seed=99, partition_size=20,
                      frames=120, shards=8, with_mixamos=False, camera_speed_scale=.85)


class Workers:
    def __init__(self, base, batch):
        self.base = base
        self.batch = batch
        self.items = {item_identity(batch, i)["run_id"]: item_identity(batch, i) for i in range(batch["count"])}
        self.jobs = {}
        self.requests = []
        self.crash = False
        self.fail_one = False
        self.peaks = {"cpu": 0, "gpu": 0}

    def launch(self, request, ticket):
        assert all(other.key != request.key for other, _ in self.jobs.values())
        self.requests.append(request)
        self.jobs[ticket] = (request, 2)
        for field in self.peaks:
            self.peaks[field] = max(self.peaks[field], sum(getattr(job, field) for job, _ in self.jobs.values()))
        if self.crash:
            self.crash = False
            raise RuntimeError("controller stopped after spawn")
        return ticket

    def poll(self, ticket, handle):
        r, ticks = self.jobs[ticket]
        if ticks:
            self.jobs[ticket] = (r, ticks - 1)
            return None
        del self.jobs[ticket]
        args = r.args
        if r.stage == "render" and self.fail_one:
            self.fail_one = False
            self.preempted = r
            return {"ok": False, "error": "preempted", "retryable": True}
        if r.stage == "pack":
            scene = self.items[args["run_id"]]
            dst = (self.base / "runs" / scene["run_id"]
                   / f"s{args['seed']}_r{args['room_count']}_f{args['frames']}" / "dataset")
            dst.mkdir(parents=True)
            artifacts = {}
            for name in SCENE_ARTIFACTS:
                path = dst / name
                path.write_bytes(b"mock artifact")
                artifacts[name] = {"bytes": path.stat().st_size, "sha256": file_sha256(path)}
            expect = scene_expectation(self.batch, scene, args["seed"])
            expect["n_frames"] = expect.pop("frames")
            expect["size"] = expect.pop("resolution")
            atomic_json(dst / "scene_manifest.json",
                        {**expect, "schema_version": SCENE_SCHEMA_VERSION, "ok": True, "artifacts": artifacts})
        return {"ok": True}


def _run(batch, siblings, where, workers, gpu, **kwargs):
    return run_budgeted(batch, siblings, output_root=where, controller=workers,
                        journal=DirectoryJournal(where / "journal"), backend="test",
                        limits=Limits(128, gpu, 20, 128 << 30, 1), poll_interval=0, **kwargs)


@pytest.mark.parametrize("gpus", [8, 16, 20])
def test_production_dispatch_utilizes_gpu_budget_and_limits_cpu(tmp_path, gpus):
    batch = _batch()
    workers = Workers(tmp_path, batch)
    workers.fail_one = True
    result = _run(batch, [0, 1], tmp_path, workers, gpus)
    assert result["ok"]
    assert workers.peaks["gpu"] == gpus
    assert workers.peaks["cpu"] + 1 <= 128
    assert len({r.args["run_id"] for r in workers.requests if r.stage == "pack"}) == 40
    assert sum(r == workers.preempted for r in workers.requests) == 2
    assert next(r for r in workers.requests if r.stage == "pack" and
                r.args["run_id"] == workers.preempted.args["run_id"]).args["seed"] == workers.preempted.args["seed"]
    assert (tmp_path / partition_report_path(batch, 1)).is_file()
    count = len(workers.requests)
    assert _run(batch, [0, 1], tmp_path, workers, gpus)["ok"]
    assert len(workers.requests) == count


def test_lost_launch_handle_recovered_even_when_resuming_another_partition(tmp_path):
    batch = _batch(21)
    workers = Workers(tmp_path, batch)
    workers.crash = True
    with pytest.raises(RuntimeError, match="stopped after spawn"):
        _run(batch, [0], tmp_path, workers, 8)
    assert len(workers.requests) == 1
    lost = workers.requests[0]
    assert _run(batch, [1], tmp_path, workers, 16)["ok"]
    assert sum(r.key == lost.key for r in workers.requests) == 1
    assert {r.args["run_id"] for r in workers.requests} == {
        item_identity(batch, 0)["run_id"], item_identity(batch, 20)["run_id"],
    }


def test_single_host_rejects_overlapping_controllers(tmp_path):
    with local_host_lock(Path(tmp_path)), pytest.raises(RuntimeError, match="still owns"):
        with local_host_lock(Path(tmp_path)):
            pytest.fail("overlapping lease")


def test_scratch_limit_protects_active_workspace_count(tmp_path):
    batch = _batch(3)
    workers = Workers(tmp_path, batch)
    result = run_budgeted(batch, [0], output_root=tmp_path, controller=workers,
                          journal=DirectoryJournal(tmp_path / "journal"), backend="test",
                          limits=Limits(128, 16, 20, 6 << 30), poll_interval=0)
    assert result["ok"]
    assert result["peak_reservations"]["active_scenes"] == 2
    expected = {"build": (4, 0), "render": (4, 1), "mask": (2, 0), "pack": (2, 0)}
    assert all((r.cpu, r.gpu) == expected[r.stage] for r in workers.requests)


@pytest.mark.parametrize("old_report", [True, False])
def test_budgeted_report_round_trips_through_the_verified_downloader(tmp_path, old_report):
    from tools.generate_house_tour_dataset import _FolderVolume, _report_or_download, build_parser

    batch = _batch(1)
    work = tmp_path / "work"
    assert _run(batch, [0], work, Workers(work, batch), 2)["ok"]
    path = work / partition_report_path(batch, 0)
    report = json_object(path)
    assert report["items"]["0"]["volume_path"].endswith("/dataset")
    if old_report:
        report["items"]["0"].pop("volume_path")
        atomic_json(path, report)
    out = tmp_path / "verified"
    args = build_parser().parse_args(["--out-dir", str(out), "--backend", "local", "--download-only"])
    assert _report_or_download(_FolderVolume(work), batch, args, out) == 0
    assert (out / "scenes/scene_00000000/scene_manifest.json").is_file()
