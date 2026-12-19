from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from lbmca.synth.house_tour_batch import (
    LEGACY_MASK_NAME,
    LEGACY_VIDEO_NAME,
    MASK_ARCHIVE_NAME,
    SCENE_ARTIFACTS,
    SCENE_MANIFEST,
    SCENE_SCHEMA_VERSION,
    atomic_json,
    batch_key,
    file_sha256,
    item_for_seed,
    item_identity,
    make_batch,
    partition_bounds,
    partition_count,
    partition_report,
    partition_report_path,
    read_partition_report,
    resumable_pilot_call,
    scene_expectation,
    validate_scene_package,
)
from tools import generate_house_tour_dataset as cli


def _batch(**kwargs):
    return make_batch(**{"name": "sample", "count": 10_000, "start_seed": 42, "with_mixamos": False, **kwargs})


def _package(dest, batch, identity, seed, *, legacy=False):
    dest.mkdir(parents=True, exist_ok=True)
    names = (set(SCENE_ARTIFACTS) - {MASK_ARCHIVE_NAME}) | {LEGACY_MASK_NAME, LEGACY_VIDEO_NAME} if legacy else SCENE_ARTIFACTS
    for name in names:
        (dest / name).write_bytes(name.encode())
    marker = {
        "schema_version": 1 if legacy else SCENE_SCHEMA_VERSION,
        "pipeline_version": batch["pipeline_version"], "seed": seed,
        "ok": True, "run_id": identity["run_id"],
        "n_frames": batch["scene_config"]["frames"], "fps": batch["scene_config"]["fps"],
        "size": batch["scene_config"]["resolution"],
        "artifacts": {
            name: {"bytes": (dest / name).stat().st_size, "sha256": file_sha256(dest / name)}
            for name in names
        },
    }
    if legacy:
        marker["overlay_ok"] = True
    atomic_json(dest / SCENE_MANIFEST, marker)


def test_partitions_and_retry_seeds_cover_ten_thousand_without_collisions():
    batch = _batch(partition_size=33)
    indices = [i for p in range(partition_count(batch)) for i in partition_bounds(batch, p)]
    assert indices == list(range(10_000))
    assert len(partition_bounds(batch, partition_count(batch) - 1)) == 1
    identities = [item_identity(batch, i) for i in indices]
    seeds = [s for item in identities for s in item["seed_candidates"]]
    assert len(seeds) == len(set(seeds)) == 40_000
    assert len({item["run_id"] for item in identities}) == 10_000
    assert item_for_seed(batch, identities[199]["seed_candidates"][2]) == 199
    assert item_identity(batch, 199) == identities[199]
    with pytest.raises(ValueError):
        partition_bounds(batch, partition_count(batch))


def test_legacy_local_timeout_resumes_the_original_detached_worker():
    assert resumable_pilot_call({"status": "running", "pilot_call_id": "fc-current"}) == "fc-current"
    stale = {"status": "failed", "error": "TimeoutError: ", "last_pilot_call_id": "fc-detached"}
    assert resumable_pilot_call(stale) == "fc-detached"
    assert resumable_pilot_call({**stale, "error": "RuntimeError: missing render output"}) is None
    assert resumable_pilot_call({**stale, "status": "succeeded"}) is None


@pytest.mark.parametrize("change", [{"fps": 30}, {"room_count": 6}, {"samples": 32},
                                      {"partition_size": 5}, {"name": "another"}])
def test_configuration_changes_use_a_distinct_namespace(change):
    baseline, changed = _batch(), _batch(**change)
    assert batch_key(baseline) != batch_key(changed)
    assert item_identity(baseline, 0)["run_id"] != item_identity(changed, 0)["run_id"]


def test_production_batch_rejects_non_native_resolution_and_single_frame_tours():
    with pytest.raises(ValueError, match="1280×720"):
        _batch(resolution=(640, 360))
    with pytest.raises(ValueError, match="at least two frames"):
        _batch(frames=1)


def test_actor_requirements_and_catalog_pin_validation():
    with pytest.raises(ValueError, match="enabled Mixamos"):
        _batch(require_walker=True)
    with pytest.raises(ValueError, match="asset-catalog"):
        _batch(with_mixamos=True)
    a = _batch(with_mixamos=True, asset_catalog="/catalog.json", mixamo_pool="/cache", catalog_sha256="a" * 64)
    b = _batch(with_mixamos=True, asset_catalog="/catalog.json", mixamo_pool="/cache", catalog_sha256="b" * 64)
    assert batch_key(a) != batch_key(b)


def test_partition_report_never_treats_failed_or_pending_as_complete(tmp_path):
    batch = _batch(count=3)
    rows = {
        "0": {**item_identity(batch, 0), "status": "succeeded"},
        "1": {**item_identity(batch, 1), "status": "failed", "error": "pack_failed"},
    }
    report = partition_report(batch, 0, rows, stop_reason="time_budget")
    atomic_json(tmp_path / "report", report)
    loaded = read_partition_report(tmp_path / "report", batch, 0)
    assert not loaded["ok"]
    assert loaded["counts"] == {"succeeded": 1, "failed": 1, "running": 0, "pending": 1}
    assert loaded["items"]["1"]["error"] == "pack_failed"
    with pytest.raises(ValueError, match="does not match"):
        read_partition_report(tmp_path / "report", _batch(count=3, fps=30), 0)


@pytest.mark.parametrize("legacy", [False, True])
def test_marker_identity_and_checksums(tmp_path, legacy):
    batch = _batch(count=1)
    identity = item_identity(batch, 0)
    seed = identity["seed_candidates"][0]
    expected = scene_expectation(batch, identity, seed)
    _package(tmp_path, batch, identity, seed, legacy=legacy)
    validate_scene_package(tmp_path, verify_hashes=True, **expected)
    with pytest.raises(ValueError, match="wrong run_id"):
        validate_scene_package(tmp_path, **{**expected, "run_id": "unrelated"})
    (tmp_path / "camera_segments.json").unlink()
    with pytest.raises(ValueError, match="size mismatch"):
        validate_scene_package(tmp_path, **expected)
    (tmp_path / "camera_segments.json").write_bytes(b"x" * len("camera_segments.json"))
    with pytest.raises(ValueError, match="checksum mismatch"):
        validate_scene_package(tmp_path, verify_hashes=True, **expected)


class _FakeVolume:
    def __init__(self, path):
        self.path = path

    def read_file_into_fileobj(self, path, stream):
        stream.write((self.path / path).read_bytes())


def test_download_does_not_publish_partial_package_and_repairs_bad_local_copy(tmp_path):
    batch = _batch(count=1)
    identity = item_identity(batch, 0)
    seed = identity["seed_candidates"][0]
    remote = tmp_path / "remote"
    local = tmp_path / "local"
    package = remote / cli._scene_remote(batch, identity, seed)
    _package(package, batch, identity, seed)
    (package / MASK_ARCHIVE_NAME).unlink()
    with pytest.raises(FileNotFoundError):
        cli._download_scene(_FakeVolume(remote), batch, identity, seed, local)
    final = local / "scenes" / "scene_00000000"
    assert not final.exists()
    _package(package, batch, identity, seed)
    assert not cli._download_scene(_FakeVolume(remote), batch, identity, seed, local)["reused"]
    assert not (final / LEGACY_VIDEO_NAME).exists()
    assert cli._download_scene(_FakeVolume(remote), batch, identity, seed, local)["reused"]
    (final / "video.mp4").write_bytes(b"x" * len("video.mp4"))
    assert not cli._download_scene(_FakeVolume(remote), batch, identity, seed, local)["reused"]
    assert (final / "video.mp4").read_bytes() == b"video.mp4"


def test_cli_pins_seed_config_and_omits_mixamo_token(tmp_path, monkeypatch):
    invocations = []
    monkeypatch.setattr(cli.subprocess, "run", lambda *args, **kwargs: invocations.append((args, kwargs)))
    monkeypatch.setenv("MIXAMO_TOKEN", "do-not-export")
    args = ["--out-dir", str(tmp_path), "--batch-name", "example", "--no-mixamos"]
    assert cli.main(args) == 0
    seed = json.loads((tmp_path / "batch.json").read_text())["start_seed"]
    assert cli.main(["--out-dir", str(tmp_path)]) == 0
    assert cli.main([*args, "--fps", "30"]) == 1
    assert len(invocations) == 2
    for (command,), kwargs in invocations:
        assert command[3].endswith(".py::main")
        for flag, value in (("--batch-start-seed", str(seed)), ("--res-x", "1280"), ("--res-y", "720")):
            assert command[command.index(flag) + 1] == value
        assert "--no-with-mixamos" in command
        assert "MIXAMO_TOKEN" not in kwargs["env"]
        assert "do-not-export" not in command


def test_plan_exposes_same_asset_scene_id_for_retries(tmp_path, capsys):
    args = ["--out-dir", str(tmp_path), "--batch-name", "mixamo", "--asset-catalog", "/catalog.json",
            "--mixamo-pool", "/cache", "--catalog-sha256", "a" * 64, "--plan"]
    assert cli.main(args) == 0
    first = json.loads(capsys.readouterr().out)
    assert cli.main(["--out-dir", str(tmp_path), "--plan"]) == 0
    assert first == json.loads(capsys.readouterr().out)
    assert [row["scene_id"] for row in first["asset_selections"]] == [
        f"{first['run_id']}/{s}" for s in first["seed_candidates"]
    ]


def test_status_counts_failed_running_and_never_submitted_partitions(tmp_path, capsys):
    batch = _batch(count=5, partition_size=2)
    rows = {
        "0": {**item_identity(batch, 0), "status": "failed", "error": "pack_failed"},
        "1": {**item_identity(batch, 1), "status": "running"},
    }
    report = partition_report(batch, 0, rows, stop_reason="time_budget")
    atomic_json(tmp_path / cli._VOL_OUT_ROOT / partition_report_path(batch, 0), report)
    args = cli.build_parser().parse_args(["--out-dir", str(tmp_path), "--status"])
    assert cli._report_or_download(_FakeVolume(tmp_path), batch, args, tmp_path) == 1
    result = capsys.readouterr()
    assert "pack_failed" in result.err
    status = json.loads(result.out)
    assert status["counts"] == {"succeeded": 0, "failed": 1, "running": 1, "pending": 3}
    assert status["incomplete_partitions"] == [0, 1, 2]


def test_controller_reattaches_interrupted_pilot_and_rechecks_prior_success(tmp_path, monkeypatch):
    modal = pytest.importorskip("modal")
    if not hasattr(modal, "App"):
        pytest.skip("Modal SDK is not installed")
    path = Path(__file__).resolve().parents[1] / "modal" / "modal_synth_infinigen_house_tour.py"
    spec = importlib.util.spec_from_file_location("batch_controller_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    batch, calls, owners, launches = _batch(count=1), {}, {}, []
    mount = tmp_path / "vol"
    out = mount / "LBMCA/outputs/infinigen_house_tour"
    monkeypatch.setattr(module, "OUT_ROOT", str(out))
    monkeypatch.setattr(module, "VOLUME_MOUNT", str(mount))
    monkeypatch.setattr(module, "volume", SimpleNamespace(commit=lambda: None, reload=lambda: None))

    def put(key, value, *, skip_if_exists):
        if key in owners:
            return False
        owners[key] = value
        return True

    owner = ["fc-controller-1"]
    monkeypatch.setattr(module, "modal", SimpleNamespace(
        Dict=SimpleNamespace(from_name=lambda *a, **k: SimpleNamespace(put=put, get=owners.get)),
        FunctionCall=SimpleNamespace(from_id=lambda call_id: calls[call_id]),
        current_function_call_id=lambda: owner[0],
        exception=modal.exception,
    ))

    def spawn(**kwargs):
        assert kwargs["with_mixamos"] is False
        assert kwargs["resolution"] == (1280, 720)
        assert kwargs["run_id"] == item_identity(batch, 0)["run_id"]
        assert kwargs["seeds"] == item_identity(batch, 0)["seed_candidates"]
        call_id = f"fc-pilot-{len(launches)}"
        launches.append(call_id)

        def result(**_):
            raise modal.exception.TimeoutError()

        calls[call_id] = SimpleNamespace(object_id=call_id, get=result)
        return calls[call_id]

    monkeypatch.setattr(module, "run_house_tour_pilot", SimpleNamespace(spawn=spawn))
    run = module.run_house_tour_batch.local
    params = dict(batch_name="sample", count=1, start_seed=42, with_mixamos=False)
    with pytest.warns(UserWarning, match="executing locally"):
        paused = run(**params)
    assert paused["stop_reason"] == "time_budget"
    assert paused["counts"]["running"] == 1
    identity = item_identity(batch, 0)
    seed = identity["seed_candidates"][2]

    def pilot_finished(**_):
        _package(mount / cli._scene_remote(batch, identity, seed), batch, identity, seed)
        return {"ok": True, "build": {"seed": seed}}

    calls["fc-pilot-0"].get = pilot_finished
    calls[owner[0]] = SimpleNamespace(get=lambda **_: paused)
    owner[0] = "fc-controller-2"
    with pytest.warns(UserWarning, match="executing locally"):
        completed = run(**params)
    assert completed["ok"]
    assert launches == ["fc-pilot-0"]
    state = read_partition_report(out / partition_report_path(batch, 0), batch, 0)
    assert state["items"]["0"]["chosen_seed"] == seed
    (mount / cli._scene_remote(batch, identity, seed) / MASK_ARCHIVE_NAME).unlink()
    calls[owner[0]] = SimpleNamespace(get=lambda **_: completed)
    owner[0] = "fc-controller-3"
    with pytest.warns(UserWarning, match="executing locally"):
        paused = run(**params)
    assert not paused["ok"]
    assert paused["counts"]["running"] == 1
    assert launches == ["fc-pilot-0", "fc-pilot-1"]
