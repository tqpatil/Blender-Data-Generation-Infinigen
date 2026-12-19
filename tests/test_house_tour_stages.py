import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from lbmca.synth import house_tour_stages as stages
from lbmca.synth.blender_two_face_doorways import _export_masks, _finalize, _write_chunk
from lbmca.synth.house_tour_batch import LEGACY_VIDEO_NAME, MASK_ARCHIVE_NAME, SCENE_SCHEMA_VERSION
from lbmca.synth.house_tour_camera_phases import RRT_REVISION, SEGMENTS_FORMAT
from lbmca.synth.house_tour_mask_archive import MaskArchive


@pytest.fixture
def worker(tmp_path):
    examples = tmp_path / "examples"
    script = examples / "house_tour/render.py"
    script.parent.mkdir(parents=True)
    script.touch()
    events = []
    runtime = stages.StageRuntime(
        Path(stages.__file__).resolve().parents[2], tmp_path / "output", examples,
        reload=lambda: events.append("reload"), commit=lambda: events.append("commit"),
    )
    return runtime, events


def _arg(cmd, name):
    return cmd[cmd.index(name) + 1]


def _fake_blend(path):
    with Path(path).open("wb") as stream:
        stream.truncate(1_000_001)


@pytest.mark.parametrize("layout_written", [True, False])
def test_build_separates_baseline_and_output_frames(worker, monkeypatch, layout_written):
    runtime, events = worker
    out = runtime.scene_dir(1, 5, 20, "test")

    def run(cmd, log, *, env):
        i = cmd.index("--frames")
        assert cmd[i + 1:i + 3] == ["1", "17"]
        if log.name == "build.log":
            wrapper = Path(cmd[1])
            compile(wrapper.read_text(), str(wrapper), "exec")
            _fake_blend(_arg(cmd, "--save_blend"))
            (out / "doorways.json").write_text('{"matched_speed_mps": 1.0}')
        else:
            assert _arg(cmd, "--output-frames") == "20"
            assert _arg(cmd, "--camera-speed-scale") == "0.85"
            assert Path(_arg(cmd, "--layout-json")) == out / "doorways.json"
            _fake_blend(_arg(cmd, "--out-blend"))
            Path(_arg(cmd, "--segments-out")).write_text("{}")
            Path(_arg(cmd, "--meta-out")).write_text('{"ok": true}')
            if layout_written:
                Path(_arg(cmd, "--out-layout")).write_text('{"matched_speed_mps": 0.84}')
        return 0, ""

    monkeypatch.setattr(stages, "_run", run)
    result = stages.build_house_tour(runtime, seed=1, frames=20, base_frames=17, camera_speed_scale=.85, run_id="test")
    assert result["ok"] is layout_written
    assert result["frames"] == 20
    assert result["camera_timing"]["baseline_frames"] == 17
    assert (out / "scene.blend").exists() is layout_written
    assert json.loads((out / "doorways.json").read_text())["matched_speed_mps"] == (.84 if layout_written else 1.0)
    assert events == ["reload", "commit"]


def _write_shard(camera, first, last, *, wrong_position=False):
    camera.mkdir(parents=True)
    for frame in range(first, last + 1):
        Image.new("RGB", (4, 2)).save(camera / f"{frame:04d}.png")
    count = last - first + 1
    poses = np.repeat(np.eye(4)[None], count, axis=0)
    poses[:, 0, 3] = np.arange(first - 1, last)
    if wrong_position:
        poses[0, 0, 3] += .1
    np.savez(camera / "camera.npz", K=np.repeat(np.eye(3)[None], count, axis=0), T=poses,
             HW=np.repeat([[2, 4]], count, axis=0))


def test_cuda_retry_stays_in_the_worker_and_reuses_cpu_result(worker, monkeypatch):
    runtime, events = worker
    out = runtime.scene_dir(1, 5, 2)
    out.mkdir(parents=True)
    (out / "scene.blend").touch()
    attempts = []

    def run(cmd, log, *, env):
        wrapper = Path(cmd[1])
        code = wrapper.read_text()
        compile(code, str(wrapper), "exec")
        assert _arg(cmd, "--render_frames") == "1"
        assert cmd[cmd.index("--frames") + 1:cmd.index("--frames") + 3] == ["1", "2"]
        if "device = 'CUDA'" in code:
            attempts.append("CUDA")
            (log.parent / "cuda-partial").touch()
            return 1, "failed CUDA"
        assert "device = 'CPU'" in code
        assert not (log.parent / "cuda-partial").exists()
        attempts.append("CPU")
        _write_shard(log.parent / "Camera", 1, 2)
        return 0, ""

    monkeypatch.setattr(stages, "_run", run)
    options = dict(seed=1, room_count=5, frames=2, frame_start=1, frame_end=2, resolution=[4, 2], device="CUDA")
    result = stages.render_house_tour_shard(runtime, **options)
    assert result["ok"] and result["device"] == "CPU"
    assert events == ["reload", "commit", "commit"]
    assert stages.render_house_tour_shard(runtime, **options)["reused"]
    assert attempts == ["CUDA", "CPU"]


def _package_inputs(runtime, *, wrong_position=False):
    out = runtime.scene_dir(1, 5, 31, "test")
    _write_shard(out / "shards/f0001_0031/Camera", 1, 31, wrong_position=wrong_position)
    (out / "scene.blend").touch()
    xyz = [[0, 0, 0], [30, 0, 0]]
    layout = {
        "accepted_camera_rrt": {
            "planner_revision": RRT_REVISION, "goal_path_indices": [0, 1],
            "path_xyz": xyz, "path_keyframes": [1, 31],
        },
        "camera_goals": [{"end_xyz": point} for point in xyz],
    }
    phases = {
        "format": SEGMENTS_FORMAT, "frame_count": 31, "fps": 24,
        "segments": [{"phase_id": "phase-000", "kind": "orbit", "start_frame": 1, "stop_frame": 32,
                      "orbit_end_frame_inclusive": 31}],
    }
    (out / "doorways.json").write_text(json.dumps(layout))
    (out / "camera_segments.json").write_text(json.dumps(phases))
    return out, dict(seed=1, room_count=5, frames=31, resolution=[4, 2], run_id="test")


def test_pack_rejects_mismatched_render_position_before_mask_workers(worker):
    runtime, _ = worker
    out, options = _package_inputs(runtime, wrong_position=True)
    for stage in (stages.prepare_mask_chunks, stages.finalize_package):
        with pytest.raises(ValueError, match="disagree with the accepted RRT"):
            stage(runtime, **options)
    assert not (out / "dataset").exists()


def test_pack_dispatches_calibrated_chunks_and_reuses_published_scene(worker, monkeypatch):
    runtime, events = worker
    out, options = _package_inputs(runtime)
    spans = []
    masks = (np.arange(31 * 2 * 4).reshape(31, 2, 4) % 17 == 0)

    def run(cmd, log, *, env):
        assert Path(_arg(cmd, "--calibration-shards")) == out / "shards"
        assert env["OMP_NUM_THREADS"] == "2"
        dest = Path(_arg(cmd, "--out"))
        raw = dest / "raw"
        if "--action" not in cmd:
            start, stop = int(_arg(cmd, "--start")), int(_arg(cmd, "--stop"))
            spans.append((start, stop))
            raw.mkdir(parents=True, exist_ok=True)
            path = raw / f"{start:04d}-{stop:04d}.npy"
            _write_chunk(path, masks[start:stop])
            path.with_suffix(".json").write_text("{}")
        else:
            assert _arg(cmd, "--action") == "finalize"
            assert spans == [(0, 30), (30, 31)]
            args = SimpleNamespace(out=dest, chunk_size=30, mode="flush-opening",
                                   camera_profile="infinigen-cycles", calibration_shards=out / "shards")
            storage, nonempty, _ = _export_masks(args, raw, spans, masks.shape)
            _finalize(args, storage, nonempty, [])
            (dest / "doorway_mask_runtime.json").write_text("{}")
        return 0, ""

    monkeypatch.setattr(stages, "_run", run)
    monkeypatch.setattr(stages, "encode_rgb_sequence", lambda rgb, output, *args: output.write_bytes(b"video"))
    monkeypatch.setattr(stages, "validate_video", lambda *args: None)
    first, second = stages.prepare_mask_chunks(runtime, **options)
    stages.render_flush_mask_chunk(runtime, **first)
    stages.render_scene_mask_chunk(runtime, **options, start=second["start"], stop=second["stop"])
    meta = stages.finalize_package(runtime, **options)
    assert meta["ok"] and meta["n_frames"] == 31
    assert meta["schema_version"] == SCENE_SCHEMA_VERSION
    assert LEGACY_VIDEO_NAME not in meta["artifacts"] and not (out / "dataset" / LEGACY_VIDEO_NAME).exists()
    np.testing.assert_array_equal(MaskArchive(out / "dataset" / MASK_ARCHIVE_NAME, expected_shape=masks.shape).read(), masks)
    assert not (out / "shards").exists()
    with np.load(out / "dataset/camera_trajectory.npz") as calibration:
        np.testing.assert_array_equal(calibration["frame_id"], np.arange(1, 32))
        np.testing.assert_array_equal(calibration["T"][:, 0, 3], np.arange(31))
    assert stages.prepare_mask_chunks(runtime, **options) == []
    assert stages.finalize_package(runtime, **options)["reused"]
    stages.render_scene_mask_chunk(runtime, **options, start=0, stop=30)
    assert events.count("commit") == 4  # two chunks, publication, and cleanup
