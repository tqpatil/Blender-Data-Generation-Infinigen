import json
import subprocess

import numpy as np
import pytest

from lbmca.synth.house_tour_batch import LEGACY_MASK_NAME, MASK_ARCHIVE_NAME
from lbmca.synth.house_tour_camera_data import HouseTourReader, main, write_camera_trajectory
from lbmca.synth.house_tour_camera_phases import SEGMENTS_FORMAT
from lbmca.synth.house_tour_mask_archive import write_mask_archive
from lbmca.synth.house_tour_package import render_shard_sequence


@pytest.fixture(params=["archive", "legacy"])
def rendered_scene(tmp_path, request):
    torch = pytest.importorskip("torch")
    ffmpeg = pytest.importorskip("imageio_ffmpeg")
    Image = pytest.importorskip("PIL.Image")
    count, width, height = 17, 16, 12
    expected_rgb = np.arange(count * height * width * 3, dtype=np.uint8).reshape(count, height, width, 3)
    expected_masks = ((expected_rgb[..., 0] % 19) < 3).astype(np.uint8)
    expected_T = np.repeat(np.eye(4)[None], count, axis=0)
    expected_T[:, 0, 3] = np.arange(count) / 8.0
    expected_K = np.repeat(np.eye(3)[None], count, axis=0)
    expected_K[:, 0, 0] = 100.0 + np.arange(count)
    expected_hw = np.repeat([[height, width]], count, axis=0)

    raw = tmp_path / "shards"
    # Create out of order, and straddle two declared phases.
    for first, last in [(6, 12), (1, 5), (13, 17)]:
        shard = raw / f"f{first:04d}_{last:04d}" / "Camera"
        shard.mkdir(parents=True)
        sl = slice(first - 1, last)
        for i in range(first, last + 1):
            Image.fromarray(expected_rgb[i - 1]).save(shard / f"{i:04d}.png")
        np.savez(shard / "camera.npz", K=expected_K[sl], T=expected_T[sl], HW=expected_hw[sl])
    rgb_paths, camera = render_shard_sequence(raw, count, (width, height))
    for i, rgb in enumerate(rgb_paths):
        np.testing.assert_array_equal(np.asarray(Image.open(rgb)), expected_rgb[i])
    write_camera_trajectory(tmp_path / "camera_trajectory.npz", frame_id=np.arange(1, count + 1), **camera)
    if request.param == "legacy":
        torch.save(torch.from_numpy(expected_masks), tmp_path / LEGACY_MASK_NAME)
    else:
        write_mask_archive(tmp_path / MASK_ARCHIVE_NAME, (expected_masks[i:i + 5] for i in range(0, count, 5)),
                           shape=expected_masks.shape, chunk_frames=5)
    subprocess.run(
        [ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{width}x{height}", "-framerate", "24", "-i", "pipe:0",
         "-c:v", "libx264rgb", "-crf", "0", "-g", "12", "-bf", "3", str(tmp_path / "video.mp4")],
        input=expected_rgb.tobytes(), check=True,
    )
    phases = [
        {"phase_id": "phase-000", "kind": "orbit", "start_frame": 1, "stop_frame": 4,
         "orbit_end_frame_inclusive": 3},
        {"phase_id": "phase-001", "kind": "transit", "start_frame": 4, "stop_frame": 15},
        {"phase_id": "phase-002", "kind": "orbit", "start_frame": 15, "stop_frame": 18,
         "orbit_end_frame_inclusive": 17},
    ]
    (tmp_path / "camera_segments.json").write_text(json.dumps({
        "format": SEGMENTS_FORMAT, "frame_count": count, "fps": 24, "segments": phases,
    }))
    return expected_rgb, expected_masks, expected_T, expected_K, expected_hw


def test_slices_reconstruct_frames_masks_poses_and_intrinsics(rendered_scene, tmp_path):
    rgb, masks, T, K, HW = rendered_scene
    reader = HouseTourReader(tmp_path)
    parts = [reader.read_phase(meta["phase_id"]) for meta in reader.timeline["segments"]]
    middle = parts[1]
    assert middle.frame_slice == slice(3, 14)
    np.testing.assert_array_equal(middle.frame_id, np.arange(4, 15))
    np.testing.assert_array_equal(np.stack(list(reader.iter_rgb())), rgb)
    np.testing.assert_array_equal(reader.read_masks(3, 14), masks[3:14])
    np.testing.assert_array_equal(np.stack(list(reader.iter_masks())), masks)
    np.testing.assert_array_equal(np.concatenate([np.stack(list(p.iter_rgb())) for p in parts]), rgb)
    np.testing.assert_array_equal(np.concatenate([p.frame_id for p in parts]), np.arange(1, 18))
    np.testing.assert_array_equal(np.concatenate([p.masks.numpy() for p in parts]), masks)
    for name, expected in (("T", T), ("K", K), ("HW", HW)):
        np.testing.assert_array_equal(np.concatenate([getattr(p, name) for p in parts]), expected)

    output = tmp_path / "phase-output"
    main([str(tmp_path), "--phase", "phase-002", "--out", str(output)])
    np.testing.assert_array_equal(np.load(output / "rgb.npy"), rgb[14:])
    np.testing.assert_array_equal(np.load(output / "doorway_masks.npy"), masks[14:])
    with np.load(output / "camera_trajectory.npz") as data:
        np.testing.assert_array_equal(data["frame_id"], [15, 16, 17])
        np.testing.assert_array_equal(data["T"], T[14:])


def test_reader_rejects_misaligned_frame_ids(rendered_scene, tmp_path):
    _, _, T, K, HW = rendered_scene
    np.savez(tmp_path / "camera_trajectory.npz", frame_id=np.arange(17), T=T, K=K, HW=HW)
    with pytest.raises(ValueError, match="ordered frames 1..N"):
        HouseTourReader(tmp_path)
