import numpy as np
import pytest
from PIL import Image

from lbmca.synth.house_tour_package import (
    package_inventory,
    render_shard_sequence,
    validated_phases,
)
from tools.verify_house_tour_scene import overlay_residual


def _shard(root, first, last):
    dest = root / f"f{first:04d}_{last:04d}" / "Camera"
    dest.mkdir(parents=True)
    for frame in range(first, last + 1):
        Image.new("RGB", (32, 18)).save(dest / f"{frame:04d}.png")
    count = last - first + 1
    k = np.broadcast_to(np.eye(3), (count, 3, 3))
    t = np.broadcast_to(np.eye(4), (count, 4, 4)).copy()
    t[:, 0, 3] = np.arange(first, last + 1)
    np.savez(dest / "camera.npz", K=k, T=t, HW=np.tile([18, 32], (count, 1)))
    return dest


def test_rgb_and_calibration_merge_retain_global_frame_ids(tmp_path):
    _shard(tmp_path, 3, 4)
    _shard(tmp_path, 1, 2)
    rgb, camera = render_shard_sequence(tmp_path, 4, (32, 18))
    assert [int(p.stem) for p in rgb] == [1, 2, 3, 4]
    np.testing.assert_array_equal(camera["T"][:, 0, 3], [1, 2, 3, 4])
    assert camera["K"].shape == (4, 3, 3)


@pytest.mark.parametrize("failure", ["overlap", "gap", "missing_rgb", "wrong_size", "missing_camera"])
def test_bad_render_shards_cannot_publish(tmp_path, failure):
    first = _shard(tmp_path, 1, 2)
    if failure == "overlap":
        _shard(tmp_path, 2, 4)
    elif failure == "gap":
        _shard(tmp_path, 4, 4)
    else:
        _shard(tmp_path, 3, 4)
        if failure == "missing_rgb":
            (first / "0002.png").unlink()
        if failure == "wrong_size":
            Image.new("RGB", (30, 18)).save(first / "0002.png")
        if failure == "missing_camera":
            (first / "camera.npz").unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        render_shard_sequence(tmp_path, 4, (32, 18))


def test_package_checksums_detect_partial_or_corrupted_artifacts(tmp_path):
    path = tmp_path / "example"
    path.write_bytes(b"abc")
    expected = package_inventory(tmp_path, ["example"])
    path.write_bytes(b"xyz")
    assert package_inventory(tmp_path, ["example"]) != expected
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="Missing"):
        package_inventory(tmp_path, ["example"])


def test_phase_timeline_cannot_have_overlaps_or_uncovered_frames():
    phases = [{"start_frame": 1, "stop_frame": 5}, {"start_frame": 5, "stop_frame": 8}]
    assert validated_phases({"segments": phases}, 7) == phases
    for broken in ([*phases[:1], {"start_frame": 4, "stop_frame": 8}], phases[:1]):
        with pytest.raises(ValueError):
            validated_phases({"segments": broken}, 7)


def test_overlay_check_distinguishes_correct_tint_from_missing_or_shifted_mask():
    rgb = np.full((128, 128, 3), 110, dtype=np.uint8)
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    mask[8:120, 8:40] = 1
    expected = np.where(mask[..., None], rgb * .62 + np.array([0, 220, 255]) * .38, rgb).astype(np.uint8)
    noisy = np.clip(expected.astype(np.int16) + 2, 0, 255).astype(np.uint8)
    assert overlay_residual(rgb, noisy, mask)[2] < .1
    assert overlay_residual(rgb, rgb, mask)[2] == 1
    assert overlay_residual(rgb, np.roll(expected, 48, axis=1), mask)[2] == 1
    assert overlay_residual(rgb, rgb, np.zeros_like(mask))[2] is None
