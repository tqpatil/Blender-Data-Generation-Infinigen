import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest

from lbmca.synth.house_tour_mask_archive import FORMAT, HEADER, MaskArchive, write_mask_archive


def _chunks(data, size):
    return (data[i:i + size] for i in range(0, len(data), size))


def test_odd_width_round_trip_reads_only_intersecting_blocks(tmp_path, monkeypatch):
    masks = np.random.default_rng(42).integers(0, 2, (11, 4, 17), dtype=np.uint8)
    masks[0] = 0
    path = tmp_path / "masks.zip"
    _, count = write_mask_archive(path, _chunks(masks, 3), shape=masks.shape, chunk_frames=3)
    reader = MaskArchive(path, expected_shape=masks.shape)
    assert count == 10
    np.testing.assert_array_equal(reader.read(), masks)
    read = ZipFile.read
    members = []

    def tracked(self, name, *args, **kwargs):
        members.append(name)
        return read(self, name, *args, **kwargs)

    monkeypatch.setattr(ZipFile, "read", tracked)
    np.testing.assert_array_equal(reader.read(5, 8), masks[5:8])
    assert members == ["00000003.bits", "00000006.bits"]
    assert reader.read(11, 11).shape == (0, 4, 17)
    with pytest.raises(ValueError, match="frame range"):
        reader.read(10, 12)


def test_hd_sparse_masks_take_far_less_space_than_byte_masks(tmp_path):
    masks = np.zeros((31, 720, 1280), dtype=bool)
    for i, mask in enumerate(masks):
        mask[210 - i:580, 510 + 3 * i:760] = True
    path = tmp_path / "masks.zip"
    write_mask_archive(path, _chunks(masks, 30), shape=masks.shape, chunk_frames=30)
    assert path.stat().st_size < masks.nbytes // 100
    np.testing.assert_array_equal(MaskArchive(path, expected_shape=masks.shape).read(), masks)


def test_failed_write_keeps_previous_archive_and_removes_partial(tmp_path):
    masks = np.zeros((3, 5, 9), dtype=np.uint8)
    path = tmp_path / "masks.zip"
    write_mask_archive(path, _chunks(masks, 2), shape=masks.shape, chunk_frames=2)
    original = path.read_bytes()
    masks[-1, 0, 0] = 2
    with pytest.raises(ValueError, match="binary"):
        write_mask_archive(path, _chunks(masks, 2), shape=masks.shape, chunk_frames=2)
    with pytest.raises(ValueError):
        write_mask_archive(path, [masks[:2]], shape=masks.shape, chunk_frames=2)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == original


def test_invalid_archive_member_size_or_shape_is_rejected(tmp_path):
    path = tmp_path / "masks.zip"
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(HEADER, json.dumps({"format": FORMAT, "shape": [1, 4, 9], "chunk_frames": 1}))
        archive.writestr("00000000.bits", b"\x00" * 7)  # Expect 8 bytes.
    with pytest.raises(ValueError, match="timeline"):
        MaskArchive(path, expected_shape=(1, 4, 16))
    with pytest.raises(ValueError, match="block"):
        MaskArchive(path, expected_shape=(1, 4, 9))
