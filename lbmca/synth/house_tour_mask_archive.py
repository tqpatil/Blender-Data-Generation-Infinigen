"""Lossless, frame-indexed storage for binary house-tour doorway masks."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

FORMAT = "doorway-bitpack-deflate-v1"
HEADER = "metadata.json"


def _blocks(shape, chunk_frames):
    return ((start, min(start + chunk_frames, shape[0])) for start in range(0, shape[0], chunk_frames))


def _name(start):
    return f"{start:08d}.bits"


def _validate_layout(shape, chunk_frames):
    if (len(shape) != 3 or any(type(dim) is not int or dim <= 0 for dim in shape)
            or type(chunk_frames) is not int or not 1 <= chunk_frames <= 90):
        raise ValueError("Invalid doorway mask archive shape or chunk size")


def write_mask_archive(path: Path, chunks, *, shape, chunk_frames):
    """Write from ordered binary [F,H,W] blocks without staging a full tensor."""
    shape = tuple(shape)
    _validate_layout(shape, chunk_frames)
    header = {"format": FORMAT, "shape": list(shape), "chunk_frames": chunk_frames}
    path = Path(path)
    nonempty = 0
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as pending:
        tmp = Path(pending.name)
    try:
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            archive.writestr(HEADER, json.dumps(header))
            for (start, stop), data in zip(_blocks(shape, chunk_frames), chunks, strict=True):
                block = np.asarray(data)
                if (block.shape != (stop - start, *shape[1:]) or block.dtype not in (np.bool_, np.uint8)
                        or (block.dtype == np.uint8 and block.max() > 1)):
                    raise ValueError(f"Invalid binary doorway mask block {start}:{stop}")
                packed = np.packbits(block, axis=-1, bitorder="little")
                nonempty += int(np.count_nonzero(packed.any(axis=(1, 2))))
                archive.writestr(_name(start), packed.tobytes())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return {**header, "path": path.name}, nonempty


class MaskArchive:
    """Read only the compressed blocks that overlap a requested frame range."""

    def __init__(self, path: Path, *, expected_shape):
        self.path = Path(path)
        self.shape = tuple(int(dim) for dim in expected_shape)
        with ZipFile(self.path) as archive:
            if archive.getinfo(HEADER).file_size > 4096:
                raise ValueError("Oversized doorway mask archive header")
            header = json.loads(archive.read(HEADER))
            if header.get("format") != FORMAT or header.get("shape") != list(self.shape):
                raise ValueError("Doorway mask archive does not match the camera timeline")
            self.chunk_frames = header.get("chunk_frames")
            _validate_layout(header["shape"], self.chunk_frames)
            if archive.namelist() != [HEADER, *(_name(start) for start, _ in _blocks(self.shape, self.chunk_frames))]:
                raise ValueError("Unexpected doorway mask archive members")
            self._packed_width = (self.shape[2] + 7) // 8
            for start, stop in _blocks(self.shape, self.chunk_frames):
                member = archive.getinfo(_name(start))
                if (member.file_size != (stop - start) * self.shape[1] * self._packed_width
                        or member.compress_type != ZIP_DEFLATED):
                    raise ValueError(f"Invalid doorway mask archive block {start}:{stop}")

    def iter_blocks(self, start=0, stop=None):
        """Yield uint8 [F,H,W] blocks for the zero-based half-open range."""
        stop = self.shape[0] if stop is None else stop
        if not 0 <= start <= stop <= self.shape[0]:
            raise ValueError("Invalid doorway mask frame range")
        if start == stop:
            return
        _, height, width = self.shape
        with ZipFile(self.path) as archive:
            for first in range(start // self.chunk_frames * self.chunk_frames, stop, self.chunk_frames):
                packed = np.frombuffer(archive.read(_name(first)), dtype=np.uint8).reshape(
                    -1, height, self._packed_width,
                )
                packed = packed[max(start - first, 0):stop - first]
                yield np.unpackbits(packed, axis=-1, count=width, bitorder="little")

    def read(self, start=0, stop=None):
        stop = self.shape[0] if stop is None else stop
        blocks = self.iter_blocks(start, stop)
        first = next(blocks, None)
        if first is None:
            return np.empty((0, *self.shape[1:]), dtype=np.uint8)
        if len(first) == stop - start:
            return first
        result = np.empty((stop - start, *self.shape[1:]), dtype=np.uint8)
        result[:len(first)] = first
        offset = len(first)
        for block in blocks:
            result[offset:offset + len(block)] = block
            offset += len(block)
        return result
