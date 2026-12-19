"""Stable identities and completion checks shared by house-tour producers and readers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path, PurePosixPath

BATCH_SCHEMA_VERSION = 1
SCENE_SCHEMA_VERSION = 2
DATASET_PIPELINE_VERSION = "room-orbit-flush-v4"
VOLUME_OUTPUT_ROOT = PurePosixPath("LBMCA/outputs/infinigen_house_tour")
SCENE_MANIFEST = "scene_manifest.json"
MASK_ARCHIVE_NAME = "doorway_masks.zip"
LEGACY_MASK_NAME = "doorway_masks.pt"
LEGACY_VIDEO_NAME = "video_doors.mp4"
SCENE_ARTIFACTS = (
    "video.mp4",
    MASK_ARCHIVE_NAME,
    "camera_segments.json",
    "camera_trajectory.npz",
    "doorways.json",
    "doorway_mask_meta.json",
    "doorway_mask_runtime.json",
)
MAX_PARTITION_SIZE = 64
MAX_PARTITIONS_PER_SUBMISSION = 8
SEED_SPACE = 2_000_000_000
SEEDS_PER_ITEM = 4
_BATCH_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}\Z")


def _encoded(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def fingerprint(value: object) -> str:
    return hashlib.sha256(_encoded(value)).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    """Replace one JSON document without exposing a partial write to readers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(_encoded(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def json_object(path: Path) -> dict:
    result = json.loads(path.read_text())
    if not isinstance(result, dict):
        raise ValueError(f"{path.name} must be a JSON object")
    return result


def make_batch(
    *,
    name: str,
    count: int,
    start_seed: int,
    partition_size: int = 16,
    room_count: int = 5,
    frames: int = 1440,
    samples: int = 256,
    resolution: tuple[int, int] = (1280, 720),
    shards: int = 8,
    fps: int = 24,
    with_mixamos: bool = True,
    require_walker: bool = False,
    max_actors: int = 36,
    max_per_room: int = 6,
    min_cam_dist: float = 1.6,
    max_cam_dist: float = 2.8,
    cam_speed_lo: float = 0.0,
    cam_speed_hi: float = 0.0,
    asset_catalog: str = "",
    mixamo_pool: str = "",
    catalog_sha256: str = "",
    require_transitions: bool = False,
    camera_speed_scale: float | None = None,
) -> dict:
    if not _BATCH_NAME.fullmatch(name):
        raise ValueError("batch name must be 1–63 letters, digits, underscores or hyphens, starting alphanumeric")
    if not 1 <= count <= SEED_SPACE // SEEDS_PER_ITEM:
        raise ValueError("count is outside the supported seed space")
    if not 1 <= start_seed <= SEED_SPACE:
        raise ValueError(f"start seed must be in [1, {SEED_SPACE}]")
    if not 1 <= partition_size <= MAX_PARTITION_SIZE:
        raise ValueError(f"partition size must be in [1, {MAX_PARTITION_SIZE}]")
    if (require_walker or require_transitions) and (not with_mixamos or min(max_actors, max_per_room) <= 0):
        raise ValueError("walker and transition requirements need enabled Mixamos and positive actor limits")
    if tuple(resolution) != (1280, 720):
        raise ValueError("production house tours require native 1280×720")
    if frames < 2 or min(room_count, fps, samples) < 1:
        raise ValueError("at least two frames and positive room count, FPS, and sample count are required")
    if camera_speed_scale is not None and fps != 24:
        raise ValueError("retimed production house tours require 24 fps to preserve native actor playback")
    if not 1 <= shards <= 8:
        raise ValueError("shards must be in [1, 8]")
    if min(max_actors, max_per_room, min_cam_dist, cam_speed_lo) < 0:
        raise ValueError("actor limits, camera distance and camera speed cannot be negative")
    if max_cam_dist < min_cam_dist or cam_speed_hi < cam_speed_lo:
        raise ValueError("camera maximums cannot be below minimums")
    if not with_mixamos and (asset_catalog or mixamo_pool or catalog_sha256):
        raise ValueError("asset options cannot be used with --no-mixamos")
    if with_mixamos and not (asset_catalog and mixamo_pool and catalog_sha256):
        raise ValueError("Mixamo batches require --asset-catalog, --mixamo-pool and --catalog-sha256")
    if catalog_sha256 and not re.fullmatch(r"[a-f0-9]{64}", catalog_sha256):
        raise ValueError("catalog SHA-256 must be 64 lowercase hexadecimal digits")
    for path in (asset_catalog, mixamo_pool):
        if path and (not path.startswith("/") or ".." in PurePosixPath(path).parts or "\n" in path):
            raise ValueError("asset locations must be absolute mounted paths")
    result = {
        "schema_version": BATCH_SCHEMA_VERSION,
        "pipeline_version": DATASET_PIPELINE_VERSION,
        "name": name,
        "count": count,
        "start_seed": start_seed,
        "partition_size": partition_size,
        "scene_config": {
            "room_count": room_count, "frames": frames, "samples": samples,
            "resolution": list(resolution), "shards": shards, "fps": fps,
            "with_mixamos": with_mixamos, "require_walker": require_walker,
            "max_actors": max_actors, "max_per_room": max_per_room,
            "min_cam_dist": float(min_cam_dist), "max_cam_dist": float(max_cam_dist),
            "cam_speed_lo": float(cam_speed_lo), "cam_speed_hi": float(cam_speed_hi),
            "asset_catalog": asset_catalog, "mixamo_pool": mixamo_pool,
            "catalog_sha256": catalog_sha256, "require_transitions": require_transitions,
        },
    }
    if camera_speed_scale is not None:
        from .house_tour_timing import camera_timing

        timing = camera_timing(frames, camera_speed_scale)
        result["scene_config"].update(frames=timing["output_frames"], camera_timing=timing)
    return result


def batch_key(batch: dict) -> str:
    return f"{batch['name']}-{fingerprint(batch)[:24]}"


def partition_bounds(batch: dict, partition: int) -> range:
    if partition < 0:
        raise ValueError("partition index must be nonnegative")
    start = partition * batch["partition_size"]
    if start >= batch["count"]:
        raise ValueError("partition index is outside the batch")
    return range(start, min(start + batch["partition_size"], batch["count"]))


def partition_count(batch: dict) -> int:
    return (batch["count"] + batch["partition_size"] - 1) // batch["partition_size"]


def _seed_multiplier(start_seed: int) -> int:
    multiplier = int(fingerprint(["seed-multiplier", start_seed])[:16], 16) % SEED_SPACE
    while math.gcd(multiplier, SEED_SPACE) != 1:
        multiplier = (multiplier + 1) % SEED_SPACE
    return multiplier


def item_identity(batch: dict, index: int) -> dict:
    if not 0 <= index < batch["count"]:
        raise ValueError("item index is outside the batch")
    start_seed = batch["start_seed"]
    multiplier = _seed_multiplier(start_seed)
    return {
        "item_index": index,
        "run_id": f"ds-{fingerprint(batch)[:24]}-{index:08d}",
        "seed_candidates": [
            1 + (start_seed - 1 + multiplier * (SEEDS_PER_ITEM * index + attempt)) % SEED_SPACE
            for attempt in range(SEEDS_PER_ITEM)
        ],
    }


def item_for_seed(batch: dict, seed: int) -> int:
    if not 1 <= seed <= SEED_SPACE:
        raise ValueError("seed is outside the supported seed space")
    start_seed = batch["start_seed"]
    multiplier = _seed_multiplier(start_seed)
    slot = (seed - start_seed) * pow(multiplier, -1, SEED_SPACE) % SEED_SPACE
    index = slot // SEEDS_PER_ITEM
    if index >= batch["count"]:
        raise ValueError("seed does not belong to this batch")
    return index


def partition_report_path(batch: dict, partition: int) -> PurePosixPath:
    partition_bounds(batch, partition)
    return PurePosixPath("batches", batch_key(batch), "partitions", f"p{partition:05d}.json")


def scene_package_path(batch: dict, item: dict, seed: int) -> PurePosixPath:
    config = batch["scene_config"]
    return (PurePosixPath("runs", item["run_id"]) /
            f"s{seed}_r{config['room_count']}_f{config['frames']}" / "dataset")


def resumable_pilot_call(row: dict) -> str | None:
    if row.get("status") == "running":
        return row.get("pilot_call_id")
    if row.get("status") == "failed" and str(row.get("error", "")).strip() == "TimeoutError:":
        # Older controllers treated an SDK local wait timeout as a terminal
        # child failure, even though its detached renderer was still alive.
        return row.get("last_pilot_call_id")
    return None


def partition_report(batch: dict, partition: int, rows: dict[str, dict], *, stop_reason: str) -> dict:
    indices = partition_bounds(batch, partition)
    counts = dict(succeeded=0, failed=0, running=0, pending=len(indices) - len(rows))
    for row in rows.values():
        counts[row["status"]] += 1
    return {
        "ok": counts["succeeded"] == len(indices),
        "batch": batch,
        "batch_key": batch_key(batch),
        "partition": partition,
        "item_range": [indices.start, indices.stop],
        "stop_reason": stop_reason,
        "counts": counts,
        "items": rows,
    }


def read_partition_report(path: Path, batch: dict, partition: int) -> dict:
    saved = json_object(path)
    indices = partition_bounds(batch, partition)
    if saved.get("batch") != batch or saved.get("partition") != partition:
        raise ValueError(f"{path.name} does not match the batch/partition")
    rows = saved.get("items")
    if not isinstance(rows, dict):
        raise ValueError(f"{path.name} has no item records")
    for key, row in rows.items():
        if not isinstance(row, dict) or not key.isdecimal() or int(key) not in indices or key != str(int(key)):
            raise ValueError(f"{path.name} contains an invalid item")
        for field, value in item_identity(batch, int(key)).items():
            if row.get(field) != value:
                raise ValueError(f"{path.name} contains a mismatched {field} for item {key}")
        if row.get("status") not in {"running", "failed", "succeeded"}:
            raise ValueError(f"{path.name} contains an invalid item status")
    return partition_report(batch, partition, rows, stop_reason=saved.get("stop_reason", "unknown"))


def validate_scene_marker(
    marker: dict, *, run_id: str, seed: int, frames: int, fps: int, resolution: tuple[int, int] | list[int],
    pipeline_version: str = DATASET_PIPELINE_VERSION,
    camera_timing: dict | None = None,
) -> dict:
    version = marker.get("schema_version")
    if type(version) is not int or version not in (1, SCENE_SCHEMA_VERSION):
        raise ValueError("scene completion marker has unsupported schema_version")
    expected = {
        "pipeline_version": pipeline_version,
        "run_id": run_id,
        "seed": seed,
        "n_frames": frames,
        "fps": fps,
        "size": list(resolution),
    }
    if camera_timing is not None:
        expected["camera_timing"] = camera_timing
    for key, value in expected.items():
        if marker.get(key) != value:
            raise ValueError(f"scene completion marker has wrong {key}")
    if marker.get("ok") is not True:
        raise ValueError("scene completion marker does not certify RGB and doorway masks")
    artifacts = marker.get("artifacts")
    required = set(SCENE_ARTIFACTS)
    if version == 1:
        required = {"video.mp4", LEGACY_MASK_NAME, LEGACY_VIDEO_NAME, "camera_segments.json", "camera_trajectory.npz"}
        if marker.get("overlay_ok") is not True:
            raise ValueError("legacy scene completion marker does not certify its overlay")
    if not isinstance(artifacts, dict) or not required <= artifacts.keys():
        raise ValueError("scene completion marker is missing required artifacts")
    if version == SCENE_SCHEMA_VERSION and {LEGACY_VIDEO_NAME, LEGACY_MASK_NAME} & artifacts.keys():
        raise ValueError("scene completion marker lists obsolete doorway artifacts")
    for name, entry in artifacts.items():
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", name) or name == SCENE_MANIFEST:
            raise ValueError("scene completion marker contains an unsafe artifact name")
        if (not isinstance(entry, dict) or type(entry.get("bytes")) is not int or entry["bytes"] <= 0
                or not re.fullmatch(r"[a-f0-9]{64}", str(entry.get("sha256")))):
            raise ValueError(f"scene completion marker has no valid size and checksum for {name}")
    return marker


def file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_scene_package(dataset_dir: Path, *, verify_hashes: bool = False, **expected) -> dict:
    marker = validate_scene_marker(json_object(dataset_dir / SCENE_MANIFEST), **expected)
    for name, entry in marker["artifacts"].items():
        artifact = dataset_dir / name
        if not artifact.is_file() or artifact.stat().st_size != entry["bytes"]:
            raise ValueError(f"scene artifact missing or size mismatch: {name}")
        if verify_hashes and file_sha256(artifact) != entry["sha256"]:
            raise ValueError(f"scene artifact checksum mismatch: {name}")
    return marker


def scene_expectation(batch: dict, item: dict, seed: int) -> dict:
    config = batch["scene_config"]
    return {
        "run_id": item["run_id"], "seed": seed, "frames": config["frames"],
        "fps": config["fps"], "resolution": config["resolution"], "pipeline_version": batch["pipeline_version"],
        **({"camera_timing": config["camera_timing"]} if "camera_timing" in config else {}),
    }
