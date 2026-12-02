"""Debug artifact writers for trajectory free-space geometry."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import numpy as np

from .types import FreeSpaceGrid, Roadmap, TrajectoryCandidate, jsonable


def _metadata_without_arrays(metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in metadata.items()
        if not isinstance(value, np.ndarray)
    }


def debug_summary(grid: FreeSpaceGrid) -> dict[str, Any]:
    """Return a compact JSON-compatible free-space summary."""

    finite_floor = grid.floor_z[np.isfinite(grid.floor_z)]
    finite_esdf = grid.esdf_m[np.isfinite(grid.esdf_m)]
    return {
        "shape": list(grid.shape),
        "origin_xy": grid.origin_xy.tolist(),
        "resolution_m": grid.resolution_m,
        "supported_cells": int(np.count_nonzero(grid.support)),
        "occupied_cells": int(np.count_nonzero(grid.occupied)),
        "inflated_occupied_cells": int(np.count_nonzero(grid.inflated_occupied)),
        "free_cells": int(np.count_nonzero(grid.free)),
        "floor_z_range": (
            [float(finite_floor.min()), float(finite_floor.max())]
            if len(finite_floor)
            else None
        ),
        "esdf_max_m": float(finite_esdf.max()) if len(finite_esdf) else None,
        "regions": [asdict(region) for region in grid.regions],
        "portals": [asdict(portal) for portal in grid.portals],
        "metadata": jsonable(_metadata_without_arrays(grid.metadata)),
    }


def _debug_rgb(grid: FreeSpaceGrid) -> np.ndarray:
    """Render a deterministic top-down semantic/free-space visualization."""

    height, width = grid.shape
    image = np.full((height, width, 3), 24, dtype=np.uint8)
    image[grid.support] = (54, 58, 64)
    image[grid.occupied] = (142, 49, 49)
    image[grid.inflated_occupied & ~grid.occupied] = (102, 64, 54)

    room_labels = grid.metadata.get("semantic_room_labels")
    if isinstance(room_labels, np.ndarray) and room_labels.shape == grid.shape:
        palette = np.asarray(
            [
                (67, 133, 188),
                (73, 160, 120),
                (187, 139, 57),
                (137, 95, 173),
                (55, 158, 163),
                (184, 91, 126),
                (119, 142, 62),
                (192, 111, 63),
            ],
            dtype=np.float64,
        )
        for room_id in np.unique(room_labels[grid.free]):
            if room_id >= 0:
                color = palette[int(room_id) % len(palette)]
                clearance = np.clip(
                    grid.esdf_m / max(0.25, float(np.nanmax(grid.esdf_m))), 0.25, 1.0
                )
                mask = grid.free & (room_labels == room_id)
                image[mask] = np.clip(
                    color[None, :] * clearance[mask, None], 0, 255
                ).astype(np.uint8)
    else:
        image[grid.free] = (62, 132, 172)

    for portal in grid.portals:
        for y, x in portal.cells:
            if 0 <= y < height and 0 <= x < width:
                image[y, x] = (255, 224, 72)
    return np.flipud(image)


def write_debug_artifacts(
    grid: FreeSpaceGrid,
    output_dir: str | Path,
    *,
    prefix: str = "free_space",
) -> dict[str, Path]:
    """Write NPZ arrays, JSON metadata, and a PNG preview when Pillow exists."""

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    if not prefix or Path(prefix).name != prefix:
        raise ValueError("prefix must be a non-empty filename stem")

    npz_path = directory / f"{prefix}.npz"
    json_path = directory / f"{prefix}.json"
    room_labels = grid.metadata.get(
        "semantic_room_labels", np.full(grid.shape, -1, dtype=np.int32)
    )
    with npz_path.open("wb") as stream:
        np.savez_compressed(
            stream,
            origin_xy=grid.origin_xy,
            resolution_m=np.asarray(grid.resolution_m),
            floor_z=grid.floor_z,
            support=grid.support,
            occupied_by_height=grid.occupied_by_height,
            occupied=grid.occupied,
            inflated_occupied=grid.inflated_occupied,
            free=grid.free,
            esdf_m=grid.esdf_m,
            gradient_y=grid.gradient_y,
            gradient_x=grid.gradient_x,
            labels=grid.labels,
            semantic_room_labels=np.asarray(room_labels),
        )
    json_path.write_text(
        json.dumps(debug_summary(grid), indent=2, sort_keys=True) + "\n",
        encoding="utf8",
    )
    written = {"npz": npz_path, "json": json_path}

    try:
        from PIL import Image
    except (ImportError, ModuleNotFoundError):
        return written
    png_path = directory / f"{prefix}.png"
    Image.fromarray(_debug_rgb(grid), mode="RGB").save(png_path)
    written["png"] = png_path
    return written


def write_planner_artifacts(
    roadmap: Roadmap,
    candidates: list[TrajectoryCandidate],
    selected: list[TrajectoryCandidate],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write deterministic roadmap, candidate paths, scores, and validation."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    roadmap_path = directory / "roadmap.json"
    candidate_path = directory / "candidates.json"
    roadmap_path.write_text(
        json.dumps(
            {
                "metadata": jsonable(roadmap.metadata),
                "nodes": jsonable(roadmap.nodes),
                "edges": [
                    jsonable(edge)
                    for node_id in sorted(roadmap.adjacency)
                    for edge in roadmap.adjacency[node_id]
                    if edge.node_a <= edge.node_b
                ],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    selected_ids = {candidate.candidate_id for candidate in selected}
    candidate_path.write_text(
        json.dumps(
            [
                {
                    "candidate_id": candidate.candidate_id,
                    "selected": candidate.candidate_id in selected_ids,
                    "score": candidate.score,
                    "score_terms": candidate.score_terms,
                    "validation": jsonable(candidate.validation),
                    "history": jsonable(candidate.history),
                    "metadata": jsonable(candidate.planner_metadata),
                    "poses": jsonable(candidate.poses),
                }
                for candidate in candidates
            ],
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return {"roadmap": roadmap_path, "candidates": candidate_path}


__all__ = ["debug_summary", "write_debug_artifacts", "write_planner_artifacts"]
