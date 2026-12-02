from __future__ import annotations

from pathlib import Path
import numpy as np

from lbmca.synth.house_tour_doorways import (
    project_doorway_quad,
    rasterize_polygon_with_occlusion,
    save_doorway_masks_tensor,
)


def _cam_looking_plus_x():
    # Blender camera at (0, 0, 1.05) looking along +X (local -Z -> +X, +X -> -Y, +Y -> +Z).
    c2w = np.array(
        [
            [0.0, 0.0, -1.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 1.05],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return c2w


def _door_at_x3():
    return {
        "id": "0-1",
        "center": [3.0, 0.0, 1.05],
        "normal": [1.0, 0.0, 0.0],
        "width": 1.0,
        "height": 2.0,
    }


def test_doorway_occlusion_full_partial_and_blocked():
    w, h = 160, 120
    fx = fy = 120.0
    cx, cy = 80.0, 60.0
    c2w = _cam_looking_plus_x()
    portal = _door_at_x3()

    poly = project_doorway_quad(
        portal,
        c2w=c2w,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        width=w,
        height=h,
        blender_cam=True,
    )
    assert poly is not None

    # 1) Fully open doorway (far room at depth 6m > portal 3m)
    depth_open = np.full((h, w), 6.0, dtype=np.float64)
    m_open = np.zeros((h, w), dtype=np.uint8)
    n_open = rasterize_polygon_with_occlusion(
        m_open, portal, poly, c2w=c2w, fx=fx, fy=fy, cx=cx, cy=cy, blender_cam=True, depth_map=depth_open
    )
    assert n_open > 100

    # 2) Fully blocked by wall at depth 1.5m < portal 3m
    depth_wall = np.full((h, w), 1.5, dtype=np.float64)
    m_wall = np.zeros((h, w), dtype=np.uint8)
    n_wall = rasterize_polygon_with_occlusion(
        m_wall, portal, poly, c2w=c2w, fx=fx, fy=fy, cx=cx, cy=cy, blender_cam=True, depth_map=depth_wall
    )
    assert n_wall == 0
    assert not m_wall.any()

    # 3) Partially blocked (left half has an object at 1.5m, right half open at 6.0m)
    depth_partial = np.full((h, w), 6.0, dtype=np.float64)
    depth_partial[:, : w // 2] = 1.5
    m_part = np.zeros((h, w), dtype=np.uint8)
    n_part = rasterize_polygon_with_occlusion(
        m_part, portal, poly, c2w=c2w, fx=fx, fy=fy, cx=cx, cy=cy, blender_cam=True, depth_map=depth_partial
    )
    assert 0 < n_part < n_open
    assert not m_part[:, : w // 2].any()
    assert m_part[:, w // 2 :].any()


def test_doorway_near_plane_clipping_keeps_partial_door():
    # Camera right beside the doorway so one vertical edge is behind the near plane.
    w, h = 160, 120
    fx = fy = 120.0
    cx, cy = 80.0, 60.0
    c2w = np.array(
        [
            [0.0, 0.0, -1.0, 2.85],
            [-1.0, 0.0, 0.0, -0.25],
            [0.0, 1.0, 0.0, 1.05],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    # Angled portal where one corner is behind the camera near plane and the other is in front.
    portal = {
        "id": "0-1",
        "center": [3.0, 0.0, 1.05],
        "normal": [0.7071, 0.7071, 0.0],
        "width": 1.2,
        "height": 2.0,
    }
    poly = project_doorway_quad(
        portal, c2w=c2w, fx=fx, fy=fy, cx=cx, cy=cy, width=w, height=h, blender_cam=True
    )
    assert poly is not None and len(poly) >= 3


def test_save_doorway_masks_tensor_binary_thw(tmp_path: Path):
    arr = np.zeros((4, 16, 20), dtype=np.uint8)
    arr[1, 2:6, 3:9] = 255
    out = tmp_path / "doorway_masks.pt"
    meta = save_doorway_masks_tensor(arr, out)
    assert meta["shape"] == [4, 16, 20]
    assert meta["nonzero_frames"] == 1
    if meta["backend"] == "torch":
        import torch

        t = torch.load(out, weights_only=True)
        assert tuple(t.shape) == (4, 16, 20)
        assert t.dtype == torch.uint8
        assert set(t.unique().tolist()).issubset({0, 1})
        assert int(t[1, 3, 4].item()) == 1
        assert int(t[0, 0, 0].item()) == 0
    else:
        loaded = np.load(out.with_suffix(".npy"))
        assert loaded.shape == (4, 16, 20)
        assert set(np.unique(loaded).tolist()).issubset({0, 1})
