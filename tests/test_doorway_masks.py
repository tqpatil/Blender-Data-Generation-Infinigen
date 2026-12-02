from __future__ import annotations

from pathlib import Path
import numpy as np

from lbmca.synth.house_tour_doorways import (
    dilate_mask,
    doorway_slab_bounds,
    project_doorway_quad,
    rasterize_polygon_with_occlusion,
    ray_aabb_t,
    save_doorway_masks_tensor,
    snap_doorway_normal,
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


def test_snap_doorway_normal_nested_and_l_shaped_rooms():
    # Exact s840404 geometry where room-center deltas were rotated 90 deg from the shared wall:
    # Room 0: [0..2, 3..5] center (1.0, 4.0)
    # Room 4: [0..8.36, 0..9.0] center (4.18, 4.5)
    # Doorway 0-4 sits on horizontal wall y=5.0 -> normal must be (0, +-1).
    nx, ny = snap_doorway_normal(
        1.24,
        5.0,
        ((0.0, 3.0), (2.0, 5.0)),
        ((0.0, 0.0), (8.36, 9.0)),
        (1.0, 4.0),
        (4.18, 4.5),
    )
    assert abs(nx) == 0.0 and abs(ny) == 1.0

    # Room 3: [3.5..5.5, 5..7] center (4.5, 6.0)
    # Doorway 3-4 sits on vertical wall x=3.5 -> normal must be (+-1, 0).
    nx2, ny2 = snap_doorway_normal(
        3.5,
        5.76,
        ((3.5, 5.0), (5.5, 7.0)),
        ((0.0, 0.0), (8.36, 9.0)),
        (4.5, 6.0),
        (4.18, 4.5),
    )
    assert abs(nx2) == 1.0 and abs(ny2) == 0.0


def test_chord_clear_rejects_crossing_camera_path():
    from lbmca.synth.blender_inject_mixamos_house_tour import _chord_clear

    # Camera trajectory runs along x=0 from y=-5 to y=5.
    traj = [(0.0, -5.0, 1.5), (0.0, 5.0, 1.5)]
    always_ok = lambda *a, **kw: True
    floor_ok = lambda *a, **kw: 0.0

    # Chord from (-2, 0) to (+2, 0) has endpoints 2m from traj, but crosses x=0!
    assert not _chord_clear(
        -2.0,
        0.0,
        2.0,
        0.0,
        0.0,
        traj=traj,
        min_d=1.6,
        max_d=2.8,
        used_xy=[],
        clearance_ok=always_ok,
        segment_clear=always_ok,
        floor_hit_ok=floor_ok,
        radius=0.75,
    )

    # Chord parallel to traj at x=2.0 stays 2.0m away everywhere -> allowed.
    assert _chord_clear(
        2.0,
        -1.5,
        2.0,
        1.5,
        0.0,
        traj=traj,
        min_d=1.6,
        max_d=2.8,
        used_xy=[],
        clearance_ok=always_ok,
        segment_clear=always_ok,
        floor_hit_ok=floor_ok,
        radius=0.75,
        min_wall_clearance_fn=lambda *a, **kw: 1.2,
    )


def test_chord_clear_rejects_wall_bound_endpoint():
    from lbmca.synth.blender_inject_mixamos_house_tour import _chord_clear

    traj = [(0.0, -5.0, 1.5), (0.0, 5.0, 1.5)]
    always_ok = lambda *a, **kw: True
    floor_ok = lambda *a, **kw: 0.0

    # Endpoint clearance OK, but no open space ahead of the destination.
    def clearance_wall_ahead(x, y, z, radius=0.75):
        # Wall sits just past y=1.5 along +Y travel.
        return float(y) < 1.55

    assert not _chord_clear(
        2.0,
        -1.5,
        2.0,
        1.5,
        0.0,
        traj=traj,
        min_d=1.6,
        max_d=2.8,
        used_xy=[],
        clearance_ok=clearance_wall_ahead,
        segment_clear=always_ok,
        floor_hit_ok=floor_ok,
        radius=0.75,
        min_wall_clearance_fn=lambda *a, **kw: 1.2,
    )


def test_doorway_slab_ray_and_dilate():
    portal = _door_at_x3()
    lo, hi = doorway_slab_bounds(portal, thickness=0.20)
    assert lo[0] < 3.0 < hi[0]
    t = ray_aabb_t(
        np.array([0.0, 0.0, 1.05]),
        np.array([1.0, 0.0, 0.0]),
        lo,
        hi,
    )
    assert t is not None and 2.8 < t < 3.2
    m = np.zeros((8, 8), dtype=np.uint8)
    m[3, 3] = 1
    d = dilate_mask(m, px=1)
    assert d[3, 3] == 1 and d[2, 3] == 1 and d[3, 2] == 1
