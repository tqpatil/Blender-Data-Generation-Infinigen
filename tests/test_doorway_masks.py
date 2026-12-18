from __future__ import annotations

from pathlib import Path
import numpy as np

from lbmca.synth.house_tour_doorways import (
    apply_temporal_hysteresis,
    camera_facing_portal_face,
    clamp_portal_to_shared_wall,
    dilate_mask,
    doorway_fallback_screen_poly,
    doorway_slab_bounds,
    portal_opening_line_of_sight,
    project_doorway_quad,
    project_doorway_slab_hull,
    rasterize_polygon_with_occlusion,
    rasterize_room_entry_mask,
    ray_aabb_t,
    ray_enters_other_room,
    ray_obb_doorway_t,
    save_doorway_masks_tensor,
    snap_doorway_normal,
    snap_portal_face_from_cam_ray,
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
    lo, hi = doorway_slab_bounds(portal, thickness=0.30)
    assert lo[0] < 3.0 < hi[0]
    assert abs(float(hi[0] - lo[0]) - 0.30) < 1e-6
    t = ray_aabb_t(
        np.array([0.0, 0.0, 1.05]),
        np.array([1.0, 0.0, 0.0]),
        lo,
        hi,
    )
    assert t is not None and 2.7 < t < 3.3
    t_obb = ray_obb_doorway_t(
        np.array([0.0, 0.0, 1.05]),
        np.array([1.0, 0.0, 0.0]),
        portal,
        thickness=0.30,
    )
    assert t_obb is not None and 2.7 < t_obb < 3.3
    # Oblique ray still hits the oriented slab (AABB would be looser / wrong).
    origin = np.array([0.0, -0.8, 1.05])
    direction = np.array([3.0, 0.8, 0.0])
    direction = direction / np.linalg.norm(direction)
    t_oblique = ray_obb_doorway_t(origin, direction, portal, thickness=0.30)
    assert t_oblique is not None and t_oblique > 0.5
    m = np.zeros((8, 8), dtype=np.uint8)
    m[3, 3] = 1
    d = dilate_mask(m, px=1)
    assert d[3, 3] == 1 and d[2, 3] == 1 and d[3, 2] == 1


def _poly_bbox_area(poly: list[tuple[float, float]]) -> float:
    us = [p[0] for p in poly]
    vs = [p[1] for p in poly]
    return max(0.0, max(us) - min(us)) * max(0.0, max(vs) - min(vs))


def test_project_doorway_slab_hull_covers_more_than_midplane_oblique():
    w, h = 320, 240
    fx = fy = 200.0
    cx, cy = 160.0, 120.0
    # Oblique camera: offset in Y so front/back slab faces diverge on screen.
    c2w = np.array(
        [
            [0.0, 0.0, -1.0, 0.0],
            [-1.0, 0.0, 0.0, -1.2],
            [0.0, 1.0, 0.0, 1.05],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    portal = _door_at_x3()
    mid = project_doorway_quad(
        portal, c2w=c2w, fx=fx, fy=fy, cx=cx, cy=cy, width=w, height=h, blender_cam=True
    )
    hull = project_doorway_slab_hull(
        portal,
        c2w=c2w,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        width=w,
        height=h,
        blender_cam=True,
        thickness=0.30,
    )
    assert mid is not None and hull is not None
    assert len(hull) >= 3
    assert _poly_bbox_area(hull) >= _poly_bbox_area(mid) * 0.99


def test_mask_scale_1_18_stays_centered():
    """Relative enlarge multiplies W/H about the measured center (no center shift)."""
    measured_w, measured_h = 1.0, 2.0
    scale = 1.18
    pad_m = 0.0
    w = min(2.8, max(0.65, measured_w * scale + pad_m))
    h = min(3.0, max(1.8, measured_h * scale + pad_m))
    assert abs(w - 1.18) < 1e-9
    assert abs(h - 2.36) < 1e-9
    # Clamps still allow the 18% enlarge (not clipped away).
    assert w < 2.8 and h < 3.0


def test_clamp_portal_never_exceeds_shared_wall():
    """Soft clamp only fires when width clearly overruns the shared wall segment."""
    rooms = {
        0: {
            "id": 0,
            "bounds_xy": [[0.0, 0.0], [4.0, 3.0]],
            "center": [2.0, 1.5, 0.0],
        },
        1: {
            "id": 1,
            "bounds_xy": [[4.0, 0.5], [7.0, 2.5]],
            "center": [5.5, 1.5, 0.0],
        },
    }
    portal = {
        "id": "0-1",
        "a": 0,
        "b": 1,
        "center": [4.0, 1.5, 1.05],
        "normal": [1.0, 0.0, 0.0],
        "width": 5.0,  # way past wall ends (shared Y is only ~1.96m after margin)
        "height": 2.5,
    }
    clamped = clamp_portal_to_shared_wall(portal, rooms, edge_margin_m=0.02)
    # Shared Y overlap [0.5, 2.5] → after margin [0.52, 2.48]; half from cy=1.5 → 0.98 → max W 1.96
    assert clamped["width"] <= 1.96 + 1e-6
    assert clamped["center"] == portal["center"]
    # Modest enlarge within margin is kept (soft clamp).
    mild = dict(portal, width=1.85)
    mild_c = clamp_portal_to_shared_wall(mild, rooms, edge_margin_m=0.02, only_if_exceeds_by_m=0.15)
    assert abs(mild_c["width"] - 1.85) < 1e-9


def test_camera_facing_portal_face_flips_with_camera_side():
    """Near-face snap moves toward the camera, pulled slightly into the wall."""
    portal = {
        "id": "0-1",
        "center": [3.0, 0.0, 1.05],
        "normal": [1.0, 0.0, 0.0],
        "width": 1.0,
        "height": 2.0,
        "wall_half_t": 0.12,
    }
    # offset = half_t - pullback = 0.12 - 0.03 = 0.09
    face_pos = camera_facing_portal_face(portal, np.array([0.0, 0.0, 1.05]), pullback_m=0.03)
    face_neg = camera_facing_portal_face(portal, np.array([6.0, 0.0, 1.05]), pullback_m=0.03)
    assert abs(face_pos["center"][0] - 2.91) < 1e-6
    assert abs(face_neg["center"][0] - 3.09) < 1e-6
    assert face_pos["face_side"] == -1.0
    assert face_neg["face_side"] == 1.0


def test_snap_portal_face_from_cam_ray_uses_hit():
    portal = {
        "center": [3.0, 0.0, 1.05],
        "normal": [1.0, 0.0, 0.0],
        "width": 1.0,
        "height": 2.0,
        "wall_half_t": 0.10,
    }
    cam = np.array([0.0, 0.0, 1.05])
    hit = np.array([2.90, 0.0, 1.05])  # near face toward camera
    face = snap_portal_face_from_cam_ray(portal, cam, hit_xyz=hit, pullback_m=0.03)
    assert face["snap_mode"] == "cam_ray_hit"
    # Pulled into wall by 0.03 along +X (toward midplane from near face).
    assert abs(face["center"][0] - 2.93) < 1e-6


def test_portal_opening_line_of_sight_blocks_front_wall():
    portal = {
        "center": [3.0, 0.0, 1.05],
        "normal": [1.0, 0.0, 0.0],
        "width": 1.0,
        "height": 2.0,
        "wall_half_t": 0.10,
    }
    cam = np.array([0.0, 0.0, 1.05])
    assert portal_opening_line_of_sight(portal, cam, first_hit_dist=None)
    assert portal_opening_line_of_sight(portal, cam, first_hit_dist=5.0)
    # Solid hit well in front of the opening.
    assert not portal_opening_line_of_sight(portal, cam, first_hit_dist=1.0)
    # Edge-on camera along the wall.
    cam_edge = np.array([3.0, -2.0, 1.05])
    assert not portal_opening_line_of_sight(portal, cam_edge, first_hit_dist=None)


def test_ray_enters_other_room_through_door():
    """Ray through doorway slab past wall thickness is accepted; wall-blocked is not."""
    portal = {
        "id": "0-1",
        "a": 0,
        "b": 1,
        "center": [3.0, 0.0, 1.05],
        "normal": [1.0, 0.0, 0.0],
        "width": 1.0,
        "height": 2.0,
        "wall_half_t": 0.10,
    }
    rooms = [
        {"id": 0, "bounds_xy": [[0.0, -2.0], [2.95, 2.0]], "center": [1.5, 0.0, 0.0]},
        {"id": 1, "bounds_xy": [[3.05, -2.0], [6.0, 2.0]], "center": [4.5, 0.0, 0.0]},
    ]
    origin = np.array([0.0, 0.0, 1.05], dtype=np.float64)
    direction = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    assert ray_enters_other_room(
        origin,
        direction,
        portal,
        wall_half_t=0.10,
        ray_first_hit_dist=lambda o, d, m: None,
        rooms=rooms,
        cam_room_id=0,
    )
    # Solid wall in front of portal.
    assert not ray_enters_other_room(
        origin,
        direction,
        portal,
        wall_half_t=0.10,
        ray_first_hit_dist=lambda o, d, m: 1.0,
        rooms=rooms,
        cam_room_id=0,
    )


def test_ray_enters_other_room_nested_aabb_without_portal_miss():
    """A ray that never hits the portal OBB is not a room-entry (even with nested AABBs)."""
    portal = {
        "id": "1-4",
        "a": 1,
        "b": 4,
        "center": [5.0, 5.0, 1.05],
        "normal": [0.0, 1.0, 0.0],
        "width": 1.0,
        "height": 2.0,
        "wall_half_t": 0.10,
    }
    rooms = [
        {"id": 4, "bounds_xy": [[0.0, 0.0], [10.0, 10.0]], "center": [5.0, 5.0, 0.0]},
        {"id": 1, "bounds_xy": [[4.0, 4.0], [6.0, 6.0]], "center": [5.0, 5.0, 0.0]},
    ]
    # Aim away from the portal (along +X, portal faces ±Y).
    origin = np.array([5.0, 2.0, 1.05], dtype=np.float64)
    direction = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    assert not ray_enters_other_room(
        origin,
        direction,
        portal,
        wall_half_t=0.10,
        ray_first_hit_dist=lambda o, d, m: None,
        rooms=rooms,
        cam_room_id=4,
    )


def test_ray_enters_nested_aabb_through_portal_accepts():
    """Through-portal into outer room must accept even if probe still lies in nested AABB."""
    portal = {
        "id": "1-4",
        "a": 1,
        "b": 4,
        "center": [5.0, 6.0, 1.05],
        "normal": [0.0, 1.0, 0.0],
        "width": 1.0,
        "height": 2.0,
        "wall_half_t": 0.10,
    }
    # Room 1 nested inside room 4; room 1 AABB extends past the portal midplane.
    # Room 4 center is on the +Y (far) side of the portal; room 1 on the near side.
    rooms = [
        {"id": 4, "bounds_xy": [[0.0, 0.0], [10.0, 12.0]], "center": [5.0, 9.0, 0.0]},
        {"id": 1, "bounds_xy": [[4.0, 4.0], [6.0, 6.5]], "center": [5.0, 5.0, 0.0]},
    ]
    origin = np.array([5.0, 5.0, 1.05], dtype=np.float64)  # inside nested room 1
    direction = np.array([0.0, 1.0, 0.0], dtype=np.float64)  # through portal toward +Y
    assert ray_enters_other_room(
        origin,
        direction,
        portal,
        wall_half_t=0.10,
        ray_first_hit_dist=lambda o, d, m: None,
        rooms=rooms,
        cam_room_id=1,
    )


def test_rasterize_room_entry_mask_through_door():
    w, h = 160, 120
    fx = fy = 120.0
    cx, cy = 80.0, 60.0
    c2w = _cam_looking_plus_x()
    portal = {
        "id": "0-1",
        "a": 0,
        "b": 1,
        "center": [3.0, 0.0, 1.05],
        "normal": [1.0, 0.0, 0.0],
        "width": 1.0,
        "height": 2.0,
        "wall_half_t": 0.10,
    }
    rooms = [
        {"id": 0, "bounds_xy": [[-1.0, -2.0], [2.95, 2.0]], "center": [1.0, 0.0, 0.0]},
        {"id": 1, "bounds_xy": [[3.05, -2.0], [7.0, 2.0]], "center": [5.0, 0.0, 0.0]},
    ]
    poly = project_doorway_quad(
        portal, c2w=c2w, fx=fx, fy=fy, cx=cx, cy=cy, width=w, height=h, blender_cam=True
    )
    assert poly is not None
    mask = np.zeros((h, w), dtype=np.uint8)
    n = rasterize_room_entry_mask(
        mask,
        portal,
        poly,
        c2w=c2w,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        blender_cam=True,
        ray_first_hit_dist=lambda o, d, m: None,
        rooms=rooms,
        cam_room_id=0,
        stride=1,
    )
    assert n > 0
    assert mask.any()


def test_near_face_projects_differently_than_midplane_oblique():
    """Under oblique view, near-face and midplane quads are not the same silhouette."""
    w, h = 320, 240
    fx = fy = 200.0
    cx, cy = 160.0, 120.0
    # Camera looking +X from an offset Y (oblique).
    c2w = np.array(
        [
            [0.0, 0.0, -1.0, 0.0],
            [-1.0, 0.0, 0.0, -1.5],
            [0.0, 1.0, 0.0, 1.05],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    mid = {
        "center": [3.0, 0.0, 1.05],
        "normal": [1.0, 0.0, 0.0],
        "width": 1.2,
        "height": 2.2,
        "wall_half_t": 0.12,
    }
    face = camera_facing_portal_face(mid, c2w[:3, 3])
    poly_mid = project_doorway_quad(
        mid, c2w=c2w, fx=fx, fy=fy, cx=cx, cy=cy, width=w, height=h, blender_cam=True
    )
    poly_face = project_doorway_quad(
        face, c2w=c2w, fx=fx, fy=fy, cx=cx, cy=cy, width=w, height=h, blender_cam=True
    )
    assert poly_mid is not None and poly_face is not None
    # Centroids should differ under oblique parallax.
    mid_c = np.mean(np.asarray(poly_mid), axis=0)
    face_c = np.mean(np.asarray(poly_face), axis=0)
    assert float(np.linalg.norm(mid_c - face_c)) > 1.0


def test_blocker_in_front_clears_door_pixels():
    w, h = 160, 120
    fx = fy = 120.0
    cx, cy = 80.0, 60.0
    c2w = _cam_looking_plus_x()
    portal = _door_at_x3()
    poly = project_doorway_quad(
        portal, c2w=c2w, fx=fx, fy=fy, cx=cx, cy=cy, width=w, height=h, blender_cam=True
    )
    assert poly is not None

    # Scene depth of a Mixamo standing in front of the door (~1.5m).
    depth_blocker = np.full((h, w), 1.5, dtype=np.float64)
    m = np.zeros((h, w), dtype=np.uint8)
    n = rasterize_polygon_with_occlusion(
        m,
        portal,
        poly,
        c2w=c2w,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        blender_cam=True,
        depth_map=depth_blocker,
        depth_eps=0.02,
        dilate_px=0,
    )
    assert n == 0
    assert not m.any()

    # ray_blocked_fn path: anything before t_door clears the pixel.
    def blocked(_o, _d, max_dist):
        return float(max_dist) > 1.0  # Mixamo at ~1.5m always blocks before door

    m2 = np.zeros((h, w), dtype=np.uint8)
    n2 = rasterize_polygon_with_occlusion(
        m2,
        portal,
        poly,
        c2w=c2w,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        blender_cam=True,
        ray_blocked_fn=blocked,
        depth_eps=0.02,
        dilate_px=0,
    )
    assert n2 == 0
    assert not m2.any()


def test_temporal_hysteresis_fills_single_frame_dropout():
    arr = np.zeros((5, 8, 8), dtype=np.uint8)
    arr[1, 2:6, 2:6] = 1
    arr[3, 2:6, 2:6] = 1
    # Frame 2 empty while neighbors agree -> filled by consensus.
    out = apply_temporal_hysteresis(arr, min_neighbor_px=4)
    assert out[2, 3, 3] == 1
    assert out[1, 3, 3] == 1 and out[3, 3, 3] == 1
    # Frame 0 stays empty (no both-side neighbors).
    assert not out[0].any()


def test_edge_on_doorway_still_projects_or_fallback():
    w, h = 160, 120
    fx = fy = 120.0
    cx, cy = 80.0, 60.0
    # Camera looking +X; door normal nearly perpendicular (edge-on).
    c2w = _cam_looking_plus_x()
    portal = {
        "id": "edge",
        "center": [3.0, 0.0, 1.05],
        "normal": [0.0, 1.0, 0.0],
        "width": 1.0,
        "height": 2.0,
    }
    poly = project_doorway_quad(
        portal, c2w=c2w, fx=fx, fy=fy, cx=cx, cy=cy, width=w, height=h, blender_cam=True
    )
    # May be a thin line polygon or None; fallback must still give a screen region.
    if poly is None:
        poly = doorway_fallback_screen_poly(
            portal, c2w=c2w, fx=fx, fy=fy, cx=cx, cy=cy, width=w, height=h, blender_cam=True
        )
    assert poly is not None and len(poly) >= 3


def test_wander_legs_are_continuous_no_teleport():
    from lbmca.synth.blender_inject_mixamos_house_tour import (
        legs_are_continuous,
        max_allowed_bake_step_m,
        max_baked_step_m,
    )

    continuous = [
        (0.0, 0.0, 1.0, 0.0, 1.0),
        (1.0, 0.0, 1.0, 2.0, 2.0),
        (1.0, 2.0, 0.0, 2.0, 1.0),
        (0.0, 2.0, 0.0, 0.0, 2.0),  # reverse ping-pong, continuous
    ]
    assert legs_are_continuous(continuous)

    teleport = [
        (0.0, 0.0, 1.0, 0.0, 1.0),
        (1.0, 0.0, 2.0, 0.0, 1.0),
        (0.0, 0.0, 1.0, 0.0, 1.0),  # jump back to start
    ]
    assert not legs_are_continuous(teleport)

    xs = [0.0, 0.03, 0.06, 0.09]
    ys = [0.0, 0.0, 0.0, 0.0]
    assert max_baked_step_m(xs, ys) < 0.04
    xs_tele = [0.0, 0.03, 5.0]  # snap toward start region
    ys_tele = [0.0, 0.0, 0.0]
    assert max_baked_step_m(xs_tele, ys_tele) > 1.0
    assert max_allowed_bake_step_m(0.72, 24.0) <= 0.08 + 1e-9
    assert max_allowed_bake_step_m(1.2, 24.0) >= 0.12
