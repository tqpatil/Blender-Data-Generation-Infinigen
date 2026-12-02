from __future__ import annotations

import math

from lbmca.synth.house_tour_layout import (
    assign_room_id,
    longest_true_run,
    point_in_camera_frustum,
    sample_room_actor_quotas,
    score_trajectory_visibility,
    select_orbit_waypoints,
)


def test_sample_room_actor_quotas_range_and_deterministic():
    rooms = [3, 7, 11, 15]
    a = sample_room_actor_quotas(rooms, seed=42, max_per_room=6)
    b = sample_room_actor_quotas(rooms, seed=42, max_per_room=6)
    c = sample_room_actor_quotas(rooms, seed=43, max_per_room=6)
    assert a == b
    assert a != c
    assert set(a) == set(rooms)
    assert all(0 <= v <= 6 for v in a.values())


def test_assign_room_id_prefers_smaller_room():
    rooms = [
        {
            "id": 1,
            "bounds_xy": [[0.0, 0.0], [10.0, 10.0]],
            "center": [5.0, 5.0, 0.0],
        },
        {
            "id": 2,
            "bounds_xy": [[4.0, 4.0], [6.0, 6.0]],
            "center": [5.0, 5.0, 0.0],
        },
    ]
    assert assign_room_id(5.0, 5.0, rooms) == 2
    assert assign_room_id(0.5, 0.5, rooms) == 1
    assert assign_room_id(20.0, 20.0, rooms) is None


def test_longest_true_run_circular():
    assert longest_true_run([True, True, False, True]) == (3, 3)
    assert longest_true_run([False, False, False]) == (0, 0)
    assert longest_true_run([True, True, True]) == (0, 3)


def test_select_orbit_waypoints_full_and_partial():
    center = (0.0, 0.0)
    full_pts = []
    for i in range(16):
        ang = 2.0 * math.pi * i / 16.0
        full_pts.append([math.cos(ang), math.sin(ang), 1.4])
    full = select_orbit_waypoints(full_pts, center, n_bins=16, min_waypoints=4)
    assert full["full_orbit"] is True
    assert len(full["waypoints"]) == 16
    assert full["coverage_deg"] == 360.0

    partial_pts = full_pts[:6]
    partial = select_orbit_waypoints(partial_pts, center, n_bins=16, min_waypoints=4)
    assert partial["full_orbit"] is False
    assert partial["fallback"] == "longest_safe_arc"
    assert partial["used_bins"] >= 4
    assert partial["coverage_deg"] < 360.0


def test_visibility_prefers_in_front_of_camera():
    traj = [(0.0, 0.0, 1.5, 0.0)]  # looking +X
    front = score_trajectory_visibility((2.0, 0.0, 0.0), traj)
    behind = score_trajectory_visibility((-2.0, 0.0, 0.0), traj)
    assert front["visible_frames"] == 1
    assert behind["visible_frames"] == 0
    assert front["score"] > behind["score"]

    hit = point_in_camera_frustum((2.0, 0.0, 1.5), (0.0, 0.0, 1.5), 0.0)
    miss = point_in_camera_frustum((-2.0, 0.0, 1.5), (0.0, 0.0, 1.5), 0.0)
    assert hit["visible"] is True
    assert miss["visible"] is False
