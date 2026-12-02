from __future__ import annotations

import math
import random

from lbmca.synth.house_tour_layout import (
    assign_room_id,
    largest_connected_room_ids,
    look_direction_delta_deg,
    look_target_for_progress,
    longest_true_run,
    ordered_orbit_room_ids,
    path_length_xyz,
    point_in_camera_frustum,
    propose_orbit_ring,
    sample_room_actor_quotas,
    score_trajectory_visibility,
    select_clearance_orbit_ring,
    select_orbit_waypoints,
    smoothed_look_targets,
    speed_for_duration,
    tree_path,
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


def test_preorder_orbits_unique_no_backtrack_repeats():
    adjacency = {
        0: [1, 2],
        1: [0, 3],
        2: [0],
        3: [1],
    }
    order, parent = ordered_orbit_room_ids(adjacency, 0, rng=random.Random(7))
    assert sorted(order) == [0, 1, 2, 3]
    assert len(order) == len(set(order))
    assert parent[0] is None
    # Tree path between consecutive orbit rooms may revisit connectors, but
    # the orbit list itself never repeats a room.
    for a, b in zip(order, order[1:]):
        hop = tree_path(parent, a, b)
        assert hop[0] == a and hop[-1] == b
        assert len(hop) >= 2


def test_propose_orbit_ring_ordered_and_uniform():
    ring = propose_orbit_ring((0.0, 0.0), 2.0, height=1.4, n=8, start_angle=0.0)
    assert len(ring) == 8
    assert abs(ring[0][0] - 2.0) < 1e-9
    assert abs(ring[0][1] - 0.0) < 1e-9
    # Angular steps should be ~45deg.
    angs = [math.atan2(p[1], p[0]) % (2 * math.pi) for p in ring]
    for i in range(1, len(angs)):
        step = (angs[i] - angs[i - 1]) % (2 * math.pi)
        assert abs(step - (math.pi / 4)) < 1e-6


def test_select_clearance_orbit_ring_starts_near_entry():
    def room_point(_room):
        # Dense ring of clearance-valid points.
        i = room_point.i
        room_point.i += 1
        ang = 2.0 * math.pi * (i % 24) / 24.0
        return [2.0 * math.cos(ang), 2.0 * math.sin(ang), 1.4]

    room_point.i = 0
    entry = [2.0, 0.0]
    meta = select_clearance_orbit_ring(
        room_point,
        room=object(),
        center_xy=(0.0, 0.0),
        bounds_xy=[[-3.0, -3.0], [3.0, 3.0]],
        entry_xy=entry,
        n=8,
        n_samples=48,
        min_waypoints=4,
    )
    wps = meta["waypoints"]
    assert len(wps) >= 4
    # First waypoint should be near the entry angle ( +X ).
    assert math.hypot(wps[0][0] - 2.0, wps[0][1] - 0.0) < 0.75


def test_speed_for_duration_matches_path_over_30s():
    pts = [[0.0, 0.0, 1.0], [10.0, 0.0, 1.0], [10.0, 20.0, 1.0]]
    L = path_length_xyz(pts)
    assert abs(L - 30.0) < 1e-9
    speed = speed_for_duration(L, duration_sec=30.0)
    assert abs(speed - 1.0) < 1e-9
    # Clamp floors/ceilings.
    assert speed_for_duration(0.1, duration_sec=30.0) >= 0.08
    assert speed_for_duration(1000.0, duration_sec=30.0) <= 2.5


def test_look_target_for_progress_orbit_vs_transit():
    segments = [
        {
            "kind": "orbit",
            "path_start_m": 0.0,
            "path_end_m": 5.0,
            "look_at": [1.0, 2.0, 1.35],
        },
        {
            "kind": "transit",
            "path_start_m": 5.0,
            "path_end_m": 8.0,
            "look_at": [4.0, 0.0, 1.5],
        },
    ]
    assert look_target_for_progress(segments, 1.0) == (1.0, 2.0, 1.35)
    assert look_target_for_progress(segments, 6.0) == (4.0, 0.0, 1.5)


def test_smoothed_look_targets_bound_angular_jumps():
    segments = [
        {
            "kind": "orbit",
            "path_start_m": 0.0,
            "path_end_m": 4.0,
            "look_at": [0.0, 0.0, 1.35],
        },
        {
            "kind": "transit",
            "path_start_m": 4.0,
            "path_end_m": 6.0,
            "look_at": [10.0, 0.0, 1.5],
        },
        {
            "kind": "orbit",
            "path_start_m": 6.0,
            "path_end_m": 10.0,
            "look_at": [10.0, 10.0, 1.35],
        },
    ]
    # Dense samples around the hard boundary at 4m and 6m.
    samples = [i * 0.05 for i in range(0, 201)]  # 0..10m
    looks = smoothed_look_targets(segments, samples, blend_m=1.0)
    eye = (5.0, -5.0, 1.5)
    max_deg = 0.0
    for i in range(1, len(looks)):
        # Approximate per-frame delta if path sampled ~ every 0.05m at ~1.2m/s → ~1 frame.
        max_deg = max(
            max_deg,
            look_direction_delta_deg(eye, looks[i - 1], eye, looks[i]),
        )
    assert max_deg < 12.0


def test_largest_connected_covers_all_when_connected():
    adjacency = {0: [1], 1: [0, 2], 2: [1, 3], 3: [2]}
    ids = largest_connected_room_ids(adjacency)
    assert sorted(ids) == [0, 1, 2, 3]
    order, _parent = ordered_orbit_room_ids(adjacency, ids[0], rng=random.Random(1))
    assert sorted(order) == [0, 1, 2, 3]
    assert len(order) == len(set(order))


def test_action_seeds_differ():
    import secrets

    seeds = {secrets.randbits(31) for _ in range(16)}
    assert len(seeds) >= 2
