import json
from types import SimpleNamespace

import numpy as np
import pytest

from lbmca.synth.house_tour_camera_phases import (
    RRT_REVISION,
    build_camera_phases,
    capture_fixed_goal_path,
    exact_look_progress,
    load_camera_segments,
    timed_trace,
    verify_baked_location,
    verify_rendered_camera_positions,
)
from lbmca.synth.house_tour_timing import camera_timing, retimed_frame


def _orbit(visit_id, room_id, xyz):
    return dict(kind="orbit", visit_id=visit_id, room_id=room_id, end_xyz=xyz, look_at=[1, 1, 2])


def _door(a, b, xyz):
    return dict(kind="doorway", from_room=a, to_room=b, doorway_id=f"{min(a, b)}-{max(a, b)}",
                end_xyz=xyz, look_at=xyz)


def _visit(vid, room, start, end, status):
    return dict(
        visit_id=vid, room_id=room, goal_start=start, goal_end=end, status=status,
        fallback={"full": "full_orbit", "partial": "longest_safe_arc", "point_fallback": "room_point_fallback"}[status],
        coverage_deg={"full": 360.0, "partial": 150.0, "point_fallback": 0.0}[status],
    )


@pytest.fixture
def tour():
    goals = [
        _orbit("a0", 1, [0, 0, 1]),
        _orbit("a0", 1, [1, 0, 1]),
        _door(1, 2, [1, 1, 1]),
        _orbit("b0", 2, [2, 1, 1]),
        _orbit("b0", 2, [2, 2, 1]),
        _door(2, 1, [1, 1, 1]),
        _door(1, 3, [0, 1, 1]),
        _orbit("c0", 3, [-1, 1, 1]),
        _door(3, 1, [0, 1, 1]),
        _orbit("a1", 1, [0, 0, 1]),
        _orbit("a1", 1, [1, 0, 1]),
    ]
    visits = [_visit("a0", 1, 0, 1, "full"), _visit("b0", 2, 3, 4, "partial"),
              _visit("c0", 3, 7, 7, "point_fallback"), _visit("a1", 1, 9, 10, "partial")]
    keyframes = [1, 2.5, 3, 4, 5, 6.5, 8, 9, 11, 12, 13, 15.25, 17]
    points = [goal["end_xyz"] for goal in goals]
    # Detour before the first orbit ends and one after a doorway. The first
    # interior vertex is coincident with a later goal: matching by location
    # would silently bind that goal to the wrong visit.
    points.insert(1, [1, 1, 1])
    points.insert(4, [8, 1, 1])
    anchors = [0, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12]
    return dict(path_xyz=points, path_keyframes=keyframes, goal_path_indices=anchors,
                planner_revision=RRT_REVISION), goals, visits


def test_pinned_rrt_hook_traces_appended_endpoints_and_restores():
    rrt = SimpleNamespace()
    goals = [np.array([x, 0, 0]) for x in (0, 3, 7, 3)]

    def rrt_path(rng, colliders, bbox, start, goal, **kwargs):
        return [goals[-1].copy(), np.asarray(goal)] if goal[0] == 7 else [np.asarray(goal)]

    def goals_path(rng, colliders, bbox, goals, clearance, point_pred, step_range, max_rrt_iter):
        points = [goals[0]]
        for goal in goals[1:]:
            points += rrt.rrt_path(rng, colliders, bbox, points[-1], goal)
        return points

    rrt.rrt_path, rrt._goals_path = rrt_path, goals_path
    with capture_fixed_goal_path(rrt) as trace:
        path = rrt._goals_path(None, None, None, goals, 0.5, None, (1, 2), 10)
        np.testing.assert_array_equal(trace["path_xyz"], path)
        assert trace["goal_path_indices"] == [0, 1, 3, 4]
    assert rrt._goals_path is goals_path
    assert rrt.rrt_path is rrt_path


def test_edge_ranges_detours_connector_revisits_and_point_visits(tour):
    trace, goals, visits = tour
    timeline = build_camera_phases(trace, goals, visits, frame_count=17, fps=24)
    segments = timeline["segments"]
    assert [(s["kind"], s["start_frame"], s["stop_frame"]) for s in segments] == [
        ("orbit", 1, 4), ("transit", 4, 7), ("orbit", 7, 9), ("transit", 9, 13),
        ("transit", 13, 16), ("orbit", 16, 18),
    ]
    assert segments[0]["orbit_end_frame_inclusive"] == 3
    assert segments[1]["doorway_hops"][0]["accepted_doorway_anchor"]["path_index"] == 3
    assert segments[3]["room_ids"] == [2, 1, 3]
    assert [hop["doorway_id"] for hop in segments[3]["doorway_hops"]] == ["1-2", "1-3"]
    assert segments[3]["doorway_hops"][0]["accepted_doorway_anchor"]["path_index"] == 7
    assert segments[2]["status"] == "partial"
    assert timeline["visits"][2]["status"] == "point_fallback"
    assert timeline["visits"][2]["orbit_phase_id"] is None
    assert segments[0]["room_id"] == segments[-1]["room_id"]
    assert segments[0]["visit_id"] != segments[-1]["visit_id"]
    assert segments[-1]["orbit_end_frame_inclusive"] == 17

    look_edges, progress = exact_look_progress(trace, goals, 17)
    assert look_edges[2]["kind"] == "transit"  # last doorway → first orbit waypoint
    assert look_edges[2]["path_end_m"] - look_edges[2]["path_start_m"] == 13  # accepted detour
    assert np.isclose(progress[2], np.sqrt(2) + 1)


def test_unsampled_phase_is_rejected(tour):
    trace, goals, visits = tour
    trace["path_keyframes"][1:3] = [1.5, 1.75]
    # Place the entire first transit after frame 1 but before frame 2.
    trace["path_keyframes"][3:6] = [1.8, 1.85, 1.9]
    with pytest.raises(ValueError, match="cannot represent phase-001"):
        build_camera_phases(trace, goals, visits, frame_count=17, fps=24)


def test_bpy_bake_keeps_exact_subframe_timing(tour, tmp_path):
    bpy = pytest.importorskip("bpy")
    from lbmca.synth.blender_reorient_house_tour_camera import main

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    scene.render.fps = 24
    trace, goals, visits = tour
    trace["path_xyz"][4] = [8.1276, 1.1532, 1.5678]
    for frame, xyz in zip(trace["path_keyframes"], trace["path_xyz"]):
        cam.location = xyz
        cam.keyframe_insert("location", frame=frame)
    for fc in cam.animation_data.action.fcurves:
        for key in fc.keyframe_points:
            key.interpolation = "LINEAR"
    trace = timed_trace(cam, trace, 17)
    raw = tmp_path / "raw.blend"
    baked = tmp_path / "baked.blend"
    phases = tmp_path / "camera_segments.json"
    layout = tmp_path / "layout.json"
    layout.write_text(json.dumps({"camera_goals": goals, "orbits": visits, "accepted_camera_rrt": trace}))
    bpy.ops.wm.save_as_mainfile(filepath=str(raw))
    main(["script.py", "--", "--blend", str(raw), "--out-blend", str(baked),
          "--layout-json", str(layout), "--frames", "1", "17", "--segments-out", str(phases)])
    bpy.ops.wm.open_mainfile(filepath=str(baked))
    cam = bpy.context.scene.camera
    verify_baked_location(cam, trace, 17)
    assert cam.rotation_mode == "QUATERNION"
    assert load_camera_segments(phases) == build_camera_phases(trace, goals, visits, frame_count=17, fps=24)
    poses = []
    for frame in range(1, 18):
        bpy.context.scene.frame_set(frame)
        poses.append(np.array(cam.matrix_world))
    poses = np.asarray(poses)
    verify_rendered_camera_positions(json.loads(layout.read_text()), poses)
    poses[2, 0, 3] += 0.08
    with pytest.raises(ValueError, match="disagree with the accepted RRT"):
        verify_rendered_camera_positions(json.loads(layout.read_text()), poses)

    retimed_layout = tmp_path / "retimed.json"
    retimed_blend = tmp_path / "slower.blend"
    layout.write_text(json.dumps({**json.loads(layout.read_text()), "path_length_m": 42.0}))
    main(["script.py", "--", "--blend", str(raw), "--out-blend", str(retimed_blend),
          "--layout-json", str(layout), "--frames", "1", "17", "--segments-out", str(phases),
          "--output-frames", "20", "--camera-speed-scale", "0.85", "--out-layout", str(retimed_layout)])
    output = json.loads(retimed_layout.read_text())
    slower = output["accepted_camera_rrt"]
    assert slower["path_xyz"] == trace["path_xyz"]
    assert slower["goal_path_indices"] == trace["goal_path_indices"]
    assert load_camera_segments(phases, frame_count=20, fps=24)["camera_timing"] == camera_timing(17, .85)
    bpy.ops.wm.open_mainfile(filepath=str(retimed_blend))
    scene = bpy.context.scene
    assert (scene.frame_end, scene.render.fps) == (20, 24)
    verify_baked_location(scene.camera, slower, 20)
    for frame, expected in enumerate(poses, 1):
        mapped = retimed_frame(frame, 17, 20)
        scene.frame_set(int(mapped), subframe=mapped % 1)
        expected = np.array(expected)
        expected[0, 3] -= 0.08 if frame == 3 else 0
        np.testing.assert_allclose(np.array(scene.camera.matrix_world), expected, atol=2e-5, rtol=0)


def test_slowdown_recomputes_phase_ownership_from_unrounded_anchors(tour):
    trace, goals, visits = tour
    assert camera_timing(720, .85)["output_frames"] == 847
    assert camera_timing(720, 1)["output_frames"] == 720
    slower = {**trace, "path_keyframes": [retimed_frame(f, 17, 20)
                                         for f in trace["path_keyframes"]]}
    phases = build_camera_phases(slower, goals, visits, frame_count=20, fps=24)["segments"]
    assert [f for p in phases for f in range(p["start_frame"], p["stop_frame"])] == list(range(1, 21))
    assert phases[0]["end_anchor"]["keyframe"] == 3.375
    assert phases[0]["orbit_end_frame_inclusive"] == 3
    assert phases[1]["start_frame"] == 4
    assert phases[1]["doorway_hops"][0]["accepted_doorway_anchor"]["path_index"] == 3
