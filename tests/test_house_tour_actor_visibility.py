import math

from lbmca.synth.actor_transitions import RootFrame
from lbmca.synth.house_tour_actor_visibility import (
    TURN_MARKERS,
    schedule_emote,
    showcase_acceptance,
    showcase_motion_windows,
    showcase_visibility,
    visible_translation,
)


def _scene():
    track = (
        [RootFrame((i / 80, 0), 0, "translating_emote", i) for i in range(24)]
        + [RootFrame((.3, 0), i / 20, "step_turn") for i in range(20)]
        + [RootFrame((.3, 0), 1, "settle")] * 146
    )
    trajectory = [(-3, 0, 1.1, 0 if 70 <= i < 114 else 3.14, 11 + i) for i in range(190)]
    return track, trajectory


def test_delay_keeps_native_motion_join_and_final_settle():
    track, trajectory = _scene()
    result, delay = schedule_emote(track, trajectory, frame_start=11, fps=24, floor=0,
                                   line_of_sight=lambda *_: True, can_place=lambda _: True)
    assert 68 <= delay <= 72
    assert result[:delay] == [RootFrame((0, 0), 0, "pre_emote")] * delay
    assert result[delay:delay + 44] == track[:44]
    assert len(result) == len(track)
    assert result[-15:] == [track[-1]] * 15


def test_occlusion_and_collisions_do_not_force_a_delayed_route():
    track, trajectory = _scene()
    result, delay = schedule_emote(track, trajectory, frame_start=11, fps=24, floor=0,
                                   line_of_sight=lambda *_: False,
                                   can_place=lambda frames: frames[0].phase != "pre_emote")
    assert delay == 0 and result == track
    result, delay = schedule_emote(track, trajectory, frame_start=11, fps=24, floor=0,
                                   line_of_sight=lambda *_: True, can_place=lambda _: False)
    assert delay == 0 and result is None


def test_visible_translating_intent_counts_emote_and_join_not_wait_or_settle():
    assert visible_translation({"translating_emote": 8, "brake": 3, "step_turn": 5})
    assert not visible_translation({"translating_emote": 8, "step_turn": 7, "settle": 30})
    assert not visible_translation({"translating_emote": 7, "walk": 30, "pre_emote": 30})


def test_showcase_scheduler_rejects_occluded_joins_without_disabling_normal_placement():
    track, trajectory = _scene()
    common = dict(frame_start=11, fps=24, floor=0, can_place=lambda _: True)
    fallback, fallback_delay = schedule_emote(track, trajectory, **common, line_of_sight=lambda *_: False)
    assert fallback[fallback_delay:fallback_delay + 44] == track[:44]
    assert schedule_emote(track, trajectory, **common, line_of_sight=lambda *_: False,
                          require_visible=True) == (None, 0)
    result, delay = schedule_emote(track, trajectory, **common, line_of_sight=lambda *_: True,
                                   require_visible=True)
    assert result is not None
    assert 68 <= delay <= 72


def _showcase_actor(angle, *, intent="return", hidden=None, no_turn=False, no_walk_out=False):
    pre = ["pre_emote"] * 4 + ["translating_emote"] * 10 + ["emote_brake"] * 2
    turn = [] if no_turn else ["step_turn"] * 32
    walk = [] if no_walk_out else ["accelerate"] * 3 + ["walk"] * 7 + ["brake"] * 3
    yaw = math.radians(175)
    phases = pre + turn + walk + ["settle"] * 40 + ["step_turn"] * 32
    track = [RootFrame((0, 0), yaw, phase) for phase in phases]
    windows = showcase_motion_windows(track)
    start, stop = len(pre), len(pre) + len(turn)
    # Use evaluated yaw samples (not RootFrame.yaw) and cross the Euler wrap.
    yaws = {i: (yaw + math.radians(angle) * (i - start + 1) / 32 + math.pi) % math.tau - math.pi
            for i in range(start - 1, stop)}
    by_frame = {i: set(TURN_MARKERS) - set((hidden or {}).get(i - start, ())) for i in range(start, stop)}
    return {
        "role": "translating_emoter",
        "intent": intent,
        "asset_slot": 4,
        "validation": {"ok": True},
        "showcase_visibility": showcase_visibility(
            windows, frame_start=11, fps=24, root_yaws=yaws, turn_visible=by_frame,
            torso_visible=set(range(len(track))),
        ),
    }


def test_showcase_accepts_150_degree_return_and_records_absolute_frames_and_relative_times():
    actor = _showcase_actor(150)
    gate = showcase_acceptance([actor])
    assert gate["selected_gate"] == "return_150"
    selected = gate["return_150"]
    assert math.isclose(selected["turn_deg"], 150)
    assert selected["actor_index"] == 0 and selected["asset_slot"] == 4
    assert (selected["start_frame"], selected["stop_frame"]) == (15, 72)
    assert (selected["start_time_s"], selected["stop_time_s"]) == (4 / 24, 61 / 24)
    turn = actor["showcase_visibility"]["step_turn"]
    assert (turn["start_frame"], turn["stop_frame"]) == (27, 59)
    assert turn["visible_frames"] == list(range(27, 59))
    assert turn["marker_visible_frames"] == {marker: turn["visible_frames"] for marker in TURN_MARKERS}
    assert math.isclose(selected["turn"]["turn_deg"], 150 * 31 / 32)
    assert actor["showcase_visibility"]["walk_out"]["visible_frames"] == list(range(59, 72))


def test_showcase_fallback_requires_35_degrees_and_preferred_gate_requires_return_intent():
    assert showcase_acceptance([_showcase_actor(34.99)])["selected_gate"] is None
    assert showcase_acceptance([_showcase_actor(-35, intent="onward")])["selected_gate"] == "fallback_35"
    assert showcase_acceptance([_showcase_actor(149.99)])["selected_gate"] == "fallback_35"
    onward = _showcase_actor(170, intent="onward")
    assert showcase_acceptance([onward])["return_150"] is None
    gate = showcase_acceptance([onward, _showcase_actor(150)])
    assert gate["selected_gate"] == "return_150"
    assert gate["return_150"]["actor_index"] == 1
    assert gate["fallback_35"]["actor_index"] == 0


def test_walk_and_brake_visibility_cannot_substitute_for_the_step_turn_or_walk_out():
    assert visible_translation({"translating_emote": 10, "walk": 13})
    assert showcase_acceptance([_showcase_actor(150, no_turn=True)])["selected_gate"] is None
    assert showcase_acceptance([_showcase_actor(150, no_walk_out=True)])["selected_gate"] is None
    invalid = _showcase_actor(150)
    invalid["validation"]["ok"] = False
    assert showcase_acceptance([invalid])["selected_gate"] is None


def test_showcase_turn_keeps_emote_and_walk_but_rejects_occluded_shoes_or_hips():
    for marker in TURN_MARKERS:
        actor = _showcase_actor(150, hidden={i: {marker} for i in range(32)})
        turn = actor["showcase_visibility"]["step_turn"]
        assert turn["marker_visible_frames"][marker] == []
        assert all(len(turn["marker_visible_frames"][m]) == 32 for m in TURN_MARKERS if m != marker)
        assert turn["visible_frame_count"] == 0
        assert showcase_acceptance([actor])["selected_gate"] is None

    # Most frames are visible overall, but the missing middle splits the
    # visible yaw into two partial turns that cannot be counted together.
    obscured = _showcase_actor(150, hidden={16: {"right_foot"}})
    assert obscured["showcase_visibility"]["step_turn"]["visible_frame_count"] == 31
    assert showcase_acceptance([obscured])["selected_gate"] is None


def test_blender_checks_each_turn_marker_against_the_camera_and_static_obstacles():
    try:
        import bpy
    except ImportError:
        import pytest

        pytest.skip("requires Blender's bpy")
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    from lbmca.synth.blender_inject_mixamos_house_tour import (
        _point_in_static_view,
        _turn_marker_bones,
        _turn_marker_positions,
    )

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    bpy.ops.object.armature_add()
    arm = bpy.context.object
    bpy.ops.object.mode_set(mode="EDIT")
    for label, point in (
        ("LeftFoot", (-.28, 0, .10)), ("LeftToeBase", (-.28, -.08, .04)),
        ("RightFoot", (.28, 0, .10)), ("RightToeBase", (.28, -.08, .04)),
        ("Hips", (0, 0, .95)),
    ):
        bone = arm.data.edit_bones.new("mixamorig:" + label)
        bone.head, bone.tail = Vector(point), Vector(point) + Vector((0, 0, .1))
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.camera_add(location=(0, -4, 1))
    camera = bpy.context.object
    camera.data.lens = 35
    camera.rotation_euler = (Vector((0, 0, .62)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    markers = dict(_turn_marker_positions(arm, _turn_marker_bones(arm), bpy.context.evaluated_depsgraph_get()))
    assert set(markers) == set(TURN_MARKERS)
    assert math.isclose(markers["left_foot"].z, .07, abs_tol=1e-6)

    # A low obstacle just in front of one shoe is inside the old chest
    # probe's 30cm end margin, but cannot be ignored by the marker estimate.
    bvh = BVHTree.FromPolygons(
        [(-.5, -.15, 0), (-.05, -.15, 0), (-.05, -.15, .20), (-.5, -.15, .20)],
        [(0, 1, 2, 3)],
    )

    def in_view(point, obstacle=None, margin=.02):
        return _point_in_static_view(scene, camera, camera.matrix_world.translation, point, obstacle,
                                     world_to_camera_view, ray_end_margin=margin)

    assert all(in_view(point) for point in markers.values())
    assert not in_view(markers["left_foot"], bvh)
    assert in_view(markers["left_foot"], bvh, margin=.30)
    assert in_view(markers["right_foot"], bvh) and in_view(markers["hips"], bvh)
    assert not in_view(Vector((0, 0, -2)))
