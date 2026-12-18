from lbmca.synth.actor_transitions import RootFrame
from lbmca.synth.house_tour_actor_visibility import schedule_emote, visible_translation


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
