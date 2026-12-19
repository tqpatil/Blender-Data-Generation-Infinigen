"""Time a translating emote so its join can be seen during the actual tour."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np


VISIBLE_JOIN_PHASES = frozenset(("step_turn", "walk", "curve", "accelerate", "brake"))
WALK_OUT_PHASES = VISIBLE_JOIN_PHASES - {"step_turn"}
TURN_MARKERS = ("left_foot", "right_foot", "hips")
SHOWCASE_MIN_EMOTE_FRAMES = 8
SHOWCASE_MIN_TURN_FRAMES = 8
SHOWCASE_MIN_WALK_OUT_FRAMES = 8
SHOWCASE_MIN_VISIBLE_TURN_FRACTION = .75
SHOWCASE_RETURN_DEG = 150.
SHOWCASE_FALLBACK_DEG = 35.


def visible_translation(counts):
    """Require visibility of both the source emote and its locomotion join."""
    return (counts.get("translating_emote", 0) >= 8
            and sum(counts.get(phase, 0) for phase in VISIBLE_JOIN_PHASES) >= 8)


def showcase_motion_windows(track):
    """Offsets of the native emote, its initial step turn, and its walk-out.

    An optional native brake is not a walk-out. Later patrol turns, pre-emote
    waits, and the final settle never contribute to this evidence.
    """
    phases = [f.phase for f in track]
    try:
        i = phases.index("translating_emote")
    except ValueError:
        return {}
    windows = {}
    for label, accepted in (
        ("translating_emote", {"translating_emote"}),
        ("emote_brake", {"emote_brake"}),
        ("step_turn", {"step_turn"}),
        ("walk_out", WALK_OUT_PHASES),
    ):
        start = i
        while i < len(phases) and phases[i] in accepted:
            i += 1
        if start < i and label != "emote_brake":
            windows[label] = (start, i)
    return windows


def _frame_span(start, stop, frame_start, fps):
    return {
        "start_frame": frame_start + start,
        "stop_frame": frame_start + stop,
        "start_time_s": start / fps,
        "stop_time_s": stop / fps,
    }


def _turn_sweep(yaws, start, stop):
    """Signed net yaw of adjacent baked frames, without +/-pi wrap artifacts."""
    values = [yaws.get(i) for i in range(start, stop)]
    if not values or any(y is None or not math.isfinite(y) for y in values):
        return None
    return math.degrees(sum((b - a + math.pi) % math.tau - math.pi
                            for a, b in zip(values, values[1:])))


def _visible_spans(frames):
    spans = []
    for frame in frames:
        if not spans or frame != spans[-1][1]:
            spans.append([frame, frame + 1])
        else:
            spans[-1][1] += 1
    return spans


def showcase_visibility(windows, *, frame_start, fps, torso_visible, turn_visible, root_yaws):
    """Summarize exact-frame static frustum/LOS estimates from the baked scene.

    Inputs use zero-based scene offsets. Output frames are Blender frame IDs;
    stop bounds are exclusive and timestamps are relative to the output start.
    Torso visibility is a proxy for the emote and walk-out. Each turn frame
    requires all three evaluated body markers, independently of that proxy.
    """
    result = {}
    for label, (start, stop) in windows.items():
        phase = result[label] = _frame_span(start, stop, frame_start, fps)
        if label == "step_turn":
            by_marker = {marker: [] for marker in TURN_MARKERS}
            visible = []
            for i in range(start, stop):
                markers = turn_visible.get(i, ())
                for marker in TURN_MARKERS:
                    if marker in markers:
                        by_marker[marker].append(i + frame_start)
                if all(marker in markers for marker in TURN_MARKERS):
                    visible.append(i)
            phase["marker_visible_frames"] = by_marker
            # The first planned step ends at start; include its change from
            # the preceding frame in the total, but never count unseen motion.
            phase["turn_deg"] = _turn_sweep(root_yaws, max(0, start - 1), stop)
        else:
            visible = [i for i in range(start, stop) if i in torso_visible]
        phase["visible_frames"] = [i + frame_start for i in visible]
        phase["visible_frame_count"] = len(visible)
        phase["visible_spans"] = []
        for a, b in _visible_spans(visible):
            span = _frame_span(a, b, frame_start, fps)
            if label == "step_turn":
                span["turn_deg"] = _turn_sweep(root_yaws, a, b)
            phase["visible_spans"].append(span)
    return result


def showcase_acceptance(actors):
    """Select a preferred return or a fallback from one validated actor each.

    A qualifying turn shows at least 75% of its measured sweep with hips and
    both feet continuously in view. Walking or glimpses from different spans
    cannot substitute for that evidence. Prefer the 150-degree return across
    all screened scenes before using a fallback from any single scene.
    """
    thresholds = {
        "return_min_turn_deg": SHOWCASE_RETURN_DEG,
        "fallback_min_turn_deg": SHOWCASE_FALLBACK_DEG,
        "min_emote_visible_frames": SHOWCASE_MIN_EMOTE_FRAMES,
        "min_turn_consecutive_visible_frames": SHOWCASE_MIN_TURN_FRAMES,
        "min_visible_turn_fraction": SHOWCASE_MIN_VISIBLE_TURN_FRACTION,
        "min_walk_out_visible_frames": SHOWCASE_MIN_WALK_OUT_FRAMES,
    }
    preferred = fallback = None
    for index, actor in enumerate(actors):
        if actor.get("role") != "translating_emoter" or not actor.get("validation", {}).get("ok"):
            continue
        intent = actor.get("intent")
        if intent not in {"return", "onward"}:
            continue
        evidence = actor.get("showcase_visibility") or {}
        emote, walk, turn = (evidence.get(key, {}) for key in ("translating_emote", "walk_out", "step_turn"))
        signed_angle = turn.get("turn_deg")
        if (emote.get("visible_frame_count", 0) < SHOWCASE_MIN_EMOTE_FRAMES
                or walk.get("visible_frame_count", 0) < SHOWCASE_MIN_WALK_OUT_FRAMES
                or signed_angle is None or abs(signed_angle) + 1e-9 < SHOWCASE_FALLBACK_DEG):
            continue
        angle = abs(signed_angle)
        visible_turn = max((
            span for span in turn["visible_spans"]
            if span["stop_frame"] - span["start_frame"] >= SHOWCASE_MIN_TURN_FRAMES
            and span.get("turn_deg") is not None
            and math.copysign(1, span["turn_deg"]) == math.copysign(1, signed_angle)
        ), key=lambda span: abs(span["turn_deg"]), default=None)
        if visible_turn is None or abs(visible_turn["turn_deg"]) + 1e-9 < angle * SHOWCASE_MIN_VISIBLE_TURN_FRACTION:
            continue
        # Cover the qualifying sequence for excerpting; preserve phase-specific
        # bounds in each actor's evidence. Use the visible segment for the turn.
        candidate = {
            "actor_index": index,
            "asset_slot": actor.get("asset_slot"),
            "intent": intent,
            "turn_deg": signed_angle,
            "turn": visible_turn,
            "start_frame": emote["visible_spans"][0]["start_frame"],
            "start_time_s": emote["visible_spans"][0]["start_time_s"],
            "stop_frame": walk["visible_spans"][-1]["stop_frame"],
            "stop_time_s": walk["visible_spans"][-1]["stop_time_s"],
        }
        if fallback is None or angle > abs(fallback["turn_deg"]):
            fallback = candidate
        if intent == "return" and angle + 1e-9 >= SHOWCASE_RETURN_DEG:
            if preferred is None or angle > abs(preferred["turn_deg"]):
                preferred = candidate
    return {
        "thresholds": thresholds,
        "return_150": preferred,
        "fallback_35": fallback,
        "selected_gate": "return_150" if preferred else "fallback_35" if fallback else None,
    }


def schedule_emote(track, trajectory, *, frame_start, fps, floor, line_of_sight, can_place,
                   require_visible=False):
    """Choose a delay using camera samples, with motion and settled time preserved.

    Returns the full scene-time track and the number of frames preceding the
    motion bake. The rig holds its stable native start pose before its first key.
    """
    moving = np.flatnonzero([f.phase != "settle" for f in track])
    if len(moving) == 0:
        return track, 0
    latest = max(0, len(track) - int(moving[-1]) - 1 - math.ceil(.60 * fps))
    samples = np.asarray(trajectory, dtype=float)
    if samples.size == 0:
        return (track, 0) if not require_visible and can_place(track) else (None, 0)
    frame_idx = samples[:, 4].astype(int) - frame_start
    camera = samples[:, :3]
    forwards = np.column_stack((np.cos(samples[:, 3]), np.sin(samples[:, 3])))
    xyz = np.asarray([[*f.xy, floor + 1.10] for f in track])
    is_native = np.asarray([f.native_index is not None for f in track])
    first_join = int(np.count_nonzero(is_native))
    join_mask = (np.arange(len(track)) < first_join + round(1.7 * fps)) & np.asarray(
        [f.phase in VISIBLE_JOIN_PHASES for f in track]
    )
    step = max(1, round(fps / 12))
    candidates = []
    for delay in range(0, latest + 1, step):
        indexes = frame_idx - delay
        active = (indexes >= 0) & (indexes <= moving[-1])
        indices = np.flatnonzero(active)
        actor_indices = indexes[active]
        if not len(indices):
            continue
        delta = xyz[actor_indices] - camera[indices]
        distances = np.linalg.norm(delta, axis=1)
        centered = (delta[:, :2] * forwards[indices]).sum(axis=1) / np.maximum(distances, 1e-8)
        visible = (centered >= .55) & (distances >= 1.0) & (distances <= 7.5)
        selected = indices[visible]
        native = is_native[indexes[selected]]
        join = join_mask[indexes[selected]] & ~native
        score = 4 * min(native.sum(), join.sum()) + 2 * join.sum() + len(selected)
        candidates.append((int(score), delay, selected))

    def pad(delay):
        return [replace(track[0], phase="pre_emote", native_index=None)] * delay + track[:len(track)-delay]

    ranked = sorted(candidates, key=lambda x: (-x[0], x[1]))
    best = None
    # Keep LOS and full trajectory/actor checks bounded when scaling to long
    # tours. A zero-delay fallback retains the native sequence on empty views.
    for _, delay, selected in ranked[:16]:
        clear = [i for i in selected if line_of_sight(camera[i], xyz[frame_idx[i] - delay])]
        idx = frame_idx[clear] - delay
        native = np.count_nonzero(is_native[idx])
        join = np.count_nonzero(join_mask[idx] & ~is_native[idx])
        # This is only a permissive prefilter for the showcase. The evaluated
        # camera and the final clip must still pass their stricter visibility
        # and collision checks before publication.
        if require_visible and min(native, join) * step < 4:
            continue
        score = 4 * min(native, join) + 2 * join + len(idx)
        if best is not None and best[0] >= score:
            continue
        padded = pad(delay)
        if can_place(padded):
            best = (score, padded, delay)
    if best is not None:
        return best[1:]
    return (track, 0) if not require_visible and can_place(track) else (None, 0)
