"""Time a translating emote so its join can be seen during the actual tour."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np


VISIBLE_JOIN_PHASES = frozenset(("step_turn", "walk", "curve", "accelerate", "brake"))


def visible_translation(counts):
    """Require visibility of both the source emote and its locomotion join."""
    return (counts.get("translating_emote", 0) >= 8
            and sum(counts.get(phase, 0) for phase in VISIBLE_JOIN_PHASES) >= 8)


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
