"""Accepted Infinigen RRT goal anchors and house-tour phase timing."""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
from pathlib import Path

import numpy as np


RRT_REVISION = "53033dd55c7191cbc436be6ffbb63c026935a509"
SEGMENTS_FORMAT = "lbmca_house_tour_camera_segments_v1"
SEGMENTS_NAME = "camera_segments.json"


@contextmanager
def capture_fixed_goal_path(rrt):
    """Instrument the pinned `_goals_path`, without replacing its planning.

    At 53033dd, `_goals_path` appends one `rrt_path` leg (start excluded,
    goal included) per goal after the first. Its result is passed unmodified
    to `camera_follow_path`. Record the append indices, not nearest points:
    another leg can pass through the same coordinate, even the same doorway.
    Only the caller knows which attempted camera passes `_trajectory_accepted`.
    """
    captured = {}
    goals_path = rrt._goals_path
    rrt_path = rrt.rrt_path

    def trace_goal_path(rng, colliders, bbox, goals, clearance, point_pred, step_range, max_rrt_iter):
        anchors = [0]
        captured.clear()

        def trace_leg(*args, **kwargs):
            leg = rrt_path(*args, **kwargs)
            if not leg:
                raise ValueError("Pinned RRT returned an empty goal leg")
            anchors.append(anchors[-1] + len(leg))
            return leg

        rrt.rrt_path = trace_leg
        try:
            path = goals_path(
                rng, colliders, bbox, goals, clearance, point_pred, step_range, max_rrt_iter
            )
        finally:
            rrt.rrt_path = rrt_path
        points = np.asarray(path, dtype=float)
        if (len(anchors) != len(goals) or anchors[-1] != len(points) - 1
                or not np.allclose(points[anchors], goals, atol=1e-8, rtol=0)):
            raise ValueError("Pinned RRT goal-to-path contract changed")
        captured.update(path_xyz=points.tolist(), goal_path_indices=anchors)
        return path

    rrt._goals_path = trace_goal_path
    try:
        yield captured
    finally:
        rrt._goals_path = goals_path


def location_keyframes(camera):
    """Read the actual stored linear Blender location keys, including subframes."""
    action = camera.animation_data.action
    curves = {fc.array_index: fc for fc in action.fcurves if fc.data_path == "location"}
    if set(curves) != {0, 1, 2} or camera.parent or camera.constraints:
        raise ValueError("Expected the pinned, unparented RRT camera location animation")
    streams = []
    for axis in range(3):
        fc = curves[axis]
        if fc.modifiers or any(kp.interpolation != "LINEAR" for kp in fc.keyframe_points):
            raise ValueError("Expected unmodified linear location keys")
        streams.append(np.array([tuple(kp.co) for kp in fc.keyframe_points]))
    frames = streams[0][:, 0]
    if any(not np.array_equal(stream[:, 0], frames) for stream in streams[1:]):
        raise ValueError("Location keyframe axes have different timestamps")
    return frames, np.column_stack([stream[:, 1] for stream in streams])


def timed_trace(camera, captured, frame_end):
    """Match the accepted path one-to-one against Blender's actual keyframes."""
    frames, xyz = location_keyframes(camera)
    points = np.asarray(captured["path_xyz"])
    if (frames.shape != (len(points),) or frames[0] != 1 or frames[-1] != frame_end
            or not np.all(np.diff(frames) > 0) or not np.array_equal(xyz, points.astype(np.float32))):
        raise ValueError("Accepted RRT path does not map one-to-one to stored Blender keys")
    return {**captured, "path_keyframes": frames.tolist(), "planner_revision": RRT_REVISION}


def verify_baked_location(camera, trace, frame_end):
    """Reject changed timing/path rather than estimating replacement boundaries."""
    actual = timed_trace(camera, trace, frame_end)
    if actual["path_keyframes"] != trace["path_keyframes"]:
        raise ValueError("RRT location timing changed in the final camera bake")


def _trace_arrays(trace, goals, frame_count):
    if trace["planner_revision"] != RRT_REVISION:
        raise ValueError("Unknown RRT trace revision")
    keyframes = np.asarray(trace["path_keyframes"], dtype=float)
    xyz = np.asarray(trace["path_xyz"], dtype=float)
    indices = np.asarray(trace["goal_path_indices"])
    if (keyframes.ndim != 1 or keyframes.size < 2 or xyz.shape != (len(keyframes), 3)
            or not np.isfinite(xyz).all() or not np.all(np.diff(keyframes) > 0)
            or keyframes[0] != 1 or keyframes[-1] != frame_count
            or indices.shape != (len(goals),) or indices.size < 2 or indices.dtype.kind not in "iu"
            or indices[0] != 0 or indices[-1] != len(xyz) - 1 or not np.all(np.diff(indices) > 0)):
        raise ValueError("Invalid accepted RRT path and goal indices")
    if not np.allclose(xyz[indices], [goal["end_xyz"] for goal in goals], atol=1e-8, rtol=0):
        raise ValueError("Accepted RRT anchors disagree with their goal records")
    return keyframes, xyz, indices


def build_camera_phases(trace, goals, visits, *, frame_count, fps):
    """Partition actual samples by legs, then collapse contiguous legs into phases.

    A sample exactly on a shared goal key still belongs to the incoming leg:
    it has not moved toward the next goal yet. The outgoing leg's first
    possible sample is floor(shared key time) + 1. Frame 1 belongs to the
    first leg. A point-only visit has an anchor but no orbit edge or phase.
    """
    keyframes, _, indices = _trace_arrays(trace, goals, frame_count)
    visit_records = {}

    def anchor(i):
        idx = int(indices[i])
        return {"goal_index": i, "path_index": idx, "keyframe": float(keyframes[idx])}

    for visit in visits:
        vid = visit["visit_id"]
        start, end = visit["goal_start"], visit["goal_end"]
        if (vid in visit_records or visit["status"] not in {"full", "partial", "point_fallback"}
                or not 0 <= start <= end < len(goals)
                or (start == end) != (visit["status"] == "point_fallback")
                or any(goal["kind"] != "orbit" or goal["visit_id"] != vid
                       or goal["room_id"] != visit["room_id"] for goal in goals[start:end + 1])):
            raise ValueError(f"Invalid visit {vid}")
        visit_records[vid] = {
            "visit_id": vid, "room_id": visit["room_id"], "status": visit["status"],
            "fallback": visit["fallback"], "waypoint_coverage_deg": visit["coverage_deg"],
            "start_anchor": anchor(start), "end_anchor": anchor(end),
            "orbit_phase_id": None,
        }
    if (not visit_records or visits[0]["goal_start"] != 0 or visits[-1]["goal_end"] != len(goals) - 1
            or any(a["goal_end"] >= b["goal_start"] for a, b in zip(visits, visits[1:]))):
        raise ValueError("Invalid ordered visit ranges")

    intervals = []
    for i, visit in enumerate(visits):
        start, end = visit["goal_start"], visit["goal_end"]
        if start < end:
            intervals.append((start, end, {
                "kind": "orbit", "visit_id": visit["visit_id"], "room_id": visit["room_id"],
                "status": visit["status"], "fallback": visit["fallback"],
                "waypoint_coverage_deg": visit["coverage_deg"],
            }))
        if i + 1 == len(visits):
            continue
        nxt = visits[i + 1]
        rooms = [visit["room_id"]]
        doorways = []
        dest = nxt["goal_start"]
        for j in range(end + 1, dest):
            goal = goals[j]
            if (goal["kind"] != "doorway" or goal["from_room"] != rooms[-1]
                    or not goal["doorway_id"]):
                raise ValueError("Transit goals do not describe an ordered doorway route")
            rooms.append(goal["to_room"])
            doorways.append({
                "doorway_id": goal["doorway_id"], "from_room": goal["from_room"],
                "to_room": goal["to_room"], "accepted_doorway_anchor": anchor(j),
            })
        if rooms[-1] != nxt["room_id"]:
            raise ValueError("Transit route does not reach the next visit's room")
        intervals.append((end, dest, {
            "kind": "transit", "from_visit_id": visit["visit_id"], "to_visit_id": nxt["visit_id"],
            "room_ids": rooms, "doorway_hops": doorways,
        }))

    segments = []
    for i, (start, end, phase) in enumerate(intervals):
        start_anchor, end_anchor = anchor(start), anchor(end)
        phase_id = f"phase-{i:03d}"
        lo = math.floor(start_anchor["keyframe"]) + 1 if i else 1
        hi = math.floor(end_anchor["keyframe"]) + 1
        if lo >= hi:
            raise ValueError(f"Frame budget cannot represent {phase_id} ({phase['kind']})")
        phase.update(
            phase_id=phase_id, start_frame=lo, stop_frame=hi,
            start_anchor=start_anchor, end_anchor=end_anchor,
        )
        if phase["kind"] == "orbit":
            phase["orbit_end_frame_inclusive"] = hi - 1
            visit_records[phase["visit_id"]]["orbit_phase_id"] = phase_id
        segments.append(phase)
    payload = {
        "format": SEGMENTS_FORMAT,
        "frame_count": frame_count, "fps": fps, "planner_revision": RRT_REVISION,
        "timing_source": "accepted_rrt_location_keyframes_preserved_in_final_bake",
        "visits": list(visit_records.values()),
        "segments": segments,
    }
    validate_camera_segments(payload)
    return payload


def validate_camera_segments(payload, *, frame_count=None, fps=None):
    """Ensure publication/slicing sees one exhaustive, non-overlapping timeline."""
    count = payload.get("frame_count")
    rate = payload.get("fps")
    if (payload.get("format") != SEGMENTS_FORMAT or type(count) is not int or count < 2
            or type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0
            or (frame_count is not None and count != frame_count)
            or (fps is not None and not math.isclose(rate, fps, abs_tol=1e-6, rel_tol=0))):
        raise ValueError("Invalid camera segment format, frame count, or FPS")
    first = 1
    for i, phase in enumerate(payload["segments"]):
        lo, hi = phase["start_frame"], phase["stop_frame"]
        kind = phase["kind"]
        if (type(lo) is not int or type(hi) is not int or not first == lo < hi <= count + 1
                or phase["phase_id"] != f"phase-{i:03d}" or kind not in {"orbit", "transit"}
                or (kind == "orbit" and phase.get("orbit_end_frame_inclusive") != hi - 1)):
            raise ValueError(f"Invalid camera segment at index {i}")
        first = hi
    if first != count + 1:
        raise ValueError("Camera segments do not cover the full timeline")
    return payload


def load_camera_segments(path, *, frame_count=None, fps=None):
    return validate_camera_segments(json.loads(Path(path).read_text()), frame_count=frame_count, fps=fps)


def verify_rendered_camera_positions(layout, poses):
    """Audit the selected RGB sidecars against the accepted path used for phases."""
    trace = layout["accepted_camera_rrt"]
    keyframes, xyz, _ = _trace_arrays(trace, layout["camera_goals"], len(poses))
    frames = np.arange(1, len(poses) + 1)
    expected = np.column_stack([np.interp(frames, keyframes, axis) for axis in xyz.T])
    # Blender stores/evaluates location keys as float32. Allow the rounding
    # error of evaluation, not reorientation, retiming or path replacement.
    if not np.allclose(poses[:, :3, 3], expected, atol=1e-5, rtol=2e-7):
        raise ValueError("RGB render camera positions disagree with the accepted RRT phase timing")


def exact_look_progress(trace, goals, frame_count):
    """Look targets use distances along the accepted path, never goal chords."""
    keyframes, xyz, indices = _trace_arrays(trace, goals, frame_count)
    arclength = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
    look_edges = []
    for i, (left, right) in enumerate(zip(goals, goals[1:])):
        # The edge arriving at the first orbit waypoint is still transit.
        orbit = (left["kind"] == right["kind"] == "orbit"
                 and left["visit_id"] == right["visit_id"])
        target = right["look_at"] if orbit or right["kind"] == "doorway" else right["end_xyz"]
        look_edges.append({
            "kind": "orbit" if orbit else "transit", "look_at": target,
            "path_start_m": float(arclength[indices[i]]),
            "path_end_m": float(arclength[indices[i + 1]]),
        })
    progress = np.interp(np.arange(1, frame_count + 1), keyframes, arclength)
    return look_edges, progress
