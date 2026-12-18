"""Root and contact planning for house-tour actors (no Blender dependency).

Tracks are sampled on the render clock. A route is rejected, not projected onto
an endpoint, when a mandatory phase cannot fit the time or clearance budget.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


class MotionRejected(ValueError):
    """A candidate clip/route cannot satisfy the motion constraints."""


@dataclass(frozen=True)
class RootFrame:
    xy: tuple[float, float]
    yaw: float
    phase: str
    native_index: int | None = None


@dataclass(frozen=True)
class FootFrame:
    xyz: tuple[float, float, float]
    yaw: float
    stance: bool


def rotate(xy, yaw):
    x, y = xy
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array((c * x - s * y, s * x + c * y))


def angle_near(yaw, reference):
    return reference + (yaw - reference + math.pi) % math.tau - math.pi


def _yaw(d):
    return math.atan2(float(d[0]), -float(d[1]))


def smooth(t):
    return t * t * (3 - 2 * t)


def phase_ranges(track, frame_start=0):
    out = []
    for i, f in enumerate(track, frame_start):
        if not out or out[-1]["phase"] != f.phase:
            out.append({"phase": f.phase, "start_frame": i, "stop_frame": i + 1})
        else:
            out[-1]["stop_frame"] = i + 1
    return out


class Route:
    def __init__(self, xy, yaw, fps, speed):
        self.frames = [RootFrame(tuple(xy), float(yaw), "start")]
        self.fps = float(fps)
        self.speed = float(speed)

    def append(self, xy, yaw, phase):
        self.frames.append(RootFrame(tuple(xy), angle_near(yaw, self.frames[-1].yaw), phase))

    def straight(self, end, yaw, *, start, stop):
        origin = np.asarray(self.frames[-1].xy)
        end = np.asarray(end)
        dist = float(np.linalg.norm(end - origin))
        if dist <= 1e-6:
            return
        # Integrate a trapezoid velocity profile to get a real brake/acceleration,
        # reducing peak velocity on short legs, without an endpoint correction.
        ramp_s = 0.36
        peak = min(self.speed, dist / (0.5 * ramp_s * (start + stop))) if start or stop else self.speed
        cruise_s = max(0.0, dist / peak - 0.5 * ramp_s * (start + stop))
        duration = cruise_s + ramp_s * (start + stop)
        count = max(1, math.ceil(duration * self.fps))
        for i in range(1, count + 1):
            t = i / count * duration
            if start and t <= ramp_s:
                meters = 0.5 * peak * t * t / ramp_s
                phase = "accelerate"
            elif stop and t >= duration - ramp_s:
                meters = dist - 0.5 * peak * (duration - t) ** 2 / ramp_s
                phase = "brake"
            else:
                meters = peak * (t - 0.5 * ramp_s * start)
                phase = "walk"
            self.append(origin + (end - origin) * (meters / dist), yaw, phase)

    def turn(self, yaw, *, direction=None):
        last = self.frames[-1]
        delta = angle_near(yaw, last.yaw) - last.yaw
        if abs(abs(delta) - math.pi) < 1e-7 and direction:
            delta = direction * abs(delta)
        if abs(delta) < math.radians(1):
            return
        # Keep each alternating touchdown within ~40 degrees. The center shifts
        # laterally so the supporting leg takes weight instead of a frozen spin.
        duration = max(0.52, abs(delta) / math.radians(92))
        count = math.ceil(duration * self.fps)
        side = direction if direction is not None else (1 if delta > 0 else -1)
        for i in range(1, count + 1):
            u = i / count
            heading = last.yaw + delta * smooth(u)
            bulge = rotate((side * 0.10 * math.sin(math.pi * u) ** 2, 0), heading)
            self.append(np.asarray(last.xy) + bulge, heading, "step_turn")

    def curve(self, vertex, end, facing_offset=0.0):
        start = np.asarray(self.frames[-1].xy)
        vertex, end = np.asarray(vertex), np.asarray(end)
        grid = np.linspace(0.0, 1.0, 33)

        def point(u):
            v = 1 - u
            return v * v * start + 2 * v * u * vertex + u * u * end

        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff([point(u) for u in grid], axis=0), axis=1))]
        sweep = abs(angle_near(_yaw(end - vertex), _yaw(vertex - start)) - _yaw(vertex - start))
        count = math.ceil(self.fps * max(0.30, arc[-1] / self.speed, sweep / math.radians(95)))
        for i in range(1, count + 1):
            u = float(np.interp(i / count * arc[-1], arc, grid))
            v = 1 - u
            self.append(point(u), _yaw(v * (vertex - start) + u * (end - vertex)) +
                        facing_offset, "curve")


def _check_clear(track, clear, *, offset=0):
    if clear is not None:
        for i, f in enumerate(track, offset):
            if not clear(i, *f.xy):
                raise MotionRejected(f"route_blocked_at_{i}_{f.phase}")


def _route(points, fps, speed, *, facing_offset=0.0, initial_yaw=None,
           use_curves=True, direction=None):
    points = np.asarray(points, dtype=float)
    vectors = np.diff(points, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    if len(lengths) == 0 or np.min(lengths) < 0.25:
        raise MotionRejected("route_leg_too_short")
    headings = [_yaw(d) + facing_offset for d in vectors]
    route = Route(points[0], headings[0] if initial_yaw is None else initial_yaw, fps, speed)
    if initial_yaw is not None:
        route.turn(headings[0], direction=direction)
    from_stop = True
    for i, heading in enumerate(headings):
        vertex = points[i + 1]
        last = i + 1 == len(headings)
        corner = 0.0 if last else abs(angle_near(headings[i + 1], heading) - heading)
        if use_curves and not last and math.radians(5) < corner <= math.radians(65):
            trim = min(0.56, 0.31 * lengths[i], 0.31 * lengths[i + 1])
            edge_in = vertex - vectors[i] * (trim / lengths[i])
            edge_out = vertex + vectors[i + 1] * (trim / lengths[i + 1])
            route.straight(edge_in, heading, start=from_stop, stop=False)
            route.curve(vertex, edge_out, facing_offset)
            from_stop = False
        else:
            stopped = last or corner > math.radians(1)
            route.straight(vertex, heading, start=from_stop, stop=stopped)
            if not last and stopped:
                route.turn(headings[i + 1], direction=direction)
            from_stop = stopped
    return route.frames


def walker_track(points, *, n_frames, fps, speed, clear=None, facing_offset=0.0):
    """Produce curved shallow corners and explicit stepped direction changes."""
    for curves, direction in ((True, 1), (False, 1), (False, -1)):
        track = _route(points, fps, speed, facing_offset=facing_offset, use_curves=curves,
                       direction=direction)
        track = track[:n_frames]
        if n_frames < 8:
            raise MotionRejected("walker_frame_budget")
        # A partial final turn would leave neither a completed turn nor a settle.
        if track[-1].phase == "step_turn":
            cut = len(track) - 1
            while track[cut].phase == "step_turn":
                cut -= 1
            track = track[:cut + 1]
        f = track[-1]
        track.extend([RootFrame(f.xy, f.yaw, "settle")] * (n_frames - len(track)))
        try:
            _check_clear(track, clear)
            return track
        except MotionRejected as exc:
            last_error = exc
    raise last_error


def translating_track(root_xy, *, home, yaw, destination, intent, n_frames, fps,
                      speed, clear=None, facing_offset=0.0, native_headings=None):
    """Native emote root → matched support → walked return/onward → settle."""
    if intent not in {"return", "onward"}:
        raise ValueError(f"unknown emote intent {intent!r}")
    root_xy = np.asarray(root_xy)
    if len(root_xy) < max(7, round(fps * 0.35)):
        raise MotionRejected("emote_too_short")
    home = np.asarray(home)
    endpoint = home + rotate(root_xy[-1] - root_xy[0], yaw)
    destination = np.asarray(home if intent == "return" else destination)
    if (np.linalg.norm(endpoint - home) < 0.36 or
            np.linalg.norm(destination - endpoint) < 0.32 or
            (intent == "onward" and np.linalg.norm(destination - home) < 0.85)):
        raise MotionRejected("emote_endpoint_too_close")
    if native_headings is None:
        native_headings = np.zeros(len(root_xy))
    native = [
        RootFrame(tuple(home + rotate(p - root_xy[0], yaw)), yaw + float(native_headings[i]),
                  "translating_emote", i)
        for i, p in enumerate(root_xy)
    ]
    _check_clear(native, clear)
    dh = max(1, min(3, len(native) - 1))
    exit_velocity = (np.asarray(native[-1].xy) - np.asarray(native[-1 - dh].xy)) * fps / dh
    exit_speed = float(np.linalg.norm(exit_velocity))
    brake = []
    if exit_speed >= 0.19:
        # If the clip ends in contact but has residual body velocity, brake
        # along its exiting trajectory before planning the next heading.
        braking = Route(endpoint, native[-1].yaw, fps, exit_speed)
        endpoint = endpoint + 0.18 * exit_velocity
        braking.straight(endpoint, native[-1].yaw, start=False, stop=True)
        brake = [RootFrame(f.xy, f.yaw, "emote_brake") for f in braking.frames[1:]]
    last_error = None
    for direction in (1, -1):
        route = _route([endpoint, destination], fps, speed, initial_yaw=native[-1].yaw,
                       direction=direction, facing_offset=facing_offset)
        track = native + brake + route[1:]
        # Reserve time for the final paired landing, not a held single-leg pose.
        settle_frames = max(4, round(0.46 * fps))
        if len(track) + settle_frames > n_frames:
            raise MotionRejected("emote_transition_frame_budget")
        track.extend([RootFrame(tuple(destination), track[-1].yaw, "settle")] *
                     (n_frames - len(track)))
        try:
            _check_clear(track, clear, offset=0)
            return track
        except MotionRejected as exc:
            last_error = exc
    raise last_error


def plan_feet(track, fps, offsets, *, initial=None, first_swing=0, clear=None):
    """Alternating steps with flat stance contacts and clearance-tested swings.

    offsets are (local lateral, local forward-axis, ankle height above floor).
    initial, when set, are measured ankle frames at the preceding native pose.
    """
    if not track:
        return []
    step_frames = max(5, round(0.29 * fps))

    def neutral(frame, foot):
        side, ahead, height = offsets[foot]
        xy = np.asarray(frame.xy) + rotate((side, ahead), frame.yaw)
        return FootFrame((float(xy[0]), float(xy[1]), height), frame.yaw, True)

    feet = list(initial) if initial is not None else [neutral(track[0], foot) for foot in range(2)]
    out = [tuple(feet)]
    last_active = max((i for i, f in enumerate(track) if f.phase != "settle"), default=0)
    # Allow one full pair of final steps; after that, keep the same stance.
    end = min(len(track) - 1, last_active + 2 * step_frames)
    swing = first_swing
    a = 0
    while a < end:
        b = min(a + step_frames, end)
        lookahead = min(last_active, b + step_frames // 2)
        goal = neutral(track[lookahead], swing)
        start = feet[swing]
        delta = np.asarray(goal.xyz) - start.xyz
        turn = angle_near(goal.yaw, start.yaw) - start.yaw
        travel = float(np.linalg.norm(delta[:2]))
        if travel > 0.76 or abs(turn) > math.radians(108):
            raise MotionRejected("step_outside_reach_or_turn_budget")
        height = min(0.13, 0.055 + 0.13 * travel + 0.025 * abs(turn))
        active = travel > 0.017 or abs(turn) > math.radians(5) or abs(delta[2]) > 0.014
        for i in range(a + 1, b + 1):
            u = (i - a) / (b - a)
            if active:
                t = smooth(u)
                xyz = np.asarray(start.xyz) + t * delta
                # Zero lift and zero lift velocity at toe-off/touchdown.
                xyz[2] += height * math.sin(math.pi * u) ** 2
                feet[swing] = FootFrame(tuple(xyz), start.yaw + turn * t, i == b)
            out.append(tuple(feet))
        swing = 1 - swing
        a = b
    out.extend([tuple(feet)] * (len(track) - len(out)))
    if clear is not None:
        for i, feet in enumerate(out):
            for f in feet:
                if not clear(i, f):
                    raise MotionRejected(f"foot_route_blocked_at_{i}")
    return out
