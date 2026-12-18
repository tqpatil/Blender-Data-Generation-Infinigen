"""Unit tests for Mixamo walker facing vs travel direction."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import numpy as np

from lbmca.synth.blender_inject_mixamos_house_tour import (
    _bake_wander_track,
    facing_offset_for_loco_clip,
)
from lbmca.synth.actor_transitions import (
    MotionRejected,
    phase_ranges,
    plan_feet,
    translating_track,
    walker_track,
)
from lbmca.synth.mixamo_actor import face_yaw_from_tangent


def _angle_diff(a: float, b: float) -> float:
    return abs((float(a) - float(b) + math.pi) % (2.0 * math.pi) - math.pi)


class FaceYawFromTangentTest(unittest.TestCase):
    def test_cardinals_mesh_forward(self):
        cases = [
            ((1.0, 0.0), math.pi / 2),  # +X
            ((0.0, 1.0), math.pi),  # +Y
            ((-1.0, 0.0), -math.pi / 2),  # -X
            ((0.0, -1.0), 0.0),  # -Y
        ]
        for tang, expected in cases:
            got = face_yaw_from_tangent(tang)
            self.assertLess(
                _angle_diff(got, expected),
                1e-6,
                msg=f"tang={tang} got={got} expected={expected}",
            )
            # R_z(yaw) @ (0,-1) == normalize(tang)
            fx, fy = math.sin(got), -math.cos(got)
            n = math.hypot(*tang)
            self.assertAlmostEqual(fx, tang[0] / n, places=6)
            self.assertAlmostEqual(fy, tang[1] / n, places=6)


class FacingOffsetClipTest(unittest.TestCase):
    def test_forward_zero(self):
        self.assertEqual(facing_offset_for_loco_clip("Walking.fbx"), 0.0)
        self.assertEqual(facing_offset_for_loco_clip("Walking With A Swagger.fbx"), 0.0)

    def test_backwards_pi(self):
        self.assertAlmostEqual(
            facing_offset_for_loco_clip("Walking Backwards.fbx"), math.pi
        )
        self.assertAlmostEqual(
            facing_offset_for_loco_clip("Walk_Backward.fbx"), math.pi
        )

    def test_strafe_signs(self):
        self.assertAlmostEqual(
            facing_offset_for_loco_clip("Left Strafe.fbx"), 0.5 * math.pi
        )
        self.assertAlmostEqual(
            facing_offset_for_loco_clip("Walking Strafe To The Right.fbx"),
            -0.5 * math.pi,
        )


class BakeWanderFacingTest(unittest.TestCase):
    def test_right_angle_and_reversal_take_real_steps(self):
        track = walker_track([(0, 0), (1.3, 0), (1.3, 1.3), (1.3, 0)],
                             n_frames=270, fps=24, speed=0.72)
        feet = plan_feet(track, 24, ((0.11, 0, 0.09), (-0.11, 0, 0.09)))
        turns = [r for r in phase_ranges(track) if r["phase"] == "step_turn"]
        self.assertEqual(len(turns), 2)
        for turn, degrees in zip(turns, [90, 180]):
            a, b = turn["start_frame"], turn["stop_frame"]
            self.assertEqual(track[a - 1].phase, "brake")
            self.assertEqual(track[b].phase, "accelerate")
            self.assertAlmostEqual(math.degrees(_angle_diff(track[a - 1].yaw, track[b].yaw)), degrees)
            self.assertTrue(all(any(foot.stance for foot in pair) for pair in feet[a:b]))
            for side in range(2):
                self.assertGreater(max(row[side].xyz[2] for row in feet[a:b]), 0.13)
        self.assertLess(max(abs(a.yaw - b.yaw) for a, b in zip(track, track[1:])), math.radians(6.5))
        for prev, curr in zip(feet, feet[1:]):
            for a, b in zip(prev, curr):
                if a.stance and b.stance:
                    self.assertEqual(a.xyz, b.xyz)

    def test_shallow_turn_cuts_corner_only_if_clear(self):
        points = [(0, 0), (1.6, 0), (2.7, 0.9)]
        track = walker_track(points, n_frames=154, fps=24, speed=0.72)
        curve = [p for p in track if p.phase == "curve"]
        self.assertTrue(curve)
        x, y = curve[len(curve) // 2].xy
        detour = walker_track(points, n_frames=154, fps=24, speed=0.72,
                              clear=lambda i, a, b: math.dist((x, y), (a, b)) >= 0.045)
        self.assertIn("step_turn", {p.phase for p in detour})
        with self.assertRaisesRegex(MotionRejected, "route_blocked"):
            walker_track(points, n_frames=154, fps=24, speed=0.72,
                         clear=lambda i, a, b: a < 0.7)

    def test_backwards_offset_faces_opposite_velocity(self):
        legs = [(0.0, 0.0, 2.0, 0.0, 2.0)]  # travel +X
        xs, ys, yaws, n_move = _bake_wander_track(
            legs,
            n_out=24,
            walk_speed=1.0,
            fps=24.0,
            facing_offset_rad=math.pi,
        )
        self.assertGreater(n_move, 5)
        for i in range(1, n_move):
            dx = xs[i] - xs[i - 1]
            dy = ys[i] - ys[i - 1]
            if math.hypot(dx, dy) < 1e-6:
                continue
            # Facing should be opposite +X → -X ≈ -π/2
            desired = face_yaw_from_tangent((dx, dy)) + math.pi
            desired = (desired + math.pi) % (2.0 * math.pi) - math.pi
            self.assertLess(_angle_diff(yaws[i], desired), math.radians(1.0))
            self.assertLess(_angle_diff(yaws[i], -math.pi / 2), math.radians(2.0))

    def test_settle_does_not_spin_pose_after_move(self):
        track = walker_track([(0, 0), (1, 0)], n_frames=100, fps=24, speed=0.65)
        self.assertEqual(track[-1].phase, "settle")
        self.assertEqual(track[-1].yaw, track[-15].yaw)
        self.assertEqual(track[-1].xy, (1, 0))

    def test_translating_emote_preserves_root_and_intent(self):
        native = np.array([(0.03 * math.sin(t * math.pi) ** 2, -0.85 * t) for t in np.linspace(0, 1, 32)])
        home, onward = (0, 0), (0, -2.0)
        for intent, dest in (("return", home), ("onward", onward)):
            args = dict(home=home, yaw=0.0, destination=dest, intent=intent, n_frames=165,
                        fps=24, speed=0.65)
            track = translating_track(native, **args)
            np.testing.assert_allclose([f.xy for f in track[:len(native)]], native)
            self.assertEqual(track[-1].xy, dest)
            self.assertEqual(any(f.phase == "step_turn" for f in track), intent == "return")
            phases = phase_ranges(track, frame_start=7)
            self.assertEqual(phases[0]["start_frame"], 7)
            self.assertEqual(phases[-1]["stop_frame"], 172)
            args["n_frames"] = 38
            with self.assertRaisesRegex(MotionRejected, "frame_budget"):
                translating_track(native, **args)
            with self.assertRaisesRegex(MotionRejected, "too_short"):
                translating_track(native[:4], **args)


class CyclicWalkClipFilterTest(unittest.TestCase):
    def test_allows_backwards_and_strafe(self):
        from lbmca.synth.blender_inject_mixamos_house_tour import _is_cyclic_walk_clip

        self.assertTrue(_is_cyclic_walk_clip(Path("Walking Backwards.fbx")))
        self.assertTrue(_is_cyclic_walk_clip(Path("Left Strafe Walk.fbx")))
        self.assertTrue(_is_cyclic_walk_clip(Path("Walking With A Swagger.fbx")))
        self.assertFalse(_is_cyclic_walk_clip(Path("Running.fbx")))
        self.assertFalse(_is_cyclic_walk_clip(Path("Left Turn.fbx")))


if __name__ == "__main__":
    unittest.main()
