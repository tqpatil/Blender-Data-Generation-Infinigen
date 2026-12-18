"""Evaluated FBX fixture. Run with Blender 4.2's bpy and the local Mixamo pool:

    python -m unittest discover -s tests -p test_blender_actor_transitions.py
"""

import importlib.util
import math
import os
import unittest
from pathlib import Path

import numpy as np

from lbmca.synth.actor_transitions import MotionRejected, rotate, translating_track, walker_track


POOL = Path(os.environ.get(
    "LBMCA_MIXAMO_FIXTURE_DIR",
    Path(__file__).resolve().parents[1] / "models" / "mixamo" / "realistic",
))
SKIN = POOL / "Remy.fbx"
STRUT = POOL / "loco_root" / "Male Strut Walk.fbx"
EMOTE = POOL / "loco_root" / "Male Walking And Opening A Door Inwards.fbx"
TURN = POOL / "emotes" / "Turning 90 Degrees Left.fbx"
FPS = 24
START = 13


@unittest.skipUnless(importlib.util.find_spec("bpy"), "requires Blender's bpy")
@unittest.skipUnless(all(p.is_file() for p in (SKIN, STRUT, EMOTE, TURN)), "requires local Mixamo FBX fixture")
class BlenderActorTransitionsTest(unittest.TestCase):
    def setUp(self):
        import bpy

        from lbmca.synth.blender_actor_transitions import sample_clip
        from lbmca.synth.mixamo_actor import import_mixamo_actor

        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = FPS
        self.arm, self.meshes, self.scale, _ = import_mixamo_actor(SKIN, STRUT)
        self.walk = sample_clip(self.arm, STRUT, self.scale, FPS, role="walker")
        self.assertEqual(bpy.context.scene.render.fps / bpy.context.scene.render.fps_base, FPS)

    def _bake_and_scrub(self, track, *, name, emote=None, transition=None):
        import bpy

        from lbmca.synth.blender_actor_transitions import bake_motion
        from lbmca.synth.mixamo_actor import mesh_world_pts

        root, meta = bake_motion(
            self.arm, self.meshes, track, root_name=name, floor=0, fps=FPS,
            walk=self.walk, emote=emote, transition=transition, frame_start=START,
        )
        qa = meta["motion_qa"]
        self.assertGreater(qa["stance_drift_samples"], 35)
        self.assertLessEqual(qa["stance_drift_p95_m"], 0.020)
        self.assertLess(qa["max_hips_step_m"], 0.135)
        self.assertEqual(meta["phases"][0]["start_frame"], START)
        self.assertEqual(meta["phases"][-1]["stop_frame"], START + len(track))
        minima = []
        right_ankle = []
        scene = bpy.context.scene
        for i, wanted in enumerate(track):
            scene.frame_set(i + START)
            arr = mesh_world_pts(self.meshes)
            self.assertGreater(float(np.ptp(arr[:, 2])), 1.0)
            minima.append(float(arr[:, 2].min()))
            np.testing.assert_allclose(root.matrix_world.translation[:2], wanted.xy, atol=1e-5)
            foot = next(b for b in self.arm.pose.bones if b.name.endswith("RightFoot"))
            right_ankle.append((self.arm.matrix_world @ foot.head).z)
        self.assertGreaterEqual(min(minima), -0.02, f"minimum evaluated skin Z={min(minima):.4f}")
        return meta, right_ankle

    def test_walking_right_angle_and_reversal(self):
        from lbmca.synth.blender_actor_transitions import sample_clip

        turn = sample_clip(self.arm, TURN, self.scale, FPS, role="transition")
        # Left 90° turn from +X to +Y, then 180° backtrack.
        track = walker_track([(0, 0), (1.45, 0), (1.45, 1.3), (1.45, 0)],
                             n_frames=270, fps=FPS, speed=0.65)
        meta, ankle = self._bake_and_scrub(track, name="fixture_walker", transition=turn)
        self.assertGreater(meta["transition_clip"]["used_frames"], 0)
        turns = [p for p in meta["phases"] if p["phase"] == "step_turn"]
        self.assertEqual(len(turns), 2)
        for phase in turns:
            samples = ankle[phase["start_frame"] - START:phase["stop_frame"] - START]
            self.assertGreater(max(samples) - min(samples), 0.045)
        self.assertGreater(ankle[-1], 0.02)

    def test_evaluated_geometry_rejects_camera_actor_and_wall_overlap(self):
        import bpy
        from mathutils.bvhtree import BVHTree

        from lbmca.synth.blender_actor_transitions import bake_motion
        from lbmca.synth.blender_inject_mixamos_house_tour import _validate_final_actor

        track = walker_track([(0, 0), (1.4, 0)], n_frames=66, fps=FPS, speed=0.65)
        root, _ = bake_motion(
            self.arm, self.meshes, track, root_name="fixture_blocked", floor=0, fps=FPS,
            walk=self.walk, frame_start=START,
        )
        args = dict(root=root, arm=self.arm, meshes=self.meshes, floor_z=0, radius=0.58,
                    role="walker", n_frames=len(track), prior_actors=[], clearance_ok=None,
                    floor_hit_ok=lambda x, y, z: 0.0, min_wall_clearance_fn=lambda x, y, z: 2.0,
                    obstacle_bvh=None, frame_start=START, motion_track=track)
        wall = BVHTree.FromPolygons(
            [(0.8, -1, 0), (0.8, 1, 0), (0.8, 1, 2), (0.8, -1, 2)], [(0, 1, 2, 3)]
        )
        bad_wall = _validate_final_actor(**(args | {"obstacle_bvh": wall}))
        self.assertFalse(bad_wall["ok"])
        self.assertIn(bad_wall["error"], {"body_core_obstacle_overlap", "animated_bounds_obstacle_overlap"})
        bad_actor = _validate_final_actor(**(args | {"prior_actors": [
            {"xy": [f.xy for f in track], "radius": 0.58}
        ]}))
        self.assertEqual(bad_actor["error"], "actor_overlap")
        self.assertEqual(bad_actor["error_frame"], START)
        bpy.ops.object.camera_add(location=(0, 0, 1.4))
        bpy.context.scene.camera = bpy.context.object
        self.assertEqual(_validate_final_actor(**args)["error"], "camera_actor_collision")

    def _emote(self, intent):
        from lbmca.synth.blender_actor_transitions import sample_clip

        emote = sample_clip(self.arm, EMOTE, self.scale, FPS, role="translating_emote")
        end = emote.root[-1, :2]
        onward = (float(end[0]), float(end[1] - 1.1))
        args = dict(home=(0, 0), yaw=0, destination=onward, intent=intent, n_frames=350,
                    fps=FPS, speed=0.65, native_headings=emote.heading)
        track = translating_track(emote.root[:, :2], **args)
        meta, _ = self._bake_and_scrub(track, name=f"fixture_{intent}", emote=emote)
        self.assertEqual(meta["phases"][0]["phase"], "translating_emote")
        self.assertEqual(meta["phases"][0]["stop_frame"] - START, len(emote.root))
        np.testing.assert_allclose(track[-1].xy, (0, 0) if intent == "return" else onward)
        with self.assertRaisesRegex(MotionRejected, "route_blocked"):
            translating_track(emote.root[:, :2], **args, clear=lambda _f, x, y: abs(y) < 0.25)
        args["n_frames"] = len(emote.root) + 1
        with self.assertRaisesRegex(MotionRejected, "frame_budget"):
            translating_track(emote.root[:, :2], **args)
        args["native_headings"] = None
        with self.assertRaisesRegex(MotionRejected, "too_short"):
            translating_track(emote.root[:4, :2], **args)

    def test_emote_returns_to_start(self):
        self._emote("return")

    def test_emote_continues_to_new_location(self):
        self._emote("onward")

    def test_return_turn_keeps_contact_at_a_rotated_house_placement(self):
        from lbmca.synth.blender_actor_transitions import sample_clip

        emote = sample_clip(self.arm, EMOTE, self.scale, FPS, role="translating_emote")
        home, yaw = (4.2, -2.7), math.radians(117)
        relative_end = rotate(emote.root[-1, :2] - emote.root[0, :2], yaw)
        track = translating_track(emote.root[:, :2], home=home, yaw=yaw, destination=home,
                                  intent="return", n_frames=350, fps=FPS, speed=.72,
                                  native_headings=emote.heading)
        np.testing.assert_allclose(track[len(emote.root) - 1].xy, np.asarray(home) + relative_end)
        np.testing.assert_allclose(track[-1].xy, home)
        meta, _ = self._bake_and_scrub(track, name="fixture_rotated_return", emote=emote)
        turn = next(p for p in meta["phases"] if p["phase"] == "step_turn")
        self.assertGreater(abs(turn["turn_deg"]), 160)
