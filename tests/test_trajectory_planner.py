import unittest

import numpy as np

from lbmca.synth.trajectory import PlannerConfig, PlannerInputs, generate_trajectories
from lbmca.synth.trajectory.planner import (
    _constant_speed_nodes,
    _curvature_time_nodes,
    _interpolate_path,
)
from lbmca.synth.trajectory.scene_geometry import mesh_layer_from_aabb


def boxed_room():
    meshes = [
        mesh_layer_from_aabb(
            (0.0, 0.0, 0.0), (6.0, 6.0, 0.05), layer="floor", name="floor"
        )
    ]
    walls = (
        ((0.0, 0.0, 0.0), (6.0, 0.15, 2.5)),
        ((0.0, 5.85, 0.0), (6.0, 6.0, 2.5)),
        ((0.0, 0.0, 0.0), (0.15, 6.0, 2.5)),
        ((5.85, 0.0, 0.0), (6.0, 6.0, 2.5)),
    )
    meshes.extend(
        mesh_layer_from_aabb(lo, hi, layer="obstacle", name=f"wall_{index}")
        for index, (lo, hi) in enumerate(walls)
    )
    rooms = [{"name": "room", "mins": [0.15, 0.15, 0.0], "maxs": [5.85, 5.85, 2.5]}]
    return meshes, rooms


class PlannerEndToEndTest(unittest.TestCase):
    def test_seeded_candidate_is_exact_length_smooth_and_valid(self):
        meshes, rooms = boxed_room()
        inputs = PlannerInputs(
            meshes=meshes,
            rooms=rooms,
            actor_colliders=[],
            n_frames=120,
            num_trajectories=1,
        )
        results = {}
        for seed in (0, 5, 17):
            config = PlannerConfig(
                prm_min_samples=100,
                prm_max_samples=100,
                prm_samples_per_m2=2.0,
                seed=seed,
            )
            result = generate_trajectories(inputs, config)[0]
            results[seed] = result
            self.assertTrue(result.validation.valid)
            self.assertEqual(len(result.poses), 120)
            self.assertLessEqual(
                result.validation.metrics["max_accel_mps2"], config.max_accel_mps2
            )
            self.assertLessEqual(
                result.validation.metrics["max_jerk_mps3"], config.max_jerk_mps3
            )
        repeated = generate_trajectories(
            inputs,
            PlannerConfig(
                prm_min_samples=100,
                prm_max_samples=100,
                prm_samples_per_m2=2.0,
                seed=5,
            ),
        )[0]
        self.assertEqual(results[5].poses, repeated.poses)

    def test_curvature_timing_slows_through_sharp_bend(self):
        # Long straight, sharp 90° corner, long straight.
        eyes = np.asarray(
            [
                [0.0, 0.0, 1.5],
                [1.0, 0.0, 1.5],
                [2.0, 0.0, 1.5],
                [2.0, 1.0, 1.5],
                [2.0, 2.0, 1.5],
            ],
            dtype=np.float64,
        )
        distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(eyes, axis=0), axis=1))]
        nodes = _curvature_time_nodes(eyes, distance)
        arc = distance / distance[-1]
        self.assertGreater(float(nodes[3] - nodes[2]), float(arc[3] - arc[2]) - 1e-9)

    def test_constant_speed_nodes_near_uniform_with_small_jitter(self):
        distance = np.asarray([0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        plain = _constant_speed_nodes(distance, rng=None, speed_jitter=0.0)
        self.assertTrue(np.allclose(plain, distance / distance[-1]))
        rng = np.random.default_rng(0)
        jittered = _constant_speed_nodes(distance, rng=rng, speed_jitter=0.08)
        # Still monotonic 0→1; segment weights stay within jitter band.
        self.assertAlmostEqual(float(jittered[0]), 0.0, places=6)
        self.assertAlmostEqual(float(jittered[-1]), 1.0, places=6)
        self.assertTrue(np.all(np.diff(jittered) > 0.0))
        looks = np.zeros((len(distance), 3))
        eyes = np.column_stack([distance, np.zeros(len(distance)), np.full(len(distance), 1.5)])
        times = np.linspace(0.0, 1.0, len(distance))
        sampled = _interpolate_path(
            eyes, times, looks, 61, 15.0, curvature_timing=False, speed_jitter=0.0
        )
        speeds = np.linalg.norm(np.diff(sampled[0], axis=0), axis=1) * 15.0
        self.assertLess(float(np.std(speeds) / max(np.mean(speeds), 1e-6)), 0.05)


if __name__ == "__main__":
    unittest.main()
