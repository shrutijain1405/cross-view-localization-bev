from types import SimpleNamespace
import unittest

import gtsam
import numpy as np
from pyquaternion import Quaternion
from roboteye.ground_robot import Frames
import torch

from aeromatch.eval.protocol import relative_motion, propagate_prior
from aeromatch.utils.local_odom import LocalOdomWrapper
from state_estimation.factor_graphs import SE2VOFactorGraph, SE3VOFactorGraph, BEVLocFactorGraph


def transform(position, rotation):
    pose = np.eye(4)
    pose[:3, :3] = rotation.rotation_matrix
    pose[:3, 3] = position
    return pose


def stored_pose(pose):
    q = Quaternion(matrix=pose[:3, :3]).normalised
    return np.r_[pose[:3, 3], q.elements[[1, 2, 3, 0]]]


def matrix_motion(previous, current):
    translation, rotation = relative_motion(stored_pose(previous), stored_pose(current))
    return transform(translation, rotation)


class MotionTests(unittest.TestCase):
    def test_translation_in_rotated_previous_axes(self):
        first = transform([2, 3, 0], Quaternion(axis=[0, 0, 1], degrees=90))
        second = transform([2, 4, 0], Quaternion(axis=[0, 0, 1], degrees=120))
        motion = matrix_motion(first, second)
        np.testing.assert_allclose(motion[:3, 3], [1, 0, 0], atol=1e-10)
        np.testing.assert_allclose(first @ motion, second, atol=1e-10)

    def test_noncommuting_rotations_and_common_frame_invariance(self):
        first = transform([2, -4, 1], Quaternion(axis=[1, 2, 3], angle=0.9))
        second = transform([3, -2, 4], Quaternion(axis=[-2, 3, 1], angle=-0.7))
        common = transform([50, -20, 10], Quaternion(axis=[2, 1, -1], angle=1.1))
        motion = matrix_motion(first, second)
        np.testing.assert_allclose(first @ motion, second, atol=1e-10)
        np.testing.assert_allclose(matrix_motion(common @ first, common @ second), motion, atol=1e-10)

    def test_agrees_with_actual_projection_transform(self):
        first = transform([2, -1, 0], Quaternion(axis=[1, 2, 3], angle=0.9))
        second = transform([3, 2, 1], Quaternion(axis=[2, -1, 1], angle=-0.5))
        frames, _ = LocalOdomWrapper(np.eye(3)).process(torch.tensor(np.stack([stored_pose(first), stored_pose(second)])))
        actual_projection = frames[-1].get_P(Frames.IMG_FRAME, Frames.WORLD_FRAME)[2]
        np.testing.assert_allclose(matrix_motion(first, second), actual_projection, atol=1e-10)

    def test_prior_uses_previous_heading_before_turn(self):
        position, yaw = propagate_prior([10, 20], np.pi / 2, [2, 0, 0], Quaternion(axis=[0, 0, 1], angle=np.pi / 2))
        np.testing.assert_allclose(position, [12, 20], atol=1e-10)
        self.assertAlmostEqual(yaw, -np.pi)

    def test_overlapping_references_reconstruct_turning_trajectory(self):
        poses = [transform([0.2*i, 0.015*i*i, 0], Quaternion(axis=[0, 0, 1], angle=0.08*i)) for i in range(24)]
        previous = poses[0]
        en, yaw = previous[:2, 3][::-1].copy(), 0.
        for index in [7, 9, 11, 13, 15, 17, 19, 21, 23]:
            translation, rotation = relative_motion(stored_pose(previous), stored_pose(poses[index]))
            en, yaw = propagate_prior(en, yaw, translation, rotation)
            np.testing.assert_allclose(en, poses[index][:2, 3][::-1], atol=1e-10)
            self.assertAlmostEqual(yaw, 0.08*index)
            previous = poses[index]

    def test_se2_initial_values_and_optimized_trajectory(self):
        pose = gtsam.Pose2(10, -5, 0.7)
        q = Quaternion(axis=[0, 0, 1], angle=-pose.theta())
        graph = SE2VOFactorGraph(np.array([pose.x(), pose.y()]), q.elements[[1, 2, 3, 0]])
        for distance, angle in [(2, 0.4), (1, -0.8), (3, 1.2)]:
            delta = gtsam.Pose2(distance, 0.3, angle)
            pose = pose.compose(delta)
            graph.process(SimpleNamespace(rob_pos=np.array([distance, 0.3, 0]), q=Quaternion(axis=[0, 0, 1], angle=angle)))
            initial = graph.values.atPose2(graph.latest_pose_key)
            np.testing.assert_allclose(initial.matrix(), pose.matrix(), atol=1e-10)
            np.testing.assert_allclose(graph.opt(), [pose.x(), pose.y(), pose.theta()], atol=1e-8)

    def test_se3_initial_values_and_optimized_trajectory(self):
        rotation = Quaternion(axis=[0, 0, 1], angle=0.4)
        q = rotation.inverse
        graph = SE3VOFactorGraph(np.array([10., -5.]), torch.tensor(q.elements[[1, 2, 3, 0]]))
        pose = gtsam.Pose3(gtsam.Rot3(rotation.rotation_matrix), np.array([10., -5., 0.]))
        for axis, angle in [([1, 0, 0], 0.3), ([0, 1, 0], -0.4), ([0, 0, 1], 0.7)]:
            q = Quaternion(axis=axis, angle=angle)
            translation = np.array([1., 0.3, -0.1])
            pose = pose.compose(gtsam.Pose3(gtsam.Rot3(q.rotation_matrix), translation))
            graph.process(SimpleNamespace(rob_pos=translation, q=q))
            initial = graph.values.atPose3(graph.latest_pose_key)
            np.testing.assert_allclose(initial.matrix(), pose.matrix(), atol=1e-10)
            graph.opt()
            np.testing.assert_allclose(graph.opt_values.atPose3(graph.latest_pose_key).matrix(), pose.matrix(), atol=1e-8)

    def test_quaternion_validation_and_normalization(self):
        first = stored_pose(np.eye(4))
        second = stored_pose(transform([1, 2, 3], Quaternion(axis=[1, 1, 0], angle=0.4)))
        expected = relative_motion(first, second)
        first[3:7] *= 3
        second[3:7] *= 2
        actual = relative_motion(first, second)
        np.testing.assert_allclose(actual[0], expected[0], atol=1e-10)
        np.testing.assert_allclose(actual[1].rotation_matrix, expected[1].rotation_matrix, atol=1e-10)
        for invalid in [np.zeros(7), np.zeros(6), np.full(7, np.nan), np.zeros((1, 7))]:
            with self.assertRaises(ValueError):
                relative_motion(invalid, second)


class CovarianceTests(unittest.TestCase):
    def setUp(self):
        from aeromatch.utils.uncertainty import registration_covariance, pose2_registration_covariance, registration_variance_limit
        self.covariance = registration_covariance
        self.pose_covariance = pose2_registration_covariance
        self.limit = registration_variance_limit

    def test_units_normalization_and_standard_deviations(self):
        probability = np.zeros((31, 31))
        for x, y in [(5, 11), (5, 19), (25, 11), (25, 19)]:
            probability[y, x] = 7
        covariance = self.covariance(probability, [15, 15], np.eye(2), 0.3)
        np.testing.assert_allclose(covariance, [[9, 0], [0, 1.44]], atol=1e-10)
        np.testing.assert_allclose(np.sqrt(np.diag(covariance)), [3, 1.2], atol=1e-10)
        np.testing.assert_allclose(self.covariance(probability, [15, 15], np.eye(2), 0.6), 4*covariance, atol=1e-10)

    def test_full_covariance_matches_transformed_point_moments(self):
        probability = np.zeros((9, 9))
        locations = np.array([[1, 2], [3, 4], [7, 5]])
        weights = np.array([0.2, 0.3, 0.5])
        probability[locations[:, 1], locations[:, 0]] = weights
        for angle in [0., 0.4, np.pi/2, -1.1]:
            rotation = Quaternion(axis=[0, 0, 1], angle=angle).rotation_matrix[:2, :2]
            points = np.stack([np.array([0.3, -0.3]) * (rotation @ (xy - [3, 4])) for xy in locations])
            expected = sum(w*np.outer(p, p) for w, p in zip(weights, points))
            actual = self.covariance(probability, [3, 4], rotation, 0.3)
            np.testing.assert_allclose(actual, expected, atol=1e-10)
            self.assertGreaterEqual(np.linalg.eigvalsh(actual).min(), -1e-10)

    def test_rotation_preserves_uncertainty(self):
        probability = np.zeros((31, 31))
        probability[15, 5] = probability[15, 25] = 0.4
        probability[11, 15] = probability[19, 15] = 0.1
        initial = self.covariance(probability, [15, 15], np.eye(2), 0.3)
        rotation = Quaternion(axis=[0, 0, 1], angle=np.pi/4).rotation_matrix[:2, :2]
        rotated = self.covariance(probability, [15, 15], rotation, 0.3)
        np.testing.assert_allclose(np.linalg.eigvalsh(rotated), np.linalg.eigvalsh(initial), atol=1e-10)
        self.assertAlmostEqual(np.trace(rotated), np.trace(initial))

    def test_gate_preserves_unrotated_legacy_acceptance(self):
        scale = 0.3
        for pixel_variance in [0, 100, 3333, 3334, 10000]:
            self.assertEqual(pixel_variance*scale < 1000, pixel_variance*scale**2 < self.limit(scale))
        self.assertAlmostEqual(self.limit(scale), 300)

    def test_gtsam_covariance_and_world_frame_error(self):
        covariance_en = np.array([[9., 2.], [2., 4.]])
        offset_en = np.array([0.8, -0.6])
        expected_error = 0.5*offset_en @ np.linalg.inv(covariance_en) @ offset_en
        for yaw in [0., 0.4, np.pi/2, -1.2]:
            q = Quaternion(axis=[0, 0, 1], angle=-yaw)
            graph = BEVLocFactorGraph(np.array([10., 20.]), q.elements[[1, 2, 3, 0]])
            graph.process(SimpleNamespace(rob_pos=np.zeros(3), q=Quaternion()))
            graph.add_reg_factor(np.array([20., 10.]), yaw, covariance_en)
            factor = graph.graph.at(graph.graph.size()-1)
            actual_covariance = factor.noiseModel().covariance()
            np.testing.assert_allclose(actual_covariance, self.pose_covariance(covariance_en, yaw), atol=1e-10)
            graph.values.update(graph.latest_pose_key, gtsam.Pose2(10+offset_en[1], 20+offset_en[0], yaw))
            self.assertAlmostEqual(factor.error(graph.values), expected_error, places=8)

    def test_singular_covariance_and_invalid_probabilities(self):
        probability = np.zeros((3, 3)); probability[1, 1] = 1
        covariance = self.covariance(probability, [1, 1], np.eye(2), 0.3)
        np.testing.assert_allclose(covariance, np.zeros((2, 2)))
        self.assertTrue(np.all(np.linalg.eigvalsh(self.pose_covariance(covariance, 0.4)) > 0))
        for invalid in [np.zeros((3, 3)), -np.ones((3, 3)), np.full((3, 3), np.nan)]:
            with self.assertRaises(ValueError):
                self.covariance(invalid, [1, 1], np.eye(2), 0.3)
        with self.assertRaises(ValueError):
            self.pose_covariance(np.diag([1, -1]), 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
