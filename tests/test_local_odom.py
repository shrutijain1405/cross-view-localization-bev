import unittest

import numpy as np
from pyquaternion import Quaternion
from roboteye.ground_robot import Frames
import torch

from aeromatch.utils.local_odom import LocalOdomWrapper


def rotation(roll, pitch, yaw):
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def odometry(poses):
    values = np.zeros((len(poses), 7))
    values[:, :3] = poses[:, :3, 3]
    for i, pose in enumerate(poses):
        values[i, 3:7] = Quaternion(matrix=pose[:3, :3]).elements[[1, 2, 3, 0]]
    return torch.tensor(values, dtype=torch.float64)


def projection(frame):
    return frame.get_P(Frames.IMG_FRAME, Frames.WORLD_FRAME)


class LocalOdomTests(unittest.TestCase):
    def setUp(self):
        self.intrinsics = np.array([[300., 0, 256], [0, 310., 192], [0, 0, 1]])
        self.wrapper = LocalOdomWrapper(self.intrinsics)

    def turning_poses(self):
        poses = np.tile(np.eye(4), (8, 1, 1))
        for i, pose in enumerate(poses):
            pose[:3, :3] = rotation(0.02*i, -0.015*i, 0.08*i)
            pose[:3, 3] = [0.1*i, 0.02*i*i, -0.01*i]
        return poses

    def assert_relative_frames(self, poses, frames, reference):
        self.assertEqual(len(frames), len(poses))
        for i, frame in enumerate(frames):
            expected = np.linalg.inv(poses[reference]) @ poses[i]
            np.testing.assert_allclose(projection(frame)[2], expected, atol=1e-10)
        np.testing.assert_allclose(projection(frames[reference])[2], np.eye(4), atol=1e-10)

    def test_stationary_and_single_frame(self):
        pose = np.eye(4)
        pose[:3, :3] = rotation(0.2, -0.1, 1.3)
        pose[:3, 3] = [14, -22, 3]
        for count in (1, 8):
            forward, backward = self.wrapper.process(odometry(np.tile(pose, (count, 1, 1))))
            for frame in forward + backward:
                np.testing.assert_allclose(projection(frame)[2], np.eye(4), atol=1e-10)

    def test_chronological_translation_and_pure_yaw(self):
        poses = np.tile(np.eye(4), (8, 1, 1))
        poses[:, 0, 3] = np.arange(8)
        forward, backward = self.wrapper.process(odometry(poses))
        np.testing.assert_allclose([r.rob_pos[0] for r in backward], np.arange(-7, 1))
        self.assert_relative_frames(poses, forward, 0)
        self.assert_relative_frames(poses, backward, -1)
        poses[:, :3, 3] = 0
        for i, pose in enumerate(poses):
            pose[:3, :3] = rotation(0, 0, -np.deg2rad(10*i))
        _, backward = self.wrapper.process(odometry(poses))
        np.testing.assert_allclose([np.rad2deg(r.q.yaw_pitch_roll[0]) for r in backward], np.arange(-70, 1, 10), atol=1e-10)
        self.assert_relative_frames(poses, backward, -1)

    def test_translation_uses_rotated_reference_axes(self):
        poses = np.tile(np.eye(4), (2, 1, 1))
        poses[1, :3, :3] = rotation(0, 0, np.pi/2)
        poses[1, 0, 3] = 1
        _, backward = self.wrapper.process(odometry(poses))
        np.testing.assert_allclose(backward[0].rob_pos, [0, 1, 0], atol=1e-10)
        self.assert_relative_frames(poses, backward, -1)

    def test_turning_translation_and_noncommuting_rotations(self):
        poses = self.turning_poses()
        forward, backward = self.wrapper.process(odometry(poses))
        self.assert_relative_frames(poses, forward, 0)
        self.assert_relative_frames(poses, backward, -1)

    def test_shared_landmarks_through_pixel_depth_projection(self):
        poses = self.turning_poses()
        _, backward = self.wrapper.process(odometry(poses))
        camera_to_body = projection(backward[-1])[1]
        landmarks = np.array([[8., 1, 0.6, 1], [10., -0.5, 0.2, 1], [12., 2, -0.4, 1]])
        for landmark in landmarks:
            expected = np.linalg.inv(poses[-1]) @ landmark
            for i, frame in enumerate(backward):
                camera_point = np.linalg.inv(camera_to_body) @ np.linalg.inv(poses[i]) @ landmark
                depth = camera_point[2]
                self.assertGreater(depth, 0)
                pixel = self.intrinsics @ camera_point[:3] / depth
                inverse_k, extrinsics, transform = projection(frame)
                reconstructed = transform @ extrinsics @ np.r_[depth*(inverse_k @ pixel), 1]
                np.testing.assert_allclose(reconstructed, expected, atol=1e-10)

    def test_common_odometry_frame_change_is_invariant(self):
        poses = self.turning_poses()
        common = np.eye(4)
        common[:3, :3] = rotation(-0.3, 0.2, 1.1)
        common[:3, 3] = [100, -50, 7]
        original = self.wrapper.process(odometry(poses))
        changed = self.wrapper.process(odometry(common @ poses))
        for old_frames, new_frames in zip(original, changed):
            for old, new in zip(old_frames, new_frames):
                np.testing.assert_allclose(projection(old)[2], projection(new)[2], atol=1e-10)

    def test_consecutive_windows_and_quaternion_normalization(self):
        poses = self.turning_poses()
        self.wrapper.process(odometry(poses[:4]))
        values = odometry(poses[2:])
        values[:, 3:7] *= 2
        forward, backward = self.wrapper.process(values)
        self.assert_relative_frames(poses[2:], forward, 0)
        self.assert_relative_frames(poses[2:], backward, -1)

    def test_invalid_cumulative_poses_fail_explicitly(self):
        invalid = [torch.empty((0, 7)), torch.zeros((2, 6)), torch.zeros((2, 7)), torch.full((2, 7), float('nan'))]
        for values in invalid:
            with self.subTest(shape=tuple(values.shape)):
                with self.assertRaises(ValueError):
                    self.wrapper.process(values)


if __name__ == '__main__':
    unittest.main(verbosity=2)
