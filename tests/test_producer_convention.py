import json
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from aeromatch.eval.protocol import relative_motion


class ProducerConventionTests(unittest.TestCase):
    def test_quarter_turn_forward_step(self):
        s = np.sqrt(.5)
        previous = np.array([0., 0., 0., 0., 0., s, s])
        current = np.array([0., 1., 0., 0., 0., s, s])
        translation, rotation = relative_motion(previous, current)
        np.testing.assert_allclose(translation, [1., 0., 0.], atol=1e-12)
        np.testing.assert_allclose(rotation.rotation_matrix, np.eye(3), atol=1e-12)

    def test_positive_turn_stays_positive(self):
        previous = np.array([0., 0., 0., 0., 0., np.sin(np.pi/4), np.cos(np.pi/4)])
        current = np.array([0., 0., 0., 0., 0., np.sin(np.pi/3), np.cos(np.pi/3)])
        _, rotation = relative_motion(previous, current)
        self.assertAlmostEqual(rotation.yaw_pitch_roll[0], np.pi/6)

    def test_frozen_training_poses_reconstruct_producer_pose(self):
        fixture = json.loads((Path(__file__).parent / 'fixtures/tartanvo_train_poses.json').read_text())
        poses = np.asarray(fixture['poses_xyzw'])
        for previous, current in zip(poses[:-1], poses[1:]):
            translation, rotation = relative_motion(previous, current)
            rp = Rotation.from_quat(previous[3:7]).as_matrix()
            rc = Rotation.from_quat(current[3:7]).as_matrix()
            np.testing.assert_allclose(rp @ translation + previous[:3], current[:3], atol=1e-10)
            np.testing.assert_allclose(rp @ rotation.rotation_matrix, rc, atol=1e-10)


if __name__ == '__main__':
    unittest.main()
