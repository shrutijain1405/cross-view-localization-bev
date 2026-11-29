import numpy as np
import pytest

from aeromatch.retrain.fine import fine_posterior


def test_selected_pose_uses_visual_weights_and_recentered_covariance():
    poses = np.array([[1.0, 2.0, np.pi - 0.02], [4.0, -2.0, -np.pi + 0.03]])
    scores = np.array([0.7, 0.2])
    options = {"temperature": 0.4, "covariance_scale": 2.0}
    baseline = fine_posterior(poses, scores, 0.3, **options)
    control = fine_posterior(poses, scores, 0.3, candidate_index=0, **options)
    assert baseline["yaw_rad"] == control["yaw_rad"]
    np.testing.assert_array_equal(baseline["covariance_en_yaw"], control["covariance_en_yaw"])
    selected = fine_posterior(poses, scores, 0.3, candidate_index=1, **options)
    np.testing.assert_array_equal(selected["xy_px"], poses[1, :2])
    assert selected["yaw_rad"] == poses[1, 2]
    np.testing.assert_array_equal(selected["probabilities"], baseline["probabilities"])
    delta = np.array([-0.9, -1.2, -0.05])
    expected = 2 * (baseline["probabilities"][0] * np.outer(delta, delta)
                    + np.diag([0.25 ** 2, 0.25 ** 2, np.deg2rad(2) ** 2]))
    np.testing.assert_allclose(selected["covariance_en_yaw"], expected)
    assert np.min(np.linalg.eigvalsh(selected["covariance_en_yaw"])) > 0
    with pytest.raises(ValueError, match="out of range"):
        fine_posterior(poses, scores, 0.3, candidate_index=-1, **options)
