import json

import numpy as np

from aeromatch.retrain.sequence_capture import candidate_map_poses, sequence_break_before, write_candidate_capture


def test_continuity_uses_camera_timestamps_and_index_stride():
    previous = {"frame_indices": list(range(8))}
    current = {"frame_indices": list(range(8, 16))}
    camera = np.arange(24) * 0.1
    assert sequence_break_before(None, previous, camera, 8, 0.15)
    assert not sequence_break_before(previous, current, camera, 8, 0.15)
    assert sequence_break_before(previous, {"frame_indices": list(range(16, 24))}, camera, 8, 0.15)
    camera[8:] += 0.08
    assert sequence_break_before(previous, current, camera, 8, 0.15)


def test_capture_converts_asymmetric_pixel_pose_and_preserves_empty_window(tmp_path):
    pixels = np.array([[12.0, 7.0, -0.5]])
    converted = candidate_map_poses(pixels, np.array([600000.0, 4400000.0]), np.array([0.3, -0.3]))
    np.testing.assert_allclose(converted, [[600003.6, 4399997.9, -0.5]], rtol=0, atol=1e-8)
    np.testing.assert_array_equal(pixels, [[12.0, 7.0, -0.5]])
    target = tmp_path / "capture" / "run.jsonl"
    write_candidate_capture(
        target, {"run": "run"},
        [
            {"window_id": "run/1", "candidate_poses_en_yaw": converted, "candidate_scores": np.array([0.5])},
            {"window_id": "run/2", "candidate_poses_en_yaw": np.empty((0, 3)), "candidate_scores": np.empty(0)},
        ],
    )
    metadata, first, second = map(json.loads, target.read_text().splitlines())
    assert metadata == {"type": "metadata", "schema_version": 1, "run": "run", "window_count": 2}
    assert first["candidate_poses_en_yaw"] == converted.tolist()
    assert first["candidate_scores"] == [0.5]
    assert second["type"] == "window"
    assert second["candidate_poses_en_yaw"] == second["candidate_scores"] == []
