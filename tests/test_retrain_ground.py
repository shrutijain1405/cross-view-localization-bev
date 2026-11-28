import math

import numpy as np
import torch

from aeromatch.retrain.ground import load_cached_bev, pool_voxels, project_voxels
from aeromatch.retrain.windows import clean_gps_timestamps, index_trajectory, synchronize_gps


def gps_track(times, east, north, heading_rad=0):
    result = np.zeros((len(times), 7))
    result[:, 0] = north
    result[:, 1] = east
    result[:, 5] = -np.sin(heading_rad / 2)
    result[:, 6] = np.cos(heading_rad / 2)
    return result


def test_gps_timestamps_sort_and_keep_latest_duplicate_without_reordering_poses():
    timestamps = np.array([2., 1., 2., float("nan"), 3.])
    poses = np.arange(5)
    ordered, aligned, repairs = clean_gps_timestamps(timestamps, poses)
    np.testing.assert_array_equal(ordered, [1, 2, 3])
    np.testing.assert_array_equal(aligned, [1, 2, 4])
    assert repairs == {"invalid_timestamps": 1, "backward_timestamp_steps": 1, "duplicate_timestamps": 1}


def test_gps_synchronization_drops_jumps_and_preserves_north_clockwise_heading():
    times = np.arange(31) / 10
    gps = gps_track(times, 800 + times, 1200, math.pi / 2)
    gps[15, 1] += 30
    position, yaw, valid, jumps = synchronize_gps(times, times, gps, 15, 0.5)
    assert jumps == 2
    assert not valid[13:17].any()
    assert valid[:13].all() and valid[17:].all()
    np.testing.assert_allclose(position[valid], np.column_stack((800 + times[valid], np.full(valid.sum(), 1200))))
    np.testing.assert_allclose(yaw[valid], math.pi / 2)


def test_windows_are_chronological_and_skip_stationary_periods_and_frame_gaps():
    times = np.arange(40) / 10
    times[20:] += 0.2
    gps = gps_track(times, 1000.0 + np.maximum(times - 1.0, 0), 1500.0)
    pose = np.zeros((len(times), 7))
    pose[:, 6] = 1
    inventory = {"run": "a", "source_split": "train", "frame_ids": [str(i) for i in range(len(times))]}
    options = {
        "window_size": 8, "stride": 1, "max_frame_gap_s": 0.15, "maximum_speed_mps": 15.0,
        "gps_gap_seconds": 0.5, "stationary_speed_mps": 0.25, "max_translation_m": 1.0,
    }
    geometry = np.array([800.0, 1700.0]), np.array([0.3, -0.3]), (1500, 1500), np.array([384.0, 384.0])
    camera_times = times.copy()
    camera_times[29] = camera_times[28]
    windows, counts = index_trajectory(inventory, camera_times, times, gps, pose, geometry, options)
    assert counts["stationary_windows"] > 0
    assert counts["discontinuous_windows"] == 15
    assert counts["non_increasing_camera_frames"] == 1
    assert counts["kept_windows"] == len(windows)
    for window in windows:
        frames = window["frame_indices"]
        assert frames == list(range(frames[-1] - 7, frames[-1] + 1))
        assert not frames[0] < 20 <= frames[-1]
        assert 29 not in frames
        assert window["timestamp"] == camera_times[frames[-1]]


def test_voxel_projection_excludes_invalid_depth_and_flips_north_to_image_up():
    depth = torch.tensor([[0, float("nan"), 2.6], [float("inf"), -3, 0]])
    image_to_ego = torch.tensor([[0, 0, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.float32)
    geometry = (32, 32, 16), (0.3, 0.3, 3)
    coordinates, north_cell = project_voxels(depth, image_to_ego, 0, *geometry)
    _, east_cell = project_voxels(depth, image_to_ego, math.pi / 2, *geometry)
    assert coordinates.shape == (1, 2)
    assert north_cell.item() == ((7 * 32 + 16) * 16 + 8)
    assert east_cell.item() == ((16 * 32 + 24) * 16 + 8)


def test_voxel_mean_then_height_max_keeps_valid_negative_features():
    feature = torch.tensor([[[2.0, 6.0, 3.0]], [[-3.0, -5.0, -7.0]]])
    coordinates = torch.tensor([[-2 / 3, 0], [0, 0], [2 / 3, 0]])
    identifiers = torch.tensor([0, 0, 1])
    bev, cells, counts = pool_voxels(feature, coordinates, identifiers, (32, 32, 16), "mean", "max")
    assert cells.tolist() == [0] and counts.tolist() == [3]
    torch.testing.assert_close(bev, torch.tensor([[4.0, -4.0]]))


def test_sparse_cache_round_trip_keeps_frames_and_controls_separate(tmp_path):
    path = tmp_path / "window.npz"
    np.savez(path, shape=[8, 2, 32, 32], cells=[32, 7 * 1024 + 63],
             real=np.array([[1, 2], [3, 4]], np.float16),
             black=np.array([[5, 6], [7, 8]], np.float16))
    real = load_cached_bev(path)
    black = load_cached_bev(path, black=True)
    assert real.shape == (8, 2, 32, 32)
    np.testing.assert_array_equal(real[0, :, 1, 0], [1, 2])
    np.testing.assert_array_equal(real[7, :, 1, 31], [3, 4])
    np.testing.assert_array_equal(black[0, :, 1, 0], [5, 6])
    assert np.count_nonzero(real) == 4


def test_prepare_stereo_uses_rectified_right_frames_and_an_isolated_overlay(tmp_path):
    import cv2

    from aeromatch.retrain.ground import prepare_disparities

    run = tmp_path / "train" / "route"
    (run / "image_left_color").mkdir(parents=True)
    out = tmp_path / "prepared"
    right_dir = out / "route" / "image_right"
    right_dir.mkdir(parents=True)
    left = np.random.default_rng(42).integers(0, 256, (96, 192), dtype=np.uint8)
    right = np.zeros_like(left)
    right[:-1, :-8] = left[1:, 8:]
    assert cv2.imwrite(str(run / "image_left_color" / "000001.png"), left)
    assert cv2.imwrite(str(right_dir / "000001.png"), right)
    manifest = {"splits": {"train": ["route"], "val": [], "test": []}}
    settings = {"training": {"train_split": str(run.parent)}, "sensor": {"depth_dir": "depth_left_sgbm"}}
    first = prepare_disparities(settings, manifest, out, ("train",), workers=2)["route"]
    assert first["created"] == 1 and not first["missing_right"]
    disparity = np.load(out / "route" / "depth_left_sgbm" / "000001.npy", allow_pickle=False)
    assert disparity.shape == left.shape and disparity.dtype == np.float32
    np.testing.assert_allclose(np.median(disparity[10:-10, 84:-12]), 8, atol=0.1)
    assert not (run / "depth_left_sgbm").exists()
    assert not (run / "image_right").exists()
    second = prepare_disparities(settings, manifest, out, ("train",))["route"]
    assert second["created"] == 0 and second["reused"] == 1


def test_index_command_defaults_to_the_approved_validation_split(monkeypatch):
    import sys

    from aeromatch.retrain import __main__ as cli

    selected = []
    monkeypatch.setattr(cli, "index_windows", lambda args: selected.append(args.holdout_run))
    monkeypatch.setattr(sys, "argv", ["bevloc", "index", "--index", "windows.json"])
    cli.main()
    assert selected == [None]
