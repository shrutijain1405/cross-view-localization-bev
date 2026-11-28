from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch

import aeromatch.models.bev_loc as bev_loc
from aeromatch.eval.eval_utils import MetricCalculator
from aeromatch.matching.matcher import Matcher
from aeromatch.utils.aerial_processing import AeroBEVNetWrapper


def constant_fine_features(chips):
    return torch.ones((len(chips), 1))


@pytest.mark.parametrize("foreground", [True, False])
def test_legacy_fine_match_returns_xy(monkeypatch, foreground):
    matcher = Matcher((64, 64), (2, 2), [1, 5])
    matcher.angle_list = [0]
    final_mask = np.zeros((64, 64), dtype=np.uint8)
    if foreground:
        final_mask[21:26, 39:48] = 255
    monkeypatch.setattr(cv2, "morphologyEx", lambda *_: final_mask)

    _, result_mask, best, _ = matcher.match_fine(
        0, torch.ones((1, 1)), SimpleNamespace(forward=constant_fine_features),
        np.array([[46, 26]]), np.zeros((64, 64, 3), dtype=np.uint8), None,
    )

    assert bool(result_mask.any()) == foreground
    np.testing.assert_array_equal(best, [43, 23])


@pytest.mark.parametrize("swap_ranks", [False, True])
def test_legacy_fine_match_weights_each_accepted_chip(swap_ranks):
    matcher = Matcher((112, 112), (10, 10), [1, 10])
    matcher.angle_list = [0]
    matches = np.array([
        [20, 20], [40, 20], [60, 20], [80, 20], [5, 50],
        [20, 50], [40, 50], [60, 50], [80, 50], [90, 80],
    ])
    if swap_ranks:
        matches[[0, -1]] = matches[[-1, 0]]

    scores, _, _, _ = matcher.match_fine(
        0, torch.ones((1, 1)), SimpleNamespace(forward=constant_fine_features),
        matches, np.zeros((112, 112, 3), dtype=np.uint8), None,
    )

    expected_scores = (0.025, 1.0) if swap_ranks else (1.0, 0.025)
    np.testing.assert_allclose([scores[20, 20], scores[80, 90]], expected_scores)
    np.testing.assert_allclose(scores[[45, 50], 5], [0.05, 0.05])
    assert scores[50, 0] == 0


def evaluate_marker_crop(monkeypatch, yaw, best_is_center=False):
    crop_size = (64, 64)
    grid_size = (10, 10)
    resolution_xy = np.array([0.30, -0.30])
    prior_en = np.array([30.0, 40.0])
    map_center = np.array([64, 64])
    crop_center = np.array([32, 32])
    reference_xy = crop_center + [10, 0]

    aerial = AeroBEVNetWrapper.__new__(AeroBEVNetWrapper)
    torch.nn.Module.__init__(aerial)
    aerial.img = np.zeros((128, 128, 3), dtype=np.uint8)
    aerial.img[64, 74, 0] = 255
    aerial.img[64, 54, 1] = 255
    aerial.crop_size = crop_size
    aerial.prior_loc = None
    aerial.prior_yaw = 0.0
    aerial.aero_net_fine = None
    aerial.coord_tform = SimpleNamespace(
        resolution=resolution_xy,
        get_map_origin=lambda: prior_en - resolution_xy * map_center,
        get_map_resolution=lambda: resolution_xy,
    )
    aerial.gps_to_east_north = Mock(return_value=prior_en)

    def match_fine(_, __, ___, ____, local_map, reference_aligned):
        east = np.unravel_index(np.argmax(local_map[..., 0]), local_map.shape[:2])
        west = np.unravel_index(np.argmax(local_map[..., 1]), local_map.shape[:2])
        np.testing.assert_allclose(reference_aligned, east[::-1], atol=1e-10)
        probabilities = np.zeros(local_map.shape[:2])
        probabilities[east] = 0.5 if best_is_center else 1.0
        if best_is_center:
            probabilities[west] = 0.5
        best = crop_center if best_is_center else np.array(east[::-1])
        return probabilities, probabilities, best, probabilities

    settings = {
        "training": {}, "sensor": {"K": np.eye(3).tolist()},
        "grid_size": grid_size, "coarse_crop_size": crop_size,
        "eval": {"mode": "closed_loop"},
    }
    coarse_matches = np.tile(reference_xy, (10, 1))
    metric_calc = MetricCalculator([1, 3, 5, 10], crop_size, grid_size)
    metric_calc.process_pose = Mock()
    metric_calc.process_frame_error = Mock(wraps=metric_calc.process_frame_error)
    graph = Mock()
    graph.opt.return_value = [prior_en[1], prior_en[0], yaw]
    model = SimpleNamespace(
        settings=settings, device="cpu", eval_type="closed_loop", aero_bev=aerial,
        metric_calc=metric_calc, k=0, cam_calib={"K": np.eye(3)}, odom_wrapper=None,
        vo_factor_graph=graph, bevloc_factor_graph=graph, traj_num=0,
        matcher=SimpleNamespace(
            match_coarse=Mock(return_value=(coarse_matches, np.zeros(crop_size))),
            match_fine=match_fine,
        ),
        logger=None, log=Mock(), evaluation_recorder=[],
        forward=Mock(return_value=(None, None, None, None, None, np.tile(reference_xy, (8, 1)))),
    )
    placeholder_image = np.zeros((8, 8, 3), dtype=np.uint8)
    monkeypatch.setattr(bev_loc, "visualize_coarse_result", Mock(return_value=placeholder_image))
    monkeypatch.setattr(bev_loc, "visualize_fine_result", Mock(return_value=placeholder_image))
    monkeypatch.setattr(bev_loc, "overlay_localization", lambda image, *_: image)

    gps_odom = torch.zeros((8, 13), dtype=torch.float64)
    gps_odom[:, 5] = -np.sin(yaw / 2)
    gps_odom[:, 6] = np.cos(yaw / 2)
    local_odom = torch.zeros((8, 7), dtype=torch.float64)
    local_odom[:, 6] = 1
    batch = {
        "traj_num": torch.zeros(8, dtype=torch.long), "gps_odom": gps_odom, "local_odom": local_odom,
        "color_img": torch.ones((8, 3, 2, 3)), "aerial_img": torch.ones((8, 2, 32, 32, 3)),
        "img_scale": torch.ones((8, 2)), "depth_img": torch.ones((8, 2, 3)),
        "imu": torch.zeros((8, 40, 6)), "imu_ts": torch.zeros((8, 40)),
        "image_timestamp": 1000 + torch.arange(8, dtype=torch.float64) / 10,
        "source_index": torch.arange(8),
    }
    bev_loc.BEVLoc.test_step(model, batch, 0)
    return model


@pytest.mark.parametrize("yaw", [0, np.arctan2(3, 4), np.pi / 2])
def test_legacy_evaluator_inverts_the_opencv_crop(monkeypatch, yaw):
    model = evaluate_marker_crop(monkeypatch, yaw)
    registration_en, _, _ = model.bevloc_factor_graph.add_reg_factor.call_args.args
    np.testing.assert_allclose(registration_en - [30, 40], [3, 0], atol=1e-10)
    match_xy, _ = model.metric_calc.process_frame_error.call_args.args
    np.testing.assert_allclose(match_xy, [42, 32], atol=1e-10)
    assert model.evaluation_recorder[0]["fine_error_m"] == pytest.approx(0, abs=1e-10)


def test_legacy_evaluator_rotates_covariance_into_east_north(monkeypatch):
    model = evaluate_marker_crop(monkeypatch, np.arctan2(3, 4), best_is_center=True)
    _, _, covariance = model.bevloc_factor_graph.add_reg_factor.call_args.args
    np.testing.assert_allclose(covariance, [[9, 0], [0, 0]], atol=1e-10)
