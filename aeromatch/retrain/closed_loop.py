import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from aeromatch.eval.metrics import trajectory_metrics, wrap_angle
from aeromatch.eval.protocol import PeriodicSchedule, relative_motion
from aeromatch.retrain.aerial import _sha256
from aeromatch.retrain.ground import cache_path, load_cached_bev
from aeromatch.retrain.model import crop_scores
from aeromatch.retrain.sequence_capture import candidate_map_poses, sequence_break_before, write_candidate_capture
from aeromatch.retrain.sequence_online import CausalSequenceSelector
from aeromatch.retrain.training import Crops, autocast, load_caches, read_checkpoint, write_json


def load_gyro(run):
    folder = Path(run) / "novatel_imu"
    timestamps = np.loadtxt(folder / "timestamps.txt", ndmin=1)
    measurements = np.load(folder / "imu.npy", allow_pickle=False)
    if len(timestamps) != len(measurements) or measurements.ndim != 2 or measurements.shape[1] < 3:
        raise ValueError(f"Invalid NovAtel IMU data at {folder}")
    rate = -measurements[:, 2]
    finite = np.isfinite(timestamps) & np.isfinite(rate)
    order = np.argsort(timestamps[finite], kind="stable")
    timestamps, rate = timestamps[finite][order], rate[finite][order]
    if len(timestamps) < 2:
        raise ValueError(f"Fewer than two valid IMU timestamps at {folder}")
    unique = np.r_[np.diff(timestamps) > 0, True]
    timestamps, rate = timestamps[unique], rate[unique]
    if len(timestamps) < 2:
        raise ValueError(f"Fewer than two valid IMU timestamps at {folder}")
    elapsed = np.diff(timestamps)
    integrated = np.r_[0.0, np.cumsum((rate[:-1] + rate[1:]) * 0.5 * elapsed)]
    gaps = np.r_[0, np.cumsum(elapsed > 0.05)]
    return timestamps, integrated, gaps


def gyro_delta(gyro, before, after):
    timestamps, integrated, gaps = gyro
    if before < timestamps[0] or after > timestamps[-1]:
        return None
    first, last = np.searchsorted(timestamps, (before, after))
    first = max(first - (timestamps[first] > before), 0)
    if gaps[last] != gaps[first]:
        return None
    return float(np.diff(np.interp([before, after], timestamps, integrated))[0])


def to_pose(gtsam, position, heading):
    return gtsam.Pose2(float(position[0]), float(position[1]), float(np.pi / 2 - heading))


def pose_vector(pose):
    return np.array([pose.x(), pose.y(), wrap_angle(np.pi / 2 - pose.theta())])


def tangent_covariance(covariance, pose):
    c, s = np.cos(pose.theta()), np.sin(pose.theta())
    rotation = np.array([[c, s, 0], [-s, c, 0], [0, 0, -1]])
    local = rotation @ covariance @ rotation.T
    eigenvalues, eigenvectors = np.linalg.eigh((local + local.T) / 2)
    return (eigenvectors * np.maximum(eigenvalues, 1e-6)) @ eigenvectors.T


class RegistrationGraph:
    def __init__(self, position, heading, gps_sigma_m=3.0, gate=11.345):
        import gtsam

        self.gtsam = gtsam
        self.solver = gtsam.ISAM2()
        self.gate = gate
        self.position_sigma = gps_sigma_m
        self.key = 0
        self.pose = to_pose(gtsam, position, heading)
        graph, values = gtsam.NonlinearFactorGraph(), gtsam.Values()
        values.insert(self.key, self.pose)
        noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([gps_sigma_m, gps_sigma_m, 0.15]))
        graph.add(gtsam.PriorFactorPose2(self.key, self.pose, noise))
        self._update(graph, values)

    def _update(self, graph, values):
        self.solver.update(graph, values)
        self.pose = self.solver.calculateEstimatePose2(self.key)

    def advance(self, motion, elapsed, gps=None):
        gtsam = self.gtsam
        previous = self.key
        self.key += 1
        graph, values = gtsam.NonlinearFactorGraph(), gtsam.Values()
        guess = self.pose.compose(motion)
        values.insert(self.key, guess)
        distance = np.hypot(motion.x(), motion.y())
        scale = np.sqrt(max(elapsed, 0.1))
        sigma = np.array([0.12 + 0.15 * distance, 0.12 + 0.15 * distance, 0.01 + 0.02 * scale])
        noise = gtsam.noiseModel.Diagonal.Sigmas(sigma)
        graph.add(gtsam.BetweenFactorPose2(previous, self.key, motion, noise))
        if gps is not None:
            gps_position = gtsam.Point2(float(gps[0]), float(gps[1]))
            gps_noise = gtsam.noiseModel.Isotropic.Sigma(2, self.position_sigma)
            graph.add(gtsam.PoseTranslationPrior2D(self.key, gtsam.Pose2(*gps_position, guess.theta()), gps_noise))
        self._update(graph, values)

    def register(self, position, heading, covariance):
        gtsam = self.gtsam
        measurement = to_pose(gtsam, position, heading)
        innovation = self.pose.localCoordinates(measurement)
        predicted_cov = self.solver.marginalCovariance(self.key)
        joint_cov = predicted_cov + tangent_covariance(covariance, self.pose)
        mahalanobis = float(innovation @ np.linalg.solve(joint_cov, innovation))
        if mahalanobis > self.gate:
            return False, mahalanobis
        gaussian = gtsam.noiseModel.Gaussian.Covariance(tangent_covariance(covariance, measurement))
        robust = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(1.345), gaussian)
        graph = gtsam.NonlinearFactorGraph()
        graph.add(gtsam.PriorFactorPose2(self.key, measurement, robust))
        self._update(graph, gtsam.Values())
        return True, mahalanobis


def old_trajectory(results_path, run, rows):
    if results_path is None:
        return {"available": False}
    results_path = Path(results_path)
    result = json.loads(results_path.read_text()).get(run, {})
    if result.get("status") != "complete":
        return {"available": False}
    candidates = list(Path(result["attempt"]).rglob("frames.jsonl"))
    if len(candidates) != 1:
        raise ValueError(f"Expected a single released frame log for {run}")
    old_rows = [json.loads(line) for line in candidates[0].read_text().splitlines()]
    stamps = np.asarray([row["timestamp_s"] for row in old_rows])
    common = []
    max_delta = 0.002
    for row in rows:
        i = int(np.searchsorted(stamps, row["timestamp_s"]))
        nearest = min((j for j in (i - 1, i) if 0 <= j < len(stamps)),
                      key=lambda j: abs(stamps[j] - row["timestamp_s"]), default=None)
        if nearest is not None and abs(stamps[nearest] - row["timestamp_s"]) <= max_delta:
            common.append({**row, "released": old_rows[nearest]["bevloc_pose_en_yaw"]})
    return {
        "available": bool(common), "matched_timestamps": len(common),
        "timestamp_tolerance_s": max_delta,
        "all_released_windows": trajectory_metrics(old_rows, "bevloc_pose_en_yaw"),
        "common_windows": {method: trajectory_metrics(common, method)
                           for method in ("tartanvo", "imu_vo", "released", "retrained")},
    }


@torch.inference_mode()
def evaluate_closed_loop(index, ground_dir, aerial_dir, coarse_checkpoint, fine_checkpoint, split, args):
    from aeromatch.retrain.fine import fine_posterior, ground_descriptor, read_fine_checkpoint, search_fine

    device = torch.device(args.device)
    metadata, aerial = load_caches(index, ground_dir, aerial_dir)
    if metadata["orientation"] != "north_up":
        raise ValueError("Closed-loop evaluation requires a north-up ground cache")
    coarse, _ = read_checkpoint(coarse_checkpoint, metadata, aerial, device)
    fine, fine_record = read_fine_checkpoint(fine_checkpoint, coarse_checkpoint, metadata, aerial, device)
    coarse.eval()
    fine.eval()
    origin = np.asarray(index["map"]["origin_xy"])
    resolution = np.asarray(index["map"]["resolution_xy"])
    windows = index["splits"][split]
    run_filter = getattr(args, "run_id", None)
    if run_filter is not None:
        windows = [window for window in windows if window["run"] == run_filter]
        if not windows:
            raise ValueError(f"No indexed windows for {run_filter} in the {split} split")
    capture_candidates = getattr(args, "capture_candidates", False)
    sequence_matching = getattr(args, "sequence_matching", False)
    imu_root = getattr(args, "imu_root", None)
    fine_checkpoint_sha256 = _sha256(fine_checkpoint) if capture_candidates or sequence_matching else None
    calibration = fine_record["calibration"]
    top_k = fine_record["config"]["top_k"]
    if args.limit_windows is not None and args.limit_windows < 1:
        raise ValueError("Window limit must be positive")
    report = {"split": split, "gps_period_s": args.gps_period_s, "gate_chi_square_3d": 11.345,
              "smoke": fine_record["config"]["smoke"] or fine_record["config"].get("limited", False)
              or args.limit_windows is not None or run_filter is not None, "runs": {}}
    if sequence_matching:
        sequence_options = {
            "lookback": getattr(args, "sequence_lookback", 4),
            "motion_weight": getattr(args, "sequence_motion_weight", 0.15),
            "temperature": calibration["temperature"],
        }
        report["sequence_selection"] = {
            **sequence_options, "lookahead": 0, "shortlist_limit": 10,
            "position_radius_m": 2.0, "heading_radius_deg": 15.0,
            "translation_sigma_m": 1.0, "heading_sigma_deg": 15.0,
            "coarse_checkpoint_sha256": fine_record["coarse_sha256"],
            "fine_checkpoint_sha256": fine_checkpoint_sha256,
        }
    for run in dict.fromkeys(window["run"] for window in windows):
        run_windows = [window for window in windows if window["run"] == run]
        if args.limit_windows is not None:
            run_windows = run_windows[:args.limit_windows]
        geometry = Crops(index, aerial, run_windows, "north_up")
        first = run_windows[0]
        run_path = Path(index["runs"][run]["path"])
        gyro_path = run_path if imu_root is None else imu_root / run
        gyro = load_gyro(gyro_path)
        selector = CausalSequenceSelector(**sequence_options) if sequence_matching else None
        if capture_candidates or sequence_matching:
            capture_start = perf_counter()
            camera_timestamps = np.loadtxt(run_path / "image_left_color" / "timestamps.txt", ndmin=1)
        if capture_candidates:
            capture_rows = []
            capture_seconds = perf_counter() - capture_start
        graph = RegistrationGraph(first["utm_en"], first["heading_rad"])
        vo = imu_vo = graph.pose
        schedule = PeriodicSchedule(args.gps_period_s)
        rows = []
        previous = None
        segment = 0
        for window in run_windows:
            timestamp = window["timestamp"]
            gps = schedule.due(timestamp)
            gyro_missing = False
            vo_increment = None
            if previous is not None:
                elapsed = timestamp - previous["timestamp"]
                translation, rotation = relative_motion(previous["local_pose"], window["local_pose"])
                raw_yaw = rotation.yaw_pitch_roll[0]
                yaw_change = gyro_delta(gyro, previous["timestamp"], timestamp)
                gyro_missing = yaw_change is None
                if gyro_missing:
                    yaw_change = raw_yaw
                if elapsed > 0.5:
                    segment += 1
                vo_increment = (float(translation[0]), -float(translation[1]), -float(raw_yaw))
                vo = vo.compose(graph.gtsam.Pose2(*vo_increment))
                motion = graph.gtsam.Pose2(float(translation[0]), -float(translation[1]), -yaw_change)
                imu_vo = imu_vo.compose(motion)
                graph.advance(motion, elapsed, window["utm_en"] if gps else None)
            prior = pose_vector(graph.pose)
            center = np.rint((prior[:2] - origin) / resolution)
            candidates = center + geometry.offsets
            valid = aerial.valid(candidates, geometry.cell)
            registered = False
            distance = None
            result = None
            fine_poses, fine_scores = np.empty((0, 3)), np.empty(0)
            if valid.any():
                path = cache_path(ground_dir, window["id"])
                bev = torch.from_numpy(load_cached_bev(path)[None]).to(device)
                cartesian_error = torch.as_tensor([prior[2] - window["heading_rad"]], device=device, dtype=torch.float32)
                features = torch.from_numpy(aerial.sample(candidates[valid], geometry.cell)).to(device)
                with autocast(device):
                    ground_embedding = coarse.encode_ground(bev, cartesian_error)
                    aerial_embedding = coarse.encode_aerial(features[None])
                    scores = crop_scores(ground_embedding, aerial_embedding)[0].cpu().numpy()
                    descriptor = ground_descriptor(coarse, bev, window["heading_rad"], "north_up")
                fine_poses, fine_scores = search_fine(
                    fine, aerial, descriptor, candidates[valid], scores, prior[2], geometry.mpp,
                    top_k=top_k, nms_radius_px=getattr(args, "nms_radius_px", 0))
            selected_index = None
            if capture_candidates or sequence_matching:
                capture_start = perf_counter()
                sequence_break = sequence_break_before(
                    previous, window, camera_timestamps, index["settings"]["stride"],
                    index["settings"]["max_frame_gap_s"])
                fine_map_poses = candidate_map_poses(fine_poses, origin, resolution)
                if capture_candidates:
                    capture_seconds += perf_counter() - capture_start
            if selector is not None:
                independent_index = int(fine_scores.argmax()) if len(fine_scores) else None
                selection_start = perf_counter()
                selected_index = selector.select(fine_map_poses, fine_scores, vo_increment,
                                                 break_before=sequence_break)
                selection_seconds = perf_counter() - selection_start
            if len(fine_poses):
                result = fine_posterior(fine_poses, fine_scores, geometry.mpp, temperature=calibration["temperature"],
                                        covariance_scale=calibration["covariance_scale"], candidate_index=selected_index)
                position = origin + resolution * result["xy_px"]
                registered, distance = graph.register(position, result["yaw_rad"], result["covariance_en_yaw"])
            rows.append({
                "timestamp_s": timestamp, "segment_id": segment, "gps_reset": gps, "imu_fallback_to_vo": gyro_missing,
                "gps_pose_en_yaw": [*window["utm_en"], window["heading_rad"]],
                "tartanvo": pose_vector(vo).tolist(), "imu_vo": pose_vector(imu_vo).tolist(),
                "retrained": pose_vector(graph.pose).tolist(),
                "search_prior_en_yaw": prior.tolist(),
                "registration_added": registered, "registration_mahalanobis": distance,
                "registration_candidate": None if result is None else [
                    *position.tolist(), result["yaw_rad"]],
            })
            if selector is not None:
                rows[-1].update({
                    "window_id": window["id"], "frame_indices": window["frame_indices"],
                    "sequence_break_before": sequence_break,
                    "independent_registration_candidate": fine_map_poses[independent_index].tolist()
                    if independent_index is not None else None,
                    "online_sequence_candidate_changed": selected_index != independent_index,
                    "online_sequence_history_size": selector.history_size,
                    "online_sequence_compute_s": selection_seconds,
                })
            if capture_candidates:
                capture_start = perf_counter()
                capture_rows.append({
                    "window_id": window["id"], "timestamp_s": timestamp, "frame_indices": window["frame_indices"],
                    "sequence_break_before": sequence_break,
                    "motion_forward_left_ccw": vo_increment,
                    "reference_en_yaw": rows[-1]["gps_pose_en_yaw"],
                    "baseline_en_yaw": rows[-1]["independent_registration_candidate"] if sequence_matching
                    else rows[-1]["registration_candidate"],
                    "search_prior_en_yaw": rows[-1]["search_prior_en_yaw"],
                    "candidate_poses_en_yaw": fine_map_poses,
                    "candidate_scores": fine_scores,
                })
                capture_seconds += perf_counter() - capture_start
            previous = window
        report["runs"][run] = {
            "windows": len(rows), "gps_factors": sum(row["gps_reset"] for row in rows),
            "imu_fallbacks": sum(row["imu_fallback_to_vo"] for row in rows),
            "accepted_registrations": sum(row["registration_added"] for row in rows),
            "trajectories": {method: trajectory_metrics(rows, method) for method in ("tartanvo", "imu_vo", "retrained")},
            "released_comparison": old_trajectory(args.old_results, run, rows),
        }
        write_json(Path(args.out) / f"{run}.json", rows)
        if capture_candidates:
            capture_start = perf_counter()
            capture_path = Path(args.out) / "candidates" / f"{run}.jsonl"
            write_candidate_capture(capture_path, {
                "run": run, "split": split, "subset_id": index.get("subset_id"),
                "window_index_id": metadata["index_id"],
                "candidate_score_temperature": calibration["temperature"],
                "coarse_checkpoint_sha256": fine_record["coarse_sha256"],
                "fine_checkpoint": str(Path(fine_checkpoint).resolve()),
                "fine_checkpoint_sha256": fine_checkpoint_sha256,
                "coarse_top_k": top_k,
                "coarse_nms_radius_px": getattr(args, "nms_radius_px", 0),
                "gps_period_s": args.gps_period_s, "smoke": report["smoke"],
                "imu_root": str(imu_root.resolve()) if imu_root is not None else None,
                "search_prior_source": "sequence" if sequence_matching else "stock",
            }, capture_rows)
            report["runs"][run]["candidate_capture"] = str(capture_path)
            report["runs"][run]["candidate_capture_seconds"] = capture_seconds + perf_counter() - capture_start
    write_json(Path(args.out) / "summary.json", report)
    return report
