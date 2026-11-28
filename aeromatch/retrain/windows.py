import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def frame_catalog(directory, suffixes):
    directory = Path(directory)
    if not directory.is_dir():
        return {}
    frames = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in suffixes:
            if path.stem in frames:
                raise ValueError(f"Duplicate frame ID {path.stem} in {directory}")
            frames[path.stem] = path
    return frames


def trajectory_paths(settings, manifest):
    splits = manifest["splits"]
    if set(splits) != {"train", "val", "test"}:
        raise ValueError("Expected the approved train, val and test split lists")
    paths = {}
    for split, runs in splits.items():
        for run in runs:
            if not run or Path(run).name != run or run in {".", ".."} or run in paths:
                raise ValueError(f"Invalid or repeated run in subset manifest: {run}")
            path = Path(settings["training"][f"{split}_split"]).resolve() / run
            if not path.is_dir():
                raise FileNotFoundError(path)
            paths[run] = (split, path)
    return paths


def disparity_catalog(run, path, settings, prepared_dir):
    depth_dir = settings["sensor"].get("depth_dir", "depth_left_sgbm")
    if depth_dir != "depth_left_sgbm":
        raise ValueError("Retraining requires calibrated depth_left_sgbm disparity")
    products = frame_catalog(path / depth_dir, {".npy"})
    if prepared_dir is not None:
        additional = frame_catalog(Path(prepared_dir) / run / depth_dir, {".npy"})
        products = {**additional, **products}
    return products


def _fingerprint(paths):
    digest = hashlib.sha256()
    for path in paths:
        stat = path.stat()
        digest.update(f"{path.name}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def _single_path(directory, pattern):
    matches = sorted(directory.glob(pattern))
    if len(matches) != 1:
        raise ValueError(f"Expected one {pattern} in {directory}, found {len(matches)}")
    return matches[0]


def load_trajectory(run, source_split, path, settings, prepared_dir):
    color = frame_catalog(path / "image_left_color", {".jpg", ".jpeg", ".png"})
    if not color:
        raise FileNotFoundError(f"No left images in {path / 'image_left_color'}")
    disparity = disparity_catalog(run, path, settings, prepared_dir)
    missing = sorted(color.keys() - disparity.keys())
    if missing:
        raise FileNotFoundError(
            f"{run} is missing {len(missing)} selected SGBM disparities, starting at {missing[:5]}"
        )
    image_timestamps = path / "image_left_color" / "timestamps.txt"
    gps_timestamps = path / "gps_odom" / "timestamps.txt"
    gps_path = _single_path(path / "gps_odom", "*odometry.npy")
    tvo_path = _single_path(path / "tartanvo_odom", "*odometry.npy")
    timestamps = np.loadtxt(image_timestamps, ndmin=1)
    gps_times = np.loadtxt(gps_timestamps, ndmin=1)
    gps = np.load(gps_path, allow_pickle=False)
    tvo = load_local_poses(tvo_path)
    if timestamps.shape != (len(color),) or not np.isfinite(timestamps).all():
        raise ValueError(f"{run}: image timestamps do not match the left frame inventory")
    if len(tvo) < len(color):
        raise ValueError(f"{run}: the selected TartanVO row pairing cannot cover the left images")
    if gps.ndim != 2 or gps.shape[1] < 7 or gps_times.shape != (len(gps),):
        raise ValueError(f"{run}: GPS timestamps and poses do not match")
    gps_times, gps, gps_timestamp_repairs = clean_gps_timestamps(gps_times, gps)
    if len(gps_times) < 2:
        raise ValueError(f"{run}: fewer than two distinct, finite GPS timestamps")
    if all(stem.isdecimal() for stem in color):
        frame_stems = sorted(color, key=int)
    else:
        frame_stems = sorted(color)
    color_files = [color[stem] for stem in frame_stems]
    disparity_files = [disparity[stem] for stem in frame_stems]
    inventory = {
        "run": run,
        "source_split": source_split,
        "path": str(path),
        "tvo_path": str(tvo_path),
        "gps_timestamp_repairs": gps_timestamp_repairs,
        "frame_ids": frame_stems,
        "color_files": [str(filename) for filename in color_files],
        "disparity_files": [str(filename) for filename in disparity_files],
        "metadata_sha256": {
            filename.name + "/" + filename.parent.name: hashlib.sha256(filename.read_bytes()).hexdigest()
            for filename in (image_timestamps, gps_timestamps, gps_path, tvo_path)
        },
        "frame_inventory_fingerprint": _fingerprint(color_files + disparity_files),
    }
    return inventory, timestamps, gps_times, gps, tvo


def clean_gps_timestamps(timestamps, poses):
    finite = np.isfinite(timestamps)
    valid_times = timestamps[finite]
    valid_poses = poses[finite]
    order = np.argsort(valid_times, kind="stable")
    times = valid_times[order]
    sorted_poses = valid_poses[order]
    _, starts, count = np.unique(times, return_index=True, return_counts=True)
    selected = starts + count - 1
    return times[selected], sorted_poses[selected], {
        "invalid_timestamps": int((~finite).sum()),
        "backward_timestamp_steps": int((np.diff(valid_times) < 0).sum()),
        "duplicate_timestamps": len(times) - len(starts),
    }


def load_local_poses(path):
    poses = np.load(path, allow_pickle=False).astype(np.float64)
    if poses.ndim != 2 or poses.shape[1] < 7:
        raise ValueError(f"Expected cumulative TartanVO position and xyzw quaternion in {path}")
    return np.vstack((np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float64), poses[:, :7]))


def synchronize_gps(image_times, gps_times, gps, maximum_speed_mps, gps_gap_seconds):
    image_times = np.asarray(image_times, dtype=np.float64)
    gps_times = np.asarray(gps_times, dtype=np.float64)
    gps = np.asarray(gps, dtype=np.float64)
    east_north = np.abs(gps[:, :2])[:, ::-1]
    quaternion = gps[:, 3:7]
    point_valid = np.isfinite(east_north).all(axis=1) & np.isfinite(quaternion).all(axis=1)
    point_valid &= np.linalg.norm(quaternion, axis=1) > 0
    delta = np.diff(gps_times)
    speed = np.linalg.norm(np.diff(east_north, axis=0), axis=1) / delta
    jumps = (speed > maximum_speed_mps) & point_valid[:-1] & point_valid[1:]
    jump_neighbors = np.r_[False, jumps] | np.r_[jumps, False]
    point_valid &= ~jump_neighbors
    interval = np.clip(np.searchsorted(gps_times, image_times, side="right") - 1, 0, len(delta) - 1)
    in_gps_range = (image_times >= gps_times[0]) & (image_times <= gps_times[-1])
    valid = in_gps_range & point_valid[interval] & point_valid[interval + 1]
    valid &= delta[interval] <= gps_gap_seconds
    position = np.full((len(image_times), 2), np.nan)
    yaw = np.full(len(image_times), np.nan)
    left = interval[valid]
    alpha = (image_times[valid] - gps_times[left]) / delta[left]
    position[valid] = east_north[left] + alpha[:, None] * (east_north[left + 1] - east_north[left])
    if left.size:
        first = Rotation.from_quat(quaternion[left])
        last = Rotation.from_quat(quaternion[left + 1])
        rotation = first * Rotation.from_rotvec(alpha[:, None] * (first.inv() * last).as_rotvec())
        north_east_heading = rotation.inv().as_matrix()[:, :2, 0]
        yaw[valid] = np.arctan2(north_east_heading[:, 1], north_east_heading[:, 0])
    return position, yaw, valid, int(jumps.sum())


def index_trajectory(inventory, timestamps, gps_times, gps, tvo, map_geometry, options):
    origin, resolution, map_shape, crop_size = map_geometry
    east_north, yaw, gps_valid, gps_jumps = synchronize_gps(
        timestamps, gps_times, gps, options["maximum_speed_mps"], options["gps_gap_seconds"]
    )
    ground_truth_px = (east_north - origin) / resolution
    pose_valid = np.isfinite(tvo).all(axis=1) & (np.linalg.norm(tvo[:, 3:7], axis=1) > 0)
    pose_valid = pose_valid[:len(timestamps)]
    bad_time_gap = np.diff(timestamps) > options["max_frame_gap_s"]
    non_increasing_frames = np.r_[False, timestamps[1:] <= np.maximum.accumulate(timestamps)[:-1]]
    frame_ids = inventory["frame_ids"]
    if all(frame_id.isdecimal() for frame_id in frame_ids):
        bad_time_gap |= np.diff([int(frame_id) for frame_id in frame_ids]) != 1
    counts = {
        "left_frames": len(timestamps),
        "gps_jump_intervals": gps_jumps,
        "non_increasing_camera_frames": int(non_increasing_frames.sum()),
        "invalid_gps_windows": 0,
        "invalid_visual_odometry_windows": 0,
        "discontinuous_windows": 0,
        "stationary_windows": 0,
        "map_boundary_windows": 0,
        "kept_windows": 0,
    }
    margin = (crop_size / 2 + crop_size / 3
              + options["max_translation_m"] / np.abs(resolution) + 1)
    map_size = np.asarray(map_shape[:2])[::-1]
    windows = []
    for end in range(options["window_size"] - 1, len(timestamps), options["stride"]):
        start = end + 1 - options["window_size"]
        if bad_time_gap[start:end].any() or non_increasing_frames[start:end + 1].any():
            counts["discontinuous_windows"] += 1
            continue
        if not gps_valid[start:end + 1].all():
            counts["invalid_gps_windows"] += 1
            continue
        if not pose_valid[start:end + 1].all():
            counts["invalid_visual_odometry_windows"] += 1
            continue
        distance = np.linalg.norm(east_north[end] - east_north[start])
        if distance < options["stationary_speed_mps"] * (timestamps[end] - timestamps[start]):
            counts["stationary_windows"] += 1
            continue
        if (ground_truth_px[end] < margin).any() or (ground_truth_px[end] >= map_size - margin).any():
            counts["map_boundary_windows"] += 1
            continue
        run = inventory["run"]
        windows.append({
            "id": f"{run}/{end:08d}",
            "run": run,
            "source_split": inventory["source_split"],
            "frame_indices": list(range(start, end + 1)),
            "timestamp": float(timestamps[end]),
            "ground_truth_px": ground_truth_px[end].tolist(),
            "utm_en": east_north[end].tolist(),
            "heading_rad": float(yaw[end]),
            "local_pose": tvo[end].tolist(),
        })
    counts["kept_windows"] = len(windows)
    return windows, counts


def _route_overlap(reference, query, crop_radius_m, *, v2=False):
    if not reference or not query:
        return None
    points = np.asarray([window["utm_en"] for window in reference])
    targets = np.asarray([window["utm_en"] for window in query])
    tree = cKDTree(points)
    metres, _ = tree.query(targets)
    pixel_aligned_distance, _ = tree.query(targets, p=np.inf)
    report = {
        "minimum_window_center_distance_m": float(metres.min()),
        "median_nearest_window_center_distance_m": float(np.median(metres)),
        "query_windows": len(query),
        "query_windows_with_possible_training_crop_overlap": int((pixel_aligned_distance < 2 * crop_radius_m).sum()),
        "maximum_crop_radius_m": float(crop_radius_m),
    }
    if v2:
        report.update(
            query_windows_with_training_center_within_100_m=int((metres < 100).sum()),
            minimum_window_center_chebyshev_distance_m=float(pixel_aligned_distance.min()),
            crop_overlap_center_threshold_m=2 * crop_radius_m,
        )
    return report


def validate_v2_index(index):
    if index.get("protocol") != "v2" or (index["settings"]["window_size"], index["settings"]["stride"]) != (8, 8):
        raise ValueError("The v2 protocol requires a v2 index of nonoverlapping eight-frame windows")
    if index["validation_holdout_run"] is not None or index["validation_spatial_buffer_m"] != 0:
        raise ValueError("The v2 protocol uses the official validation drives and reports their overlap")
    membership = index["source_membership"]
    # 15 / 2 / 3 trajectories is the split size of the BEVLoc paper; 10 / 2 / more than 3 is the first v2 subset.
    sizes = tuple(len(membership[split]) for split in ("train", "val", "test"))
    if sizes != (15, 2, 3) and not (sizes[:2] == (10, 2) and sizes[2] > 3):
        raise ValueError("The v2 protocol requires 15 training, 2 validation, and 3 test runs (or the first 10 / 2 / more than 3 subset)")
    if "turnpike_flat_2023-09-12-13-42-26" in membership["test"]:
        raise ValueError("The v2 test split excludes the Turnpike run")
    for split, runs in membership.items():
        if {window["run"] for window in index["splits"][split]} != set(runs):
            raise ValueError(f"The v2 {split} split must contain indexed windows for every manifest run")
    overlap = index["route_overlap"]["test"]
    if (overlap["query_windows_with_training_center_within_100_m"] != 0
            or overlap["query_windows_with_possible_training_crop_overlap"] != 0):
        raise ValueError(
            "The v2 test split must have zero windows within 100 m of train and zero possible training crop overlaps"
        )


def build_window_index(settings, manifest, map_origin_xy, map_resolution_xy, map_shape,
                       holdout_run=None, spatial_buffer_m=0.0, prepared_dir=None):
    paths = trajectory_paths(settings, manifest)
    if holdout_run is not None and holdout_run not in manifest["splits"]["train"]:
        raise ValueError(f"Validation holdout must be an approved training run: {holdout_run}")
    origin = np.asarray(map_origin_xy, dtype=np.float64)
    resolution = np.asarray(map_resolution_xy, dtype=np.float64)
    crop_size = np.asarray(settings["coarse_crop_size"], dtype=np.float64)
    if (not np.isfinite(origin).all() or not np.allclose(resolution, (0.3, -0.3))
            or tuple(crop_size) != (384, 384) or min(map_shape[:2]) <= 0):
        raise ValueError("Retraining requires a north-up 0.3 m/px UTM map and 384×384 px crops")
    cfg = settings.get("retrain", {})
    v2 = cfg.get("protocol") == "v2"
    options = {
        "window_size": 8,
        "stride": int(cfg.get("window_stride", 8 if v2 else 1)),
        "max_frame_gap_s": float(settings.get("eval", {}).get("max_frame_gap_s", 0.15)),
        "maximum_speed_mps": float(cfg.get("maximum_speed_mps", 15.0)),
        "gps_gap_seconds": float(cfg.get("gps_gap_seconds", 0.5)),
        "stationary_speed_mps": float(cfg.get("stationary_speed_mps", 0.25)),
        "max_translation_m": float(cfg.get("translation_m", 1.0)),
    }
    if (not np.isfinite([*options.values(), spatial_buffer_m]).all()
            or options["stride"] < 1
            or min(options["max_frame_gap_s"], options["maximum_speed_mps"], options["gps_gap_seconds"]) <= 0
            or min(options["stationary_speed_mps"], options["max_translation_m"], spatial_buffer_m) < 0):
        raise ValueError("Invalid window cleaning or spatial buffer settings")
    windows = {split: [] for split in ("train", "val", "test")}
    inventories = {}
    counts = {}
    for run, (source_split, path) in paths.items():
        if source_split == "val" and holdout_run is not None:
            continue
        split = "val" if run == holdout_run else source_split
        inventory, timestamps, gps_times, gps, tvo = load_trajectory(run, source_split, path, settings, prepared_dir)
        entries, stats = index_trajectory(
            inventory, timestamps, gps_times, gps, tvo, (origin, resolution, map_shape, crop_size), options
        )
        inventories[run] = inventory
        counts[run] = stats
        windows[split].extend(entries)
    if not windows["val"]:
        raise ValueError("No cleaned validation windows")
    if spatial_buffer_m > 0 and windows["train"]:
        tree = cKDTree([window["utm_en"] for window in windows["val"]])
        distances, _ = tree.query([window["utm_en"] for window in windows["train"]], p=np.inf)
        for window, distance in zip(windows["train"], distances):
            run_counts = counts[window["run"]]
            run_counts["spatial_buffer_windows"] = run_counts.get("spatial_buffer_windows", 0) + int(distance < spatial_buffer_m)
        windows["train"] = [window for window, distance in zip(windows["train"], distances) if distance >= spatial_buffer_m]
    crop_radius_m = float((crop_size[0] / 2 + crop_size[0] / 3) * resolution[0] + options["max_translation_m"])
    if cfg.get("remove_evaluation_windows_near_train") and windows["train"]:
        # An evaluation crop must not overlap any training crop, so validation and test show unseen places only.
        tree = cKDTree([window["utm_en"] for window in windows["train"]])
        for split in ("val", "test"):
            distances, _ = tree.query([window["utm_en"] for window in windows[split]], p=np.inf)
            for window, distance in zip(windows[split], distances):
                run_counts = counts[window["run"]]
                run_counts["near_train_windows"] = run_counts.get("near_train_windows", 0) + int(distance < 2 * crop_radius_m)
            windows[split] = [w for w, distance in zip(windows[split], distances) if distance >= 2 * crop_radius_m]
        for run_counts in counts.values():
            if "near_train_windows" in run_counts:
                run_counts["kept_windows"] -= run_counts["near_train_windows"]
    if not all(windows.values()):
        raise ValueError("A cleaned training, validation or test split is empty")
    index = {
        "schema_version": 1,
        "subset_id": manifest.get("subset_id"),
        "source_membership": manifest["splits"],
        "validation_holdout_run": holdout_run,
        "validation_spatial_buffer_m": spatial_buffer_m,
        "settings": options,
        "map": {"origin_xy": origin.tolist(), "resolution_xy": resolution.tolist(), "shape_hw": list(map_shape[:2])},
        "runs": inventories,
        "window_counts": counts,
        "split_counts": {split: len(entries) for split, entries in windows.items()},
        "route_overlap": {split: _route_overlap(windows["train"], windows[split], crop_radius_m, v2=v2)
                          for split in ("val", "test")},
        "splits": windows,
    }
    if v2:
        index["protocol"] = "v2"
    return index


def window_index_id(index):
    payload = json.dumps(index, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()
