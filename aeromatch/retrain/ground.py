from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from math import prod
from pathlib import Path
import tempfile
from threading import local

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from aeromatch.retrain.windows import disparity_catalog, frame_catalog, load_local_poses, trajectory_paths, window_index_id


def _atomic_write(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def prepare_disparities(settings, manifest, out_dir, split_names=("train", "val", "test"), *, workers=1):
    import cv2

    paths = trajectory_paths(settings, manifest)
    if not set(split_names) <= set(manifest["splits"]):
        raise ValueError(f"Unknown split in {split_names}")
    if workers < 1:
        raise ValueError("Stereo preparation needs at least one CPU worker")
    output = Path(out_dir).resolve()
    if any(output == path.resolve() or path.resolve() in output.parents for _, path in paths.values()):
        raise ValueError("Use a separate directory for generated disparities")

    thread = local()

    def prepare_frame(pair):
        left_path, right_path, destination = pair
        if not hasattr(thread, "matcher"):
            thread.matcher = cv2.StereoSGBM_create(
                minDisparity=0, numDisparities=64, blockSize=5, P1=200, P2=800, disp12MaxDiff=1,
                uniquenessRatio=10, speckleWindowSize=100, speckleRange=2, preFilterCap=63,
                mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
            )
        left_image = cv2.imread(str(left_path), cv2.IMREAD_GRAYSCALE)
        right_image = cv2.imread(str(right_path), cv2.IMREAD_GRAYSCALE)
        if left_image is None or right_image is None or left_image.shape != right_image.shape:
            raise ValueError(f"Invalid stereo pair for {left_path} and {right_path}")
        right_shifted = np.zeros_like(right_image)
        right_shifted[1:] = right_image[:-1]
        disparity = thread.matcher.compute(left_image, right_shifted).astype(np.float32) / 16.0
        disparity[disparity <= 0] = 0.0
        _atomic_write(destination, lambda stream: np.save(stream, disparity, allow_pickle=False))
        return 1

    image_suffixes = {".jpg", ".jpeg", ".png"}
    output.mkdir(parents=True, exist_ok=True)
    report = {}
    with (output / ".depth-build.lock").open("a") as lock, ThreadPoolExecutor(max_workers=workers) as executor:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for run, (split, path) in paths.items():
            if split not in split_names:
                continue
            left = frame_catalog(path / "image_left_color", image_suffixes)
            if not left:
                raise FileNotFoundError(f"No left images in {path / 'image_left_color'}")
            downloaded = frame_catalog(output / run / "image_right", image_suffixes)
            right = {**downloaded, **frame_catalog(path / "image_right", image_suffixes)}
            existing = disparity_catalog(run, path, settings, output)
            absent = left.keys() - existing.keys()
            destination = output / run / "depth_left_sgbm"
            pairs = ((left[stem], right[stem], destination / f"{stem}.npy")
                     for stem in sorted(absent & right.keys()))
            report[run] = {
                "left": len(left),
                "reused": len(left) - len(absent),
                "created": sum(executor.map(prepare_frame, pairs)),
                "missing_right": sorted(absent - right.keys()),
            }
    return report


class FrozenGroundEncoder(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        if name == "dinov2-base":
            from transformers import Dinov2Backbone

            self.backbone = Dinov2Backbone.from_pretrained("facebook/dinov2-base", out_features=["stage12"])
        else:
            from torchvision.models import ResNet101_Weights, resnet101

            network = resnet101(weights=ResNet101_Weights.IMAGENET1K_V1)
            self.backbone = nn.Sequential(network.conv1, network.bn1, network.relu, network.maxpool,
                                          network.layer1, network.layer2)
            if name != "resnet101-layer2":
                self.layer3 = network.layer3
        self.requires_grad_(False)
        self.eval()

    def forward(self, image):
        image = (image - self.mean) / self.std
        if self.name == "dinov2-base":
            return self.backbone(image).feature_maps[-1]
        layer2 = self.backbone(image)
        if self.name == "resnet101-layer2":
            return layer2
        layer3 = self.layer3(layer2)
        if self.name == "resnet101-layer2-layer3":
            aligned = F.interpolate(layer2, size=layer3.shape[-2:], mode="area")
            return torch.cat((aligned, layer3), dim=1)
        return layer3


_GROUND_ENCODERS = {
    "resnet101-layer2": (512, (384, 512), "ResNet101_Weights.IMAGENET1K_V1"),
    "resnet101-layer3": (1024, (384, 512), "ResNet101_Weights.IMAGENET1K_V1"),
    "resnet101-layer2-layer3": (1536, (384, 512), "ResNet101_Weights.IMAGENET1K_V1"),
    "dinov2-base": (768, (378, 504), "facebook/dinov2-base:stage12"),
}


def load_frame(color_path, disparity_path, sensor, image_shape):
    import cv2

    image = cv2.imread(str(color_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read RGB frame {color_path}")
    disparity = np.load(disparity_path, allow_pickle=False).astype(np.float32)
    if disparity.ndim != 2 or not min(disparity.shape):
        raise ValueError(f"Expected one disparity image in {disparity_path}")
    height, width = image_shape
    original_h, original_w = image.shape[:2]
    calibration = np.array(sensor["K"], dtype=np.float64)
    scale = np.diag([width / original_w, height / original_h, 1])
    intrinsics = scale @ calibration
    disparity_focal = calibration[0, 0] * disparity.shape[1] / original_w
    depth = np.zeros_like(disparity)
    valid = np.isfinite(disparity) & (disparity > 0)
    np.divide(disparity_focal * sensor["bl_m"], disparity, out=depth, where=valid)
    depth[(depth < sensor["min_depth"]) | (depth > sensor["max_depth"]) | ~np.isfinite(depth)] = 0
    depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
    image = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (width, height), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(image).permute(2, 0, 1), torch.from_numpy(depth), intrinsics


def _project_samples(depth, image_to_ego, heading, grid_size, voxel_size):
    height, width = depth.shape
    cols, rows, levels = grid_size
    east_resolution, north_resolution, vertical_resolution = voxel_size
    y, x = torch.where(torch.isfinite(depth) & (depth > 0))
    d = depth[y, x]
    camera_points = torch.stack((x * d, y * d, d, torch.ones_like(d)))
    x_ego, y_ego, z_ego = image_to_ego @ camera_points
    cos_heading, sin_heading = np.cos(heading), np.sin(heading)
    north = cos_heading * x_ego - sin_heading * y_ego
    east = sin_heading * x_ego + cos_heading * y_ego
    coordinates = torch.stack((cols / 2 + east / east_resolution, rows / 2 - north / north_resolution,
                               levels / 2 + z_ego / vertical_resolution), dim=-1)
    limits = coordinates.new_tensor(grid_size)
    valid = ((coordinates >= 0) & (coordinates < limits)).all(dim=-1)
    grid = torch.stack(((2 * x[valid] + 1) / width - 1, (2 * y[valid] + 1) / height - 1), dim=-1)
    return grid, coordinates[valid]


def _voxel_ids(coordinates, grid_size):
    col, row, level = coordinates.unbind(dim=-1)
    cols, _, levels = grid_size
    return (row * cols + col) * levels + level


def project_voxels(depth, image_to_ego, heading, grid_size, voxel_size):
    grid, coordinates = _project_samples(depth, image_to_ego, heading, grid_size, voxel_size)
    return grid, _voxel_ids(coordinates.floor().long(), grid_size)


def _sample_features(features, sample_grid):
    return F.grid_sample(features.float().unsqueeze(0), sample_grid.view(1, 1, -1, 2),
                         mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0].T


def pool_voxels(features, sample_grid, voxel_ids, grid_size, pooling, height_pooling):
    channels = features.shape[0]
    if voxel_ids.numel() == 0:
        return features.new_empty((0, channels)), voxel_ids, voxel_ids
    sampled = _sample_features(features, sample_grid)
    voxel_ids, order = voxel_ids.sort(stable=True)
    unique, lengths = torch.unique_consecutive(voxel_ids, return_counts=True)
    values = torch.segment_reduce(sampled[order].contiguous(), "sum", lengths=lengths)
    values = _pool_contributions(values, lengths, pooling)
    bev, cells, inverse = _pool_height(values, unique, grid_size[2], height_pooling)
    sample_counts = lengths.new_zeros(len(cells)).scatter_add_(0, inverse, lengths)
    return bev, cells, sample_counts


def _pool_contributions(values, mass, pooling):
    if pooling == "mean":
        return values / mass[:, None]
    if pooling == "log1p_sum":
        return values.sign() * values.abs().log1p()
    raise ValueError(f"Unknown voxel pooling: {pooling}")


def _pool_height(values, voxels, levels, height_pooling):
    cells, inverse = (voxels // levels).unique_consecutive(return_inverse=True)
    channels = values.shape[1]
    if height_pooling == "max":
        bev = values.new_full((len(cells), channels), -torch.inf)
        bev.scatter_reduce_(0, inverse[:, None].expand(-1, channels), values, reduce="amax")
    elif height_pooling == "mean":
        bev = values.new_zeros((len(cells), channels)).index_add_(0, inverse, values)
        bev = bev / torch.bincount(inverse)[:, None]
    else:
        raise ValueError(f"Unknown height pooling: {height_pooling}")
    return bev, cells, inverse


def _trilinear_weights(coordinates, grid_size):
    centers = coordinates - 0.5
    lower = centers.floor()
    sizes = lower.new_tensor(grid_size, dtype=torch.long)
    lower_index = lower.long()
    upper_fraction = torch.where((lower_index >= 0) & (lower_index + 1 < sizes), centers - lower, 0.0)
    lower_index = lower_index.clamp_min(0)
    offsets = lower_index.new_tensor(((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1),
                                      (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)))
    neighbors = torch.minimum(lower_index[:, None, :] + offsets, sizes - 1)
    weights = torch.where(offsets.bool(), upper_fraction[:, None, :], 1 - upper_fraction[:, None, :]).prod(dim=-1)
    return _voxel_ids(neighbors, grid_size), weights


def _trilinear_plan(coordinates, grid_size):
    neighbors, weights = _trilinear_weights(coordinates, grid_size)
    voxel_mass = weights.new_zeros(prod(grid_size))
    groups = []
    for ids, coefficients in zip(neighbors.unbind(dim=-1), weights.unbind(dim=-1)):
        points = torch.where(coefficients > 0)[0]
        if points.numel() == 0:
            continue
        sorted_ids, order = ids[points].sort(stable=True)
        voxels, lengths = torch.unique_consecutive(sorted_ids, return_counts=True)
        points = points[order]
        sorted_weights = coefficients[points]
        voxel_mass.index_add_(0, voxels, torch.segment_reduce(sorted_weights, "sum", lengths=lengths))
        groups.append((points, sorted_weights, voxels, lengths))
    return torch.where(voxel_mass > 0)[0], voxel_mass, groups


def _pool_trilinear(features, sample_grid, plan, grid_size, pooling, height_pooling):
    voxels, voxel_mass, groups = plan
    channels = features.shape[0]
    if voxels.numel() == 0:
        return features.new_empty((0, channels)), voxels, voxel_mass.new_empty(0)
    sampled = _sample_features(features, sample_grid)
    sums = sampled.new_zeros((len(voxel_mass), channels))
    for points, weights, targets, lengths in groups:
        contributions = sampled[points].contiguous()
        contributions.mul_(weights[:, None])
        sums.index_add_(0, targets, torch.segment_reduce(contributions, "sum", lengths=lengths))
    mass = voxel_mass[voxels]
    values = _pool_contributions(sums[voxels], mass, pooling)
    bev, cells, inverse = _pool_height(values, voxels, grid_size[2], height_pooling)
    cell_mass = mass.new_zeros(len(cells)).index_add_(0, inverse, mass)
    return bev, cells, cell_mass


def cache_path(cache_dir, window_id):
    return Path(cache_dir) / "windows" / f"{window_id}.npz"


def load_cached_bev(path, black=False):
    path = Path(path)
    with np.load(path, allow_pickle=False) as cached:
        frames, channels, rows, cols = map(int, cached["shape"])
        key = "black" if black else "real"
        if key not in cached:
            raise ValueError(f"Missing {key} ground input in {path}")
        cells = cached["cells"]
        output = np.zeros((frames * rows * cols, channels), dtype=np.float16)
        output[cells] = cached[key]
    return output.reshape(frames, rows, cols, channels).transpose(0, 3, 1, 2)


def ground_cache_metadata(cache_dir):
    return json.loads((Path(cache_dir) / "metadata.json").read_text())


def _lift_window(frame_data, black, local_poses, heading, grid_size, voxel_size, pooling, height_pooling,
                 voxel_assignment="hard"):
    from roboteye.ground_robot import Frames

    from aeromatch.utils.local_odom import LocalOdomWrapper

    wrapper = LocalOdomWrapper(frame_data[0][2])
    _, frames = wrapper.process(torch.from_numpy(local_poses), cumulative=True)
    real_values, black_values, cells, counts = [], [], [], []
    cols, rows, levels = grid_size
    masses = []
    for frame_index, (robot, (features, depth, intrinsics)) in enumerate(zip(frames, frame_data)):
        _, extrinsic, motion = robot.get_P(Frames.IMG_FRAME, Frames.WORLD_FRAME)
        inverse_camera = np.eye(4)
        inverse_camera[:3, :3] = np.linalg.inv(intrinsics)
        image_to_ego = np.asarray(motion) @ np.asarray(extrinsic) @ inverse_camera
        transform = torch.as_tensor(image_to_ego[:3], dtype=depth.dtype, device=depth.device)
        if voxel_assignment == "trilinear":
            sample_grid, coordinates = _project_samples(depth, transform, heading, grid_size, voxel_size)
            plan = _trilinear_plan(coordinates, grid_size)
            real, cell_ids, cell_mass = _pool_trilinear(features, sample_grid, plan, grid_size, pooling, height_pooling)
            hard_cells = _voxel_ids(coordinates.floor().long(), grid_size) // levels
            sample_counts = torch.bincount(hard_cells, minlength=rows * cols)[cell_ids]
            masses.append(cell_mass.cpu().numpy())
            if black is not None:
                value, _, _ = _pool_trilinear(black, sample_grid, plan, grid_size, pooling, height_pooling)
                black_values.append(value.to(device="cpu", dtype=torch.float16).numpy())
        else:
            sample_grid, voxel_ids = project_voxels(depth, transform, heading, grid_size, voxel_size)
            real, cell_ids, sample_counts = pool_voxels(
                features, sample_grid, voxel_ids, grid_size, pooling, height_pooling
            )
            if black is not None:
                value, _, _ = pool_voxels(black, sample_grid, voxel_ids, grid_size, pooling, height_pooling)
                black_values.append(value.to(device="cpu", dtype=torch.float16).numpy())
        real_values.append(real.to(device="cpu", dtype=torch.float16).numpy())
        cells.append((cell_ids + frame_index * rows * cols).cpu().numpy())
        counts.append(sample_counts.cpu().numpy())
    payload = {
        "shape": np.asarray([len(frames), frame_data[0][0].shape[0], rows, cols]),
        "cells": np.concatenate(cells).astype(np.int32),
        "samples": np.concatenate(counts).astype(np.int32),
        "real": np.concatenate(real_values),
    }
    if masses:
        payload["sample_mass"] = np.concatenate(masses).astype(np.float32)
    if black_values:
        payload["black"] = np.concatenate(black_values)
    return payload


@torch.inference_mode()
def build_ground_cache(index, settings, cache_dir, *, device, split_names=("train", "val", "test"),
                       backbone="resnet101-layer3", pooling="mean", black=True, orientation="north_up",
                       batch_frames=8, max_windows_per_split=None, voxel_assignment="hard"):
    if backbone not in _GROUND_ENCODERS:
        raise ValueError(f"Unknown ground backbone: {backbone}")
    if orientation not in {"north_up", "ego"} or pooling not in {"mean", "log1p_sum"}:
        raise ValueError("Invalid ground cache orientation or pooling")
    if voxel_assignment not in {"hard", "trilinear"}:
        raise ValueError(f"Unknown voxel assignment: {voxel_assignment}")
    if batch_frames < 1 or (max_windows_per_split is not None and max_windows_per_split < 1):
        raise ValueError("Frame batch size and window cap must be positive")
    grid_size = tuple(settings["grid_size"])
    voxel_size = tuple(settings["voxel_size"])
    sensor = settings["sensor"]
    if (grid_size[:2] != (32, 32) or len(grid_size) != 3 or grid_size[2] <= 0
            or not np.allclose(voxel_size[:2], (0.3, 0.3)) or len(voxel_size) != 3 or voxel_size[2] <= 0
            or sensor["min_depth"] != 2.5 or sensor["max_depth"] != 40 or sensor["bl_m"] <= 0):
        raise ValueError("Expected a 32×32 BEV at 0.3 m/voxel and calibrated 2.5–40 m SGBM depth")
    height_pooling = settings.get("retrain", {}).get("height_pooling", "max")
    if height_pooling not in {"max", "mean"}:
        raise ValueError(f"Invalid height pooling {height_pooling}")
    channels, image_shape, weights = _GROUND_ENCODERS[backbone]
    metadata = {
        "schema_version": 1,
        "index_id": window_index_id(index),
        "backbone": backbone,
        "weights": weights,
        "channels": channels,
        "image_shape": list(image_shape),
        "grid_size": list(grid_size),
        "voxel_size": list(voxel_size),
        "voxel_pooling": pooling,
        "height_pooling": height_pooling,
        "orientation": orientation,
        "black": black,
        "sensor": sensor,
    }
    if voxel_assignment == "trilinear":
        metadata["voxel_assignment"] = voxel_assignment
        metadata["sample_mass"] = "sum of trilinear weights in each BEV cell"
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    metadata_path = directory / "metadata.json"
    with (directory / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if metadata_path.exists():
            if ground_cache_metadata(directory) != metadata:
                raise ValueError(f"Ground cache settings differ from existing metadata in {directory}")
        else:
            _atomic_write(metadata_path, lambda stream: stream.write(json.dumps(metadata, indent=2).encode()))
        selected = [
            window for split in split_names
            for window in index["splits"][split][:max_windows_per_split]
        ]
        pending = [window for window in selected if not cache_path(directory, window["id"]).is_file()]
        if not pending:
            return {"present": len(selected), "created": 0, "metadata": metadata}
        encoder = FrozenGroundEncoder(backbone).to(device)
        black_features = None
        if black:
            black_features = encoder(torch.zeros(1, 3, *image_shape, device=device))[0].float()
        frame_cache = OrderedDict()
        current_run = None
        created = 0
        for position, window in enumerate(pending):
            run = window["run"]
            if run != current_run:
                current_run = run
                inventory = index["runs"][run]
                local_poses = load_local_poses(inventory["tvo_path"])
                frame_cache.clear()
            near = pending[position:position + batch_frames]
            next_frames = list(dict.fromkeys(
                frame for entry in near if entry["run"] == run for frame in entry["frame_indices"]
            ))
            missing = [frame for frame in next_frames if frame not in frame_cache]
            for offset in range(0, len(missing), batch_frames):
                batch = missing[offset:offset + batch_frames]
                frames = [
                    load_frame(inventory["color_files"][frame], inventory["disparity_files"][frame], sensor, image_shape)
                    for frame in batch
                ]
                images = torch.stack([entry[0] for entry in frames]).to(device=device, dtype=torch.float32).div_(255)
                encoded = encoder(images).float()
                for frame, features, (_, depth, intrinsics) in zip(batch, encoded, frames):
                    frame_cache[frame] = features, depth.to(device), intrinsics
            indices = window["frame_indices"]
            payload = _lift_window(
                [frame_cache[frame] for frame in indices],
                black_features,
                local_poses[indices],
                window["heading_rad"] if orientation == "north_up" else 0.0,
                grid_size,
                voxel_size,
                pooling,
                height_pooling,
                voxel_assignment,
            )
            _atomic_write(cache_path(directory, window["id"]), lambda stream: np.savez(stream, **payload))
            created += 1
            if created == 1 or created % 100 == 0:
                print(f"Ground cache {created}/{len(pending)}: {window['id']}", flush=True)
            for frame in tuple(frame_cache):
                if frame < indices[0]:
                    del frame_cache[frame]
        return {"present": len(selected) - created, "created": created, "metadata": metadata}


def save_ground_diagnostic(index, cache_dir, window_id, image_path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from PIL import Image

    window = next(
        (entry for split in index["splits"].values() for entry in split if entry["id"] == window_id),
        None,
    )
    if window is None:
        raise ValueError(f"Unknown window {window_id}")
    inventory = index["runs"][window["run"]]
    path = cache_path(cache_dir, window_id)
    with np.load(path, allow_pickle=False) as cached:
        frames, _, rows, cols = map(int, cached["shape"])
        samples = np.zeros(frames * rows * cols, dtype=np.int32)
        samples[cached["cells"]] = cached["samples"]
    samples = samples.reshape(frames, rows, cols)
    magnitude = np.linalg.norm(load_cached_bev(path).astype(np.float32), axis=1)
    figure = Figure(figsize=(15, 6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(3, frames)
    for column, frame in enumerate(window["frame_indices"]):
        with Image.open(inventory["color_files"][frame]) as rgb:
            axes[0, column].imshow(rgb)
        axes[0, column].set_title(f"Frame {inventory['frame_ids'][frame]}")
        axes[1, column].imshow(np.log1p(samples[column]), vmin=0, vmax=max(1, np.log1p(samples.max())), cmap="magma")
        axes[2, column].imshow(magnitude[column], vmin=0, vmax=max(1, magnitude.max()), cmap="viridis")
        for axis in axes[:, column]:
            axis.set_xticks([])
            axis.set_yticks([])
    for label, axis in zip(("RGB", "Projected stereo points", "Feature magnitude"), axes[:, 0]):
        axis.set_ylabel(label)
    figure.suptitle(f"{window['run']} at {window['timestamp']:.3f} s")
    figure.savefig(image_path, dpi=130)
