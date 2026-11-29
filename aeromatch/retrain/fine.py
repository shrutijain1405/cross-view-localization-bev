import math
from operator import index
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from aeromatch.retrain.aerial import _sha256
from aeromatch.retrain.metrics import nms_order
from aeromatch.retrain.training import (
    Crops, autocast, eval_offsets, load_caches, make_loader, read_checkpoint,
    write_checkpoint, write_json,
)


_CELL_PIXELS = 32
_SPATIAL_BINS = 2
_TRAIN_TEMPERATURE = 0.07
_CHI_SQUARE_95 = 7.814727903251179


class FineMatcher(nn.Module):
    def __init__(self, ground_dim, aerial_dim):
        super().__init__()
        self.ground_head = nn.Sequential(nn.Linear(ground_dim, 512), nn.GELU(), nn.Linear(512, 256))
        self.aerial_head = nn.Sequential(nn.Linear(aerial_dim, 512), nn.GELU(), nn.Linear(512, 256))

    def forward(self, ground, aerial):
        ground = F.normalize(self.ground_head(ground.float()).float(), dim=-1)
        aerial = F.normalize(self.aerial_head(aerial.float()).float(), dim=-1)
        return (ground.unsqueeze(-2) * aerial).sum(dim=-1)


def ground_descriptor(coarse, bev, cached_heading, orientation):
    undo = -torch.as_tensor(cached_heading, device=bev.device) if orientation == "north_up" else None
    features = coarse.ground_features(bev, rotation_rad=undo)
    return F.adaptive_avg_pool2d(features, (_SPATIAL_BINS, _SPATIAL_BINS)).flatten(1)


def _wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _hard_negatives(truth, heading, metres_per_pixel, count, rng):
    batch = len(truth)
    xy_radius = np.sqrt(rng.uniform(2 ** 2, 10 ** 2, size=(batch, count))) / metres_per_pixel
    xy_angle = rng.uniform(-np.pi, np.pi, size=xy_radius.shape)
    delta_xy = np.stack((np.cos(xy_angle), np.sin(xy_angle)), axis=-1) * xy_radius[..., None]
    delta_heading = np.deg2rad(rng.uniform(10, 45, size=xy_radius.shape) * rng.choice((-1, 1), size=xy_radius.shape))
    delta_xy[:, 1::3] = 0
    delta_heading[:, ::3] = 0
    xy = np.concatenate((truth[:, None], truth[:, None] + delta_xy), axis=1)
    angles = np.concatenate((heading[:, None], heading[:, None] + delta_heading), axis=1)
    return xy, _wrap_angle(angles)


def _aerial_descriptors(aerial, xy, angles, device):
    valid = aerial.valid(xy, _CELL_PIXELS, heading_rad=angles)
    features = np.zeros((*valid.shape, aerial.channels * _SPATIAL_BINS ** 2), dtype=np.float16)
    features[valid] = aerial.sample(
        xy[valid], _CELL_PIXELS, heading_rad=angles[valid], spatial_bins=_SPATIAL_BINS
    )
    return torch.from_numpy(features).to(device), torch.from_numpy(valid).to(device)


def _fine_loss(model, coarse, windows, rows, bev, aerial, orientation, mpp, negatives, rng, device,
               train_ground=False):
    selected = [windows[int(row)] for row in rows]
    truth = np.asarray([window["ground_truth_px"] for window in selected], dtype=np.float64)
    heading = np.asarray([window["heading_rad"] for window in selected], dtype=np.float32)
    xy, angle = _hard_negatives(truth, heading, mpp, negatives, rng)
    aerial_features, valid = _aerial_descriptors(aerial, xy, angle, device)
    if not valid[:, 0].all():
        raise ValueError("Fine training positive is outside the aerial map")
    # Joint training lets the fine loss reach the shared ground encoder, as the released code does.
    with torch.set_grad_enabled(train_ground), autocast(device):
        descriptor = ground_descriptor(coarse, bev.to(device), heading, orientation)
    with autocast(device):
        scores = model(descriptor, aerial_features)
    labels = torch.zeros(len(truth), dtype=torch.long, device=device)
    loss = F.cross_entropy(scores.masked_fill(~valid, -torch.inf) / _TRAIN_TEMPERATURE, labels)
    accuracy = (scores.masked_fill(~valid, -torch.inf).argmax(dim=-1) == labels).float().mean()
    return loss, accuracy


@torch.inference_mode()
def search_fine(model, aerial, descriptor, coarse_centers_xy, coarse_scores, prior_heading_rad,
                metres_per_pixel, *, top_k=5, nms_radius_px=0):
    coarse_xy = np.asarray(coarse_centers_xy, dtype=np.float64)
    coarse_scores = np.asarray(coarse_scores, dtype=np.float64)
    if coarse_xy.shape != (len(coarse_scores), 2) or top_k < 1 or metres_per_pixel <= 0:
        raise ValueError("Invalid coarse candidates or fine search parameters")
    keep = np.isfinite(coarse_scores) & np.isfinite(coarse_xy).all(axis=-1)
    if nms_radius_px > 0:
        ranking = nms_order(coarse_scores[keep], coarse_xy[keep], np.ones(int(keep.sum()), dtype=bool), top_k, nms_radius_px)
    else:
        ranking = np.argsort(-coarse_scores[keep], kind="stable")[:top_k]
    xy = coarse_xy[keep][ranking]
    # With NMS, the cells next to a kept cell are suppressed, so the search around each kept cell must reach them.
    reach_m = max(4, 2 * math.ceil(nms_radius_px * metres_per_pixel / 2))
    offsets = np.arange(-reach_m, reach_m + 1, 2, dtype=np.float64) / metres_per_pixel
    dx, dy = np.meshgrid(offsets, offsets)
    xy = xy[:, None] + np.stack((dx, dy), axis=-1).reshape(1, -1, 2)
    xy = np.unique(xy.reshape(-1, 2), axis=0)
    angles = _wrap_angle(prior_heading_rad + np.deg2rad(np.arange(-30, 31, 15)))
    xy = np.broadcast_to(xy[:, None], (len(xy), len(angles), 2))
    angles = np.broadcast_to(angles, xy.shape[:-1])
    valid = aerial.valid(xy, _CELL_PIXELS, heading_rad=angles)
    poses = np.column_stack((xy[valid], angles[valid]))
    if len(poses) == 0:
        return poses, np.empty(0)
    device = next(model.parameters()).device
    features = aerial.sample(poses[:, :2], _CELL_PIXELS, heading_rad=poses[:, 2], spatial_bins=_SPATIAL_BINS)
    with autocast(device):
        aerial_features = torch.from_numpy(features.astype(np.float16)).to(device)[None]
        scores = model(descriptor.reshape(1, -1).to(device), aerial_features)[0].cpu().numpy()
    if not np.isfinite(scores).all():
        raise FloatingPointError("Fine matcher produced nonfinite candidate scores")
    return poses, scores


def _residual_en(candidate_poses, reference, metres_per_pixel):
    residual = np.asarray(candidate_poses, dtype=np.float64) - reference
    residual[..., :2] *= np.array([metres_per_pixel, -metres_per_pixel])
    residual[..., 2] = _wrap_angle(residual[..., 2])
    return residual


def fine_posterior(poses, scores, metres_per_pixel, *, temperature, covariance_scale, candidate_index=None):
    poses = np.asarray(poses, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if poses.shape != scores.shape + (3,) or scores.ndim != 1:
        raise ValueError("Expected one fine score for each x/y/yaw candidate")
    if len(poses) == 0:
        return None
    if not np.isfinite(poses).all() or not np.isfinite(scores).all():
        raise ValueError("Fine posterior requires finite poses and scores")
    scale = np.array([metres_per_pixel, temperature, covariance_scale])
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Fine posterior scale, temperature, and covariance multiplier must be positive")
    weights = (scores - scores.max()) / temperature
    weights = np.exp(weights)
    weights /= weights.sum()
    if candidate_index is None:
        candidate_index = int(weights.argmax())
    else:
        candidate_index = index(candidate_index)
        if not 0 <= candidate_index < len(poses):
            raise ValueError("Fine posterior candidate index is out of range")
    best = poses[candidate_index]
    residuals = _residual_en(poses, best, metres_per_pixel)
    covariance = (residuals * weights[:, None]).T @ residuals
    covariance += np.diag([0.25 ** 2, 0.25 ** 2, np.deg2rad(2) ** 2])
    return {
        "xy_px": best[:2], "yaw_rad": float(best[2]), "probabilities": weights,
        "covariance_en_yaw": covariance * covariance_scale,
    }


@torch.inference_mode()
def _search_split(model, coarse, index, windows, ground_dir, aerial, orientation, device, batch_size,
                  workers, seed, top_k, nms_radius_px=0):
    loader = make_loader(windows, ground_dir, batch_size, workers, device)
    geometry = Crops(index, aerial, windows, orientation)
    heading_from_cache = geometry.headings.copy()
    priors = _wrap_angle(heading_from_cache + eval_offsets(windows, seed + 1, np.deg2rad(15))[:, 0])
    geometry.headings = priors
    offsets = eval_offsets(windows, seed, geometry.radius)
    result = []
    for rows, bev in loader:
        rows = rows.numpy()
        bev = bev.to(device)
        with autocast(device):
            correction = priors[rows] - heading_from_cache[rows] if orientation == "north_up" else None
            if correction is not None:
                correction = torch.as_tensor(correction, dtype=torch.float32, device=device)
            ground = coarse.encode_ground(bev, rotation_rad=correction)
            descriptor = ground_descriptor(coarse, bev, heading_from_cache[rows], orientation)
            features, candidates, _, valid = geometry.sample(rows, offsets[rows], device)
            candidate_features = coarse.encode_aerial(features)
        scores = torch.einsum("bd,bkd->bk", ground, candidate_features).masked_fill(~valid, -torch.inf)
        candidates = candidates.cpu().numpy()
        scores = scores.cpu().numpy()
        for i, row in enumerate(rows):
            result.append(search_fine(model, aerial, descriptor[i], candidates[i], scores[i],
                                      priors[row], geometry.mpp, top_k=top_k, nms_radius_px=nms_radius_px))
    return result


def _truth_pose(window):
    return np.asarray([*window["ground_truth_px"], window["heading_rad"]], dtype=np.float64)


def _calibrate(windows, candidates, mpp):
    temperatures = np.geomspace(0.01, 2.0, 49)
    losses = np.zeros_like(temperatures)
    support = 0
    fit_windows = 0
    for window, (poses, scores) in zip(windows, candidates):
        if len(poses) == 0:
            continue
        residual = _residual_en(poses, _truth_pose(window), mpp)
        distance = (residual[:, :2] ** 2).sum(axis=-1) / (2 ** 2) + (residual[:, 2] / np.deg2rad(15)) ** 2
        nearest = int(distance.argmin())
        logits = (scores - np.max(scores))[:, None] / temperatures
        losses += np.log(np.exp(logits).sum(axis=0)) - logits[nearest]
        support += int(np.linalg.norm(residual[nearest, :2]) <= 2 and abs(residual[nearest, 2]) <= np.deg2rad(15))
        fit_windows += 1
    if fit_windows == 0:
        raise ValueError("Fine covariance calibration needs finite validation predictions")
    temperature = float(temperatures[losses.argmin()])
    values = []
    for window, (poses, scores) in zip(windows, candidates):
        posterior = fine_posterior(poses, scores, mpp, temperature=temperature, covariance_scale=1.0)
        if posterior is not None:
            predicted = np.r_[posterior["xy_px"], posterior["yaw_rad"]]
            error = _residual_en(_truth_pose(window), predicted, mpp)
            values.append(float(error @ np.linalg.solve(posterior["covariance_en_yaw"], error)))
    return {
        "temperature": temperature,
        "covariance_scale": max(1e-3, float(np.quantile(values, 0.95, method="higher")) / _CHI_SQUARE_95),
        "fit_split": "val", "fit_windows": fit_windows,
        "nearest_grid_support_windows": support, "coverage_target": 0.95,
    }


def _summarize_metrics(errors, heading_errors, mahalanobis, cell_metres):
    finite = np.isfinite(errors)
    median = float(np.median(errors))
    result = {
        "windows": len(errors), "predictions": int(finite.sum()), "coverage": float(finite.mean()),
        "median_error_m": median if np.isfinite(median) else None,
        "finite_median_error_m": float(np.median(errors[finite])) if finite.any() else None,
        "finite_rmse_m": float(np.sqrt(np.mean(errors[finite] ** 2))) if finite.any() else None,
        "median_heading_error_deg": float(np.median(heading_errors[finite])) if finite.any() else None,
        "calibrated_95_pct_coverage": float((mahalanobis <= _CHI_SQUARE_95).mean()),
        "random_point_reference_m": 46.0, "coarse_cell_metres": cell_metres,
        "passes_error_thresholds": bool(median < min(46.0, cell_metres)),
    }
    return result


def _fine_report(windows, candidates, mpp, calibration, predictions_out=None):
    errors, heading_errors, mahalanobis = np.full((3, len(windows)), np.inf)
    posterior_weights, row_stops = [], [0]
    estimates = np.full((len(windows), 3), np.nan)
    covariance = np.full((len(windows), 3, 3), np.nan)
    for row, (window, (poses, scores)) in enumerate(zip(windows, candidates)):
        posterior = fine_posterior(poses, scores, mpp, temperature=calibration["temperature"],
                                   covariance_scale=calibration["covariance_scale"])
        row_stops.append(row_stops[-1] + len(poses))
        if posterior is None:
            continue
        estimates[row] = np.r_[posterior["xy_px"], posterior["yaw_rad"]]
        covariance[row] = posterior["covariance_en_yaw"]
        error = _residual_en(_truth_pose(window), estimates[row], mpp)
        errors[row] = np.linalg.norm(error[:2])
        heading_errors[row] = abs(np.rad2deg(error[2]))
        mahalanobis[row] = error @ np.linalg.solve(covariance[row], error)
        posterior_weights.append(posterior["probabilities"])
    cell_metres = _CELL_PIXELS * mpp
    report = _summarize_metrics(errors, heading_errors, mahalanobis, cell_metres)
    runs = np.asarray([window["run"] for window in windows])
    report["per_run"] = {
        run: _summarize_metrics(errors[runs == run], heading_errors[runs == run], mahalanobis[runs == run], cell_metres)
        for run in dict.fromkeys(runs)
    }
    report["calibration"] = calibration
    if predictions_out is not None:
        target = Path(predictions_out)
        target.parent.mkdir(parents=True, exist_ok=True)
        pending = target.with_suffix(target.suffix + ".tmp")
        with pending.open("wb") as output:
            np.savez_compressed(
                output, window_ids=np.asarray([window["id"] for window in windows]),
                row_stops=np.asarray(row_stops), candidate_xy_px_yaw_rad=np.concatenate([p for p, _ in candidates]),
                probability=np.concatenate(posterior_weights) if posterior_weights else np.empty(0),
                estimate_xy_px_yaw_rad=estimates, covariance_en_yaw=covariance,
            )
        pending.replace(target)
        report["posterior_file"] = str(target)
    return report


def _check_identity(record, ground, aerial, coarse_sha):
    if (record["ground_cache"] != ground or record["aerial_cache"] != aerial.metadata
            or record["coarse_sha256"] != coarse_sha):
        raise ValueError("Fine checkpoint requires the original coarse checkpoint and input caches")


def read_fine_checkpoint(path, coarse_checkpoint, ground_metadata, aerial, device):
    record = torch.load(path, map_location="cpu", weights_only=True)
    _check_identity(record, ground_metadata, aerial, _sha256(coarse_checkpoint))
    model = FineMatcher(**record["architecture"]).to(device)
    model.load_state_dict(record["weights"])
    model.eval()
    return model, record


def export_joint_fine(index, ground_dir, ground, aerial, run_dir, args, top_k=5):
    """Calibrate the fine head stored in best.pt and write fine.pt in the format eval-fine reads."""
    run_dir = Path(run_dir)
    coarse_path = run_dir / "best.pt"
    device = torch.device(args.device)
    coarse, record = read_checkpoint(coarse_path, ground, aerial, device)
    coarse.eval()
    model = FineMatcher(**record["fine_architecture"]).to(device)
    model.load_state_dict(record["fine_weights"])
    model.eval()
    config = record["config"]
    smoke = config["smoke"]
    limited = smoke or config["max_train_steps"] is not None
    windows = index["splits"]["val"]
    if smoke:
        windows = windows[:max(args.eval_batch_size, 2)]
    mpp = abs(float(index["map"]["resolution_xy"][0]))
    candidates = _search_split(model, coarse, index, windows, ground_dir, aerial, ground.get("orientation", "north_up"),
                               device, args.eval_batch_size, args.workers, config["seed"], top_k)
    calibration = _calibrate(windows, candidates, mpp)
    result = _fine_report(windows, candidates, mpp, calibration, run_dir / "fine-validation-posteriors.npz")
    result.update(split="val", smoke=smoke, limited=limited, best_epoch=record["best_epoch"])
    if limited:
        result["passes_error_thresholds"] = False
    write_checkpoint(run_dir / "fine.pt", {
        "architecture": record["fine_architecture"], "ground_cache": ground, "aerial_cache": aerial.metadata,
        "coarse_sha256": _sha256(coarse_path), "best_epoch": record["best_epoch"],
        "config": {"top_k": top_k, "smoke": smoke, "limited": limited, "joint": True},
        "weights": record["fine_weights"], "calibration": calibration,
    })
    write_json(run_dir / "fine-validation.json", result)
    return result


def train_fine(index, ground_dir, aerial_dir, coarse_checkpoint, run_dir, args):
    device = torch.device(args.device)
    batch_size, workers, seed = args.batch_size, args.workers, args.seed
    negatives = getattr(args, "negatives", 24)
    top_k = getattr(args, "top_k", 5)
    smoke, resume = getattr(args, "smoke", False), getattr(args, "resume", False)
    max_steps = getattr(args, "max_train_steps", None)
    if min(args.epochs, batch_size, top_k, args.learning_rate) <= 0 or negatives < 3:
        raise ValueError("Fine training options must be positive with at least three negatives")
    if max_steps is not None and max_steps < 1:
        raise ValueError("Maximum fine training steps must be positive")
    ground, aerial = load_caches(index, ground_dir, aerial_dir)
    if aerial.stage != "last":
        raise ValueError("Fine training requires last-stage DINOv2 features")
    coarse, coarse_record = read_checkpoint(coarse_checkpoint, ground, aerial, device)
    coarse.requires_grad_(False).eval()
    orientation = ground.get("orientation", "north_up")
    mpp = abs(float(index["map"]["resolution_xy"][0]))
    sha = _sha256(coarse_checkpoint)
    architecture = dict(ground_dim=256 * _SPATIAL_BINS ** 2, aerial_dim=aerial.channels * _SPATIAL_BINS ** 2)
    coarse_config = coarse_record.get("config", {})
    limited = (smoke or max_steps is not None or coarse_config.get("smoke", False)
               or coarse_config.get("max_train_steps") is not None)
    config = {
        "seed": seed, "epochs": args.epochs, "batch_size": batch_size, "negatives": negatives,
        "learning_rate": args.learning_rate, "top_k": top_k, "smoke": smoke, "max_train_steps": max_steps,
        "limited": limited,
    }
    train_windows = index["splits"]["train"]
    val_windows = index["splits"]["val"]
    if not train_windows or not val_windows:
        raise ValueError("Fine training requires train and validation windows")
    if smoke:
        train_windows = train_windows[:batch_size * (max_steps or 1)]
        val_windows = val_windows[:batch_size]
    validation = make_loader(val_windows, ground_dir, batch_size, workers, device)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    last_path = run_dir / "last.pt"
    if last_path.exists() != resume:
        raise ValueError("Use an unused fine run directory or resume a run with last.pt")
    torch.manual_seed(seed)
    model = FineMatcher(**architecture).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    record = {
        "ground_cache": ground, "aerial_cache": aerial.metadata, "coarse_sha256": sha,
        "architecture": architecture, "config": config, "history": [], "best_loss": float("inf"),
    }
    if resume:
        record = torch.load(last_path, map_location="cpu", weights_only=True)
        _check_identity(record, ground, aerial, sha)
        if record["config"] != config or record["architecture"] != architecture:
            raise ValueError("Resume options differ from the stored fine run")
        model.load_state_dict(record["weights"])
        optimizer.load_state_dict(record["optimizer"])
        scaler.load_state_dict(record["scaler"])

    for epoch in range(len(record["history"]), args.epochs):
        rng = np.random.default_rng(seed + epoch)
        training = make_loader(train_windows, ground_dir, batch_size, workers, device, shuffle=True, seed=seed + epoch)
        seen = 0
        train_loss = 0.0
        model.train()
        for step, (rows, bev) in enumerate(training):
            optimizer.zero_grad(set_to_none=True)
            loss, _ = _fine_loss(
                model, coarse, train_windows, rows, bev, aerial, orientation, mpp, negatives, rng, device
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite fine loss at epoch {epoch + 1}, batch {step + 1}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.detach()) * len(rows)
            seen += len(rows)
            if max_steps is not None and step + 1 >= max_steps:
                break

        model.eval()
        validation_rng = np.random.default_rng(seed + args.epochs)
        val_loss = val_accuracy = 0.0
        with torch.no_grad():
            for rows, bev in validation:
                loss, accuracy = _fine_loss(
                    model, coarse, val_windows, rows, bev, aerial, orientation, mpp, negatives, validation_rng, device
                )
                val_loss += float(loss) * len(rows)
                val_accuracy += float(accuracy) * len(rows)
        val_loss /= len(val_windows)
        if not np.isfinite(val_loss):
            raise FloatingPointError(f"Nonfinite fine validation loss at epoch {epoch + 1}")
        record["history"].append({
            "epoch": epoch + 1, "train_windows": seen, "train_loss": train_loss / seen,
            "val_loss": val_loss, "val_contrastive_accuracy": val_accuracy / len(val_windows),
        })
        record.update(weights=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict())
        if val_loss < record["best_loss"]:
            record["best_loss"] = val_loss
            record["best_epoch"] = epoch + 1
            record["best_weights"] = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        write_checkpoint(last_path, record)
        write_json(run_dir / "history.json", record["history"])

    model.load_state_dict(record["best_weights"])
    model.eval()
    candidates = _search_split(model, coarse, index, val_windows, ground_dir, aerial, orientation, device,
                               batch_size, workers, seed, top_k)
    calibration = _calibrate(val_windows, candidates, mpp)
    result = _fine_report(val_windows, candidates, mpp, calibration, run_dir / "validation-posteriors.npz")
    result.update(split="val", smoke=smoke, limited=limited, best_epoch=record["best_epoch"])
    if limited:
        result["passes_error_thresholds"] = False
    checkpoint = {key: record[key] for key in ("architecture", "ground_cache", "aerial_cache", "coarse_sha256",
                                               "config", "best_epoch")}
    checkpoint.update(weights=record["best_weights"], calibration=calibration)
    write_checkpoint(run_dir / "best.pt", checkpoint)
    write_json(run_dir / "validation.json", result)
    return result


def evaluate_fine(index, ground_dir, aerial_dir, coarse_checkpoint, fine_checkpoint, split, args):
    device = torch.device(args.device)
    ground, aerial = load_caches(index, ground_dir, aerial_dir)
    coarse, _ = read_checkpoint(coarse_checkpoint, ground, aerial, device)
    coarse.eval()
    model, record = read_fine_checkpoint(fine_checkpoint, coarse_checkpoint, ground, aerial, device)
    windows = index["splits"][split]
    smoke = getattr(args, "smoke", False) or record["config"]["smoke"]
    if not windows:
        raise ValueError(f"Window index has no {split} windows")
    if smoke:
        windows = windows[:args.batch_size]
    top_k = record["config"]["top_k"]
    requested_top_k = getattr(args, "top_k", None)
    if requested_top_k is not None and requested_top_k != top_k:
        raise ValueError("Fine evaluation top-k differs from the calibrated search")
    nms_radius_px = getattr(args, "nms_radius_px", 0)
    candidates = _search_split(model, coarse, index, windows, ground_dir, aerial, ground.get("orientation", "north_up"),
                               device, args.batch_size, args.workers, args.seed, top_k, nms_radius_px)
    mpp = abs(float(index["map"]["resolution_xy"][0]))
    report = _fine_report(windows, candidates, mpp, record["calibration"], getattr(args, "predictions_out", None))
    if nms_radius_px > 0:
        # The stored covariance calibration was fitted without NMS, so the coverage number is only indicative here.
        report.update(nms_radius_px=nms_radius_px, calibration_fitted_without_nms=True)
    limited = smoke or record["config"]["limited"]
    report.update(split=split, smoke=smoke, limited=limited, best_epoch=record["best_epoch"])
    if limited:
        report["passes_error_thresholds"] = False
    return report
