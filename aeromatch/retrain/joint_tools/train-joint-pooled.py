import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch


COMMIT = "56b3419f033bfd56f4a579900dec045d92f76a25"
SOURCE_SHA256 = {
    "aerial.py": "3d687ca219bd327070a0db0dba27e03a746c3f45968c97f9ed39ac591d8b05f5",
    "fine.py": "118bd8bc5722018796fc908e05a437c439e2d0dc135b273023af0fdee5a7d485",
    "ground.py": "46cfb48f209f807c4c0d3aab997221695df830ccc4005611a263063d5d41ae63",
    "model.py": "96326951594ed7a3b0433368587f2c786065be6c1acc59f6125799ad70297e5d",
    "training.py": "d011c2906db0c3c35fd3db6759e27c6c91395ab75413ee5cd66fc8f33b42111a",
    "windows.py": "70530e49b0a2f4207748917d01e240506c035ef09675f149d222f9b9b24fe819",
}
INDEX_SHA256 = "3072e50ff407bd57baf53916a1bf6b3f1d2e2cae427c32cedb6a63c2c9475244"
COARSE_SHA256 = "c36943d5f411e84b9513694ee388b7bfcd3b4f309a1fccf4ecc593f9e2adf147"
GROUND_SHA256 = "40e30614a624268cc484fcb9a94661f0d29776097e9d3f88a6ae204078ec2551"
AERIAL_SHA256 = "7c6c5da214d7a769b2beb11e742a6d0b27257c87aab60139169f81d7bab605e6"
FEATURES_SHA256 = "97331c2e3f3975f48ba64520d12ac7bb6438e0c5d4113ec8a9434edd9f89c3ce"
COARSE_CONFIG = {
    "protocol": "v2", "objective": "infonce", "neighbors": "soft", "temperature": 0.07,
    "vicreg_weight": 0.1, "rotation_degrees": 15, "translation_metres": 1,
    "smoke": False, "max_train_steps": None, "negative_control": False,
}
SPLIT_COUNTS = {"train": 3071, "val": 491, "test": 2768}
VALIDATION_SPLITS = ["val", "test"]
SEED, EVAL_BATCH_SIZE, TOP_K, NEGATIVES = 0, 16, 5, 24
COARSE_LR, FINE_LR = 1e-4, 3e-4


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}, allow_nan=False), flush=True)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}")


def adapt(function, original, replacement, **extra):
    source = inspect.getsource(inspect.unwrap(function))
    if source.count(original) != 1:
        raise ValueError(f"Pinned {function.__name__} source does not contain the expected line")
    source = source.replace(original, replacement, 1)
    namespace = {**inspect.unwrap(function).__globals__, **extra}
    exec(compile(source, f"{function.__name__} [joint fine-tuning]", "exec"), namespace)
    return namespace[function.__name__]


def preflight(args):
    repo = args.repo.resolve()
    git = ["git", "-C", str(repo)]
    if subprocess.run([*git, "merge-base", "--is-ancestor", COMMIT, "HEAD"]).returncode != 0:
        raise ValueError(f"Expected a checkout containing source commit {COMMIT}")
    for filename, digest in SOURCE_SHA256.items():
        verify(repo / "aeromatch" / "retrain" / filename, digest)
    verify(args.index, INDEX_SHA256)
    verify(args.coarse_checkpoint, COARSE_SHA256)
    verify(args.ground_dir / "metadata.json", GROUND_SHA256)
    verify(args.aerial_dir / "metadata.json", AERIAL_SHA256)
    verify(args.aerial_dir / "features.npy", FEATURES_SHA256)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(repo))
    from aeromatch.retrain import fine, training
    from aeromatch.retrain.__main__ import training_output

    return fine, training, training_output


def ranking_loss(model, bev, rows, geometry, jitter, rotation, shift, training, device):
    features, centers, targets, valid = geometry.sample(rows, jitter, device)
    with training.autocast(device):
        ground, aerial = model(bev, features, rotation, shift, normalize=False)
    if shift is not None:
        targets = targets + shift
    return training.coarse_loss(
        ground, aerial, centers, targets, valid, cell_px=geometry.cell, metres_per_pixel=geometry.mpp,
        temperature=COARSE_CONFIG["temperature"], neighbor_mode=COARSE_CONFIG["neighbors"],
        vicreg_weight=COARSE_CONFIG["vicreg_weight"], objective=COARSE_CONFIG["objective"],
        far_thresh_m=3.0, normalize_variance=True,
    )["loss"]


def pose_loss(loss_fn, match, coarse, windows, rows, bev, aerial, orientation, mpp, rng, device):
    dropout_training = coarse.feature_dropout.training
    coarse.feature_dropout.eval()
    try:
        return loss_fn(match, coarse, windows, rows, bev, aerial, orientation, mpp, NEGATIVES, rng, device)
    finally:
        coarse.feature_dropout.train(dropout_training)


def gradient_norms(groups, gradients):
    result = {}
    offset = 0
    for name, parameters in groups.items():
        stop = offset + len(parameters)
        values = [grad.detach().float().norm() for grad in gradients[offset:stop] if grad is not None]
        norm = float(torch.stack(values).norm()) if values else 0.0
        if not math.isfinite(norm) or norm <= 0:
            raise FloatingPointError(f"Expected nonzero finite gradients in {name}, measured {norm}")
        result[name] = norm
        offset = stop
    return result


def group_parameters(groups):
    return tuple(parameter for parameters in groups.values() for parameter in parameters)


def smoke_gradients(coarse, match, coarse_loss, fine_loss, scaler):
    trunk = (*coarse.ground_projection.parameters(), *coarse.conv1.parameters(),
             *coarse.conv1_norm.parameters(), *coarse.bev_blocks.parameters())
    ranking = {"coarse_ground_head": tuple(coarse.ground_head.parameters()),
               "coarse_aerial_head": tuple(coarse.aerial_head.parameters()), "shared_bev_trunk": trunk}
    pose = {"fine_ground_head": tuple(match.ground_head.parameters()),
            "fine_aerial_head": tuple(match.aerial_head.parameters()), "shared_bev_trunk": trunk}
    paths = {}
    for name, loss, groups in (("coarse_loss", coarse_loss, ranking), ("fine_loss", fine_loss, pose)):
        gradients = torch.autograd.grad(scaler.scale(loss), group_parameters(groups), retain_graph=True)
        paths[name] = {key: norm / scaler.get_scale() for key, norm in gradient_norms(groups, gradients).items()}
    return paths, {**ranking, **pose}


def gradients_after_step(groups, prior):
    result = {}
    for name, parameters in groups.items():
        values = [(after.detach().float() - before).norm() for before, after in zip(prior[name], parameters)]
        norm = float(torch.stack(values).norm())
        if not math.isfinite(norm) or norm <= 0:
            raise FloatingPointError(f"Expected a finite parameter update in {name}, measured {norm}")
        result[name] = norm
    return result


def loss_means(totals, count):
    return {name: float(value / count) for name, value in zip(("coarse_loss", "fine_loss", "fine_accuracy"), totals)}


def collect(totals, batch_size, coarse_loss, fine_loss, accuracy, phase):
    values = np.asarray([float(value.detach()) for value in (coarse_loss, fine_loss, accuracy)])
    if not np.isfinite(values).all():
        raise FloatingPointError(f"Nonfinite {phase} joint loss or accuracy")
    totals += values * batch_size


def snapshot(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def coarse_report(windows, estimated, candidates, mpp, fine):
    truth = np.asarray([fine._truth_pose(window) for window in windows])
    error = fine._residual_en(truth, estimated, mpp)
    finite = np.isfinite(estimated).all(axis=1)
    position = np.linalg.norm(error[:, :2], axis=-1)
    heading = np.abs(np.rad2deg(error[:, 2]))
    valid = np.asarray([bool(len(poses)) for poses, _ in candidates])
    supported = []
    for target, (poses, _) in zip(truth, candidates):
        delta = fine._residual_en(poses, target, mpp)
        supported.append(((np.linalg.norm(delta[:, :2], axis=-1) <= 2)
                          & (np.abs(delta[:, 2]) <= np.deg2rad(15))).any())
    supported = np.asarray(supported)

    def metrics(mask):
        predicted = mask & finite
        return {
            "windows": int(mask.sum()), "valid_fine_pose_windows": int(valid[mask].sum()),
            "oracle_support_windows": int(supported[mask].sum()), "oracle_support_rate": float(supported[mask].mean()),
            "coarse_top1": {
                "predictions": int(predicted.sum()), "coverage": float(finite[mask].mean()),
                "position_finite_rmse_m": float(np.sqrt(np.mean(position[predicted] ** 2))) if predicted.any() else None,
                "position_finite_median_m": float(np.median(position[predicted])) if predicted.any() else None,
                "prior_heading_rmse_deg": float(np.sqrt(np.mean(heading[predicted] ** 2))) if predicted.any() else None,
                "prior_heading_median_deg": float(np.median(heading[predicted])) if predicted.any() else None,
            },
        }

    runs = np.asarray([window["run"] for window in windows])
    result = metrics(np.ones(len(windows), dtype=bool))
    result["per_run"] = {run: metrics(runs == run) for run in dict.fromkeys(runs)}
    return result


def evaluate(args, fine, training, index, windows, coarse, match, aerial, ground, device, record):
    estimated = np.full((len(windows), 3), np.nan)
    coarse_top5 = np.full((len(windows), TOP_K, 2), np.nan)

    def collect_top1(row, centers, scores, prior):
        valid = np.isfinite(scores) & np.isfinite(centers).all(axis=-1)
        if valid.any():
            order = np.argsort(-scores[valid], kind="stable")[:TOP_K]
            selected = centers[valid][order]
            coarse_top5[row, :len(selected)] = selected
            estimated[row] = (*selected[0], prior)
        if (row + 1) % 256 == 0 or row + 1 == len(windows):
            emit("final_search_progress", windows=int(row + 1), total=len(windows))

    search = adapt(
        fine._search_split, "        for i, row in enumerate(rows):",
        "        for i, row in enumerate(rows):\n            collect_top1(row, candidates[i], scores[i], priors[row])",
        collect_top1=collect_top1,
    )
    coarse.load_state_dict(record["best_coarse_weights"])
    match.load_state_dict(record["best_fine_weights"])
    coarse.eval()
    match.eval()
    emit("final_search_started", windows=len(windows), best_epoch=record["best_epoch"])
    orientation = ground["orientation"]
    candidates = search(match, coarse, index, windows, args.ground_dir, aerial, orientation, device,
                        EVAL_BATCH_SIZE, args.workers, SEED, TOP_K)
    mpp = abs(float(index["map"]["resolution_xy"][0]))
    calibration = fine._calibrate(windows, candidates, mpp)
    calibration["fit_split"] = "val+test"
    report = fine._fine_report(windows, candidates, mpp, calibration, args.out / "validation-posteriors.npz")
    report.update(split="val+test", smoke=args.smoke, limited=args.smoke, best_epoch=record["best_epoch"],
                  validation_source_counts={split: SPLIT_COUNTS[split] for split in VALIDATION_SPLITS})
    if args.smoke:
        report["passes_error_thresholds"] = False
    coarse_output = args.out / "best-coarse.pt"
    common = {key: record[key] for key in ("ground_cache", "aerial_cache", "initial_coarse_sha256", "best_epoch", "source")}
    training.write_checkpoint(coarse_output, {
        **common, "architecture": record["coarse_architecture"], "weights": record["best_coarse_weights"],
        "config": record["initial_coarse_config"], "joint_config": record["config"], "history": record["history"],
    })
    coarse_sha256 = sha256(coarse_output)
    training.write_checkpoint(args.out / "best-fine.pt", {
        **common, "architecture": record["fine_architecture"], "weights": record["best_fine_weights"],
        "config": record["config"], "coarse_sha256": coarse_sha256, "calibration": calibration,
    })
    training.write_json(args.out / "validation.json", report)
    comparison = coarse_report(windows, estimated, candidates, mpp, fine)
    comparison.update(split="val+test", smoke=args.smoke, best_epoch=record["best_epoch"], coarse_sha256=coarse_sha256,
                      initial_coarse_sha256=COARSE_SHA256, top_k=TOP_K, seed=SEED,
                      position_threshold_m=2.0, heading_threshold_deg=15.0)
    training.write_json(args.out / "validation-coarse.json", comparison)
    geometry = training.Crops(index, aerial, windows, orientation)
    offsets = training.eval_offsets(windows, SEED, geometry.radius)
    priors = fine._wrap_angle(geometry.headings + training.eval_offsets(windows, SEED + 1, np.deg2rad(15))[:, 0])
    pending = args.out / "validation-coarse-poses.npz.pending"
    with pending.open("wb") as stream:
        np.savez_compressed(stream, window_ids=np.asarray([window["id"] for window in windows]),
                            estimate_xy_px_yaw_rad=estimated, coarse_top5_xy_px=coarse_top5,
                            position_offsets_px=offsets, prior_heading_rad=priors)
    pending.replace(args.out / "validation-coarse-poses.npz")
    emit("validation_complete", best_epoch=record["best_epoch"], coarse_rmse_m=comparison["coarse_top1"]["position_finite_rmse_m"],
         fine_rmse_m=report["finite_rmse_m"], windows=len(windows), coarse_sha256=coarse_sha256)


def train(args, fine, training):
    index = json.loads(args.index.read_text())
    splits = index["splits"]
    if {key: len(value) for key, value in splits.items()} != SPLIT_COUNTS:
        raise ValueError("Unexpected original split sizes")
    train_windows = splits["train"]
    val_windows = [window for split in VALIDATION_SPLITS for window in splits[split]]
    device = torch.device(args.device)
    ground, aerial = training.load_caches(index, args.ground_dir, args.aerial_dir)
    if aerial.stage != "last":
        raise ValueError("Joint training requires cached last-stage DINOv2 features")
    for windows in (train_windows, val_windows):
        training.GroundWindows(windows, args.ground_dir, include_black=False)
        xy = np.asarray([window["ground_truth_px"] for window in windows], dtype=np.float64)
        heading = np.asarray([window["heading_rad"] for window in windows], dtype=np.float32).astype(np.float64)
        if not aerial.valid(xy, fine._CELL_PIXELS, heading_rad=fine._wrap_angle(heading)).all():
            raise ValueError("Some ground-truth poses cannot be sampled from the cached aerial map")
    if args.smoke:
        train_windows = train_windows[:args.train_batch_size]
        val_windows = val_windows[:EVAL_BATCH_SIZE]
    torch.manual_seed(SEED)
    coarse, initial = training.read_checkpoint(args.coarse_checkpoint, ground, aerial, device)
    if (len(initial["history"]) != 1 or initial["history"][0]["epoch"] != 1
            or any(initial["config"].get(key) != value or key not in initial["config"] for key, value in COARSE_CONFIG.items())):
        raise ValueError("Unexpected v2 coarse checkpoint configuration")
    coarse.requires_grad_(True)
    fine_architecture = dict(ground_dim=256 * fine._SPATIAL_BINS ** 2,
                             aerial_dim=aerial.channels * fine._SPATIAL_BINS ** 2)
    match = fine.FineMatcher(**fine_architecture).to(device)
    optimizer = torch.optim.AdamW([{"params": coarse.parameters(), "lr": COARSE_LR},
                                  {"params": match.parameters(), "lr": FINE_LR}], weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda", init_scale=1024)
    source = {"commit": COMMIT, "files": SOURCE_SHA256, "runner_sha256": sha256(Path(__file__)),
              "index_sha256": INDEX_SHA256, "ground_metadata_sha256": GROUND_SHA256,
              "aerial_metadata_sha256": AERIAL_SHA256, "aerial_features_sha256": FEATURES_SHA256}
    config = {"epochs": args.epochs, "smoke": args.smoke, "limited": args.smoke, "seed": SEED,
              "batch_size": args.train_batch_size, "eval_batch_size": EVAL_BATCH_SIZE,
              "top_k": TOP_K, "negatives": NEGATIVES, "coarse_lr": COARSE_LR,
              "fine_lr": FINE_LR, "coarse_weight": 1.0, "fine_weight": 1.0, "device": args.device,
              "validation_splits": VALIDATION_SPLITS, "coarse_loss_config": COARSE_CONFIG}
    record = {"config": config, "source": source, "initial_coarse_sha256": COARSE_SHA256,
              "initial_coarse_config": initial["config"], "coarse_architecture": initial["architecture"],
              "fine_architecture": fine_architecture, "ground_cache": ground, "aerial_cache": aerial.metadata,
              "history": [], "best_loss": float("inf")}
    del initial
    last_path = args.out / "last.pt"
    epoch_dir = args.out / "epochs"
    if last_path.is_file() != args.resume:
        raise ValueError("Use an unused output directory or resume an existing joint run")
    epoch_dir.mkdir(exist_ok=True)
    if args.resume:
        saved = torch.load(last_path, map_location="cpu", weights_only=True)
        for key in ("config", "source", "initial_coarse_sha256", "coarse_architecture", "fine_architecture", "ground_cache", "aerial_cache"):
            if saved[key] != record[key]:
                raise ValueError(f"Cannot resume joint run with different {key}")
        record = saved
        coarse.load_state_dict(record["coarse_weights"])
        match.load_state_dict(record["fine_weights"])
        optimizer.load_state_dict(record["optimizer"])
        scaler.load_state_dict(record["scaler"])
        training.write_json(args.out / "history.json", record["history"])
    training.write_json(args.out / "run-config.json", {"training": config, "source": source, "initial_coarse_sha256": COARSE_SHA256})

    differentiable_loss = adapt(fine._fine_loss, "    with torch.no_grad(), autocast(device):", "    with autocast(device):")
    orientation = ground["orientation"]
    train_geometry = training.Crops(index, aerial, train_windows, orientation)
    val_geometry = training.Crops(index, aerial, val_windows, orientation)
    headings = val_geometry.headings.copy()
    val_geometry.headings = fine._wrap_angle(headings + training.eval_offsets(
        val_windows, SEED + 1, np.deg2rad(COARSE_CONFIG["rotation_degrees"]))[:, 0])
    val_offsets = training.eval_offsets(val_windows, SEED, val_geometry.radius)
    val_rotations = val_geometry.headings - headings
    validation = training.make_loader(val_windows, args.ground_dir, EVAL_BATCH_SIZE, args.workers, device)
    emit("joint_preflight", train_windows=len(train_windows), validation_windows=len(val_windows), smoke=args.smoke)
    for epoch in range(len(record["history"]), args.epochs):
        started = time.monotonic()
        torch.manual_seed(SEED + epoch)
        coarse_rng = np.random.default_rng(SEED + epoch)
        fine_rng = np.random.default_rng(SEED + args.epochs + epoch)
        validation_rng = np.random.default_rng(SEED + 2 * args.epochs)
        loader = training.make_loader(train_windows, args.ground_dir, args.train_batch_size, args.workers, device,
                                      shuffle=True, seed=SEED + epoch)
        coarse.train()
        match.train()
        train_totals = np.zeros(3)
        train_seen = 0
        skipped_updates = 0
        emit("epoch_start", epoch=epoch + 1, training_batches=len(loader), validation_batches=len(validation))
        if args.smoke and device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for step, (rows, bev) in enumerate(loader, 1):
            rows = rows.numpy()
            bev = bev.to(device, non_blocking=device.type == "cuda")
            jitter = coarse_rng.uniform(-train_geometry.radius, train_geometry.radius, size=(len(rows), 2))
            rotation, shift = training.bev_augmentation(len(rows), device=device, metres_per_pixel=train_geometry.mpp,
                                                         rotation_degrees=COARSE_CONFIG["rotation_degrees"],
                                                         translation_metres=COARSE_CONFIG["translation_metres"])
            optimizer.zero_grad(set_to_none=True)
            rank = ranking_loss(coarse, bev, rows, train_geometry, jitter, rotation, shift, training, device)
            pose, accuracy = pose_loss(differentiable_loss, match, coarse, train_windows, rows, bev, aerial,
                                       orientation, train_geometry.mpp, fine_rng, device)
            collect(train_totals, len(rows), rank, pose, accuracy, "training")
            if args.smoke:
                paths, groups = smoke_gradients(coarse, match, rank, pose, scaler)
                prior = {key: [p.detach().float().clone() for p in params] for key, params in groups.items()}
            scaler.scale(rank + pose).backward()
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped_updates += scaler.get_scale() < previous_scale
            if args.smoke:
                audit = {"gradient_norms_by_loss": paths, "parameter_update_norms": gradients_after_step(groups, prior),
                         "batch_windows": len(rows), "coarse_loss": float(rank.detach()), "fine_loss": float(pose.detach())}
                if device.type == "cuda":
                    audit["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                    audit["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
                training.write_json(args.out / "smoke-gradients.json", audit)
                emit("smoke_gradient_check_passed", **audit)
            train_seen += len(rows)
            if step == 1 or step % 25 == 0 or step == len(loader):
                emit("training_progress", epoch=epoch + 1, batch=step, batches=len(loader))

        coarse.eval()
        match.eval()
        val_totals = np.zeros(3)
        val_seen = 0
        with torch.no_grad():
            for step, (rows, bev) in enumerate(validation, 1):
                rows = rows.numpy()
                bev = bev.to(device, non_blocking=device.type == "cuda")
                rotation = torch.as_tensor(val_rotations[rows], device=device, dtype=torch.float32) if orientation == "north_up" else None
                rank = ranking_loss(coarse, bev, rows, val_geometry, val_offsets[rows], rotation, None, training, device)
                pose, accuracy = pose_loss(differentiable_loss, match, coarse, val_windows, rows, bev, aerial,
                                           orientation, val_geometry.mpp, validation_rng, device)
                collect(val_totals, len(rows), rank, pose, accuracy, "validation")
                val_seen += len(rows)
                if step == 1 or step % 25 == 0 or step == len(validation):
                    emit("validation_progress", epoch=epoch + 1, batch=step, batches=len(validation))
        train_metrics, val_metrics = loss_means(train_totals, train_seen), loss_means(val_totals, val_seen)
        for metrics in (train_metrics, val_metrics):
            metrics["joint_loss"] = metrics["coarse_loss"] + metrics["fine_loss"]
        epoch_log = {"epoch": epoch + 1, "train_windows": train_seen, "val_windows": val_seen,
                     "optimizer_steps": len(loader), "amp_skipped_steps": skipped_updates,
                     "train": train_metrics, "validation": val_metrics, "seconds": time.monotonic() - started}
        if val_metrics["joint_loss"] < record["best_loss"]:
            record.update(best_loss=val_metrics["joint_loss"], best_epoch=epoch + 1,
                          best_coarse_weights=snapshot(coarse), best_fine_weights=snapshot(match))
        record["history"].append(epoch_log)
        record.update(coarse_weights=coarse.state_dict(), fine_weights=match.state_dict(),
                      optimizer=optimizer.state_dict(), scaler=scaler.state_dict())
        epoch_keys = ("config", "source", "initial_coarse_sha256", "coarse_architecture", "fine_architecture",
                      "ground_cache", "aerial_cache", "coarse_weights", "fine_weights")
        training.write_checkpoint(epoch_dir / f"epoch-{epoch + 1:02d}.pt", {
            **{key: record[key] for key in epoch_keys}, "epoch": epoch + 1, "metrics": epoch_log,
        })
        training.write_checkpoint(last_path, record)
        training.write_json(args.out / "history.json", record["history"])
        emit("epoch_complete", **epoch_log)
    evaluate(args, fine, training, index, val_windows, coarse, match, aerial, ground, device, record)


def main():
    parser = argparse.ArgumentParser(description="Jointly fine-tune the pinned BEVLoc coarse and fine matchers")
    for flag in ("--repo", "--index", "--ground-dir", "--aerial-dir", "--coarse-checkpoint", "--out"):
        parser.add_argument(flag, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--train-batch-size", type=int, choices=(16, 32), default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers < 0 or args.epochs != (1 if args.smoke else 10):
        parser.error("Use a nonnegative worker count and 10 full epochs or --epochs 1 --smoke")
    fine, training, lock = preflight(args)
    with lock(args.out):
        train(args, fine, training)
        artifacts = [
            "best-coarse.pt", "best-fine.pt", "last.pt", "history.json", "run-config.json",
            "validation.json", "validation-coarse.json", "validation-posteriors.npz",
            "validation-coarse-poses.npz",
        ]
        artifacts.extend(f"epochs/epoch-{epoch:02d}.pt" for epoch in range(1, args.epochs + 1))
        if args.smoke:
            artifacts.append("smoke-gradients.json")
        manifest = args.out / "results.sha256"
        pending = manifest.with_suffix(".sha256.pending")
        pending.write_text("".join(f"{sha256(args.out / name)}  {name}\n" for name in artifacts))
        pending.replace(manifest)


if __name__ == "__main__":
    main()
