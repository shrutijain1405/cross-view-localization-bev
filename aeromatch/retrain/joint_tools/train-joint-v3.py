import argparse
from importlib.util import module_from_spec, spec_from_file_location
import inspect
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch


TOOLS = Path(__file__).resolve().parent
ORIGINAL_RUNNER_SHA256 = "55732e776ed0eb79f53914a67d99bce783af66ce150812ac712bb61586e96ac2"
DERIVED_INDEX_SHA256 = "651f0af4229bb46dde7ba5d29f1590ca01cd9fbbf07d51f6c61f96069e161a95"
DERIVED_INDEX_ID = "6fede62a74c29785ced6bc27062d81b48fe2d011fdf9965d52426f492710e634"
DERIVED_GROUND_SHA256 = "280dec1caf77aaadc181e5c5bab4dde5fec3581f685dbba04ecd34663f59d4e5"
RELEASED_CHECKPOINT_SHA256 = "b06fd04a000a923c7989a8c70c895ed1eefee0c2ddada2904ee24d0b57c35a1f"
SEED, TRAIN_BATCH_SIZE, EVAL_BATCH_SIZE, EPOCHS, PILOT_STEPS = 0, 32, 16, 10, 50
COARSE_LR, FINE_LR = 3e-4, 3e-4


def original_runner():
    path = TOOLS / "train-joint-pooled.py"
    spec = spec_from_file_location("original_joint_runner", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.verify(path, ORIGINAL_RUNNER_SHA256)
    return module


def load_inputs(args, joint, training, split):
    receipt = json.loads(args.split_receipt.read_text())
    if (receipt["split_protocol"] != split.SPLIT_PROTOCOL or receipt["subset_id"] != split.SUBSET_ID
            or receipt["splits"] != split.APPROVED_SPLITS or receipt["split_counts"] != split.SPLIT_COUNTS):
        raise ValueError("Expected the approved v3 train/validation split receipt")
    identity = receipt["derived"]
    if (identity["index_sha256"], identity["index_id"], identity["ground_metadata_sha256"]) != (
            DERIVED_INDEX_SHA256, DERIVED_INDEX_ID, DERIVED_GROUND_SHA256):
        raise ValueError("Unexpected v3 index or ground metadata identity")
    if identity["ground_archive_count"] != sum(split.SPLIT_COUNTS.values()):
        raise ValueError("Unexpected v3 verified ground archive count")
    joint.verify(args.index, identity["index_sha256"])
    joint.verify(args.ground_dir / "metadata.json", identity["ground_metadata_sha256"])
    joint.verify(args.aerial_dir / "metadata.json", joint.AERIAL_SHA256)
    joint.verify(args.aerial_dir / "features.npy", joint.FEATURES_SHA256)
    if (receipt["source"]["aerial_metadata_sha256"], receipt["source"]["aerial_features_sha256"]) != (
            joint.AERIAL_SHA256, joint.FEATURES_SHA256):
        raise ValueError("Split receipt names a different aerial cache")
    index = json.loads(args.index.read_text())
    split.validate_v3_index(index)
    if training.window_index_id(index) != identity["index_id"]:
        raise ValueError("V3 index logical identity differs from the split receipt")
    joint.verify(args.map_path, index["map"]["map_sha256"])
    joint.verify(args.released_checkpoint, RELEASED_CHECKPOINT_SHA256)
    cache_loader = joint.adapt(training.load_caches, "        validate_v2_index(index)",
                               "        validate_v3_index(index)", validate_v3_index=split.validate_v3_index)
    ground, aerial = cache_loader(index, args.ground_dir, args.aerial_dir)
    if aerial.stage != "last" or ground["orientation"] != "north_up":
        raise ValueError("V3 requires last-stage aerial features and north-up ground features")
    return index, ground, aerial, identity


def audit_positive_crops(fine, training, index, ground_dir, aerial):
    for split in ("train", "val"):
        windows = index["splits"][split]
        training.GroundWindows(windows, ground_dir, include_black=False)
        xy = np.asarray([window["ground_truth_px"] for window in windows], dtype=np.float64)
        headings = np.asarray([window["heading_rad"] for window in windows], dtype=np.float32).astype(np.float64)
        if not aerial.valid(xy, fine._CELL_PIXELS, heading_rad=fine._wrap_angle(headings)).all():
            raise ValueError(f"Some {split} ground-truth crops cannot be sampled on the map")


def final_evaluator(joint, counts):
    source = inspect.getsource(joint.evaluate)
    original_label, new_label = '"val+test"', '"val"'
    if source.count(original_label) != 3:
        raise RuntimeError("The pinned final evaluator no longer has the expected validation labels")
    namespace = {**vars(joint), "SPLIT_COUNTS": counts, "VALIDATION_SPLITS": ["val"], "COARSE_SHA256": None}
    exec(compile(source.replace(original_label, new_label), f"{joint.__file__} [v3 validation]", "exec"), namespace)
    return namespace["evaluate"]


def losses(joint, mode, epoch, loader, steps, compute, optimizer, scaler, coarse, match, args, training):
    is_training = mode == "train"
    coarse.train(is_training)
    match.train(is_training)
    totals = np.zeros(3)
    seen = skipped = 0
    started = time.monotonic()
    for step, (rows, bev) in enumerate(loader, 1):
        if is_training:
            optimizer.param_groups[0]["lr"] = training.learning_rate(COARSE_LR, (epoch - 1) * len(loader) + step - 1,
                                                                     len(loader), EPOCHS)
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(is_training):
            rank, pose, accuracy = compute(rows.numpy(), bev)
        joint.collect(totals, len(rows), rank, pose, accuracy, mode)
        seen += len(rows)
        if is_training:
            trace = epoch == 1 and step == 1
            if trace:
                paths, groups = joint.smoke_gradients(coarse, match, rank, pose, scaler)
                prior = {key: [p.detach().float().clone() for p in params] for key, params in groups.items()}
            scaler.scale(rank + pose).backward()
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped += scaler.get_scale() < previous_scale
            if trace:
                audit = {"gradient_norms_by_loss": paths, "parameter_update_norms": joint.gradients_after_step(groups, prior),
                         "batch_windows": len(rows), "coarse_loss": float(rank.detach()), "fine_loss": float(pose.detach())}
                if args.device == "cuda":
                    audit["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                    audit["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
                training.write_json(args.out / "gradient-paths.json", audit)
                joint.emit("gradient_paths_verified", **audit)
        if step == 1 or step % 10 == 0 or step == steps:
            progress = joint.loss_means(totals, seen)
            progress["joint_loss"] = progress["coarse_loss"] + progress["fine_loss"]
            row = {"epoch": epoch, "phase": mode, "batch": step, "batches": steps,
                   "windows": seen, "seconds": time.monotonic() - started, **progress}
            training.write_json(args.out / "loss-live.json", row)
            joint.emit("loss_progress", **row)
        if step == steps:
            break
    means = joint.loss_means(totals, seen)
    means["joint_loss"] = means["coarse_loss"] + means["fine_loss"]
    return means, seen, skipped, time.monotonic() - started


def checkpoint_epoch(out, record, row, coarse, match, optimizer, scaler, training):
    record["history"].append(row)
    record.update(coarse_weights=coarse.state_dict(), fine_weights=match.state_dict(),
                  optimizer=optimizer.state_dict(), scaler=scaler.state_dict())
    keys = ("config", "source", "initial_coarse_sha256", "coarse_architecture", "fine_architecture",
            "ground_cache", "aerial_cache", "coarse_weights", "fine_weights")
    training.write_checkpoint(out / "epochs" / f"epoch-{row['epoch']:02d}.pt", {
        **{key: record[key] for key in keys}, "epoch": row["epoch"], "metrics": row,
    })
    training.write_checkpoint(out / "last.pt", record)
    training.write_json(out / "history.json", record["history"])


def optimize(args, joint, fine, training, split, progress, diagnostics_class, recall_at_10, checkout):
    index, ground, aerial, identity = load_inputs(args, joint, training, split)
    audit_positive_crops(fine, training, index, args.ground_dir, aerial)
    train_windows = index["splits"]["train"]
    val_windows = index["splits"]["val"]
    orientation = ground["orientation"]
    device = torch.device(args.device)
    epochs = 1 if args.pilot else EPOCHS
    torch.manual_seed(SEED)
    coarse_architecture = {"ground_channels": ground["channels"], "aerial_channels": aerial.channels,
                           "window_size": index["settings"]["window_size"], "normalization": "group", "feature_dropout": 0.1}
    fine_architecture = {"ground_dim": 256 * fine._SPATIAL_BINS ** 2,
                         "aerial_dim": aerial.channels * fine._SPATIAL_BINS ** 2}
    coarse = training.CoarseMatcher(**coarse_architecture).to(device)
    match = fine.FineMatcher(**fine_architecture).to(device)
    optimizer = torch.optim.AdamW([{"params": coarse.parameters(), "lr": COARSE_LR},
                                   {"params": match.parameters(), "lr": FINE_LR}], weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda", init_scale=1024)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    config = {"protocol": split.SPLIT_PROTOCOL, "seed": SEED, "epochs": epochs, "pilot": args.pilot,
              "max_train_steps": PILOT_STEPS if args.pilot else None, "smoke": args.pilot, "limited": args.pilot,
              "initialization": "fresh", "batch_size": TRAIN_BATCH_SIZE, "eval_batch_size": EVAL_BATCH_SIZE,
              "eval_every": 1, "top_k": joint.TOP_K, "negatives": joint.NEGATIVES, "coarse_weight": 1.0,
              "fine_weight": 1.0, "coarse_lr": COARSE_LR, "fine_lr": FINE_LR,
              "coarse_lr_schedule": "one-epoch warmup then cosine", "fine_lr_schedule": "constant",
              "patience_reference": 8, "stop_on_diagnostics": False, "validation_splits": ["val"],
              "split_counts": split.SPLIT_COUNTS, "device": str(device), "coarse_loss_config": joint.COARSE_CONFIG}
    source = {"commit": checkout, "baseline_commit": joint.COMMIT, "files": joint.SOURCE_SHA256,
              "runner_sha256": joint.sha256(Path(__file__)), "joint_helpers_sha256": ORIGINAL_RUNNER_SHA256,
              "split_module_sha256": joint.sha256(Path(split.__file__)),
              "diagnostics_sha256": joint.sha256(TOOLS / "v3_diagnostics.py"),
              "reporting_sha256": joint.sha256(TOOLS / "v3_reporting.py"),
              "split_receipt_sha256": joint.sha256(args.split_receipt), "index_id": identity["index_id"],
              "index_sha256": identity["index_sha256"], "ground_metadata_sha256": identity["ground_metadata_sha256"],
              "aerial_metadata_sha256": joint.AERIAL_SHA256, "aerial_features_sha256": joint.FEATURES_SHA256,
              "released_checkpoint_sha256": RELEASED_CHECKPOINT_SHA256}
    record = {"config": config, "source": source, "ground_cache": ground, "aerial_cache": aerial.metadata,
              "coarse_architecture": coarse_architecture, "fine_architecture": fine_architecture,
              "initial_coarse_sha256": None, "initial_coarse_config": {**joint.COARSE_CONFIG, "seed": SEED},
              "history": [], "best_loss": float("inf"), "best_recall_at_10": None, "best_recall_epoch": None}
    last = args.out / "last.pt"
    if last.exists() != args.resume:
        raise ValueError("Use an unused output directory or resume its existing v3 last checkpoint")
    (args.out / "epochs").mkdir(exist_ok=True)
    if args.resume:
        saved = torch.load(last, map_location="cpu", weights_only=True)
        for key in ("config", "source", "ground_cache", "aerial_cache", "coarse_architecture", "fine_architecture"):
            if saved[key] != record[key]:
                raise ValueError(f"Cannot resume with a different {key}")
        record = saved
        coarse.load_state_dict(record["coarse_weights"])
        match.load_state_dict(record["fine_weights"])
        optimizer.load_state_dict(record["optimizer"])
        scaler.load_state_dict(record["scaler"])
        training.write_json(args.out / "history.json", record["history"])
        progress(args.out, record["history"], expected_epochs=epochs, completed=False)
    training.write_json(args.out / "run-config.json", {"training": config, "source": source, "initial_coarse_sha256": None})
    train_geometry = training.Crops(index, aerial, train_windows, orientation)
    val_geometry = training.Crops(index, aerial, val_windows, orientation)
    degrees = joint.COARSE_CONFIG["rotation_degrees"]
    heading = val_geometry.headings.copy()
    val_geometry.headings = fine._wrap_angle(heading + training.eval_offsets(val_windows, SEED + 1, np.deg2rad(degrees))[:, 0])
    val_rotation = val_geometry.headings - heading
    val_jitter = training.eval_offsets(val_windows, SEED, val_geometry.radius)
    validation = training.make_loader(val_windows, args.ground_dir, EVAL_BATCH_SIZE, args.workers, device)
    differentiable = joint.adapt(fine._fine_loss, "    with torch.no_grad(), autocast(device):", "    with autocast(device):")
    diagnostics = None if args.pilot else diagnostics_class(index, aerial, args.ground_dir, orientation, device, args.workers,
                                                          args.released_checkpoint, args.map_path, SEED, EVAL_BATCH_SIZE)
    joint.emit("v3_preflight", train_windows=len(train_windows), val_windows=len(val_windows), pilot=args.pilot, source=source)
    for epoch in range(len(record["history"]) + 1, epochs + 1):
        started = time.monotonic()
        torch.manual_seed(SEED + epoch - 1)
        coarse_rng = np.random.default_rng(SEED + epoch - 1)
        fine_rng = np.random.default_rng(SEED + EPOCHS + epoch - 1)
        val_rng = np.random.default_rng(SEED + 2 * EPOCHS)
        loader = training.make_loader(train_windows, args.ground_dir, TRAIN_BATCH_SIZE, args.workers, device,
                                      shuffle=True, seed=SEED + epoch - 1)
        steps = min(PILOT_STEPS, len(loader)) if args.pilot else len(loader)

        def train_batch(rows, bev):
            bev = bev.to(device, non_blocking=device.type == "cuda")
            jitter = coarse_rng.uniform(-train_geometry.radius, train_geometry.radius, size=(len(rows), 2))
            rotation, shift = training.bev_augmentation(len(rows), device=device, metres_per_pixel=train_geometry.mpp,
                                                         rotation_degrees=degrees,
                                                         translation_metres=joint.COARSE_CONFIG["translation_metres"])
            rank = joint.ranking_loss(coarse, bev, rows, train_geometry, jitter, rotation, shift, training, device)
            pose, accuracy = joint.pose_loss(differentiable, match, coarse, train_windows, rows, bev, aerial,
                                             orientation, train_geometry.mpp, fine_rng, device)
            return rank, pose, accuracy

        def val_batch(rows, bev):
            bev = bev.to(device, non_blocking=device.type == "cuda")
            rotation = torch.as_tensor(val_rotation[rows], device=device, dtype=torch.float32)
            rank = joint.ranking_loss(coarse, bev, rows, val_geometry, val_jitter[rows], rotation, None, training, device)
            pose, accuracy = joint.pose_loss(differentiable, match, coarse, val_windows, rows, bev, aerial,
                                             orientation, val_geometry.mpp, val_rng, device)
            return rank, pose, accuracy

        train, train_seen, skipped, optimize_seconds = losses(joint, "train", epoch, loader, steps, train_batch,
                                                              optimizer, scaler, coarse, match, args, training)
        val, val_seen, _, validation_seconds = losses(joint, "validation", epoch, validation, len(validation), val_batch,
                                                       optimizer, scaler, coarse, match, args, training)
        row = {"epoch": epoch, "train_windows": train_seen, "val_windows": val_seen, "optimizer_steps": steps,
               "amp_skipped_steps": skipped, "training_seconds": optimize_seconds, "validation_seconds": validation_seconds,
               "train": train, "validation": val}
        if diagnostics is not None:
            joint.emit("diagnostics_started", epoch=epoch)
            row["diagnostics"] = reports = diagnostics.evaluate(coarse)
            recall = recall_at_10(reports["val"])
            if record["best_recall_at_10"] is None or recall > record["best_recall_at_10"]:
                record.update(best_recall_at_10=float(recall), best_recall_epoch=epoch)
            rank = min(reports["val"]["effective_rank"].values())
            rank_held = not record["history"] or record["history"][-1]["rank_above_10_every_epoch"]
            row.update(best_recall_epoch=record["best_recall_epoch"], best_recall_at_10=record["best_recall_at_10"],
                       rank_above_10_every_epoch=bool(rank_held and rank > 10),
                       early_stop_conditions={"effective_rank_below_3": bool(rank < 3),
                                              "recall_patience_8": epoch - record["best_recall_epoch"] >= 8})
        if val["joint_loss"] < record["best_loss"]:
            record.update(best_loss=val["joint_loss"], best_epoch=epoch,
                          best_coarse_weights=joint.snapshot(coarse), best_fine_weights=joint.snapshot(match))
        row["seconds"] = time.monotonic() - started
        checkpoint_epoch(args.out, record, row, coarse, match, optimizer, scaler, training)
        progress(args.out, record["history"], expected_epochs=epochs, completed=False)
        joint.emit("epoch_complete", epoch=epoch, train=train, validation=val, best_epoch=record["best_epoch"],
                   seconds=row["seconds"], best_recall_epoch=record["best_recall_epoch"],
                   best_recall_at_10=record["best_recall_at_10"])

    if not args.pilot:
        args.smoke = False
        final_evaluator(joint, split.SPLIT_COUNTS)(args, fine, training, index, val_windows, coarse, match,
                                                 aerial, ground, device, record)
    progress(args.out, record["history"], expected_epochs=epochs, completed=True)
    artifacts = ["last.pt", "history.json", "run-config.json", "gradient-paths.json", "loss-live.json",
                 "loss-curves.png", "RUN-SUMMARY.md"]
    artifacts.extend(f"epochs/epoch-{epoch:02d}.pt" for epoch in range(1, epochs + 1))
    if not args.pilot:
        artifacts.extend(("best-coarse.pt", "best-fine.pt", "validation.json", "validation-coarse.json",
                          "validation-posteriors.npz", "validation-coarse-poses.npz"))
    pending = args.out / "results.sha256.pending"
    pending.write_text("".join(f"{joint.sha256(args.out / name)}  {name}\n" for name in artifacts))
    pending.replace(args.out / "results.sha256")


def main():
    parser = argparse.ArgumentParser(description="Train the v3 BEVLoc coarse and fine matchers from fresh weights")
    for flag in ("--repo", "--index", "--ground-dir", "--aerial-dir", "--split-receipt", "--released-checkpoint", "--out"):
        parser.add_argument(flag, type=Path, required=True)
    parser.add_argument("--map", dest="map_path", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("Worker count must be nonnegative")
    if TOOLS != args.repo.resolve() / "aeromatch/retrain/joint_tools":
        parser.error("Use the driver from the selected repository checkout")
    sys.dont_write_bytecode = True
    joint = original_runner()
    repo = args.repo.resolve()
    git = ["git", "-C", str(repo)]
    subprocess.run([*git, "merge-base", "--is-ancestor", joint.COMMIT, "HEAD"], check=True)
    checkout = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    for filename, checksum in joint.SOURCE_SHA256.items():
        joint.verify(repo / "aeromatch/retrain" / filename, checksum)
    sys.path.insert(0, str(repo))
    from aeromatch.retrain import fine, training
    from aeromatch.retrain.__main__ import training_output
    from aeromatch.retrain.joint_tools import split_v3
    from aeromatch.retrain.joint_tools.v3_diagnostics import V3Diagnostics, validation_recall
    from aeromatch.retrain.joint_tools.v3_reporting import write_progress

    with training_output(args.out):
        optimize(args, joint, fine, training, split_v3, write_progress, V3Diagnostics, validation_recall, checkout)


if __name__ == "__main__":
    main()
