import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


COMMIT = "56b3419f033bfd56f4a579900dec045d92f76a25"
INITIAL_COARSE = "c36943d5f411e84b9513694ee388b7bfcd3b4f309a1fccf4ecc593f9e2adf147"
INDEX_SHA256 = "3072e50ff407bd57baf53916a1bf6b3f1d2e2cae427c32cedb6a63c2c9475244"
INDEX_ID = "2af48296585eb4b7613030cd6a0c443af942a7fc34c64899a8101924b6fa5f8c"
GROUND_SHA256 = "40e30614a624268cc484fcb9a94661f0d29776097e9d3f88a6ae204078ec2551"
AERIAL_SHA256 = "7c6c5da214d7a769b2beb11e742a6d0b27257c87aab60139169f81d7bab605e6"
FEATURES_SHA256 = "97331c2e3f3975f48ba64520d12ac7bb6438e0c5d4113ec8a9434edd9f89c3ce"
SPLIT_COUNTS = {"train": 3071, "val": 491, "test": 2768}
VALIDATION_SPLITS = ["val", "test"]
VALIDATION_COUNTS = {split: SPLIT_COUNTS[split] for split in VALIDATION_SPLITS}
EPOCHS, SEED, TRAIN_BATCH_SIZE, EVAL_BATCH_SIZE, TOP_K = 10, 0, 32, 16, 5
POSITION_M, HEADING_DEG = 2, 15
CHI_SQUARE_95 = 7.814727903251179
LOSS_FIELDS = ("coarse_loss", "fine_loss", "joint_loss")
BEST_FILES = ("best-coarse.pt", "best-fine.pt", "last.pt")
RESULT_FILES = (*BEST_FILES, "history.json", "run-config.json", "validation.json", "validation-coarse.json",
                "validation-posteriors.npz", "validation-coarse-poses.npz",
                *(f"epochs/epoch-{epoch:02d}.pt" for epoch in range(1, EPOCHS + 1)))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def audit_manifest(run):
    entries = [line.split() for line in (run / "results.sha256").read_text().splitlines()]
    require(all(len(entry) == 2 for entry in entries) and len(entries) == len(RESULT_FILES)
            and {entry[1] for entry in entries} == set(RESULT_FILES), "Unexpected result checksum manifest layout")
    digests = {}
    for digest, name in entries:
        require(sha256(run / name) == digest, f"Result checksum mismatch for {name}")
        digests[name] = digest
    return digests


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def offsets(window_ids, seed, radius):
    return np.array([
        np.random.default_rng(int.from_bytes(hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8], "little"))
        .uniform(-radius, radius, size=2)
        for name in window_ids
    ])


def audit_inputs(index_path, shortlist_path):
    require(sha256(index_path) == INDEX_SHA256, "Unexpected original index SHA-256")
    index = read_json(index_path)
    canonical = json.dumps(index, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    require(hashlib.sha256(canonical).hexdigest() == INDEX_ID, "Unexpected logical index identity")
    splits = index["splits"]
    require({key: len(splits[key]) for key in SPLIT_COUNTS} == SPLIT_COUNTS, "Unexpected original split sizes")
    ids = [row["id"] for key in SPLIT_COUNTS for row in splits[key]]
    require(len(ids) == len(set(ids)), "Original window splits contain repeated IDs")
    shortlist = read_json(shortlist_path)
    require(shortlist["repo_commit"] == COMMIT and shortlist["windows_by_original_split"] == SPLIT_COUNTS
            and shortlist["validation_splits"] == VALIDATION_SPLITS,
            "Baseline did not use the pinned source and pooled validation")
    require((shortlist["seed"], shortlist["batch_size"], shortlist["top_k"],
             shortlist["position_threshold_m"], shortlist["heading_threshold_deg"])
            == (SEED, EVAL_BATCH_SIZE, TOP_K, POSITION_M, HEADING_DEG), "Baseline search settings differ")
    require(shortlist["index"]["sha256"] == INDEX_SHA256 and shortlist["index"]["window_index_id"] == INDEX_ID
            and shortlist["ground_cache"]["metadata_sha256"] == GROUND_SHA256
            and shortlist["aerial_cache"]["metadata_sha256"] == AERIAL_SHA256
            and shortlist["aerial_cache"]["features_sha256"] == FEATURES_SHA256,
            "Baseline input identities differ")
    baseline = shortlist["epochs"]["1"]
    require(shortlist["selected_epoch"] == 1 and shortlist["selected_checkpoint"] == baseline["checkpoint"]
            and baseline["checkpoint"]["sha256"] == INITIAL_COARSE, "Unexpected epoch-one starting model")
    windows = [row for key in VALIDATION_SPLITS for row in splits[key]]
    return index, windows, shortlist, baseline


def audit_history(history, config, shortlist, runner):
    source = {
        "commit": COMMIT, "files": shortlist["source_sha256"], "runner_sha256": sha256(runner),
        "index_sha256": INDEX_SHA256, "ground_metadata_sha256": GROUND_SHA256,
        "aerial_metadata_sha256": AERIAL_SHA256, "aerial_features_sha256": FEATURES_SHA256,
    }
    require(config["source"] == source and config["initial_coarse_sha256"] == INITIAL_COARSE,
            "Recorded trainer or input provenance differs")
    expected = {
        "epochs": EPOCHS, "smoke": False, "limited": False, "seed": SEED, "batch_size": TRAIN_BATCH_SIZE,
        "eval_batch_size": EVAL_BATCH_SIZE,
        "top_k": TOP_K, "negatives": 24, "coarse_lr": 1e-4, "fine_lr": 3e-4, "coarse_weight": 1.0,
        "fine_weight": 1.0, "device": "cuda", "validation_splits": VALIDATION_SPLITS,
        "coarse_loss_config": {
            "protocol": "v2", "objective": "infonce", "neighbors": "soft", "temperature": 0.07,
            "vicreg_weight": 0.1, "rotation_degrees": 15, "translation_metres": 1,
            "smoke": False, "max_train_steps": None, "negative_control": False,
        },
    }
    require(config["training"] == expected, "Joint run did not use the agreed configuration")
    require([row["epoch"] for row in history] == list(range(1, EPOCHS + 1)),
            "Expected ten sequential training epochs")
    batches = math.ceil(SPLIT_COUNTS["train"] / TRAIN_BATCH_SIZE)
    for row in history:
        epoch = row["epoch"]
        require((row["train_windows"], row["val_windows"], row["optimizer_steps"])
                == (SPLIT_COUNTS["train"], sum(VALIDATION_COUNTS.values()), batches),
                f"Partial or unexpected epoch {epoch}")
        require(0 <= row["amp_skipped_steps"] < batches and math.isfinite(row["seconds"]) and row["seconds"] > 0,
                f"Invalid runtime counters in epoch {epoch}")
        for split in ("train", "validation"):
            metrics = row[split]
            require(all(math.isfinite(metrics[key]) and metrics[key] >= 0 for key in LOSS_FIELDS)
                    and 0 <= metrics["fine_accuracy"] <= 1
                    and math.isclose(metrics["joint_loss"], metrics["coarse_loss"] + metrics["fine_loss"]),
                    f"Invalid {split} loss or accuracy in epoch {epoch}")
    return min(history, key=lambda row: row["validation"]["joint_loss"])


def audit_checkpoints(run, initial_path, config, history, best, coarse, fine, digests):
    import torch

    def equal_weights(left, right):
        return (left.keys() == right.keys() and bool(left)
                and all(torch.equal(value, right[name]) and torch.isfinite(value).all() for name, value in left.items()))

    require(sha256(initial_path) == INITIAL_COARSE, "Initial coarse checkpoint bytes do not match epoch one")
    updated, refined, last = [torch.load(run / name, map_location="cpu", weights_only=True) for name in BEST_FILES]
    initial = torch.load(initial_path, map_location="cpu", weights_only=True)
    epoch = best["epoch"]
    require(all(record["best_epoch"] == epoch and record["source"] == config["source"]
                and record["initial_coarse_sha256"] == INITIAL_COARSE
                and record["ground_cache"] == initial["ground_cache"]
                and record["aerial_cache"] == initial["aerial_cache"]
                for record in (updated, refined, last)), "Paired checkpoint epoch or provenance differs")
    require(updated["config"] == initial["config"] and updated["architecture"] == initial["architecture"]
            and updated["joint_config"] == refined["config"] == last["config"] == config["training"]
            and refined["architecture"] == last["fine_architecture"]
            and updated["architecture"] == last["coarse_architecture"], "Paired checkpoint configuration differs")
    require(updated["history"] == last["history"] == history and last["best_loss"] == best["validation"]["joint_loss"],
            "Paired checkpoint was not the minimum pooled validation loss")
    require(refined["coarse_sha256"] == coarse["coarse_sha256"] == digests["best-coarse.pt"]
            and refined["calibration"] == fine["calibration"], "Fine checkpoint requires a different coarse or calibration")
    for record, key in ((updated, "best_coarse_weights"), (refined, "best_fine_weights")):
        require(equal_weights(record["weights"], last[key]), f"Paired weights differ from {key} in last.pt")
    metadata_keys = ("config", "source", "initial_coarse_sha256", "coarse_architecture", "fine_architecture",
                     "ground_cache", "aerial_cache")
    for row in history:
        number = row["epoch"]
        snapshot = torch.load(run / f"epochs/epoch-{number:02d}.pt", map_location="cpu", weights_only=True)
        require(snapshot["epoch"] == number and snapshot["metrics"] == row
                and all(snapshot[key] == last[key] for key in metadata_keys), f"Inconsistent paired epoch {number}")
        for stage, best_record in (("coarse", updated), ("fine", refined)):
            key = f"{stage}_weights"
            weights = snapshot[key]
            require(weights.keys() == last[key].keys() and all(
                value.shape == last[key][name].shape and value.dtype == last[key][name].dtype
                and torch.isfinite(value).all() for name, value in weights.items()),
                f"Unexpected {stage} weight shapes, types or values in epoch {number}")
            if number == epoch:
                require(equal_weights(weights, best_record["weights"]), f"Selected {stage} weights differ from epoch {epoch}")
            if number == EPOCHS:
                require(equal_weights(weights, last[key]), f"Final {stage} snapshot differs from last.pt")
    before, after = initial["weights"], updated["weights"]
    require(before.keys() == after.keys(), "Joint coarse weights have different keys from the starting checkpoint")
    for prefix in ("ground_head.", "aerial_head.", "ground_projection.", "bev_blocks."):
        require(any(name.startswith(prefix) and not torch.equal(before[name], value) for name, value in after.items()),
                f"Selected coarse checkpoint did not update {prefix}")


def fine_candidates(top, prior, mpp, size_xy):
    offsets_xy = np.arange(-4, 5, 2, dtype=np.float64) / mpp
    dx, dy = np.meshgrid(offsets_xy, offsets_xy)
    xy = np.unique((top[:, None] + np.stack((dx, dy), axis=-1).reshape(1, -1, 2)).reshape(-1, 2), axis=0)
    angles = wrap(prior + np.deg2rad(np.arange(-30, 31, 15)))
    xy = np.broadcast_to(xy[:, None], (len(xy), len(angles), 2))
    angles = np.broadcast_to(angles, xy.shape[:-1])
    half = 16 * (np.abs(np.cos(angles)) + np.abs(np.sin(angles)))
    valid = ((xy - half[..., None] >= 0) & (xy + half[..., None] <= size_xy)).all(axis=-1)
    return np.column_stack((xy[valid], angles[valid]))


def pose_errors(estimate, truth, resolution):
    delta = estimate - truth
    delta[..., :2] *= resolution
    delta[..., 2] = wrap(delta[..., 2])
    return delta


def audit_metrics(row, expected, scope):
    for key, value in expected.items():
        actual = row[key]
        valid = actual is None if value is None else actual is not None and math.isclose(actual, value, abs_tol=1e-8)
        require(valid, f"{scope} has inconsistent {key}")


def position_heading(errors, mask):
    valid = mask & np.isfinite(errors).all(axis=1)
    position = np.linalg.norm(errors[valid, :2], axis=-1)
    heading = np.abs(np.rad2deg(errors[valid, 2]))
    count = int(valid.sum())
    return {
        "predictions": count, "coverage": count / int(mask.sum()),
        "rmse": float(np.sqrt(np.mean(position ** 2))) if count else None,
        "median": float(np.median(position)) if count else None,
        "heading": float(np.median(heading)) if count else None,
        "heading_rmse": float(np.sqrt(np.mean(heading ** 2))) if count else None,
    }


def audit_predictions(run, index, windows, baseline, coarse, fine, epoch):
    require(coarse["split"] == fine["split"] == "val+test" and fine["validation_source_counts"] == VALIDATION_COUNTS
            and coarse["smoke"] is False and fine["smoke"] is False and fine["limited"] is False
            and coarse["best_epoch"] == fine["best_epoch"] == epoch and fine["calibration"]["fit_split"] == "val+test"
            and coarse["initial_coarse_sha256"] == INITIAL_COARSE
            and (coarse["top_k"], coarse["seed"], coarse["position_threshold_m"], coarse["heading_threshold_deg"])
            == (TOP_K, SEED, POSITION_M, HEADING_DEG), "Final evaluation scope differs from the agreed pooled run")
    ids = [row["id"] for row in windows]
    truth = np.asarray([[*row["ground_truth_px"], row["heading_rad"]] for row in windows])
    n = len(ids)
    resolution = np.asarray(index["map"]["resolution_xy"])
    size_xy = np.asarray(index["map"]["shape_hw"][::-1])
    position = offsets(ids, SEED, 128)
    priors = wrap(truth[:, 2] + offsets(ids, SEED + 1, np.deg2rad(HEADING_DEG))[:, 0])
    with np.load(run / "validation-coarse-poses.npz", allow_pickle=False) as data:
        require(data["window_ids"].tolist() == ids, "Coarse predictions did not use the original pooled windows in order")
        require(np.array_equal(data["position_offsets_px"], position) and np.array_equal(data["prior_heading_rad"], priors),
                "Coarse predictions did not use the epoch-one pooled position offsets and heading priors")
        coarse_pose, top = data["estimate_xy_px_yaw_rad"], data["coarse_top5_xy_px"]
    require(coarse_pose.shape == (n, 3) and top.shape == (n, TOP_K, 2), "Invalid coarse prediction shapes")
    top_valid = np.isfinite(top).all(axis=-1)
    require(np.isnan(top[~top_valid]).all() and not np.any(np.diff(top_valid.astype(int), axis=-1) > 0),
            "Coarse shortlist is not finite and NaN-padded in rank order")
    coarse_valid = top_valid[:, 0]
    require(np.array_equal(coarse_pose[coarse_valid], np.column_stack((top[coarse_valid, 0], priors[coarse_valid])))
            and np.isnan(coarse_pose[~coarse_valid]).all(), "Coarse estimate differs from its shortlist and prior")
    delta_xy = top - np.rint(truth[:, None, :2] + position[:, None])
    require(np.isin(delta_xy[top_valid], np.arange(-160, 161, 16)).all()
            and ((top[top_valid] >= 16) & (top[top_valid] + 16 <= size_xy)).all(),
            "Coarse shortlist is outside the original search grid or map")

    with np.load(run / "validation-posteriors.npz", allow_pickle=False) as data:
        require(data["window_ids"].tolist() == ids, "Fine predictions did not use the original pooled windows in order")
        stops, candidates = data["row_stops"], data["candidate_xy_px_yaw_rad"]
        probability, fine_pose, covariance = data["probability"], data["estimate_xy_px_yaw_rad"], data["covariance_en_yaw"]
    require(stops.shape == (n + 1,) and stops.dtype.kind == "i" and stops[0] == 0 and (np.diff(stops) >= 0).all()
            and candidates.shape == (stops[-1], 3) and probability.shape == (stops[-1],)
            and fine_pose.shape == (n, 3) and covariance.shape == (n, 3, 3)
            and np.isfinite(probability).all() and (probability >= 0).all(), "Invalid fine posterior layout")
    fine_valid = np.diff(stops) > 0
    require(np.isfinite(fine_pose[fine_valid]).all() and np.isnan(fine_pose[~fine_valid]).all()
            and np.isfinite(covariance[fine_valid]).all() and np.isnan(covariance[~fine_valid]).all(),
            "Fine prediction availability differs from the candidate set")
    coarse_error = pose_errors(coarse_pose, truth, resolution)
    fine_error = pose_errors(fine_pose, truth, resolution)
    supported = np.zeros(n, dtype=bool)
    calibrated = np.zeros(n, dtype=bool)
    for row, name in enumerate(ids):
        selection = slice(stops[row], stops[row + 1])
        poses = fine_candidates(top[row, top_valid[row]], priors[row], abs(float(resolution[0])), size_xy)
        require(np.array_equal(poses, candidates[selection]), f"Fine candidates do not follow the verified priors for {name}")
        if len(poses):
            weights = probability[selection]
            require(math.isclose(weights.sum(), 1.0) and np.array_equal(fine_pose[row], poses[weights.argmax()]),
                    f"Invalid posterior estimate for {name}")
            delta = pose_errors(poses, truth[row], resolution)
            supported[row] = ((np.linalg.norm(delta[:, :2], axis=1) <= POSITION_M)
                              & (np.abs(delta[:, 2]) <= np.deg2rad(HEADING_DEG))).any()
            cov = covariance[row]
            require(np.allclose(cov, cov.T, atol=1e-10) and (np.linalg.eigvalsh(cov) > 0).all(),
                    f"Invalid fine covariance for {name}")
            error = fine_error[row]
            calibrated[row] = error @ np.linalg.solve(cov, error) <= CHI_SQUARE_95

    runs = np.asarray([row["run"] for row in windows])
    run_order = list(dict.fromkeys(runs))
    for report in (baseline, coarse, fine):
        require(set(report["per_run"]) == set(run_order), "Validation per-run membership differs")
    masks = [(None, np.ones(n, dtype=bool)), *((name, runs == name) for name in run_order)]
    supplied_heading = np.abs(np.rad2deg(wrap(priors - truth[:, 2])))
    for name, mask in masks:
        scope = name or "pooled validation"
        base_row, coarse_row, fine_row = ([report["per_run"][name] for report in (baseline, coarse, fine)]
                                         if name else (baseline, coarse, fine))
        count = int(mask.sum())
        require(base_row["windows"] == count == coarse_row["windows"] == fine_row["windows"],
                f"Validation window count differs for {scope}")
        audit_metrics(base_row["coarse_top1"], {
            "predictions": count, "coverage": 1.0, "prior_heading_median_deg": float(np.median(supplied_heading[mask])),
            "prior_heading_rmse_deg": float(np.sqrt(np.mean(supplied_heading[mask] ** 2))),
        }, f"epoch-one baseline on {scope}")
        require(base_row["coarse_top1"]["position_finite_rmse_m"] >= 0
                and math.isfinite(base_row["coarse_top1"]["position_finite_rmse_m"])
                and 0 <= base_row["oracle_support_windows"] <= base_row["valid_fine_pose_windows"] <= count,
                f"Invalid epoch-one baseline position or oracle for {scope}")
        audit_metrics(base_row, {"oracle_support_rate": base_row["oracle_support_windows"] / count}, scope)
        oracle = int(supported[mask].sum())
        audit_metrics(coarse_row, {"valid_fine_pose_windows": int(fine_valid[mask].sum()),
                                  "oracle_support_windows": oracle, "oracle_support_rate": oracle / count}, scope)
        updated = position_heading(coarse_error, mask)
        audit_metrics(coarse_row["coarse_top1"], {
            "predictions": updated["predictions"], "coverage": updated["coverage"],
            "position_finite_rmse_m": updated["rmse"], "position_finite_median_m": updated["median"],
            "prior_heading_median_deg": updated["heading"], "prior_heading_rmse_deg": updated["heading_rmse"],
        }, f"joint coarse on {scope}")
        refined = position_heading(fine_error, mask)
        audit_metrics(fine_row, {
            "predictions": refined["predictions"], "coverage": refined["coverage"], "finite_rmse_m": refined["rmse"],
            "finite_median_error_m": refined["median"], "median_heading_error_deg": refined["heading"],
            "calibrated_95_pct_coverage": float(calibrated[mask].mean()),
        }, f"joint fine on {scope}")
    base_parts = baseline["per_run"].values()
    require(baseline["oracle_support_windows"] == sum(row["oracle_support_windows"] for row in base_parts)
            and baseline["valid_fine_pose_windows"] == sum(row["valid_fine_pose_windows"] for row in base_parts)
            and math.isclose(baseline["coarse_top1"]["position_finite_rmse_m"], math.sqrt(sum(
                row["coarse_top1"]["position_finite_rmse_m"] ** 2 * row["windows"] for row in base_parts) / n)),
            "Epoch-one aggregate does not agree with its per-run metrics")
    require(fine["calibration"]["fit_windows"] == int(fine_valid.sum()), "Unexpected calibration fit count")


def fmt(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def percent(value):
    return f"{100 * value:.2f}%"


def metric_row(label, baseline, coarse, fine):
    original, updated = baseline["coarse_top1"], coarse["coarse_top1"]
    rmse = " / ".join(fmt(value) for value in (
        original["position_finite_rmse_m"], updated["position_finite_rmse_m"], fine["finite_rmse_m"]))
    heading = " / ".join(fmt(value) for value in (
        original["prior_heading_median_deg"], updated["prior_heading_median_deg"], fine["median_heading_error_deg"]))
    coverage = " / ".join(percent(row["coverage"]) for row in (original, updated, fine))
    oracle = " / ".join(f"{row['oracle_support_windows']:,} ({percent(row['oracle_support_rate'])})"
                        for row in (baseline, coarse))
    return f"| {label} | {fine['windows']:,} | {rmse} | {heading} | {coverage} | {oracle} |"


def markdown(history, best, baseline, coarse, fine, digests):
    epoch = best["epoch"]
    lines = [
        "# BEVLoc joint coarse and fine training",
        "",
        f"Ten epochs used {SPLIT_COUNTS['train']:,} training windows. Epoch {epoch} had the lowest total loss on "
        f"pooled validation, which combined {VALIDATION_COUNTS['val']:,} original validation windows and "
        f"{VALIDATION_COUNTS['test']:,} former test windows. Checkpoint selection, fine calibration, and this "
        "comparison used the same pooled windows. An independent test result requires a separate untouched split.",
        "",
        "## Localization on pooled validation",
        "",
        "The epoch-one coarse baseline and joint models used identical windows, position offsets, and heading priors. "
        "The first two heading values describe the supplied prior. The third describes the predicted fine pose. "
        "RMSE and median heading error use finite predictions. Coverage uses all windows. Oracle support counts "
        "windows with a valid candidate within 2 m and 15° among the fine poses from the top five coarse cells.",
        "",
        "| Run | Windows | RMSE m (baseline / coarse / fine) | Median heading error ° (baseline / coarse / fine) | Coverage (baseline / coarse / fine) | Oracle (baseline / joint) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        metric_row("**Pooled validation**", baseline, coarse, fine),
    ]
    lines.extend(metric_row(f"`{run}`", baseline["per_run"][run], row, fine["per_run"][run])
                 for run, row in coarse["per_run"].items())
    lines.extend([
        "",
        "## Training and pooled validation losses",
        "",
        "| Epoch | Train coarse | Train fine | Train total | Validation coarse | Validation fine | Validation total |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in history:
        label = f"**{row['epoch']}**" if row["epoch"] == epoch else str(row["epoch"])
        values = [fmt(row[split][key], 6) for split in ("train", "validation") for key in LOSS_FIELDS]
        lines.append("| " + " | ".join([label, *values]) + " |")
    attempted = sum(row["optimizer_steps"] for row in history)
    skipped = sum(row["amp_skipped_steps"] for row in history)
    lines.extend([
        "",
        f"The training history records {attempted - skipped:,} optimizer updates from {attempted:,} attempts "
        f"with {skipped:,} skipped by mixed precision. The fitted 95% pose ellipsoid covered "
        f"{percent(fine['calibrated_95_pct_coverage'])} of pooled windows.",
        "",
        f"Source commit `{COMMIT}`. Initial epoch-one coarse SHA-256 `{INITIAL_COARSE}`. "
        f"Window index SHA-256 `{INDEX_SHA256}`.",
        "",
    ])
    lines.extend(f"- `{name}` SHA-256 `{digests[name]}`" for name in BEST_FILES)
    lines.append("")
    lines.append("The checksum manifest covers all ten paired epoch checkpoints. The selected and final pairs match their corresponding epoch snapshots.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Verify and summarize the ten-epoch BEVLoc joint run")
    for name in ("--index", "--shortlist", "--initial-coarse", "--run-dir", "--out"):
        parser.add_argument(name, type=Path, required=True)
    parser.add_argument("--runner", type=Path, default=Path(__file__).with_name("train-joint-pooled.py"))
    args = parser.parse_args()

    index, windows, shortlist, baseline = audit_inputs(args.index, args.shortlist)
    run = args.run_dir
    digests = audit_manifest(run)
    history = read_json(run / "history.json")
    config = read_json(run / "run-config.json")
    best = audit_history(history, config, shortlist, args.runner)
    coarse = read_json(run / "validation-coarse.json")
    fine = read_json(run / "validation.json")
    audit_predictions(run, index, windows, baseline, coarse, fine, best["epoch"])
    audit_checkpoints(run, args.initial_coarse, config, history, best, coarse, fine, digests)
    pending = args.out.with_suffix(args.out.suffix + ".pending")
    pending.write_text(markdown(history, best, baseline, coarse, fine, digests))
    pending.replace(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
