import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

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
CHECKPOINT_SHA256 = {
    1: "c36943d5f411e84b9513694ee388b7bfcd3b4f309a1fccf4ecc593f9e2adf147",
    2: "91d93997569083845f0da978747d989ad824e36950286f56e551da5165c71b29",
    6: "43bcf1acdfe09568d3a5849bd8c7c092167926f8bae83c1fe114677f72080a02",
}
INDEX_SHA256 = "3072e50ff407bd57baf53916a1bf6b3f1d2e2cae427c32cedb6a63c2c9475244"
INDEX_ID = "2af48296585eb4b7613030cd6a0c443af942a7fc34c64899a8101924b6fa5f8c"
GROUND_METADATA_SHA256 = "40e30614a624268cc484fcb9a94661f0d29776097e9d3f88a6ae204078ec2551"
AERIAL_METADATA_SHA256 = "7c6c5da214d7a769b2beb11e742a6d0b27257c87aab60139169f81d7bab605e6"
AERIAL_FEATURE_SHA256 = "97331c2e3f3975f48ba64520d12ac7bb6438e0c5d4113ec8a9434edd9f89c3ce"
SPLIT_COUNTS = {"train": 3071, "val": 491, "test": 2768}
SEED = 0
BATCH_SIZE = 16
TOP_K = 5
POSITION_THRESHOLD_M = 2.0
HEADING_THRESHOLD_DEG = 15.0


def verify_sha256(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {digest.hexdigest()} != {expected}")


def shortlist(centers, scores):
    centers = np.asarray(centers, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    keep = np.isfinite(scores) & np.isfinite(centers).all(axis=-1)
    ranking = np.argsort(-scores[keep], kind="stable")[:TOP_K]
    return centers[keep][ranking]


def fine_poses(aerial, centers, prior, mpp, fine):
    offsets = np.arange(-4, 5, 2, dtype=np.float64) / mpp
    dx, dy = np.meshgrid(offsets, offsets)
    xy = centers[:, None] + np.stack((dx, dy), axis=-1).reshape(1, -1, 2)
    xy = np.unique(xy.reshape(-1, 2), axis=0)
    angles = fine._wrap_angle(prior + np.deg2rad(np.arange(-30, 31, 15)))
    xy = np.broadcast_to(xy[:, None], (len(xy), len(angles), 2))
    angles = np.broadcast_to(angles, xy.shape[:-1])
    valid = aerial.valid(xy, fine._CELL_PIXELS, heading_rad=angles)
    return np.column_stack((xy[valid], angles[valid]))


def oracle_supported(poses, truth, mpp, fine):
    residuals = fine._residual_en(poses, truth, mpp)
    position_ok = np.linalg.norm(residuals[:, :2], axis=-1) <= POSITION_THRESHOLD_M
    heading_ok = np.abs(residuals[:, 2]) <= np.deg2rad(HEADING_THRESHOLD_DEG)
    return bool((position_ok & heading_ok).any())


def summarize(errors, priors, pose_counts, support):
    finite = np.isfinite(errors)
    position = errors[finite]
    heading = priors[finite]
    return {
        "windows": len(errors),
        "valid_fine_pose_windows": int((pose_counts > 0).sum()),
        "oracle_support_windows": int(support.sum()),
        "oracle_support_rate": float(support.mean()),
        "coarse_top1": {
            "predictions": int(finite.sum()),
            "coverage": float(finite.mean()),
            "position_finite_rmse_m": float(np.sqrt(np.mean(position ** 2))) if len(position) else None,
            "position_finite_median_m": float(np.median(position)) if len(position) else None,
            "prior_heading_rmse_deg": float(np.sqrt(np.mean(heading ** 2))) if len(heading) else None,
            "prior_heading_median_deg": float(np.median(heading)) if len(heading) else None,
        },
    }


@torch.inference_mode()
def evaluate(index, windows, ground_dir, aerial, orientation, models, device, workers, fine, training):
    loader = training.make_loader(windows, ground_dir, BATCH_SIZE, workers, device)
    geometry = training.Crops(index, aerial, windows, orientation)
    cached_headings = geometry.headings.copy()
    priors = fine._wrap_angle(cached_headings + training.eval_offsets(windows, SEED + 1, np.deg2rad(15))[:, 0])
    geometry.headings = priors
    offsets = training.eval_offsets(windows, SEED, geometry.radius)
    truth = np.asarray([fine._truth_pose(window) for window in windows])
    heading_errors = np.abs(np.rad2deg(fine._wrap_angle(priors - truth[:, 2])))
    positions = np.full((len(models), len(windows)), np.inf)
    pose_counts = np.zeros(positions.shape, dtype=int)
    support = np.zeros(positions.shape, dtype=bool)
    processed = 0
    for rows, bev in loader:
        rows = rows.numpy()
        if not np.array_equal(rows, np.arange(processed, processed + len(rows))):
            raise ValueError("Ground loader returned the pooled validation windows out of order")
        bev = bev.to(device)
        with training.autocast(device):
            correction = priors[rows] - cached_headings[rows] if orientation == "north_up" else None
            if correction is not None:
                correction = torch.as_tensor(correction, dtype=torch.float32, device=device)
            features, candidates, _, valid = geometry.sample(rows, offsets[rows], device)
        candidates = candidates.cpu().numpy()
        for model_idx, model in enumerate(models.values()):
            with training.autocast(device):
                ground_embeddings = model.encode_ground(bev, rotation_rad=correction)
                candidate_embeddings = model.encode_aerial(features)
            scores = torch.einsum("bd,bkd->bk", ground_embeddings, candidate_embeddings).masked_fill(~valid, -torch.inf)
            for i, row_scores in enumerate(scores.cpu().numpy()):
                row = rows[i]
                centers = shortlist(candidates[i], row_scores)
                poses = fine_poses(aerial, centers, priors[row], geometry.mpp, fine)
                pose_counts[model_idx, row] = len(poses)
                support[model_idx, row] = oracle_supported(poses, truth[row], geometry.mpp, fine)
                if len(centers):
                    positions[model_idx, row] = float(np.linalg.norm(centers[0] - truth[row, :2]) * geometry.mpp)
        processed += len(rows)
        if processed % 256 == 0 or processed == len(windows):
            print(json.dumps({"event": "shortlist_progress", "windows": processed, "total": len(windows)}), flush=True)
    if processed != len(windows):
        raise ValueError(f"Ground loader returned {processed} of {len(windows)} pooled validation windows")
    runs = np.asarray([window["run"] for window in windows])
    run_masks = {run: runs == run for run in dict.fromkeys(runs)}
    reports = {}
    for model_idx, epoch in enumerate(models):
        errors = positions[model_idx]
        counts = pose_counts[model_idx]
        supported = support[model_idx]
        reports[epoch] = {
            **summarize(errors, heading_errors, counts, supported),
            "per_run": {
                run: summarize(errors[mask], heading_errors[mask], counts[mask], supported[mask])
                for run, mask in run_masks.items()
            },
        }
    return reports


def choose_epoch(reports):
    return max(reports, key=lambda epoch: (reports[epoch]["oracle_support_windows"], epoch == 2, -epoch))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--ground-dir", type=Path, required=True)
    parser.add_argument("--aerial-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be nonnegative")

    repo = args.repo.resolve()
    git = ["git", "-C", str(repo)]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if subprocess.run([*git, "merge-base", "--is-ancestor", COMMIT, commit]).returncode != 0:
        raise ValueError(f"Expected a checkout containing source commit {COMMIT}, got {commit}")
    for name, digest in SOURCE_SHA256.items():
        verify_sha256(repo / "aeromatch" / "retrain" / name, digest)
    sys.path.insert(0, str(repo))
    from aeromatch.retrain import fine, training
    from aeromatch.retrain.windows import window_index_id

    verify_sha256(args.index, INDEX_SHA256)
    verify_sha256(args.ground_dir / "metadata.json", GROUND_METADATA_SHA256)
    verify_sha256(args.aerial_dir / "metadata.json", AERIAL_METADATA_SHA256)
    verify_sha256(args.aerial_dir / "features.npy", AERIAL_FEATURE_SHA256)
    index = json.loads(args.index.read_text())
    if window_index_id(index) != INDEX_ID:
        raise ValueError("Window index identity differs from the original split")
    splits = index["splits"]
    counts = {split: len(splits[split]) for split in SPLIT_COUNTS}
    all_ids = [window["id"] for split in SPLIT_COUNTS for window in splits[split]]
    if counts != SPLIT_COUNTS or len(all_ids) != len(set(all_ids)):
        raise ValueError("Expected the original disjoint train, validation, and test windows")
    windows = splits["val"] + splits["test"]
    ground, aerial = training.load_caches(index, args.ground_dir, args.aerial_dir)
    if aerial.stage != "last":
        raise ValueError("Fine shortlist requires the last-stage aerial features")
    orientation = ground.get("orientation", "north_up")
    device = torch.device(args.device)
    models = {}
    checkpoints = {}
    for epoch, digest in CHECKPOINT_SHA256.items():
        path = args.checkpoint_dir / f"epoch-{epoch:02d}.pt"
        verify_sha256(path, digest)
        model, record = training.read_checkpoint(path, ground, aerial, device)
        if len(record["history"]) != epoch or record["history"][-1]["epoch"] != epoch:
            raise ValueError(f"Checkpoint history does not end at epoch {epoch}: {path}")
        models[epoch] = model.requires_grad_(False).eval()
        checkpoints[epoch] = {"path": str(path.resolve()), "sha256": digest}
        del record
    print(json.dumps({"event": "shortlist_preflight", "windows": counts, "epochs": list(models)}), flush=True)

    reports = evaluate(index, windows, args.ground_dir, aerial, orientation, models, device, args.workers, fine, training)
    epoch = choose_epoch(reports)
    receipt = {
        "repo_commit": COMMIT,
        "checkout_commit": commit,
        "source_sha256": SOURCE_SHA256,
        "index": {"path": str(args.index.resolve()), "sha256": INDEX_SHA256, "window_index_id": INDEX_ID},
        "ground_cache": {"path": str(args.ground_dir.resolve()), "metadata_sha256": GROUND_METADATA_SHA256},
        "aerial_cache": {
            "path": str(args.aerial_dir.resolve()), "metadata_sha256": AERIAL_METADATA_SHA256,
            "features_sha256": AERIAL_FEATURE_SHA256,
        },
        "device": str(device),
        "windows_by_original_split": counts,
        "validation_splits": ["val", "test"],
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "top_k": TOP_K,
        "position_threshold_m": POSITION_THRESHOLD_M,
        "heading_threshold_deg": HEADING_THRESHOLD_DEG,
        "selection_rule": "maximum oracle_support_windows, epoch 2 if tied for maximum, lowest epoch otherwise",
        "selected_epoch": epoch,
        "selected_checkpoint": checkpoints[epoch],
        "epochs": {key: {"checkpoint": checkpoints[key], **report} for key, report in reports.items()},
    }
    training.write_json(args.out, receipt)
    print(json.dumps({"event": "shortlist_complete", "selected_epoch": epoch, "receipt": str(args.out)}), flush=True)


if __name__ == "__main__":
    main()
