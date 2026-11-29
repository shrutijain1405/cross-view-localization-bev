from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.special import logsumexp
import torch
from torch.utils.data import DataLoader, Dataset

from aeromatch.retrain.aerial import (
    REGISTER_AERIAL_MODEL, REGISTER_HALO_TOKENS, REGISTER_TILE_TOKENS, AerialFeatureCache,
)
from aeromatch.retrain.ground import cache_path, ground_cache_metadata, load_cached_bev, validate_v2_ground_encoder
from aeromatch.retrain.metrics import derangement, paired_recall, participation_ratio, random_recall, ranked_hits, retrieval_hits
from aeromatch.retrain.model import CoarseMatcher, bev_augmentation, coarse_loss, crop_scores, same_cell_indices
from aeromatch.retrain.windows import validate_v2_index, window_index_id


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    pending.replace(path)


class GroundWindows(Dataset):
    def __init__(self, windows, directory, include_black):
        self.windows = windows
        self.paths = [cache_path(directory, window["id"]) for window in windows]
        missing = [str(path) for path in self.paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} ground cache windows missing, first: {missing[0]}")
        self.include_black = include_black

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, item):
        path = self.paths[item]
        if self.include_black:
            return item, load_cached_bev(path), load_cached_bev(path, black=True)
        return item, load_cached_bev(path)


class Crops:
    def __init__(self, index, aerial, windows, orientation):
        self.targets = np.asarray([window["ground_truth_px"] for window in windows], dtype=np.float64)
        self.headings = np.asarray([window["heading_rad"] for window in windows])
        self.aerial = aerial
        self.orientation = orientation
        self.cell = 32
        self.radius = 128
        offsets = np.arange(-160, 161, 16)
        self.offsets = np.stack(np.meshgrid(offsets, offsets), axis=-1).reshape(-1, 2)
        self.mpp = abs(float(index["map"]["resolution_xy"][0]))

    def positions(self, rows, jitter):
        centers = np.rint(self.targets[rows] + jitter)
        return centers[:, None] + self.offsets

    def sample(self, rows, jitter, device):
        candidates = self.positions(rows, jitter)
        angles = None if self.orientation == "north_up" else np.broadcast_to(self.headings[rows, None], candidates.shape[:-1])
        valid = self.aerial.valid(candidates, self.cell, heading_rad=angles)
        features = np.zeros((*valid.shape, self.aerial.channels), dtype=np.float16)
        if valid.any():
            features[valid] = self.aerial.sample(
                candidates[valid], self.cell, heading_rad=None if angles is None else angles[valid]
            )
        batch = (features, candidates.astype(np.float32), self.targets[rows].astype(np.float32), valid)
        return tuple(torch.from_numpy(array).to(device) for array in batch)


def load_caches(index, ground_dir, aerial_dir):
    ground = ground_cache_metadata(ground_dir)
    aerial = AerialFeatureCache(aerial_dir)
    if ground["index_id"] != window_index_id(index):
        raise ValueError("Ground cache belongs to a different window index")
    if not ground["black"]:
        raise ValueError("Ground cache must include the black-image control")
    if tuple(index["map"]["shape_hw"]) != aerial.map_shape:
        raise ValueError("Aerial cache map dimensions differ from the window index")
    for key in ("map_sha256", "map_vrt_sha256"):
        if index["map"].get(key) and index["map"][key] != aerial.metadata[key]:
            raise ValueError(f"Aerial cache and window index disagree on {key}")
    if index.get("protocol") == "v2":
        validate_v2_index(index)
        validate_v2_ground_encoder(ground["backbone"], ground["channels"])
        required = {
            "model_id": REGISTER_AERIAL_MODEL,
            "tile_tokens": REGISTER_TILE_TOKENS,
            "halo_tokens": REGISTER_HALO_TOKENS,
            "patch_size_px": 14,
            "image_scale": 4,
        }
        if aerial.stage == "last" and (
            aerial.channels != 768 or any(aerial.metadata.get(key) != value for key, value in required.items())
        ):
            raise ValueError("The v2 aerial cache requires the full DINOv2 register patch features")
    return ground, aerial


def make_loader(windows, ground_dir, batch_size, workers, device, *, black=False, shuffle=False, drop_last=False, seed=0):
    dataset = GroundWindows(windows, ground_dir, black)
    return DataLoader(
        dataset, batch_size=batch_size, num_workers=workers, shuffle=shuffle,
        drop_last=drop_last, pin_memory=device.type == "cuda", generator=torch.Generator().manual_seed(seed),
    )


def autocast(device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def eval_offsets(windows, seed, radius):
    return np.array([
        np.random.default_rng(int.from_bytes(hashlib.sha256(f"{seed}:{w['id']}".encode()).digest()[:8], "little"))
        .uniform(-radius, radius, size=2)
        for w in windows
    ])


def evaluation_seed(seed, split):
    if split == "val":
        return seed
    digest = hashlib.sha256(f"bevloc-retrieval:{seed}:{split}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def qualification_criteria(recall, comparisons, ranks, window_count, *, v2):
    real_r10 = recall["real"]["same_cell"]["10"]
    released_r10 = recall.get("released_aerial_only", {}).get("same_cell", {}).get("10")
    black = comparisons["black"]
    beats_black = black["real_minus_control"] > 0 and black["one_sided_block_permutation_p"] < 0.01
    gates = {
        "ground_and_aerial_rank_above_10": min(ranks.values()) > 10,
        "beats_offset_released_aerial_only": None if released_r10 is None else real_r10 > released_r10,
    }
    if v2:
        gates["beats_black_p_below_0_01"] = beats_black
    else:
        permuted = comparisons["permuted"]
        gates.update(
            validation_windows_at_least_500=window_count >= 500,
            beats_random=real_r10 > recall["random"]["same_cell"]["10"],
            beats_black_and_permuted_p_below_0_01=(
                beats_black and permuted["real_minus_control"] > 0
                and permuted["one_sided_block_permutation_p"] < 0.01
            ),
        )
    return gates


@torch.inference_mode()
def evaluate(model, index, windows, ground_dir, aerial, orientation, device, batch_size, workers, seed,
             released=None, released_scores=None, heading_error_degrees=15, report_criteria=True, temperature=0.07,
             nms_radius_px=0):
    model.eval()
    loader = make_loader(windows, ground_dir, batch_size, workers, device, black=True)
    if len(windows) < 2:
        raise ValueError("Evaluation requires at least two windows")
    geometry = Crops(index, aerial, windows, orientation)
    offsets = eval_offsets(windows, seed, geometry.radius)
    heading_errors = np.deg2rad(eval_offsets(windows, seed + 3, heading_error_degrees)[:, 0])
    for i, (rows, real, black) in enumerate(loader):
        rows = rows.numpy()
        rotation = torch.from_numpy(heading_errors[rows]).to(device)
        with autocast(device):
            real_batch = model.encode_ground(real.to(device), rotation).cpu().numpy()
            black_batch = model.encode_ground(black.to(device), rotation).cpu().numpy()
        if i == 0:
            real_emb = np.empty((len(windows), real_batch.shape[-1]), dtype=np.float32)
            black_emb = np.empty_like(real_emb)
        real_emb[rows], black_emb[rows] = real_batch, black_batch

    permuted = real_emb[derangement(len(windows), seed + 1)]
    positives = []
    hit_data = {"real": {}, "black": {}, "permuted": {}}
    if released is not None and index["map"].get("map_sha256", released.identity["map_sha256"]) != released.identity["map_sha256"]:
        raise ValueError("Released comparator was opened on a different map")
    if released is not None or released_scores is not None:
        hit_data["released_aerial_only"] = {}
    nll_sum = 0.0
    nll_windows = 0
    full_valid = []
    full_available = {"same_cell": [], "code_rule": []}
    for start in range(0, len(windows), batch_size):
        stop = min(start + batch_size, len(windows))
        rows = np.arange(start, stop)
        features, candidates, targets, valid = geometry.sample(rows, offsets[rows], device)
        with autocast(device):
            aerial_emb = model.encode_aerial(features)
        best, eligible = same_cell_indices(candidates, targets, valid, cell_px=geometry.cell)
        positives.extend(aerial_emb[torch.arange(len(rows), device=device)[eligible], best[eligible]].cpu().numpy())
        candidates_np, valid_np = candidates.cpu().numpy(), valid.cpu().numpy()
        full_valid.append(valid_np)
        hits = retrieval_hits(candidates_np, targets.cpu().numpy(), valid_np, geometry.cell)
        for rule, matches in hits.items():
            full_available[rule].append(matches)
        scores = {
            name: crop_scores(torch.from_numpy(values[rows]).to(device), aerial_emb).cpu().numpy()
            for name, values in (("real", real_emb), ("black", black_emb), ("permuted", permuted))
        }
        same_cell = hits["same_cell"]
        labeled = same_cell.any(axis=1)
        logits = scores["real"][labeled] / temperature
        all_logits = np.where(valid_np[labeled], logits, -np.inf)
        positive_logits = np.where(same_cell[labeled], logits, -np.inf)
        nll_sum += float((logsumexp(all_logits, axis=1) - logsumexp(positive_logits, axis=1)).sum())
        nll_windows += int(labeled.sum())
        if released_scores is not None:
            scores["released_aerial_only"] = released_scores[rows]
        elif released is not None:
            scores["released_aerial_only"] = released.score(candidates_np, valid_np)
        for name, score in scores.items():
            for rule, matches in hits.items():
                hit_data[name].setdefault(rule, []).append(
                    ranked_hits(matches, score, valid_np, candidates_np, nms_radius_px))

    merged = {
        name: {rule: {str(k): np.concatenate([batch[str(k)] for batch in batches])
                      for k in (1, 3, 5, 10)} for rule, batches in rules.items()}
        for name, rules in hit_data.items()
    }
    recall = {
        name: {rule: {k: float(values.mean()) for k, values in ranks.items()} for rule, ranks in rules.items()}
        for name, rules in merged.items()
    }
    valid = np.concatenate(full_valid)
    available = {rule: np.concatenate(values) for rule, values in full_available.items()}
    recall["random"] = {rule: random_recall(values, valid) for rule, values in available.items()}
    v2 = index.get("protocol") == "v2"
    per_run = {}
    for run in dict.fromkeys(w["run"] for w in windows):
        selected = np.array([w["run"] == run for w in windows])
        run_recall = {
            name: {rule: {k: float(values[selected].mean()) for k, values in ranks.items()}
                   for rule, ranks in rules.items()}
            for name, rules in merged.items()
        }
        if v2:
            run_recall["random"] = {rule: random_recall(values[selected], valid[selected])
                                    for rule, values in available.items()}
        per_run[run] = {
            "windows": int(selected.sum()),
            "same_cell_r10": {name: rules["same_cell"]["10"] for name, rules in run_recall.items()},
            "code_rule_r10": {name: rules["code_rule"]["10"] for name, rules in run_recall.items()},
        }
        if v2:
            per_run[run]["recall"] = run_recall
    real = merged["real"]["same_cell"]["10"]
    comparisons = {
        name: paired_recall(real, rules["same_cell"]["10"], windows, seed + 2)
        for name, rules in merged.items() if name != "real"
    }
    ranks = {"ground": participation_ratio(real_emb), "aerial": participation_ratio(positives)}
    report = {
        "windows": len(windows),
        "seed": seed,
        "heading_error_degrees": heading_error_degrees,
        "prior_offset_px_per_axis": geometry.radius,
        "windows_without_valid_candidate": int((~valid.any(axis=1)).sum()),
        "recall": recall, "paired_same_cell_r10": comparisons, "effective_rank": ranks,
        "same_cell_nll": nll_sum / nll_windows if nll_windows else None, "nll_windows": nll_windows,
        "per_run": per_run,
    }
    if nms_radius_px > 0:
        report["nms_radius_px"] = nms_radius_px  # the random baseline is always without NMS
    if not report_criteria:
        return report

    gates = qualification_criteria(recall, comparisons, ranks, len(windows), v2=v2)
    return {**report, "criteria": gates, "passes_all_criteria": all(gate is True for gate in gates.values())}


@torch.inference_mode()
def cache_released_scores(released, index, aerial, windows, seed, batch_size, orientation="north_up"):
    if index["map"].get("map_sha256", released.identity["map_sha256"]) != released.identity["map_sha256"]:
        raise ValueError("Released comparator was opened on a different map")
    geometry = Crops(index, aerial, windows, orientation)
    offsets = eval_offsets(windows, seed, geometry.radius)
    result = []
    for start in range(0, len(windows), batch_size):
        rows = np.arange(start, min(start + batch_size, len(windows)))
        candidates = geometry.positions(rows, offsets[rows])
        angles = None if orientation == "north_up" else np.broadcast_to(
            geometry.headings[rows, None], candidates.shape[:-1]
        )
        result.append(released.score(candidates, aerial.valid(candidates, geometry.cell, heading_rad=angles)))
    return np.concatenate(result)


def write_checkpoint(path, record):
    pending = path.with_suffix(".tmp")
    torch.save(record, pending)
    pending.replace(path)


def write_epoch_reports(run_dir, record):
    history = record["history"]
    scored = [row for row in history if row.get("validation") is not None]
    rank_held = scored[-1]["rank_above_10_every_epoch"] if scored else None
    interval = record["config"].get("eval_every", 1)
    v2 = record["config"].get("protocol") == "v2"
    next_scored = (len(history) // interval + 1) * interval
    stop_reason = record.get("stop_reason")
    write_json(run_dir / "history.json", history)
    status = {
        "epochs": len(history), "best_epoch": record["best_epoch"],
        "qualified_epoch": record["qualified_epoch"] if rank_held else None,
        "rank_above_10_every_training_epoch": rank_held is True,
        "rank_above_10_every_scored_epoch": rank_held,
        "stop_reason": stop_reason, "latest_checkpoint": "last.pt",
        "eval_every": interval,
        "scored_epochs": [row["epoch"] for row in scored],
        "last_scored_epoch": scored[-1]["epoch"] if scored else None,
        "next_scored_epoch": next_scored if next_scored <= record["config"]["epochs"] and stop_reason is None else None,
    }
    if v2:
        best = record["best_epoch"]
        passed = best > 0 and history[best - 1]["validation"]["passes_all_criteria"]
        status.update(best_passes_validation_criteria=passed, qualified_epoch=best if passed else None)
    write_json(run_dir / "status.json", status)


def emit_progress(event, epoch, last_path, *, checkpoint_epoch=None, **details):
    if checkpoint_epoch is None:
        checkpoint_epoch = epoch - 1
    print(json.dumps({
        "event": event, "epoch": epoch,
        "latest_checkpoint": last_path.name if checkpoint_epoch else None,
        "checkpoint_epoch": checkpoint_epoch or None,
        **details,
    }, allow_nan=False), flush=True)


def read_checkpoint(path, ground, aerial, device):
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record["ground_cache"] != ground or record["aerial_cache"] != aerial.metadata:
        raise ValueError("Checkpoint was trained with different cache identities")
    model = CoarseMatcher(**record["architecture"]).to(device)
    model.load_state_dict(record["weights"])
    return model, record


def learning_rate(base, step, steps_per_epoch, epochs):
    if step < steps_per_epoch:
        return base * ((step + 1) / steps_per_epoch)
    remaining = max(1, steps_per_epoch * (epochs - 1) - 1)
    progress = (step - steps_per_epoch) / remaining
    return base * (1 + math.cos(math.pi * progress)) / 2


def train(index, ground_dir, aerial_dir, run_dir, args, released=None):
    ground, aerial = load_caches(index, ground_dir, aerial_dir)
    v2 = index.get("protocol") == "v2"
    orientation = ground.get("orientation", "north_up")
    control = args.negative_control
    if control and aerial.stage != "stem":
        raise ValueError("The negative control requires a stem aerial cache")
    if not control and aerial.stage != "last":
        raise ValueError("The retrained matcher requires a last-stage aerial cache")
    if not control and args.translation_metres > index["settings"]["max_translation_m"]:
        raise ValueError("BEV translation exceeds the margin recorded in the window index")
    if min(args.rotation_degrees, args.translation_metres, args.vicreg_weight) < 0:
        raise ValueError("Rotation, translation and VICReg weight must be nonnegative")
    if control and args.batch_size not in (1, 32):
        raise ValueError("The negative control uses one window per batch")
    batch_size = 1 if control else args.batch_size
    if batch_size < 32 and not (control or args.smoke):
        raise ValueError("Use at least 32 windows per training batch")
    if min(args.epochs, batch_size, args.eval_batch_size, args.patience) < 1 or args.epochs > 50:
        raise ValueError("Epochs must be 1–50. Batch sizes and patience must be positive.")
    eval_every = getattr(args, "eval_every", 1)
    if not isinstance(eval_every, int) or eval_every < 1:
        raise ValueError("Evaluation interval must be a positive integer")
    if v2 and eval_every != 1:
        raise ValueError("The v2 protocol evaluates validation every epoch")
    schedule_epochs = getattr(args, "lr_schedule_epochs", None)
    if schedule_epochs is not None and (type(schedule_epochs) is not int or schedule_epochs < args.epochs):
        raise ValueError("The learning-rate schedule must span at least the requested training epochs")
    fixed_epochs = getattr(args, "fixed_epochs", False)
    joint_epoch_metrics = getattr(args, "joint_epoch_metrics", False)
    if joint_epoch_metrics and (control or eval_every != 1):
        raise ValueError("Joint epoch metrics require joint training evaluated every epoch")
    if args.max_train_steps is not None and args.max_train_steps < 1:
        raise ValueError("Maximum training steps must be positive")
    if v2 and released is None and not (control or args.smoke or args.max_train_steps is not None):
        raise ValueError("The v2 protocol requires the released aerial-only comparator")

    train_windows = index["splits"]["train"]
    validation = index["splits"]["val"]
    if len(train_windows) < batch_size or len(validation) < 2:
        raise ValueError("The index needs one full training batch and at least two validation windows")
    if len(train_windows) < 2:
        raise ValueError("Training retrieval controls need at least two indexed training windows")
    training_evaluation = train_windows
    if args.smoke:
        train_limit = batch_size * (args.max_train_steps or 1)
        train_windows = train_windows[:train_limit]
        training_evaluation = training_evaluation[:max(2, train_limit)]
        validation = validation[:max(args.eval_batch_size, 2)]
    device = torch.device(args.device)
    architecture = {"ground_channels": ground["channels"], "aerial_channels": aerial.channels,
                    "window_size": index["settings"]["window_size"],
                    "normalization": "batch" if control else "group",
                    "feature_dropout": 0.0 if control else args.feature_dropout}
    config = {
        "seed": args.seed, "batch_size": batch_size, "eval_batch_size": args.eval_batch_size, "epochs": args.epochs,
        "eval_every": eval_every,
        "learning_rate": args.learning_rate, "patience": args.patience, "objective": "cosine_gaussian" if control else args.loss,
        "neighbors": args.neighbors, "vicreg_weight": 0.0 if control else args.vicreg_weight,
        "temperature": args.temperature, "rotation_degrees": 0.0 if control else args.rotation_degrees,
        "translation_metres": 0.0 if control else args.translation_metres, "smoke": args.smoke,
        "max_train_steps": args.max_train_steps, "negative_control": control,
        "released_comparator": None if released is None else released.identity,
        "selection_rule": getattr(args, "selection_rule", "code_rule"),
    }
    if v2:
        config["protocol"] = "v2"
    if not control:
        config["joint_fine_negatives"] = 24
    if schedule_epochs is not None:
        config["lr_schedule_epochs"] = schedule_epochs
    if fixed_epochs:
        config["fixed_epochs"] = True
    if joint_epoch_metrics:
        from aeromatch.retrain.training_epoch import joint_fine_matches, joint_validation_losses

        config["joint_epoch_metrics"] = True
    if min(config["learning_rate"], config["temperature"]) <= 0:
        raise ValueError("Learning rate and temperature must be positive")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    last_path = run_dir / "last.pt"
    if last_path.exists() != args.resume:
        raise ValueError("Use an unused output directory for a new run or --resume with an existing last.pt")
    torch.manual_seed(args.seed)
    if args.resume:
        model, record = read_checkpoint(last_path, ground, aerial, device)
        if {**record["config"], "eval_every": eval_every} != config or record["architecture"] != architecture:
            raise ValueError("Resume options differ from the stored run")
        record["config"] = config
        write_epoch_reports(run_dir, record)
    else:
        model = CoarseMatcher(**architecture).to(device)
        record = {"history": [], "best_score": -1, "best_epoch": 0, "equal_black_epochs": 0,
                  "qualified_score": -1, "qualified_epoch": None}
    # Coarse and fine are trained together with one summed loss, as in the released BEVLoc training.
    fine = fine_loss = export_joint_fine = None
    if not control:
        from aeromatch.retrain.fine import FineMatcher, _fine_loss as fine_loss, export_joint_fine  # fine imports this module

        fine_architecture = {"ground_dim": 256 * 4, "aerial_dim": aerial.channels * 4}
        fine = FineMatcher(**fine_architecture).to(device)
        if args.resume:
            fine.load_state_dict(record["fine_weights"])
    start_epoch = len(record["history"])
    if record.get("stop_reason") is not None or start_epoch == args.epochs:
        if fine is not None and (run_dir / "best.pt").exists() and not (run_dir / "fine.pt").exists():
            export_joint_fine(index, ground_dir, ground, aerial, run_dir, args)
        return record["history"][-1]
    parameters = list(model.parameters()) + (list(fine.parameters()) if fine is not None else [])
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"], weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    if args.resume:
        optimizer.load_state_dict(record["optimizer"])
        scaler.load_state_dict(record["scaler"])

    geometry = Crops(index, aerial, train_windows, orientation)
    steps = len(train_windows) // batch_size
    if args.max_train_steps is not None:
        steps = min(args.max_train_steps, steps)
    train_evaluation_seed = evaluation_seed(args.seed, "train")
    validation_seed = evaluation_seed(args.seed, "val")
    train_comparison = validation_comparison = None
    scored = [row for row in record["history"] if row.get("validation") is not None]
    rank_held = scored[-1]["rank_above_10_every_epoch"] if scored else None
    scored_without_improvement = sum(row["epoch"] > record["best_epoch"] for row in scored)
    for epoch in range(start_epoch, args.epochs):
        started = time.perf_counter()
        torch.manual_seed(args.seed + epoch)
        rng = np.random.default_rng(args.seed + epoch)
        fine_rng = np.random.default_rng((args.seed + epoch, 1))  # own stream, so the fine negatives do not shift the coarse crop jitter
        loader = make_loader(train_windows, ground_dir, batch_size, args.workers, device,
                             shuffle=not control, drop_last=True, seed=args.seed + epoch)
        totals = {}
        seen = 0
        fine_accuracy_total = 0.0
        model.train()
        if fine is not None:
            fine.train()
        for step, (rows, bev) in enumerate(loader):
            n = len(rows)
            jitter = rng.uniform(-geometry.radius, geometry.radius, size=(n, 2))
            features, candidates, targets, valid = geometry.sample(rows.numpy(), jitter, device)
            rotation, shift = bev_augmentation(n, device=device, metres_per_pixel=geometry.mpp,
                                               rotation_degrees=config["rotation_degrees"],
                                               translation_metres=config["translation_metres"])
            step_lr = learning_rate(config["learning_rate"], epoch * steps + step, steps, schedule_epochs or args.epochs)
            if step == 0:
                first_lr = step_lr
            for group in optimizer.param_groups:
                group["lr"] = step_lr
            optimizer.zero_grad(set_to_none=True)
            with autocast(device):
                ground_emb, aerial_emb = model(bev.to(device), features, rotation, shift, normalize=False)
            losses = coarse_loss(
                ground_emb, aerial_emb, candidates, targets + shift, valid, cell_px=geometry.cell,
                metres_per_pixel=geometry.mpp, temperature=config["temperature"], neighbor_mode=config["neighbors"],
                vicreg_weight=config["vicreg_weight"], objective=config["objective"], far_thresh_m=3.0,
                normalize_variance=v2,
            )
            if fine is not None:
                losses["fine"], fine_accuracy = fine_loss(fine, model, train_windows, rows, bev, aerial, orientation, geometry.mpp,
                                                          config["joint_fine_negatives"], fine_rng, device, train_ground=True)
                losses["coarse"] = losses["loss"]
                losses["loss"] = losses["coarse"] + losses["fine"]
                if joint_epoch_metrics:
                    fine_accuracy_total += float(fine_accuracy.detach()) * n
            if not torch.isfinite(losses["loss"]):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch + 1}, batch {step + 1}")
            scaler.scale(losses["loss"]).backward()
            scaler.step(optimizer)
            scaler.update()
            for key, value in losses.items():
                totals[key] = totals.get(key, 0.0) + float(value.detach()) * n
            seen += n
            if step == 0 or (step + 1) % 50 == 0:
                emit_progress("optimizer_progress", epoch + 1, last_path, optimizer_steps_seen=step + 1,
                              optimizer_steps_total=steps, elapsed_seconds=time.perf_counter() - started)
            if step + 1 >= steps:
                break
        optimization_seconds = time.perf_counter() - started
        train_metrics = metrics = None
        improved = qualified = False
        stop = None
        if (epoch + 1) % eval_every == 0:
            if v2 and released is not None and train_comparison is None:
                emit_progress("released_scoring_started", epoch + 1, last_path,
                              split="train", windows=len(training_evaluation))
                train_comparison = cache_released_scores(
                    released, index, aerial, training_evaluation, train_evaluation_seed, args.eval_batch_size, orientation
                )
            emit_progress("scoring_started", epoch + 1, last_path, split="train", windows=len(training_evaluation))
            train_metrics = evaluate(model, index, training_evaluation, ground_dir, aerial, orientation, device,
                                     args.eval_batch_size, args.workers, train_evaluation_seed,
                                     released_scores=train_comparison,
                                     heading_error_degrees=config["rotation_degrees"], report_criteria=False,
                                     temperature=config["temperature"])
            if released is not None and validation_comparison is None:
                emit_progress("released_scoring_started", epoch + 1, last_path, split="val", windows=len(validation))
                validation_comparison = cache_released_scores(
                    released, index, aerial, validation, validation_seed, args.eval_batch_size,
                    orientation if v2 else "north_up",
                )
            emit_progress("scoring_started", epoch + 1, last_path, split="val", windows=len(validation))
            metrics = evaluate(model, index, validation, ground_dir, aerial, orientation, device,
                               args.eval_batch_size, args.workers, validation_seed, released_scores=validation_comparison,
                               heading_error_degrees=config["rotation_degrees"], temperature=config["temperature"])
            if joint_epoch_metrics:
                emit_progress("joint_scoring_started", epoch + 1, last_path,
                              train_windows=len(training_evaluation), validation_windows=len(validation))
                metrics["losses"], metrics["fine_contrastive_accuracy"] = joint_validation_losses(
                    model, fine, index, validation, ground_dir, aerial, orientation, device,
                    batch_size, args.workers, config,
                )
                metrics["loss_batch_size"] = batch_size
                train_metrics["fine_contrastive_accuracy"] = fine_accuracy_total / seen
                train_metrics["fine_match"], metrics["fine_match"] = joint_fine_matches(
                    model, fine, index, training_evaluation, validation, ground_dir, aerial, orientation, device,
                    args.eval_batch_size, args.workers, train_evaluation_seed, validation_seed,
                )
            rank_held = rank_held is not False and metrics["criteria"]["ground_and_aerial_rank_above_10"]
            metrics["passes_all_criteria"] &= (
                (v2 or rank_held) and not (control or args.smoke or args.max_train_steps is not None)
            )
            metrics["released_comparator"] = config["released_comparator"]
            # Checkpoint selection and early stopping use the released code's hit rule by default:
            # a cell centre within one cell diagonal (45.25 px) of the true position.
            real = metrics["recall"]["real"][config["selection_rule"]]["10"]
            if not v2:  # the first protocol keeps its same-cell rules, as on main
                same_cell = metrics["recall"]["real"]["same_cell"]["10"]
                black = metrics["recall"]["black"]["same_cell"]["10"]
                record["equal_black_epochs"] = record["equal_black_epochs"] + 1 if same_cell == black else 0
                qualified = metrics["passes_all_criteria"] and same_cell > record["qualified_score"]
                if qualified:
                    record.update(qualified_score=same_cell, qualified_epoch=epoch + 1)
            improved = real > record["best_score"]
            scored_without_improvement = 0 if improved else scored_without_improvement + 1
            if improved:
                record.update(best_score=real, best_epoch=epoch + 1)
            if not control and not args.smoke and not fixed_epochs:
                if min(metrics["effective_rank"].values()) < 3:
                    stop = "effective_rank_below_3"
                elif not v2 and record["equal_black_epochs"] >= 3:
                    stop = "real_and_black_recall_equal_for_three_epochs"
                elif scored_without_improvement >= args.patience:
                    stop = "validation_patience"
        epoch_metrics = {
            "epoch": epoch + 1, "train_windows": seen, "optimizer_steps": steps, "optimization_seconds": optimization_seconds,
            "losses": {key: value / seen for key, value in totals.items()}, "training": train_metrics, "validation": metrics,
            "rank_above_10_every_epoch": rank_held is True,
            "rank_above_10_every_scored_epoch": rank_held,
        }
        if joint_epoch_metrics or schedule_epochs is not None:
            epoch_metrics.update(learning_rate_first=first_lr, learning_rate_last=step_lr)
        record["history"].append(epoch_metrics)
        record.update(weights=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                      architecture=architecture, config=config, ground_cache=ground, aerial_cache=aerial.metadata,
                      stop_reason=stop)
        if fine is not None:
            record.update(fine_weights=fine.state_dict(), fine_architecture=fine_architecture)
        (run_dir / "epochs").mkdir(exist_ok=True)
        write_checkpoint(run_dir / "epochs" / f"epoch-{epoch + 1:02d}.pt", record)
        if improved:
            write_checkpoint(run_dir / "best.pt", record)
        if qualified:
            write_checkpoint(run_dir / "qualified.pt", record)
        write_checkpoint(last_path, record)
        write_epoch_reports(run_dir, record)
        if metrics is None:
            emit_progress("checkpoint_saved", epoch + 1, last_path, checkpoint_epoch=epoch + 1)
        else:
            print(json.dumps(record["history"][-1], allow_nan=False), flush=True)
        if stop is not None:
            break
    if fine is not None and (run_dir / "best.pt").exists():
        export_joint_fine(index, ground_dir, ground, aerial, run_dir, args)
    return record["history"][-1]
