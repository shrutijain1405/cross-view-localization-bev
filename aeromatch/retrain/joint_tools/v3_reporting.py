import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory


PHASES = (("train", "Train"), ("validation", "Validation"))
LOSSES = (("joint_loss", "Joint"), ("coarse_loss", "Coarse"), ("fine_loss", "Fine"))
CONTROLS = ("real", "black", "permuted", "released_aerial_only", "random")
RANKS = ("1", "3", "5", "10")


def decimal(value, precision=4):
    return "—" if value is None else f"{value:.{precision}f}"


def percent(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def outcome(value, positive="Pass", negative="Fail"):
    return "—" if value is None else positive if value else negative


def table_row(values):
    return "| " + " | ".join(str(value) for value in values) + " |"


def loss_plot(path, history):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(11.4, 3.5), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, len(LOSSES))
    epochs = [row["epoch"] for row in history]
    for axis, (loss, label) in zip(axes, LOSSES):
        axis.set_title(label)
        axis.set_xlabel("Epoch")
        axis.set_xticks(epochs)
        axis.grid(axis="y", alpha=0.22)
        axis.set_axisbelow(True)
        for (split, phase), color, marker in zip(PHASES, ("#176487", "#ad4923"), ("o", "s")):
            values = [row[split][loss] for row in history]
            axis.plot(epochs, values, color=color, marker=marker, label=phase, linewidth=1.7, markersize=4)
    axes[0].set_ylabel("Loss")
    axes[-1].legend(frameon=False)
    figure.savefig(path, dpi=150)


def loss_history(history):
    lines = [
        "## Training and validation losses",
        "",
        "| Epoch | Train coarse | Train fine | Train total | Validation coarse | Validation fine | Validation total |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in history:
        values = [decimal(row[phase][loss], 6) for phase, _ in PHASES for loss, _ in LOSSES[1:] + LOSSES[:1]]
        lines.append(table_row([row["epoch"], *values]))
    return lines


def diagnostic_history(history):
    scored = [(row["epoch"], split, report) for row in history for split, report in row.get("diagnostics", {}).items()]
    if not scored:
        return []
    lines = [
        "## V2 coarse retrieval diagnostics",
        "",
        "Gate outcomes use validation. The eight-epoch patience and rank-collapse conditions are recorded for review. "
        "Training runs for the configured epoch count.",
        "",
        "| Epoch | Split | Same-cell NLL | Ground rank | Aerial rank | Black p | Permuted p | Rank > 10 | Beats black (p < 0.01) | Beats released | All gates |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |",
    ]
    gate_keys = ("ground_and_aerial_rank_above_10", "beats_black_p_below_0_01", "beats_offset_released_aerial_only")
    for epoch, split, report in scored:
        rank = report["effective_rank"]
        controls = report["paired_same_cell_r10"]
        gates = report.get("criteria", {})
        values = [decimal(controls[name]["one_sided_block_permutation_p"], 6) if name in controls else "—"
                  for name in ("black", "permuted")]
        lines.append(table_row([
            epoch, split, decimal(report["same_cell_nll"]), decimal(rank["ground"], 2), decimal(rank["aerial"], 2),
            *values, *(outcome(gates.get(name)) for name in gate_keys), outcome(report.get("passes_all_criteria")),
        ]))
    lines.extend([
        "",
        "Recall entries show R@1, R@3, R@5, and R@10 in that order.",
        "",
        "| Epoch | Split | Rule | Real | Black images | Permuted pairs | Released aerial-only | Random |",
        "| ---: | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for epoch, split, report in scored:
        for rule, label in (("same_cell", "Same-cell"), ("code_rule", "Code rule")):
            recalls = []
            for method in CONTROLS:
                by_rank = report["recall"].get(method, {}).get(rule)
                recalls.append(" / ".join(percent(by_rank[key]) for key in RANKS) if by_rank else "—")
            lines.append(table_row([epoch, split, label, *recalls]))
    lines.extend([
        "",
        "| Epoch | Best validation same-cell R@10 | Best R@10 epoch | Rank above 10 throughout | Rank below 3 | Patience of 8 reached |",
        "| ---: | ---: | ---: | --- | --- | --- |",
    ])
    for row in history:
        if "diagnostics" in row:
            conditions = row["early_stop_conditions"]
            lines.append(table_row([
                row["epoch"], percent(row["best_recall_at_10"]), row["best_recall_epoch"],
                outcome(row["rank_above_10_every_epoch"], "Yes", "No"),
                outcome(conditions["effective_rank_below_3"], "Yes", "No"),
                outcome(conditions["recall_patience_8"], "Yes", "No"),
            ]))
    lines.extend(["", "Per-run retrieval metrics are in [history.json](history.json)."])
    return lines


def checkpoint_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_pair(out, config, epoch, coarse, fine):
    import torch

    coarse_path, fine_path = out / "best-coarse.pt", out / "best-fine.pt"
    coarse_sha = checkpoint_hash(coarse_path)
    records = [torch.load(path, map_location="cpu", weights_only=True) for path in (coarse_path, fine_path)]
    coarse_record, fine_record = records
    if (coarse["coarse_sha256"] != coarse_sha or fine_record["coarse_sha256"] != coarse_sha
            or fine_record["calibration"] != fine["calibration"]):
        raise ValueError("The final fine checkpoint or validation report identifies a different coarse model")
    if any(record["best_epoch"] != epoch or record["source"] != config["source"]
           or record["initial_coarse_sha256"] is not None for record in records):
        raise ValueError("The final pair does not match the selected epoch and fresh-run provenance")
    if coarse_record["joint_config"] != config["training"] or fine_record["config"] != config["training"]:
        raise ValueError("The final pair does not match the training configuration")

    archived = torch.load(out / "epochs" / f"epoch-{epoch:02d}.pt", map_location="cpu", weights_only=True)
    if archived["epoch"] != epoch or archived["source"] != config["source"]:
        raise ValueError("The final pair does not match evaluation epoch provenance")
    for record, key in zip(records, ("coarse_weights", "fine_weights")):
        expected = archived[key]
        weights = record["weights"]
        if weights.keys() != expected.keys() or not all(torch.equal(value, expected[name]) for name, value in weights.items()):
            raise ValueError(f"The final checkpoint differs from epoch {epoch} {key}")
    return coarse_sha, checkpoint_hash(fine_path)


def localization_row(label, coarse, fine):
    top = coarse["coarse_top1"]
    count = fine["windows"]
    coverage = (top["coverage"], fine["coverage"], coarse["oracle_support_rate"])
    counts = (top["predictions"], fine["predictions"], coarse["oracle_support_windows"])
    if (not count or count != coarse["windows"]
            or not 0 <= counts[2] <= coarse["valid_fine_pose_windows"] == counts[1] <= counts[0] <= count
            or any(not math.isclose(value, n / count) for value, n in zip(coverage, counts))):
        raise ValueError(f"Inconsistent final validation coverage for {label}")
    return table_row([
        label, f"{count:,}", decimal(top["position_finite_rmse_m"], 2), decimal(fine["finite_rmse_m"], 2),
        decimal(top["prior_heading_median_deg"], 2), decimal(fine["median_heading_error_deg"], 2),
        percent(coverage[0]), percent(coverage[1]), f"{counts[2]:,} ({percent(coverage[2])})",
    ])


def final_results(out, history, config):
    coarse, fine = [json.loads((out / name).read_text()) for name in ("validation-coarse.json", "validation.json")]
    chosen = min(history, key=lambda row: row["validation"]["joint_loss"])
    epoch = chosen["epoch"]
    validation_count = chosen["val_windows"]
    if (coarse["split"] != "val" or fine["split"] != "val" or fine["calibration"]["fit_split"] != "val"
            or coarse["best_epoch"] != epoch or fine["best_epoch"] != epoch
            or coarse["windows"] != validation_count or fine["windows"] != validation_count
            or fine["validation_source_counts"] != {"val": validation_count}
            or sum(row["windows"] for row in fine["per_run"].values()) != validation_count
            or set(coarse["per_run"]) != set(fine["per_run"])):
        raise ValueError("Final metrics do not match the minimum-loss pair on validation")
    coarse_sha, fine_sha = validate_pair(out, config, epoch, coarse, fine)
    lines = [
        "## Selected pair on validation",
        "",
        f"Epoch {epoch} had the lowest validation joint loss ({decimal(chosen['validation']['joint_loss'], 6)}). "
        "The coarse heading error uses the supplied prior. The fine heading error uses the predicted pose. RMSE and "
        "median heading error use finite predictions. Coverage uses all windows.",
        "",
        "| Run | Windows | Coarse RMSE m | Fine RMSE m | Prior median heading error ° | Fine median heading error ° | Coarse coverage | Fine coverage | Oracle support |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        localization_row("**Validation**", coarse, fine),
    ]
    lines.extend(localization_row(f"`{run}`", values, fine["per_run"][run]) for run, values in coarse["per_run"].items())
    lines.extend([
        "",
        "Oracle support counts windows with at least one valid fine candidate within 2 m and 15° of the reference pose.",
        "",
        "The selected checkpoints match the archived weights for their epoch. The fine checkpoint identifies the selected "
        "coarse checkpoint and the fitted validation calibration.",
        "",
        f"- `best-coarse.pt` SHA-256 `{coarse_sha}`",
        f"- `best-fine.pt` SHA-256 `{fine_sha}`",
    ])
    return lines


def write_progress(out, history, *, expected_epochs, completed):
    out = Path(out)
    count = len(history)
    if (expected_epochs <= 0 or count > expected_epochs or [row["epoch"] for row in history] != list(range(1, count + 1))
            or (completed and count != expected_epochs)):
        raise ValueError("Invalid completed epoch history")
    config_path = out / "run-config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    pilot = config.get("training", {}).get("pilot", False)
    status = "Complete" if completed else "Finalizing validation" if count == expected_epochs and not pilot else "In progress"
    lines = [
        "# BEVLoc v3 joint training",
        "",
        f"{status}. {count} of {expected_epochs} epochs complete.",
        "",
        "Evaluation for this run uses validation. The held-out test split is reserved for a separate evaluation.",
    ]
    if pilot:
        lines.extend(["", "This pilot records optimization and validation losses for the timed run."])
    if history and "diagnostics" in history[-1]:
        last = history[-1]
        lines.extend([
            "",
            f"Best validation real same-cell R@10 is {percent(last['best_recall_at_10'])} "
            f"at epoch {last['best_recall_epoch']}. The final coarse and fine pair is selected by validation joint loss.",
        ])
    if count:
        lines.extend(["", *loss_history(history)])
        lines.extend(["", *diagnostic_history(history)])
    if completed and not pilot:
        lines.extend(["", *final_results(out, history, config)])
    source = config.get("source")
    if source:
        lines.extend(["", f"Run source commit `{source['commit']}`. Window index SHA-256 `{source['index_sha256']}`."])
    with TemporaryDirectory(dir=out, prefix=".v3-report-") as temporary:
        staging = Path(temporary)
        picture, summary = staging / "loss-curves.png", staging / "RUN-SUMMARY.md"
        loss_plot(picture, history)
        summary.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        picture.replace(out / picture.name)
        summary.replace(out / summary.name)
