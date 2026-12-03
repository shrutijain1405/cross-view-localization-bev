import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
from pathlib import Path


BASELINE_SETTINGS = Path("aeromatch/config/pilot_baseline.json")


def read_json(path):
    return json.loads(Path(path).read_text())


def settings_for(args):
    settings = read_json(args.settings)
    settings.setdefault("retrain", {})
    return settings


def checksum(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def map_geometry(settings):
    from osgeo import gdal

    georef = gdal.Open(settings["vrt_file"])
    if georef is None:
        raise ValueError(f"Could not read georeference {settings['vrt_file']}")
    x, dx, xy, y, yx, dy = georef.GetGeoTransform()
    spatial_ref = georef.GetSpatialRef()
    if spatial_ref is None or spatial_ref.GetAuthorityCode(None) != "32617" or max(abs(xy), abs(yx)) > 1e-6:
        raise ValueError("Use a north-up EPSG:32617 map")
    return (x, y), (dx, dy), (georef.RasterYSize, georef.RasterXSize)


def prepare(args):
    import cv2

    from aeromatch.retrain.ground import prepare_disparities
    from aeromatch.retrain.training import write_json

    settings = settings_for(args)
    manifest = read_json(settings["eval"]["subset_manifest"])
    if args.workers > 1:
        cv2.setNumThreads(1)
    result = prepare_disparities(settings, manifest, args.prepared_dir, split_names=args.splits, workers=args.workers)
    write_json(Path(args.prepared_dir) / "preparation.json", result)
    counts = {run: {**stats, "missing_right": len(stats["missing_right"])} for run, stats in result.items()}
    print(json.dumps(counts, indent=2))


def index_windows(args):
    from aeromatch.retrain.training import write_json
    from aeromatch.retrain.windows import build_window_index, validate_v2_index, window_index_id

    settings = settings_for(args)
    v2 = settings["retrain"].get("protocol") == "v2"
    if args.stride is not None:
        settings["retrain"]["window_stride"] = args.stride
    manifest = read_json(settings["eval"]["subset_manifest"])
    origin, resolution, shape = map_geometry(settings)
    index = build_window_index(settings, manifest, origin, resolution, shape,
                               args.holdout_run,
                               args.spatial_buffer_m, args.prepared_dir)
    index["map"].update(map_sha256=checksum(settings["map_file"]), map_vrt_sha256=checksum(settings["vrt_file"]))
    print(json.dumps({key: index[key] for key in ("validation_holdout_run", "validation_spatial_buffer_m",
                                                  "window_counts", "split_counts", "route_overlap")},
                     indent=2), flush=True)
    if v2:
        validate_v2_index(index)
    write_json(args.index, index)
    print(f"Window index SHA-256 {window_index_id(index)}")


def ground_cache(args):
    from aeromatch.retrain.ground import build_ground_cache
    from aeromatch.retrain.windows import validate_v2_index

    settings = settings_for(args)
    index = read_json(args.index)
    if settings["retrain"].get("protocol") == "v2" or index.get("protocol") == "v2":
        validate_v2_index(index)
        if args.backbone != "resnet101-layer3":
            raise ValueError("The v2 ground cache requires all 1024 ResNet-101 layer 3 channels")
    settings["retrain"]["height_pooling"] = args.height_pooling
    result = build_ground_cache(
        index, settings, args.ground_dir, device=args.device, split_names=args.splits,
        backbone=args.backbone, pooling=args.pooling, orientation=args.orientation,
        batch_frames=args.batch_frames, max_windows_per_split=args.max_windows,
    )
    print(json.dumps(result, indent=2))


def aerial_cache(args):
    from aeromatch.retrain.aerial import (
        REGISTER_AERIAL_MODEL, REGISTER_HALO_TOKENS, REGISTER_TILE_TOKENS, build_aerial_cache, write_aerial_pca,
    )
    from aeromatch.retrain.windows import validate_v2_index

    settings = settings_for(args)
    v2 = settings["retrain"].get("protocol") == "v2"
    if v2:
        if args.index is None:
            raise ValueError("Pass --index with a verified v2 window index before building an aerial cache")
        index = read_json(args.index)
        validate_v2_index(index)
        for key, path in (("map_sha256", settings["map_file"]), ("map_vrt_sha256", settings["vrt_file"])):
            if checksum(path) != index["map"][key]:
                raise ValueError(f"Aerial cache map and window index disagree on {key}")
    register_cache = v2 and args.stage == "last"
    model = args.model or (REGISTER_AERIAL_MODEL if register_cache else "facebook/dinov2-base")
    if register_cache and (
        model != REGISTER_AERIAL_MODEL
        or args.tile_tokens not in {None, REGISTER_TILE_TOKENS}
        or args.halo_tokens != REGISTER_HALO_TOKENS
    ):
        raise ValueError("The v2 aerial cache requires DINOv2 registers, 48-token tiles and an 8-token halo")
    cache = build_aerial_cache(
        settings["map_file"], args.aerial_dir, map_vrt=settings["vrt_file"], stage=args.stage,
        model_id=model, revision=args.revision, device=args.device, local_files_only=not args.allow_download,
        tile_tokens=args.tile_tokens, halo_tokens=args.halo_tokens,
    )
    if args.pca:
        write_aerial_pca(args.aerial_dir, args.pca)
    print(json.dumps(cache.metadata, indent=2))


def diagnostics(args):
    from aeromatch.retrain.ground import save_ground_diagnostic

    index = read_json(args.index)
    save_ground_diagnostic(index, args.ground_dir, args.window_id or index["splits"][args.split][0]["id"], args.out)


def load_released(args):
    if args.released_checkpoint is None:
        return None
    from aeromatch.retrain.released import ReleasedAerialPrior

    return ReleasedAerialPrior(settings_for(args)["map_file"], args.released_checkpoint, device=args.device)


@contextmanager
def training_output(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"A trainer already uses {directory}") from exc
        yield


def train_coarse(args):
    from aeromatch.retrain.training import train
    from aeromatch.retrain.windows import validate_v2_index

    index = read_json(args.index)
    if settings_for(args)["retrain"].get("protocol") == "v2":
        validate_v2_index(index)
    with training_output(args.out):
        train(index, args.ground_dir, args.aerial_dir, args.out, args, released=load_released(args))


def evaluate_coarse(args):
    import torch

    from aeromatch.retrain.training import evaluate, evaluation_seed, load_caches, read_checkpoint, write_json
    from aeromatch.retrain.windows import validate_v2_index

    index = read_json(args.index)
    v2 = index.get("protocol") == "v2"
    if settings_for(args)["retrain"].get("protocol") == "v2":
        validate_v2_index(index)
    ground, aerial = load_caches(index, args.ground_dir, args.aerial_dir)
    device = torch.device(args.device)
    model, record = read_checkpoint(args.checkpoint, ground, aerial, device)
    if args.limit_windows is not None and args.limit_windows < 2:
        raise ValueError("Evaluation window limit must be at least two")
    windows = index["splits"][args.split][:args.limit_windows]
    released = load_released(args)
    report = evaluate(
        model, index, windows, args.ground_dir, aerial, ground["orientation"], device,
        args.eval_batch_size, args.workers, evaluation_seed(record["config"]["seed"], args.split), released=released,
        heading_error_degrees=record["config"]["rotation_degrees"], temperature=record["config"]["temperature"],
        report_criteria=not v2 or args.split == "val", nms_radius_px=args.nms_radius_px,
    )
    report["split"] = args.split
    report["released_comparator"] = None if released is None else released.identity
    config = record["config"]
    report["smoke"] = (config["smoke"] or config["max_train_steps"] is not None
                       or config["negative_control"] or args.limit_windows is not None)
    report["epoch"] = len(record["history"])
    status = args.checkpoint.parent / "status.json"
    report["rank_above_10_every_training_epoch"] = (
        read_json(status)["rank_above_10_every_training_epoch"] if status.is_file()
        else record["history"][-1]["rank_above_10_every_epoch"]
    )
    if "passes_all_criteria" in report:
        report["passes_all_criteria"] &= (v2 or report["rank_above_10_every_training_epoch"]) and not report["smoke"]
    write_json(args.out, report)
    print(json.dumps(report, indent=2))


def train_refinement(args):
    from aeromatch.retrain.fine import train_fine

    with training_output(args.out):
        report = train_fine(read_json(args.index), args.ground_dir, args.aerial_dir, args.coarse_checkpoint,
                            args.out, args)
    print(json.dumps(report, indent=2))


def evaluate_refinement(args):
    from aeromatch.retrain.fine import evaluate_fine
    from aeromatch.retrain.training import write_json

    report = evaluate_fine(read_json(args.index), args.ground_dir, args.aerial_dir, args.coarse_checkpoint,
                           args.fine_checkpoint, args.split, args)
    write_json(args.out, report)
    print(json.dumps(report, indent=2))


def closed_loop(args):
    from aeromatch.retrain.closed_loop import evaluate_closed_loop

    report = evaluate_closed_loop(read_json(args.index), args.ground_dir, args.aerial_dir, args.coarse_checkpoint,
                                  args.fine_checkpoint, args.split, args)
    print(json.dumps(report, indent=2))


def replay_candidates(args):
    from aeromatch.retrain.sequence_replay import replay_sequence

    report = replay_sequence(
        args.captures, limit=args.shortlist_size, position_radius_m=args.position_radius_m,
        heading_radius_rad=math.radians(args.heading_radius_deg), motion_weight=args.motion_weight,
        translation_sigma_m=args.translation_sigma_m, heading_sigma_rad=math.radians(args.heading_sigma_deg),
        lookback=args.lookback, lookahead=args.lookahead)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved offline sequence report to {args.out}")


def main():
    parser = argparse.ArgumentParser(description="BEVLoc cached-encoder retrained baseline")
    parser.add_argument("--settings", type=Path, default=BASELINE_SETTINGS)
    commands = parser.add_subparsers(required=True)
    data = commands.add_parser("prepare-depth")
    data.add_argument("--prepared-dir", type=Path, required=True)
    data.add_argument("--workers", type=int, default=1)
    data.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=("val",))
    data.set_defaults(run=prepare)

    indexing = commands.add_parser("index")
    indexing.add_argument("--index", type=Path, required=True)
    validation = indexing.add_mutually_exclusive_group()
    validation.add_argument("--official-validation", dest="holdout_run", action="store_const", const=None,
                            help="Use the approved validation split (default)")
    validation.add_argument("--holdout-run", help="Explicitly select a training run for a holdout experiment")
    indexing.add_argument("--prepared-dir", type=Path)
    indexing.add_argument("--stride", type=int, help="Frame step (defaults to 8 for v2 and 1 for the pilot)")
    indexing.add_argument("--spatial-buffer-m", type=float, default=0.0)
    indexing.set_defaults(run=index_windows)

    ground = commands.add_parser("cache-ground")
    ground.add_argument("--index", type=Path, required=True)
    ground.add_argument("--ground-dir", type=Path, required=True)
    ground.add_argument("--device", default="cpu")
    ground.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=("train", "val", "test"))
    ground.add_argument("--backbone", choices=("resnet101-layer3", "resnet101-layer2", "resnet101-layer2-layer3", "dinov2-base"), default="resnet101-layer3")
    ground.add_argument("--pooling", choices=("mean", "log1p_sum"), default="mean")
    ground.add_argument("--height-pooling", choices=("max", "mean"), default="max")
    ground.add_argument("--orientation", choices=("north_up", "ego"), default="north_up")
    ground.add_argument("--batch-frames", type=int, default=8)
    ground.add_argument("--max-windows", type=int)
    ground.set_defaults(run=ground_cache)

    aerial = commands.add_parser("cache-aerial")
    aerial.add_argument("--aerial-dir", type=Path, required=True)
    aerial.add_argument("--index", type=Path, help="Verified window index (required for v2)")
    aerial.add_argument("--stage", choices=("last", "stem"), default="last")
    aerial.add_argument("--model")
    aerial.add_argument("--revision")
    aerial.add_argument("--device", default="cpu")
    aerial.add_argument("--allow-download", action="store_true")
    aerial.add_argument("--tile-tokens", type=int)
    aerial.add_argument("--halo-tokens", type=int, default=8)
    aerial.add_argument("--pca", type=Path)
    aerial.set_defaults(run=aerial_cache)

    diagnostic = commands.add_parser("inspect-ground")
    diagnostic.add_argument("--index", type=Path, required=True)
    diagnostic.add_argument("--ground-dir", type=Path, required=True)
    diagnostic.add_argument("--window-id")
    diagnostic.add_argument("--split", choices=("train", "val", "test"), default="val")
    diagnostic.add_argument("--out", type=Path, required=True)
    diagnostic.set_defaults(run=diagnostics)

    for name, run in (("train-coarse", train_coarse), ("eval-coarse", evaluate_coarse)):
        command = commands.add_parser(name)
        command.add_argument("--index", type=Path, required=True)
        command.add_argument("--ground-dir", type=Path, required=True)
        command.add_argument("--aerial-dir", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--device", default="cpu")
        command.add_argument("--workers", type=int, default=0)
        command.add_argument("--eval-batch-size", type=int, default=8)
        command.add_argument("--released-checkpoint", type=Path)
        command.set_defaults(run=run)
        if name == "eval-coarse":
            command.add_argument("--checkpoint", type=Path, required=True)
            command.add_argument("--nms-radius-px", type=float, default=0,
                                 help="Inference only: suppress cells within this many map pixels of a better cell (0 = off)")
            command.add_argument("--limit-windows", type=int)
            command.add_argument("--split", choices=("train", "val", "test"), default="val")
            continue
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--batch-size", type=int, default=32)
        command.add_argument("--epochs", type=int, default=50)
        command.add_argument("--eval-every", type=int, default=1, help="Score train and validation every N epochs")
        command.add_argument("--learning-rate", type=float, default=3e-4)
        command.add_argument("--patience", type=int, default=8)
        command.add_argument("--temperature", type=float, default=0.07)
        command.add_argument("--feature-dropout", type=float, default=0.1)
        command.add_argument("--loss", choices=("infonce", "cosine_gaussian"), default="infonce")
        command.add_argument("--neighbors", choices=("soft", "exclude"), default="soft")
        command.add_argument("--vicreg-weight", type=float, default=0.1)
        command.add_argument("--rotation-degrees", type=float, default=15)
        command.add_argument("--translation-metres", type=float, default=1)
        command.add_argument("--negative-control", action="store_true")
        command.add_argument("--resume", action="store_true")
        command.add_argument("--smoke", action="store_true")
        command.add_argument("--max-train-steps", type=int)

    for name, run in (("train-fine", train_refinement), ("eval-fine", evaluate_refinement),
                      ("eval-closed-loop", closed_loop)):
        command = commands.add_parser(name)
        command.add_argument("--index", type=Path, required=True)
        command.add_argument("--ground-dir", type=Path, required=True)
        command.add_argument("--aerial-dir", type=Path, required=True)
        command.add_argument("--coarse-checkpoint", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--device", default="cpu")
        command.set_defaults(run=run)
        if name != "train-fine":
            command.add_argument("--fine-checkpoint", type=Path, required=True)
            command.add_argument("--nms-radius-px", type=float, default=0,
                                 help="Inference only: non-maximum suppression radius for the coarse candidates (0 = off)")
            command.add_argument("--split", choices=("train", "val", "test"), default="val")
        if name == "eval-closed-loop":
            command.add_argument("--gps-period-s", type=float, default=10.0)
            command.add_argument("--sequence-matching", action="store_true",
                                 help="Select each fine registration from the current and previous windows")
            command.add_argument("--sequence-lookback", type=int, default=4)
            command.add_argument("--sequence-motion-weight", type=float, default=0.15)
            command.add_argument("--imu-root", type=Path, help="Read IMU data from this run root")
            command.add_argument("--limit-windows", type=int)
            command.add_argument("--run-id", help="Evaluate just this manifest run from its first indexed window")
            command.add_argument("--capture-candidates", action="store_true",
                                 help="Save all fine hypotheses for offline replay alongside stock results")
            command.add_argument("--old-results", type=Path)
            continue
        command.add_argument("--workers", type=int, default=0)
        command.add_argument("--batch-size", type=int, default=16)
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--smoke", action="store_true")
        if name == "train-fine":
            command.add_argument("--epochs", type=int, default=10)
            command.add_argument("--learning-rate", type=float, default=3e-4)
            command.add_argument("--negatives", type=int, default=24)
            command.add_argument("--top-k", type=int, default=5)
            command.add_argument("--max-train-steps", type=int)
            command.add_argument("--resume", action="store_true")
        else:
            command.add_argument("--predictions-out", type=Path)

    replay = commands.add_parser("replay-sequence", help="Select a motion-consistent path from saved fine candidates")
    replay.add_argument("--captures", type=Path, required=True, help="Candidate JSONL directory from eval-closed-loop")
    replay.add_argument("--out", type=Path, required=True)
    replay.add_argument("--shortlist-size", type=int, default=10)
    replay.add_argument("--position-radius-m", type=float, default=2.0)
    replay.add_argument("--heading-radius-deg", type=float, default=15.0)
    replay.add_argument("--motion-weight", type=float, default=0.15)
    replay.add_argument("--translation-sigma-m", type=float, default=1.0)
    replay.add_argument("--heading-sigma-deg", type=float, default=15.0)
    replay.add_argument("--lookback", type=int, help="Previous windows in each bounded replay search")
    replay.add_argument("--lookahead", type=int, help="Future windows in each bounded replay search")
    replay.set_defaults(run=replay_candidates)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
