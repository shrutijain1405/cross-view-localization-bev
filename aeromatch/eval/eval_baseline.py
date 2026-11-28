from collections import Counter
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import uuid

sys.path.insert(0, ".")
os.environ.setdefault("WANDB_MODE", "offline")

import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

from aeromatch.config.settings import read_settings_file
from aeromatch.data.load_tartandrive2_dataset import TartanDrive
from aeromatch.eval.metrics import MetricsRecorder
from aeromatch.eval.protocol import EvaluationWindows
from aeromatch.models.bev_loc import BEVLoc


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def code_identity():
    files = sorted(p for root in ("aeromatch", "state_estimation") for p in Path(root).rglob("*.py"))
    return {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "python_sources_sha256": {str(p): sha256_file(p) for p in files}}


def data_identity(runs, depth_dir):
    result = {}
    for run in runs:
        modalities = {}
        for folder in ("image_left_color", depth_dir, "gps_odom", "tartanvo_odom", "novatel_imu"):
            directory = run/folder
            if not directory.is_dir():
                raise FileNotFoundError(f"Missing selected modality: {directory}")
            entries = sorted(p for p in directory.iterdir() if p.is_file())
            stats = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in entries]
            modalities[folder] = {"files": len(entries), "file_stat_digest": hashlib.sha256(json.dumps(stats).encode()).hexdigest(),
                                  "metadata_sha256": {p.name: sha256_file(p) for p in entries if p.suffix == ".txt" or p.name == "odometry.npy"}}
        images = {p.stem for p in (run/"image_left_color").iterdir() if p.suffix in (".png", ".jpg")}
        depths = {p.stem for p in (run/depth_dir).glob("*.npy")}
        if images != depths:
            raise ValueError(f"Image/depth frame IDs differ for {run.name}")
        result[run.name] = {"resolved_path": str(run.resolve()), "rgb_frames": len(images), "modalities": modalities}
    return result


def aggregate(results):
    records = [v["summary"]["metrics_v2"] for v in results.values() if v.get("status") == "complete"]
    failures = Counter()
    for record in records:
        failures.update(record.get("matching_failure_counts", {}))
    n = sum(r["evaluated_windows"] for r in records)
    fine_n = sum(r["fine_error_m"]["count"] for r in records)
    return {"complete_trajectories": len(records), "evaluated_windows": n,
            "recall_cell_micro": {str(k): sum(r["recall_cell"][str(k)]*r["evaluated_windows"] for r in records)/n if n else None for k in (1,3,5,10)},
            "recall_cell_macro": {str(k): float(np.mean([r["recall_cell"][str(k)] for r in records])) if records else None for k in (1,3,5,10)},
            "fine_valid_fraction": fine_n/n if n else None,
            "fine_failures": n-fine_n, "matching_failure_counts": dict(failures),
            "fine_rmse_m_micro": float(np.sqrt(sum(r["fine_error_m"]["rmse"]**2*r["fine_error_m"]["count"] for r in records if r["fine_error_m"]["count"])/fine_n)) if fine_n else None,
            "trajectory_metrics": "Per trajectory; no concatenation across trajectory boundaries"}


def export_table(path, results):
    columns = ["trajectory", "status", "windows", "recall_1", "recall_3", "recall_5", "recall_10", "fine_rmse_m", "fine_valid_fraction", "ape_horizontal_rmse_m", "rpe_rmse_m", "rpe_delta_s"]
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for name, record in results.items():
            if "summary" not in record:
                continue
            m = record["summary"]["metrics_v2"]
            writer.writerow(dict(trajectory=name, status=record["status"], windows=m["evaluated_windows"],
                                 **{f"recall_{k}": m["recall_cell"][str(k)] for k in (1,3,5,10)},
                                 fine_rmse_m=m["fine_error_m"]["rmse"], fine_valid_fraction=m["fine_valid_fraction"],
                                 ape_horizontal_rmse_m=m["trajectory_bevloc"]["ape_horizontal_m"]["rmse"],
                                 rpe_rmse_m=m["trajectory_bevloc"]["rpe_translation_m"]["rmse"],
                                 rpe_delta_s=m["trajectory_bevloc"]["rpe_delta_s"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--settings", default="aeromatch/config/pilot_baseline.json")
    parser.add_argument("--ckpts", nargs="+", default=None)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--runs", nargs="+", default=None)
    parser.add_argument("--mode", choices=["open_loop", "closed_loop"], default="closed_loop")
    parser.add_argument("--out", default="output/pilot_baseline")
    parser.add_argument("--limit-batches", type=int)
    parser.add_argument("--lift-marg", choices=["None", "max"], default="None")
    args = parser.parse_args()
    if args.limit_batches is not None and args.limit_batches < 1:
        parser.error("--limit-batches must be positive")
    settings = read_settings_file(args.settings)
    settings["eval"]["mode"] = args.mode
    manifest = json.loads(Path(settings["eval"]["subset_manifest"]).read_text())
    selected = args.runs or manifest["splits"][args.split]
    if len(selected) != len(set(selected)) or not set(selected) <= set(manifest["splits"][args.split]):
        parser.error("--runs must name distinct members of the selected approved split")
    split_root = Path(settings["training"][args.split + "_split"])
    runs = [split_root/name for name in selected]
    identities = data_identity(runs, settings["sensor"]["depth_dir"])
    source = code_identity()
    checkpoints = args.ckpts or [settings["model_ckpt_path"]]
    for checkpoint in checkpoints:
        if Path(checkpoint).name != "bevloc-b=8-g=resnet101-a=dino-b-5.ckpt":
            parser.error("This runner is configured for the verified DINO-B checkpoint")
        identity = {"schema_version": 2, "settings": settings, "subset": manifest, "split": args.split,
                    "runs": selected, "depth_data_identity": identities, "code": source,
                    "checkpoint_sha256": sha256_file(checkpoint), "lift_height_pooling": args.lift_marg,
                    "limit_batches": args.limit_batches, "seed": settings["eval"].get("seed", 0),
                    "map_sha256": {k: sha256_file(settings[k]) for k in ("map_file", "vrt_file")},
                    "packages": {k: importlib.metadata.version(k) for k in ("torch", "numpy", "pytorch-lightning")}}
        experiment_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
        directory = Path(args.out).resolve()/experiment_id
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory/"manifest.json", identity)
        (directory/"code.patch").write_text(subprocess.check_output(["git", "diff", "--", "aeromatch", "state_estimation"], text=True))
        with tarfile.open(directory/"source_snapshot.tar.gz", "w:gz") as archive:
            for filename in source["python_sources_sha256"]:
                archive.add(filename, arcname=filename)
        results_file = directory/"results.json"
        results = json.loads(results_file.read_text()) if results_file.exists() else {}
        for run in runs:
            if results.get(run.name, {}).get("status") == "complete":
                print("SKIP complete configuration", experiment_id, run.name, flush=True)
                continue
            attempt = directory/run.name/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8])
            attempt.mkdir(parents=True)
            status = {"status": "running", "attempt": str(attempt), "experiment_id": experiment_id}
            results[run.name] = status
            write_json(results_file, results)
            recorder = None
            try:
                pl.seed_everything(identity["seed"], workers=True)
                model = BEVLoc.load_from_checkpoint(checkpoint, tartan_drive_settings=settings, map_location="cuda", strict=True)
                model.eval()
                model.bev_net.bev_lift.marginalize_height = args.lift_marg
                model.model = str(attempt/"evaluation")
                model.metric_calc.traj_saver.out_dir = "."
                recorder = MetricsRecorder(attempt/"frames.jsonl", settings["eval"])
                model.evaluation_recorder = recorder
                dataset = TartanDrive([str(run)], model.get_aero_bev(), settings)
                windows = EvaluationWindows(dataset, settings)
                loader = DataLoader(windows, batch_size=None, num_workers=0)
                trainer = pl.Trainer(logger=False, accelerator="gpu", devices=1, enable_checkpointing=False,
                                     enable_progress_bar=False, limit_test_batches=args.limit_batches or 1.0)
                with torch.no_grad():
                    trainer.test(model=model, dataloaders=loader, verbose=False)
                summary = json.loads(Path(model.model + ".json").read_text())
                if not summary["metrics_v2"]["evaluated_windows"]:
                    raise RuntimeError("Evaluation produced no complete windows")
                if args.limit_batches is None:
                    windows.stats["source_frames_excluded_by_loader"] = identities[run.name]["rgb_frames"] - windows.stats["input_samples"]
                status.update(status="limited" if args.limit_batches else "complete", summary=summary,
                              window_accounting=windows.stats, rgb_frames_available=identities[run.name]["rgb_frames"])
                write_json(attempt/"result.json", status)
                write_json(results_file, results)
                write_json(directory/"aggregate.json", aggregate(results))
                export_table(directory/"metrics.csv", results)
                print(json.dumps({"trajectory": run.name, "status": status["status"], "metrics": summary["metrics_v2"]}), flush=True)
                del model, trainer, loader, dataset, windows
                torch.cuda.empty_cache()
            except Exception as error:
                status.update(status="failed", error=f"{type(error).__name__}: {error}")
                write_json(results_file, results)
                write_json(attempt/"result.json", status)
                raise
            finally:
                if recorder is not None:
                    recorder.close()


if __name__ == "__main__":
    main()
