from collections import Counter
import json
from pathlib import Path

import numpy as np


def distribution(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"count": 0, "rmse": None, "mean": None, "median": None, "p95": None, "max": None}
    return {"count": int(len(values)), "rmse": float(np.sqrt(np.mean(values**2))),
            "mean": float(values.mean()), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "max": float(values.max())}


def same_cell_hits(matches, target, grid_size, ks=(1, 3, 5, 10)):
    delta = np.asarray(target).reshape(1, 2) - np.asarray(matches).reshape(-1, 2)
    half = np.asarray(grid_size).reshape(2) / 2
    valid = np.all((delta >= -half) & (delta < half), axis=1)
    return {str(k): bool(valid[:k].any()) for k in ks}


def wrap_angle(angle):
    return (angle + np.pi) % (2*np.pi) - np.pi


def local_displacement(first, last):
    yaw = np.pi/2 - first[2]
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return rotation.T @ (last[:2] - first[:2])


def trajectory_metrics(rows, key, delta_s=1.0, tolerance_s=0.05):
    valid = [r for r in rows if r.get(key) is not None and r.get("gps_pose_en_yaw") is not None]
    timestamps = np.array([r["timestamp_s"] for r in valid])
    estimates = np.array([r[key] for r in valid])
    references = np.array([r["gps_pose_en_yaw"] for r in valid])
    if len(valid):
        ape = distribution(np.linalg.norm(estimates[:, :2] - references[:, :2], axis=1))
        heading = distribution(np.degrees(np.abs(wrap_angle(estimates[:, 2] - references[:, 2]))))
    else:
        ape, heading = distribution([]), distribution([])
    rpe_translation, rpe_rotation, intervals = [], [], []
    for i, timestamp in enumerate(timestamps):
        target = timestamp + delta_s
        j = int(np.searchsorted(timestamps, target))
        candidates = [k for k in (j-1, j) if i < k < len(timestamps)]
        if not candidates:
            continue
        j = min(candidates, key=lambda k: abs(timestamps[k]-target))
        if abs(timestamps[j]-target) > tolerance_s:
            continue
        if valid[i].get("segment_id", 0) != valid[j].get("segment_id", 0):
            continue
        rpe_translation.append(np.linalg.norm(local_displacement(estimates[i], estimates[j]) -
                                              local_displacement(references[i], references[j])))
        rpe_rotation.append(np.degrees(abs(wrap_angle((estimates[j,2]-estimates[i,2]) -
                                                     (references[j,2]-references[i,2])))))
        intervals.append(timestamps[j]-timestamp)
    return {"poses": len(valid), "alignment": "none; common map frame",
            "ape_horizontal_m": ape, "heading_error_deg": heading,
            "rpe_translation_m": distribution(rpe_translation), "rpe_rotation_deg": distribution(rpe_rotation),
            "rpe_delta_s": delta_s, "rpe_tolerance_s": tolerance_s,
            "rpe_pair_interval_s": distribution(intervals), "rpe_space": "SE(2), east/north, yaw converted from north/east convention"}


def summarize(rows, delta_s=1.0, tolerance_s=0.05):
    n = len(rows)
    errors = [r["fine_error_m"] for r in rows if r.get("fine_error_m") is not None]
    timestamps = np.array([r["timestamp_s"] for r in rows])
    resets = np.array([r["timestamp_s"] for r in rows if r["gps_reset"]])
    return {"evaluated_windows": n, "recall_cell": {str(k): sum(r["recall_cell"][str(k)] for r in rows)/n if n else None for k in (1,3,5,10)},
            "fine_error_m": distribution(errors), "fine_valid_fraction": len(errors)/n if n else None,
            "fine_failures": n-len(errors),
            "matching_failure_counts": dict(Counter(r.get("matching_failure") or "unspecified" for r in rows if r.get("fine_error_m") is None)), "registration_factors": sum(r["registration_added"] for r in rows),
            "fine_success_all_attempts": {str(t): sum(e<=t for e in errors)/n if n else None for t in (1,3,5,10,20)},
            "gps_resets": len(resets), "gps_reset_interval_s": distribution(np.diff(resets)),
            "matching_interval_s": distribution(np.diff(timestamps)),
            "observed_matching_rate_hz": float((n-1)/(timestamps[-1]-timestamps[0])) if n>1 else None,
            "trajectory_bevloc": trajectory_metrics(rows, "bevloc_pose_en_yaw", delta_s, tolerance_s),
            "trajectory_tartanvo": trajectory_metrics(rows, "tartanvo_pose_en_yaw", delta_s, tolerance_s)}


class MetricsRecorder:
    def __init__(self, path, settings):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("x")
        self.settings = settings
        self.rows = []

    def append(self, row):
        if self.rows and row["timestamp_s"] <= self.rows[-1]["timestamp_s"]:
            raise ValueError("Metric timestamps must increase strictly")
        line = json.dumps(row, allow_nan=False)
        self.file.write(line + "\n")
        self.file.flush()
        self.rows.append(row)

    def summary(self):
        return summarize(self.rows, self.settings.get("rpe_delta_s", 1.0), self.settings.get("rpe_tolerance_s", 0.05))

    def close(self):
        self.file.close()
