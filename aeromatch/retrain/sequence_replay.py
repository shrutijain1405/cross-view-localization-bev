import json
from pathlib import Path
from time import perf_counter

import numpy as np

from aeromatch.eval.metrics import distribution, local_displacement, wrap_angle
from aeromatch.retrain.sequence import shortlist_indices, solve_sequence


_METHODS = ("baseline", "independent", "sequence")
_RADII_M = (5, 10, 20)
_RESCUE_RADIUS_M = 10
_LARGE_JUMP_M = 10
_SHARED_METADATA = (
    "split", "subset_id", "window_index_id", "coarse_checkpoint_sha256", "fine_checkpoint", "fine_checkpoint_sha256",
    "coarse_top_k", "coarse_nms_radius_px", "gps_period_s", "smoke", "imu_root",
)


def _vector(value, name, *, optional=False):
    if value is None and optional:
        return None
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain three finite numbers")
    return vector


def _read_capture(path):
    with path.open(encoding="utf-8") as stream:
        metadata = json.loads(stream.readline())
        if not isinstance(metadata, dict) or metadata.get("type") != "metadata" or metadata.get("schema_version") != 1:
            raise ValueError(f"{path}: expected schema version 1 metadata")
        for field in ("run", "split"):
            if not isinstance(metadata.get(field), str) or not metadata[field]:
                raise ValueError(f"{path}: missing metadata field {field}")
        temperature = float(metadata["candidate_score_temperature"])
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"{path}: candidate score temperature must be positive and finite")

        seen_ids = set()
        previous_timestamp = -np.inf
        rows = []
        for line_no, line in enumerate(stream, 2):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                window_id = item["window_id"]
                if item["type"] != "window" or not isinstance(window_id, str) or not window_id:
                    raise ValueError("Expected a window with a nonempty ID")
                if window_id in seen_ids:
                    raise ValueError(f"Duplicate window ID {window_id}")
                timestamp = float(item["timestamp_s"])
                if not np.isfinite(timestamp) or timestamp <= previous_timestamp:
                    raise ValueError("Window timestamps must be finite and strictly increasing")
                if type(item["sequence_break_before"]) is not bool:
                    raise ValueError("Sequence break flag must be boolean")
                motion = _vector(item["motion_forward_left_ccw"], "Motion", optional=True)
                reference = _vector(item["reference_en_yaw"], "Reference pose", optional=True)
                baseline = _vector(item["baseline_en_yaw"], "Baseline pose", optional=True)
                prior = _vector(item.get("search_prior_en_yaw"), "Search prior", optional=True)
                poses = np.asarray(item["candidate_poses_en_yaw"], dtype=float)
                if poses.shape == (0,):
                    poses = poses.reshape(0, 3)
                scores = np.asarray(item["candidate_scores"], dtype=float)
                if poses.ndim != 2 or poses.shape[1] != 3 or scores.shape != (len(poses),):
                    raise ValueError("Candidate poses and scores must have shapes (N, 3) and (N,)")
                if not np.isfinite(poses).all() or not np.isfinite(scores).all():
                    raise ValueError("Candidate poses and scores must be finite")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc

            seen_ids.add(window_id)
            previous_timestamp = timestamp
            rows.append({
                "run": metadata["run"],
                "split": metadata["split"],
                "window_id": window_id,
                "timestamp_s": timestamp,
                "frame_indices": item.get("frame_indices"),
                "sequence_break_before": item["sequence_break_before"],
                "motion": motion,
                "reference": reference,
                "baseline": baseline,
                "prior": prior,
                "poses": poses,
                "scores": scores,
            })
        if "window_count" in metadata and (type(metadata["window_count"]) is not int or metadata["window_count"] != len(rows)):
            raise ValueError(f"{path}: captured window count does not match metadata")
    return metadata, rows


def _position_error(pose, reference):
    if pose is None or reference is None:
        return None
    return float(np.linalg.norm(pose[:2] - reference[:2]))


def _heading_error(pose, reference):
    if pose is None or reference is None:
        return None
    difference = wrap_angle(pose[2] - reference[2])
    return float(np.rad2deg(abs(difference)))


def _closest_position(poses, reference):
    if not len(poses) or reference is None:
        return None
    return float(np.min(np.linalg.norm(poses[:, :2] - reference[:2], axis=1)))


def _motion_residual(previous, current, motion):
    if previous is None or current is None or motion is None:
        return None
    return float(np.linalg.norm(local_displacement(previous, current) - motion[:2]))


def _optional_list(vector):
    return None if vector is None else vector.tolist()


def _segment_choices(segment, temperature, lookback, lookahead, solver_options):
    poses = [row["poses"][row["shortlist"]] for row in segment]
    scores = [row["scores"][row["shortlist"]] / temperature for row in segment]
    motions = [row["motion"] for row in segment]
    if lookback is None:
        return solve_sequence(poses, scores, [None, *motions[1:]], **solver_options)

    choices = []
    for target in range(len(segment)):
        start = max(0, target - lookback)
        stop = min(len(segment), target + lookahead + 1)
        path = solve_sequence(poses[start:stop], scores[start:stop],
                              [None, *motions[start + 1:stop]], **solver_options)
        choices.append(path[target - start])
        segment[target]["lookback_windows_used"] = target - start
        segment[target]["lookahead_windows_used"] = stop - target - 1
    return choices


def _evaluate_run(rows, temperature, *, limit, position_radius_m, heading_radius_rad,
                  lookback, lookahead, **solver_options):
    segments = []
    for i, row in enumerate(rows):
        row["shortlist"] = shortlist_indices(
            row["poses"], row["scores"], limit, position_radius_m, heading_radius_rad
        )
        if not row["shortlist"]:
            row["segment"] = None
            continue
        if i == 0 or row["sequence_break_before"] or row["motion"] is None or not rows[i - 1]["shortlist"]:
            segments.append([])
        row["segment"] = len(segments) - 1
        segments[-1].append(row)

    for segment in segments:
        choices = _segment_choices(segment, temperature, lookback, lookahead, solver_options)
        for row, choice in zip(segment, choices):
            row["independent_index"] = row["shortlist"][0]
            row["sequence_index"] = row["shortlist"][choice]

    output = []
    previous_predictions = {}
    for i, row in enumerate(rows):
        predictions = {"baseline": row["baseline"]}
        for method in ("independent", "sequence"):
            index = row.get(f"{method}_index")
            predictions[method] = None if index is None else row["poses"][index]
        connected = i > 0 and row["segment"] is not None and row["segment"] == rows[i - 1]["segment"]
        output.append({
            "run": row["run"],
            "split": row["split"],
            "window_id": row["window_id"],
            "timestamp_s": row["timestamp_s"],
            "frame_indices": row["frame_indices"],
            "search_prior_en_yaw": _optional_list(row["prior"]),
            "sequence_segment": row["segment"],
            "lookback_windows_used": row.get("lookback_windows_used"),
            "lookahead_windows_used": row.get("lookahead_windows_used"),
            "candidate_count": len(row["poses"]),
            "shortlist_indices": row["shortlist"],
            "independent_candidate_index": row.get("independent_index"),
            "sequence_candidate_index": row.get("sequence_index"),
            "reference_en_yaw": _optional_list(row["reference"]),
            "best_full_candidate_error_m": _closest_position(row["poses"], row["reference"]),
            "best_shortlist_candidate_error_m": _closest_position(row["poses"][row["shortlist"]], row["reference"]),
            "predictions": {
                method: {
                    "pose_en_yaw": _optional_list(predicted),
                    "position_error_m": _position_error(predicted, row["reference"]),
                    "heading_error_deg": _heading_error(predicted, row["reference"]),
                    "motion_residual_m": _motion_residual(previous_predictions.get(method), predicted, row["motion"])
                    if connected else None,
                }
                for method, predicted in predictions.items()
            },
        })
        previous_predictions = predictions
    return output


def _success(values, attempts):
    result = {}
    for radius in _RADII_M:
        count = sum(value <= radius for value in values)
        result[str(radius)] = {"count": count, "rate": count / attempts if attempts else None}
    return result


def _summary(rows):
    methods = {}
    for method in _METHODS:
        predictions = [row["predictions"][method] for row in rows]
        position = [p["position_error_m"] for p in predictions if p["position_error_m"] is not None]
        heading = [p["heading_error_deg"] for p in predictions if p["heading_error_deg"] is not None]
        motion = [p["motion_residual_m"] for p in predictions if p["motion_residual_m"] is not None]
        methods[method] = {
            "predictions": sum(p["pose_en_yaw"] is not None for p in predictions),
            "position_error_m": distribution(position),
            "heading_error_deg": distribution(heading),
            "all_attempt_success": _success(position, len(rows)),
            "motion_transitions": len(motion),
            "large_jumps": sum(error > _LARGE_JUMP_M for error in motion),
        }

    comparisons = [
        (row["predictions"]["independent"]["position_error_m"], row["predictions"]["sequence"]["position_error_m"])
        for row in rows
    ]
    comparable = [(before, after) for before, after in comparisons if before is not None and after is not None]
    return {
        "windows": len(rows),
        "reference_poses": sum(row["reference_en_yaw"] is not None for row in rows),
        "windows_with_candidates": sum(row["candidate_count"] > 0 for row in rows),
        "sequence_segments": len({(row["run"], row["sequence_segment"]) for row in rows if row["sequence_segment"] is not None}),
        "candidate_coverage": {
            key: _success([row[field] for row in rows if row[field] is not None], len(rows))
            for key, field in (("full", "best_full_candidate_error_m"), ("shortlist", "best_shortlist_candidate_error_m"))
        },
        "methods": methods,
        "sequence_vs_independent": {
            "radius_m": _RESCUE_RADIUS_M,
            "paired_windows": len(comparable),
            "rescues": sum(after <= _RESCUE_RADIUS_M < before for before, after in comparable),
            "regressions": sum(before <= _RESCUE_RADIUS_M < after for before, after in comparable),
        },
    }


def replay_sequence(
    capture_dir, *, limit=10, position_radius_m=2.0, heading_radius_rad=np.deg2rad(15),
    motion_weight=0.15, translation_sigma_m=1.0, heading_sigma_rad=np.deg2rad(15),
    lookback=None, lookahead=None,
):
    started = perf_counter()
    paths = sorted(Path(capture_dir).glob("*.jsonl"))
    if not paths:
        raise ValueError(f"No capture JSONL files in {capture_dir}")
    if limit <= 0:
        raise ValueError("Shortlist limit must be positive")
    if (lookback is None) != (lookahead is None) or (
        lookback is not None and (lookback < 0 or lookahead < 0)
    ):
        raise ValueError("Set both lookback and lookahead to nonnegative window counts, or omit both")
    solver_options = dict(
        motion_weight=motion_weight, translation_sigma_m=translation_sigma_m, heading_sigma_rad=heading_sigma_rad,
    )
    shortlist_indices(np.empty((0, 3)), [], limit, position_radius_m, heading_radius_rad)
    solve_sequence([], [], [], **solver_options)
    read_time = 0.0
    selection_time = 0.0
    rows = []
    runs = {}
    shared_metadata = {}
    for path in paths:
        tick = perf_counter()
        metadata, recorded = _read_capture(path)
        read_time += perf_counter() - tick
        run = metadata["run"]
        if run in runs:
            raise ValueError(f"Duplicate capture run {run}")
        for field in _SHARED_METADATA:
            if field in metadata and shared_metadata.setdefault(field, metadata[field]) != metadata[field]:
                raise ValueError(f"{path}: mixed capture metadata for {field}")
        temperature = float(metadata["candidate_score_temperature"])
        tick = perf_counter()
        evaluated = _evaluate_run(
            recorded, temperature, limit=limit, position_radius_m=position_radius_m,
            heading_radius_rad=heading_radius_rad, lookback=lookback, lookahead=lookahead, **solver_options,
        )
        elapsed = perf_counter() - tick
        selection_time += elapsed
        rows.extend(evaluated)
        runs[run] = {
            "split": metadata["split"],
            "candidate_score_temperature": temperature,
            "selection_and_scoring_s": elapsed,
            **_summary(evaluated),
        }

    aggregate = _summary(rows)
    return {
        "schema_version": 1,
        "capture_metadata": shared_metadata,
        "settings": {
            "limit": int(limit), "position_radius_m": float(position_radius_m),
            "heading_radius_rad": float(heading_radius_rad),
            "lookback_windows": lookback,
            "lookahead_windows": lookahead,
            **{name: float(value) for name, value in solver_options.items()},
            "large_jump_motion_residual_m": _LARGE_JUMP_M,
            "success_radii_m": list(_RADII_M),
            "rate_denominator": "all attempted windows",
        },
        "aggregate": aggregate,
        "runs": runs,
        "rows": rows,
        "timing_s": {
            "read": read_time,
            "selection_and_scoring": selection_time,
            "offline_total": perf_counter() - started,
        },
    }
