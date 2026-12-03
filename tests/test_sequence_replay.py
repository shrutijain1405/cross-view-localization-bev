import json

import pytest

from aeromatch.retrain.sequence_replay import replay_sequence


def _window(index, poses, scores, *, motion=(1, 0, 0), reference=None, baseline=None, break_before=False):
    return {
        "type": "window",
        "window_id": str(index),
        "timestamp_s": float(index),
        "sequence_break_before": break_before,
        "motion_forward_left_ccw": motion,
        "reference_en_yaw": reference,
        "baseline_en_yaw": baseline,
        "candidate_poses_en_yaw": poses,
        "candidate_scores": scores,
        "search_prior_en_yaw": None,
    }


def _capture(directory, name, rows, temperature=1.0, **metadata):
    header = {
        "type": "metadata", "schema_version": 1, "run": name,
        "split": "test", "candidate_score_temperature": temperature, "window_count": len(rows),
        **metadata,
    }
    (directory / f"{name}.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in [header, *rows]), encoding="utf-8",
    )


def test_replay_prefers_temporal_match_and_reports_unexplained_jump(tmp_path):
    _capture(tmp_path, "drive", [
        _window(0, [[0, 0, 0]], [0.5], motion=None, reference=[0, 0, 0], baseline=[0, 0, 0]),
        _window(1, [[0, 50, 0], [0, 1, 0]], [1, 0.5], reference=[0, 1, 0], baseline=[0, 50, 0]),
    ])
    report = replay_sequence(tmp_path)
    row = report["rows"][1]
    assert row["independent_candidate_index"] == 0
    assert row["sequence_candidate_index"] == 1
    assert row["predictions"]["independent"]["motion_residual_m"] == 49
    assert report["aggregate"]["methods"]["sequence"]["position_error_m"]["rmse"] == 0
    assert report["aggregate"]["methods"]["independent"]["large_jumps"] == 1
    assert report["runs"]["drive"]["sequence_vs_independent"]["rescues"] == 1
    assert report["aggregate"]["candidate_coverage"]["full"]["5"]["rate"] == 1
    json.dumps(report, allow_nan=False)


def test_absent_candidates_and_missing_motion_break_paths(tmp_path):
    _capture(tmp_path, "drive_a", [
        _window(0, [[0, 0, 0]], [1], reference=[0, 0, 0]),
        _window(1, [], [], reference=[0, 1, 0]),
        _window(2, [[0, 51, 0], [0, 2, 0]], [1, 0], reference=[0, 2, 0]),
        _window(3, [[0, 52, 0]], [1], motion=None, reference=[0, 3, 0]),
        _window(4, [[0, 53, 0]], [1], break_before=True, reference=[0, 4, 0]),
    ])
    _capture(tmp_path, "drive_b", [_window(5, [[0, 5, 0]], [1], reference=[0, 5, 0])])
    report = replay_sequence(tmp_path, limit=1)
    rows = report["rows"]
    assert [row["sequence_segment"] for row in rows] == [0, None, 1, 2, 3, 0]
    assert rows[2]["sequence_candidate_index"] == 0
    assert report["aggregate"]["windows"] == 6
    assert report["aggregate"]["methods"]["sequence"]["all_attempt_success"]["5"]["rate"] == pytest.approx(2 / 6)
    assert report["aggregate"]["candidate_coverage"]["full"]["5"]["count"] == 3
    assert report["aggregate"]["candidate_coverage"]["shortlist"]["5"]["count"] == 2
    assert report["aggregate"]["methods"]["sequence"]["motion_transitions"] == 0


def test_replay_respects_temperature_and_zero_motion_weight(tmp_path):
    rows = [
        _window(0, [[0, 0, 0]], [0], reference=[0, 0, 0]),
        _window(1, [[0, 4, 0], [0, 1, 0]], [0.5, 0], reference=[0, 4, 0]),
    ]
    _capture(tmp_path, "high_temperature", rows, temperature=2.0)
    _capture(tmp_path, "low_temperature", rows, temperature=0.5)
    report = replay_sequence(tmp_path)
    assert [row["sequence_candidate_index"] for row in report["rows"]] == [0, 1, 0, 0]
    independent = replay_sequence(tmp_path, motion_weight=0)
    assert [row["sequence_candidate_index"] for row in independent["rows"]] == [0, 0, 0, 0]


def test_replay_rejects_truncated_or_mixed_capture(tmp_path):
    _capture(tmp_path, "drive_a", [], window_count=1)
    with pytest.raises(ValueError, match="window count"):
        replay_sequence(tmp_path)
    _capture(tmp_path, "drive_a", [], split="train")
    _capture(tmp_path, "drive_b", [], split="test")
    with pytest.raises(ValueError, match="mixed capture metadata for split"):
        replay_sequence(tmp_path)


def test_bounded_replay_uses_only_available_neighbors(tmp_path):
    _capture(tmp_path, "drive", [
        _window(0, [[0, 0, 0], [0, 20, 0]], [0.0, 1.0], motion=None),
        _window(1, [[0, 1, 0], [0, 21, 0]], [0.0, 0.5]),
        _window(2, [[0, 2, 0]], [1.0]),
        _window(3, [[0, 50, 0]], [1.0], break_before=True),
    ])
    bounded = replay_sequence(tmp_path, lookback=1, lookahead=1)["rows"]
    assert [row["sequence_candidate_index"] for row in bounded] == [1, 0, 0, 0]
    assert [row["lookahead_windows_used"] for row in bounded] == [1, 1, 0, 0]
    assert [row["lookback_windows_used"] for row in bounded] == [0, 1, 1, 0]
    with pytest.raises(ValueError, match="both lookback and lookahead"):
        replay_sequence(tmp_path, lookback=1)
