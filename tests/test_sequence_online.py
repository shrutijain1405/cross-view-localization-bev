import numpy as np

from aeromatch.retrain.sequence_online import CausalSequenceSelector


def test_online_winner_uses_prior_motion_and_output_prefix_is_causal():
    motion = [1, 0, 0]
    windows = [
        ([[0, 0, 0]], [1], None),
        ([[12, 1, 0], [0, 1, 0]], [0.99, 0.90], motion),
        ([[12, 2, 0], [0, 2, 0]], [0.99, 0.90], motion),
    ]
    prefix = CausalSequenceSelector()
    expected_prefix = [prefix.select(*window) for window in windows[:2]]
    assert expected_prefix == [0, 1]

    for last_window in (windows[-1], ([[50, 2, 0]], [100], motion)):
        selector = CausalSequenceSelector()
        result = [selector.select(*window) for window in [*windows[:2], last_window]]
        assert result[:2] == expected_prefix


def test_history_is_bounded_and_matches_a_fresh_trailing_replay():
    windows = [
        ([[0, 0, 0]], [1]),
        ([[0, 1, 0], [12, 1, 0]], [0.9, 1.0]),
        ([[0, 2, 0], [12, 2, 0]], [0.9, 1.0]),
        ([[0, 3, 0], [12, 3, 0]], [0.9, 1.0]),
        ([[0, 4, 0], [12, 4, 0]], [0.9, 1.0]),
        ([[0, 5, 0], [12, 5, 0]], [0.9, 1.0]),
    ]
    causal = CausalSequenceSelector()
    result = []
    for position, window in enumerate(windows):
        result.append(causal.select(*window, None if position == 0 else [1, 0, 0]))
        assert causal.history_size == min(position + 1, 5)
    assert result[1] == 0

    trailing = CausalSequenceSelector()
    for position, window in enumerate(windows[1:]):
        winner = trailing.select(*window, None if position == 0 else [1, 0, 0])
    assert result[-1] == winner == 1


def test_break_empty_and_missing_motion_all_clear_history():
    initial_poses = [[0, 0, 0]]
    competing_poses = [[12, 1, 0], [0, 1, 0]]
    scores = [1.0, 0.9]
    motion = [1, 0, 0]

    selector = CausalSequenceSelector()
    selector.select(initial_poses, [1], None)
    assert selector.select(competing_poses, scores, motion, break_before=True) == 0
    assert selector.history_size == 1

    selector.select(initial_poses, [1], None)
    assert selector.select(np.empty((0, 3)), [], motion) is None
    assert selector.history_size == 0
    assert selector.select(competing_poses, scores, motion) == 0

    selector.select(initial_poses, [1], None)
    assert selector.select(competing_poses, scores, None) == 0
    assert selector.history_size == 1


def test_zero_weight_and_zero_lookback_use_independent_stable_argmax():
    poses = [[0, 0, 0], [1, 0, 0], [12, 0, 0]]
    scores = [[0.5, 0.7, 0.7], [0.9, 0.9, 0.8], [0.2, 0.4, 0.9]]
    for selector in (CausalSequenceSelector(motion_weight=0), CausalSequenceSelector(lookback=0)):
        assert [selector.select(poses, score, [100, 50, 2]) for score in scores] == [
            int(np.argmax(score)) for score in scores
        ]


def test_temperature_controls_appearance_weight_against_motion():
    poses = [[6, 1, 0], [0, 1, 0]]
    scores = [1.0, 0.5]
    cold = CausalSequenceSelector(temperature=0.1)
    warm = CausalSequenceSelector(temperature=10)
    for selector in (cold, warm):
        selector.select([[0, 0, 0]], [1], None)
    assert cold.select(poses, scores, [1, 0, 0]) == 0
    assert warm.select(poses, scores, [1, 0, 0]) == 1
