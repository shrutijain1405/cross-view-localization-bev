from itertools import combinations

import numpy as np
import pytest

from aeromatch.retrain.metrics import derangement, paired_recall, participation_ratio, random_recall, ranked_hits, retrieval_hits


def test_recall_rules_and_random_denominator_include_failed_crops():
    cells = np.array([[[-16, 0], [16, 0], [32, 32], [46, 0]]] * 2)
    valid = np.array([[True, True, True, True], [False] * 4])
    target = np.zeros((2, 2))
    hits = retrieval_hits(cells, target, valid, 32)
    assert hits["same_cell"].tolist() == [[False, True, False, False], [False] * 4]
    assert hits["code_rule"].tolist() == [[True, True, True, False], [False] * 4]
    random = random_recall(hits["same_cell"], valid)
    expected_r3 = sum(1 in ranking for ranking in combinations(range(4), 3)) / 4 / 2
    assert random == {"1": 0.125, "3": pytest.approx(expected_r3), "5": 0.5, "10": 0.5}
    scores = np.array([[0, 1, 2, 3]] * 2)
    ranked = ranked_hits(hits["same_cell"], scores, valid)
    assert ranked["1"].tolist() == [False, False]
    assert ranked["3"].tolist() == [True, False]


def test_controls_preserve_window_pairing_and_account_for_temporal_blocks():
    permutation = derangement(30, 1)
    assert np.array_equal(np.sort(permutation), np.arange(30))
    assert np.all(permutation != np.arange(30))
    windows = [dict(run="sample", timestamp=float(i)) for i in range(30)]
    real = np.ones(len(windows), dtype=bool)
    control = np.zeros_like(real)
    paired = paired_recall(real, control, windows, seed=1)
    assert paired["blocks"] == 3
    assert paired["real_minus_control"] == 1
    assert 0.10 < paired["one_sided_block_permutation_p"] < 0.15


def test_participation_ratio_distinguishes_constant_rank_one_and_independent_dimensions():
    assert participation_ratio(np.ones((10, 3))) == 0
    assert participation_ratio(np.arange(10)[:, None] * np.ones((1, 3))) == pytest.approx(1)
    assert participation_ratio(np.vstack((np.eye(3), -np.eye(3)))) == pytest.approx(3)
