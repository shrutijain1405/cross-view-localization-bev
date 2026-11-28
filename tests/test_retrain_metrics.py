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


def test_nms_keeps_distinct_places_and_is_off_by_default():
    from aeromatch.retrain.metrics import nms_order

    candidates = np.array([[[0, 0], [16, 0], [32, 0], [64, 0]]], dtype=float)
    scores = np.array([[0.9, 0.8, 0.7, 0.1]])
    valid = np.ones((1, 4), dtype=bool)
    hits = np.array([[False, False, False, True]])
    assert nms_order(scores[0], candidates[0], valid[0], 2, 0) == [0, 1]
    assert nms_order(scores[0], candidates[0], valid[0], 3, 32) == [0, 3]  # 16 and 32 px neighbours are suppressed
    assert not ranked_hits(hits, scores, valid)["3"][0]
    assert ranked_hits(hits, scores, valid, candidates, 32)["3"][0]
    assert not ranked_hits(hits, scores, valid, candidates, 32)["1"][0]


def test_fine_search_reaches_the_cells_that_nms_suppresses():
    import torch
    from aeromatch.retrain.fine import FineMatcher, search_fine

    class Aerial:
        channels = 4

        def valid(self, xy, cell, heading_rad):
            return np.ones(xy.shape[:-1], dtype=bool)

        def sample(self, xy, cell, heading_rad, spatial_bins):
            return np.zeros((len(xy), self.channels * spatial_bins ** 2), dtype=np.float32)

    model = FineMatcher(ground_dim=8, aerial_dim=16)
    cells = np.array([[100.0, 100.0], [116.0, 100.0]])
    reach = {}
    for radius in (0, 16, 32):
        poses, _ = search_fine(model, Aerial(), torch.zeros(8), cells, np.array([0.9, 0.8]), 0.0, 0.3,
                               top_k=2, nms_radius_px=radius)
        reach[radius] = (poses[:, 0].max() - poses[:, 0].min()) * 0.3
    assert np.isclose(reach[0], 4.8 + 8)       # two cells, each searched over +-4 m
    assert np.isclose(reach[16], 12)           # one cell kept, searched over +-6 m (covers the 4.8 m neighbour)
    assert np.isclose(reach[32], 20)           # +-10 m
