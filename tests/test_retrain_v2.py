import json

import numpy as np
import pytest
import torch

from aeromatch.retrain import aerial
from aeromatch.retrain.model import coarse_loss
from aeromatch.retrain.training import qualification_criteria
from aeromatch.retrain.windows import _route_overlap, validate_v2_index


def test_variance_uses_scaled_unit_vectors_on_both_sides():
    ground = torch.stack((torch.ones(256), -torch.ones(256)))
    aerial_features = ground.unsqueeze(1)
    targets = torch.tensor([[0.0, 0.0], [64.0, 0.0]])
    valid = torch.ones((2, 1), dtype=torch.bool)
    scales = torch.tensor([[0.02], [0.05]])
    loss = coarse_loss(ground * scales, aerial_features * scales.unsqueeze(1), targets.unsqueeze(1), targets, valid)
    for source in ("ground", "aerial"):
        assert loss[f"{source}_variance"].item() == pytest.approx(0.0)
        assert loss[f"{source}_std"].item() == pytest.approx(1.0)


def test_register_cache_uses_normalized_patches_and_rectangular_border_tiles(tmp_path, monkeypatch):
    tile_shapes = []

    class RegisterModel(torch.nn.Module):
        patch_size = 14
        embed_dim = 768
        num_register_tokens = 4

        def forward_features(self, tile):
            rows, cols = (size // self.patch_size for size in tile.shape[-2:])
            tile_shapes.append((rows, cols))
            patches = torch.arange(rows)[:, None] * 64 + torch.arange(cols)
            return {
                "x_norm_patchtokens": patches.to(torch.float32).reshape(1, rows * cols, 1).expand(-1, -1, 768),
                "x_norm_clstoken": torch.zeros((1, 768)),
                "x_norm_regtokens": torch.zeros((1, 4, 768)),
            }

    def cached_model(revision, local_files_only):
        assert revision is None
        assert local_files_only
        return RegisterModel()

    monkeypatch.setattr(aerial, "_load_register_model", cached_model)
    from PIL import Image

    map_path = tmp_path / "map.png"
    Image.fromarray(np.zeros((123, 138, 3), dtype=np.uint8)).save(map_path)
    directory = tmp_path / "cache"
    result = aerial.build_aerial_cache(map_path, directory, model_id=aerial.REGISTER_AERIAL_MODEL)
    metadata = json.loads((directory / "metadata.json").read_text())
    assert metadata["model_id"] == "dinov2_vitb14_reg"
    assert metadata["tile_tokens"] == 48
    assert metadata["interior_tile_tokens"] == 32
    assert metadata["halo_tokens"] == 8
    assert metadata["token_step_px"] == 3.5
    assert tile_shapes == [(36, 40), (36, 16), (12, 40), (12, 16)]
    assert result.features.shape == (36, 40, 768)
    assert result.features.dtype == np.float16
    assert np.all(result.features[35, 39] == 11 * 64 + 15)


def test_v2_rejects_both_close_centers_and_overlapping_crops():
    train = [{"utm_en": (0.0, 0.0)}]
    test = [{"utm_en": (70.0, 70.0)}, {"utm_en": (150.0, 150.0)}, {"utm_en": (200.0, 200.0)}]
    report = _route_overlap(train, test, 97.0, v2=True)
    assert report["query_windows_with_training_center_within_100_m"] == 1
    assert report["query_windows_with_possible_training_crop_overlap"] == 2
    membership = {split: [f"{split}-{i}" for i in range(n)]
                  for split, n in (("train", 10), ("val", 2), ("test", 4))}
    index = {
        "protocol": "v2",
        "settings": {"stride": 8, "window_size": 8},
        "validation_holdout_run": None,
        "validation_spatial_buffer_m": 0,
        "source_membership": membership,
        "splits": {split: [{"run": run} for run in runs] for split, runs in membership.items()},
        "route_overlap": {"test": report},
    }
    with pytest.raises(ValueError, match="zero windows within 100 m"):
        validate_v2_index(index)
    report["query_windows_with_training_center_within_100_m"] = 0
    with pytest.raises(ValueError, match="zero possible training crop overlaps"):
        validate_v2_index(index)
    report["query_windows_with_possible_training_crop_overlap"] = 0
    validate_v2_index(index)
    for sizes, accepted in (((15, 2, 3), True), ((15, 2, 5), False), ((10, 2, 3), False)):
        membership = {split: [f"{split}-{i}" for i in range(n)] for split, n in zip(("train", "val", "test"), sizes)}
        index.update(source_membership=membership,
                     splits={split: [{"run": run} for run in runs] for split, runs in membership.items()})
        if accepted:
            validate_v2_index(index)
        else:
            with pytest.raises(ValueError, match="15 training, 2 validation, and 3 test"):
                validate_v2_index(index)


def test_v2_qualification_depends_on_black_released_and_rank():
    recall = {
        "real": {"same_cell": {"10": 0.4}},
        "released_aerial_only": {"same_cell": {"10": 0.3}},
        "random": {"same_cell": {"10": 0.5}},
    }
    comparisons = {
        "black": {"real_minus_control": 0.2, "one_sided_block_permutation_p": 0.001},
        "permuted": {"real_minus_control": -0.1, "one_sided_block_permutation_p": 1.0},
    }
    ranks = {"ground": 11, "aerial": 12}
    assert all(qualification_criteria(recall, comparisons, ranks, 200, v2=True).values())
    assert not all(qualification_criteria(recall, comparisons, ranks, 200, v2=False).values())
    comparisons["black"]["one_sided_block_permutation_p"] = 0.01
    assert not qualification_criteria(recall, comparisons, ranks, 200, v2=True)["beats_black_p_below_0_01"]


def test_joint_fine_loss_trains_the_shared_ground_encoder():
    from aeromatch.retrain.fine import FineMatcher, _fine_loss
    from aeromatch.retrain.model import CoarseMatcher

    class Aerial:
        channels = 6

        def valid(self, xy, cell, heading_rad):
            return np.ones(xy.shape[:-1], dtype=bool)

        def sample(self, xy, cell, heading_rad, spatial_bins):
            return np.random.default_rng(0).normal(size=(len(xy), self.channels * spatial_bins ** 2))

    torch.manual_seed(0)
    coarse = CoarseMatcher(ground_channels=8, aerial_channels=6, window_size=2, normalization="group", feature_dropout=0.0)
    fine = FineMatcher(ground_dim=256 * 4, aerial_dim=6 * 4)
    windows = [{"ground_truth_px": [100.0, 100.0], "heading_rad": 0.3}] * 2
    arguments = (fine, coarse, windows, torch.arange(2), torch.randn(2, 2, 8, 32, 32), Aerial(), "north_up", 0.3, 6,
                 np.random.default_rng(0), torch.device("cpu"))
    loss, _ = _fine_loss(*arguments)
    loss.backward()
    assert coarse.conv1.weight.grad is None  # separate stage: the ground encoder gets no fine gradient
    loss, _ = _fine_loss(*arguments, train_ground=True)
    loss.backward()
    assert coarse.conv1.weight.grad.abs().sum() > 0  # joint training: the fine loss reaches the ground encoder
