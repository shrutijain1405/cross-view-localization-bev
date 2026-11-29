from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from aeromatch.retrain.ground import (
    FrozenGroundEncoder,
    build_ground_cache,
    ground_cache_metadata,
    pool_voxels,
    validate_v2_ground_encoder,
)


_BASELINE = "resnet101-layer3"
_UPSAMPLE = "resnet101-layer2-layer3-upsample"
_AREA = "resnet101-layer2-layer3"


class FixedStage(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.register_buffer("features", features)

    def forward(self, x):
        return self.features.expand(x.shape[0], -1, -1, -1)


def test_fusion_preserves_native_layer2_and_uses_center_aligned_bilinear_layer3(monkeypatch):
    layer2 = torch.arange(512 * 4 * 6, dtype=torch.float32).reshape(1, 512, 4, 6)
    layer3 = torch.tensor([[[[0.0, 0.0, 4.0], [4.0, 4.0, 8.0]]]]).expand(1, 1024, 2, 3)
    modules = SimpleNamespace(
        conv1=nn.Identity(), bn1=nn.Identity(), relu=nn.Identity(), maxpool=nn.Identity(),
        layer1=nn.Identity(), layer2=FixedStage(layer2), layer3=FixedStage(layer3),
    )
    monkeypatch.setattr("torchvision.models.resnet101", lambda *, weights: modules)
    image = torch.zeros(1, 3, 32, 48)

    fused = FrozenGroundEncoder(_UPSAMPLE)(image)
    assert fused.shape == (1, 1536, 4, 6)
    expected_y = torch.tensor([0.0, 1.0, 3.0, 4.0])
    expected_x = torch.tensor([0.0, 0.0, 0.0, 1.0, 3.0, 4.0])
    expected_layer3 = (expected_y[:, None] + expected_x[None, :]).expand(1, 1024, 4, 6)
    torch.testing.assert_close(fused[:, :512], layer2)
    torch.testing.assert_close(fused[:, 512:], expected_layer3)

    area = FrozenGroundEncoder(_AREA)(image)
    torch.testing.assert_close(area[:, :512], F.avg_pool2d(layer2, 2))
    torch.testing.assert_close(area[:, 512:], layer3)
    torch.testing.assert_close(FrozenGroundEncoder(_BASELINE)(image), layer3)

    image_samples = torch.tensor([[-0.5, 0.0], [0.25, 0.0], [0.5, 0.0]])
    voxel_ids = torch.tensor([0, 1, 16])
    options = (image_samples, voxel_ids, (32, 32, 16), "mean", "max")
    fused_bev, fused_cells, fused_counts = pool_voxels(fused[0], *options)
    expected_bev, expected_cells, expected_counts = pool_voxels(expected_layer3[0], *options)
    _, baseline_cells, baseline_counts = pool_voxels(layer3[0], *options)
    torch.testing.assert_close(fused_bev[:, 512:], expected_bev)
    torch.testing.assert_close(fused_cells, expected_cells)
    torch.testing.assert_close(fused_counts, expected_counts)
    torch.testing.assert_close(fused_cells, baseline_cells)
    torch.testing.assert_close(fused_counts, baseline_counts)


def test_v2_allows_only_the_two_paired_encoder_configs():
    validate_v2_ground_encoder(_BASELINE)
    validate_v2_ground_encoder(_UPSAMPLE)
    validate_v2_ground_encoder(_BASELINE, 1024)
    validate_v2_ground_encoder(_UPSAMPLE, 1536)
    for backbone, channels in (
        (_BASELINE, 1536), (_UPSAMPLE, 1024), (_AREA, 1536), ("resnet101-layer2", 512),
    ):
        with pytest.raises(ValueError, match="v2 ground cache"):
            validate_v2_ground_encoder(backbone, channels)


def test_upsampled_cache_records_recipe_without_rewriting_the_baseline_identity(tmp_path):
    index = {"splits": {"val": []}}
    settings = {
        "grid_size": [32, 32, 16],
        "voxel_size": [0.3, 0.3, 3.0],
        "sensor": {"min_depth": 2.5, "max_depth": 40, "bl_m": 0.2097},
    }
    options = {"device": "cpu", "split_names": ("val",)}
    baseline_dir = tmp_path / "baseline"
    upsample_dir = tmp_path / "upsampled"
    build_ground_cache(index, settings, baseline_dir, backbone=_BASELINE, **options)
    build_ground_cache(index, settings, upsample_dir, backbone=_UPSAMPLE, **options)

    baseline = ground_cache_metadata(baseline_dir)
    upsampled = ground_cache_metadata(upsample_dir)
    assert baseline["channels"] == 1024
    assert "feature_fusion" not in baseline
    assert upsampled.pop("feature_fusion") == {
        "layers": ["layer2", "layer3"],
        "target_grid": "layer2",
        "layer3_resampling": "bilinear",
        "align_corners": False,
    }
    assert upsampled == {**baseline, "backbone": _UPSAMPLE, "channels": 1536}
    assert build_ground_cache(index, settings, upsample_dir, backbone=_UPSAMPLE, **options)["created"] == 0

    with pytest.raises(ValueError, match="differ from existing metadata"):
        build_ground_cache(index, settings, baseline_dir, backbone=_UPSAMPLE, **options)
    with pytest.raises(ValueError, match="differ from existing metadata"):
        build_ground_cache(index, settings, upsample_dir, backbone=_BASELINE, **options)
