from functools import partial
import math

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18


def warp_ground(bev, rotation_rad=None, shift_xy_px=None):
    if rotation_rad is None and shift_xy_px is None:
        return bev

    batch, _, height, width = bev.shape
    dimensions = bev.new_tensor([width, height], dtype=torch.float32)
    rotation = bev.new_zeros(batch, dtype=torch.float32)
    if rotation_rad is not None:
        rotation = rotation_rad.to(device=bev.device, dtype=torch.float32).reshape(batch)
    sine, cosine = rotation.sin(), rotation.cos()
    transform = torch.stack((cosine, sine * height / width,
                             -sine * width / height, cosine), dim=-1).reshape(batch, 2, 2)
    offset = bev.new_zeros((batch, 2, 1), dtype=torch.float32)
    if shift_xy_px is not None:
        shift = shift_xy_px.to(device=bev.device, dtype=torch.float32).reshape(batch, 2)
        offset = transform @ (2 * shift / dimensions).unsqueeze(-1)
    theta = torch.cat((transform, offset), dim=2)
    grid = F.affine_grid(theta, bev.shape, align_corners=False)
    return F.grid_sample(bev.float(), grid, align_corners=False).to(bev.dtype)


def bev_augmentation(batch_size, *, device, metres_per_pixel, rotation_degrees=15.0,
                     translation_metres=1.0, generator=None):
    if min(rotation_degrees, translation_metres) < 0 or metres_per_pixel <= 0:
        raise ValueError("Augmentation ranges must be nonnegative and map resolution must be positive")
    perturbation = 2 * torch.rand(batch_size, 3, device=device, generator=generator) - 1
    return (perturbation[:, 0] * math.radians(rotation_degrees),
            perturbation[:, 1:] * (translation_metres / metres_per_pixel))


class CoarseMatcher(nn.Module):
    def __init__(self, ground_channels, aerial_channels, *, window_size=8, embedding_dim=256,
                 normalization="group", feature_dropout=0.1):
        super().__init__()
        if normalization not in {"group", "batch"}:
            raise ValueError(f"Unsupported BEV normalization: {normalization}")
        norm_layer = partial(nn.GroupNorm, 8) if normalization == "group" else nn.BatchNorm2d
        self.window_size = window_size
        self.ground_projection = nn.Conv2d(ground_channels, 64, 1, bias=False)
        self.feature_dropout = nn.Dropout2d(feature_dropout)
        trunk = resnet18(weights=None, norm_layer=norm_layer, zero_init_residual=True)
        self.conv1 = nn.Conv2d(window_size * 64, 64, 7, stride=2, padding=3, bias=False)
        self.conv1_norm = trunk.bn1
        self.bev_blocks = nn.Sequential(trunk.layer1, trunk.layer2, trunk.layer3)
        self.ground_head = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Linear(256, embedding_dim))
        self.aerial_head = nn.Sequential(nn.Linear(aerial_channels, 512), nn.GELU(), nn.Linear(512, embedding_dim))

    def ground_features(self, bev, rotation_rad=None, shift_xy_px=None):
        if bev.ndim != 5 or bev.shape[1] != self.window_size:
            raise ValueError(f"Expected a batch of {self.window_size}-frame BEVs, got {tuple(bev.shape)}")
        frames = bev.flatten(0, 1)
        if frames.device.type != "cuda" or not torch.is_autocast_enabled():
            frames = frames.to(self.ground_projection.weight.dtype)
        projected = self.ground_projection(frames)
        temporal_features = projected.reshape(bev.shape[0], -1, *bev.shape[-2:])
        temporal_features = warp_ground(temporal_features, rotation_rad, shift_xy_px)
        x = self.conv1(self.feature_dropout(temporal_features))
        return self.bev_blocks(F.relu(self.conv1_norm(x)))

    def encode_ground(self, bev, rotation_rad=None, shift_xy_px=None, *, normalize=True):
        x = self.ground_features(bev, rotation_rad, shift_xy_px)
        embedding = self.ground_head(x.mean(dim=(-2, -1))).float()
        return F.normalize(embedding, dim=-1) if normalize else embedding

    def encode_aerial(self, features, *, normalize=True):
        if features.device.type != "cuda" or not torch.is_autocast_enabled():
            features = features.to(self.aerial_head[0].weight.dtype)
        embedding = self.aerial_head(features).float()
        return F.normalize(embedding, dim=-1) if normalize else embedding

    def forward(self, bev, aerial_features, rotation_rad=None, shift_xy_px=None, *, normalize=True):
        return (self.encode_ground(bev, rotation_rad, shift_xy_px, normalize=normalize),
                self.encode_aerial(aerial_features, normalize=normalize))


def crop_scores(ground_embedding, aerial_embedding):
    ground = F.normalize(ground_embedding.float(), dim=-1)
    aerial = F.normalize(aerial_embedding.float(), dim=-1)
    return torch.einsum("bd,bkd->bk", ground, aerial).float()


def same_cell_indices(candidate_xy, target_xy, valid, *, cell_px=32.0):
    delta = candidate_xy - target_xy.unsqueeze(1)
    eligible = ((delta > -cell_px / 2) & (delta <= cell_px / 2)).all(dim=-1) & valid
    distance = delta.square().sum(dim=-1).masked_fill(~eligible, torch.inf)
    return distance.argmin(dim=-1), eligible.any(dim=-1)


def _cell_overlap(delta, cell_px):
    return (1 - delta.abs() / cell_px).clamp(min=0).prod(dim=-1)


def _weighted_cross_entropy(scores, weights, valid):
    logits = scores.float().masked_fill(~valid, torch.finfo(torch.float32).min)
    targets = weights / weights.sum(dim=-1, keepdim=True)
    return -(targets * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


def _symmetric_infonce(ground, aerial, primary, candidate_xy, target_xy, valid,
                       cell_px, temperature, neighbor_mode):
    rows = torch.arange(len(ground), device=ground.device)
    crop_logits = torch.einsum("bd,bkd->bk", ground, aerial) / temperature
    pair_logits = (ground @ aerial[rows, primary].T) / temperature
    crop_overlap = _cell_overlap(candidate_xy - target_xy[:, None], cell_px)
    pair_overlap = _cell_overlap(candidate_xy[rows, primary][None] - target_xy[:, None], cell_px)
    same_crop = torch.zeros_like(valid)
    same_crop[rows, primary] = True
    same_pair = torch.eye(len(ground), device=ground.device, dtype=torch.bool)

    if neighbor_mode == "soft":
        crop_weights = crop_overlap * valid
        pair_weights = pair_overlap.masked_fill(same_pair, 1)
        pair_valid = torch.ones_like(same_pair)
    else:
        crop_weights = same_crop.float()
        pair_weights = same_pair.float()
        valid = valid & (same_crop | (crop_overlap == 0))
        pair_valid = same_pair | (pair_overlap == 0)

    ground_to_aerial = _weighted_cross_entropy(
        torch.cat((crop_logits, pair_logits), dim=-1),
        torch.cat((crop_weights, pair_weights.masked_fill(same_pair, 0)), dim=-1),
        torch.cat((valid, pair_valid & ~same_pair), dim=-1),
    )
    aerial_to_ground = _weighted_cross_entropy(pair_logits.T, pair_weights.T, pair_valid.T)
    return ground_to_aerial, aerial_to_ground


def _cosine_gaussian(ground, aerial, primary, candidate_xy, target_xy, valid,
                     metres_per_pixel, far_thresh_m):
    similarities = torch.einsum("bd,bkd->bk", ground, aerial).float()
    distance_m = (candidate_xy - target_xy[:, None]).norm(dim=-1) * metres_per_pixel
    primary_index = primary[:, None]
    cosine_distance = (2 * (1 - similarities)).clamp(min=1e-6).sqrt()
    positive_distance = distance_m.gather(1, primary_index)
    positive_weight = torch.exp(-0.5 * (positive_distance / (64 * metres_per_pixel)).square())
    positive_loss = (positive_weight * cosine_distance.gather(1, primary_index)).mean()

    eligible = (valid & (distance_m >= far_thresh_m)).scatter(1, primary_index, False)
    negative_count = (eligible.sum(dim=-1, keepdim=True) // 4).clamp(min=1)
    ranked = similarities.detach().masked_fill(~eligible, -torch.inf).argsort(descending=True)
    keep_by_rank = torch.arange(similarities.shape[-1], device=similarities.device) < negative_count
    keep = torch.zeros_like(eligible).scatter(1, ranked, keep_by_rank)
    negative = eligible & (keep | ((similarities.detach() + 1) / 2 > 0.25))
    negative_loss = ((1.5 - cosine_distance).clamp(min=0) * negative).sum() / negative.sum().clamp(min=1)
    return positive_loss + negative_loss


def _variance(embedding):
    variance = embedding.float().var(dim=0, unbiased=False)
    penalty = (1 - (variance + 1e-4).sqrt()).clamp(min=0).mean()
    return penalty, variance.detach().sqrt().mean()


def coarse_loss(ground_embedding, aerial_embedding, candidate_xy, target_xy, valid, *,
                cell_px=32.0, metres_per_pixel=0.3, temperature=0.07, neighbor_mode="soft",
                vicreg_weight=0.1, objective="infonce", far_thresh_m=0.0, normalize_variance=True):
    if neighbor_mode not in {"soft", "exclude"} or objective not in {"infonce", "cosine_gaussian"}:
        raise ValueError(f"Unsupported loss configuration: {objective}, {neighbor_mode}")
    if min(cell_px, metres_per_pixel, temperature) <= 0 or min(vicreg_weight, far_thresh_m) < 0:
        raise ValueError("Loss scales must be positive and variance weight and minimum distance nonnegative")

    primary, usable = same_cell_indices(candidate_xy, target_xy, valid, cell_px=cell_px)
    ground_raw = ground_embedding[usable].float()
    aerial_raw = aerial_embedding[usable].float()
    zero = ground_raw.sum() + aerial_raw.sum()
    if not len(ground_raw):
        return dict.fromkeys(("loss", "ground_to_aerial", "aerial_to_ground", "ground_variance",
                              "aerial_variance", "ground_std", "aerial_std"), zero)

    primary, candidate_xy, target_xy, valid = primary[usable], candidate_xy[usable], target_xy[usable], valid[usable]
    ground = F.normalize(ground_raw, dim=-1)
    aerial = F.normalize(aerial_raw, dim=-1)
    if objective == "infonce":
        ground_to_aerial, aerial_to_ground = _symmetric_infonce(
            ground, aerial, primary, candidate_xy, target_xy, valid, cell_px, temperature, neighbor_mode,
        )
        contrastive = (ground_to_aerial + aerial_to_ground) / 2
    else:
        ground_to_aerial = _cosine_gaussian(
            ground, aerial, primary, candidate_xy, target_xy, valid, metres_per_pixel, far_thresh_m,
        )
        aerial_to_ground = zero * 0
        contrastive = ground_to_aerial

    rows = torch.arange(len(ground_raw), device=ground.device)
    scale = ground.shape[-1] ** 0.5
    ground_variance, ground_std = _variance(ground * scale if normalize_variance else ground_raw)
    aerial_variance, aerial_std = _variance(
        aerial[rows, primary] * scale if normalize_variance else aerial_raw[rows, primary]
    )
    variance = (ground_variance + aerial_variance) / 2
    return {
        "loss": contrastive + vicreg_weight * variance,
        "ground_to_aerial": ground_to_aerial,
        "aerial_to_ground": aerial_to_ground,
        "ground_variance": ground_variance,
        "aerial_variance": aerial_variance,
        "ground_std": ground_std,
        "aerial_std": aerial_std,
    }
