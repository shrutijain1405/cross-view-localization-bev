import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from aeromatch.retrain.aerial import _sha256


def _substate(state, prefix):
    return {name[len(prefix):]: value for name, value in state.items() if name.startswith(prefix)}


def _load_linear(state, prefix):
    linear_state = _substate(state, prefix)
    out_features, in_features = linear_state["weight"].shape
    layer = nn.Linear(in_features, out_features)
    layer.load_state_dict(linear_state, strict=True)
    return layer.eval().requires_grad_(False)


class ReleasedAerialPrior:
    cell_px = 32

    def __init__(self, map_path, checkpoint, device="cpu", score_batch_size=256):
        from transformers import Dinov2Config
        from transformers.models.dinov2.modeling_dinov2 import Dinov2Embeddings

        from aeromatch.models.ground_networks import BevEncoder

        if score_batch_size < 1:
            raise ValueError("Released scoring batch size must be positive")
        self.device = torch.device(device)
        self.score_batch_size = score_batch_size
        self.image = cv2.imread(str(map_path), cv2.IMREAD_COLOR)
        if self.image is None:
            raise FileNotFoundError(f"Could not read the released comparator's aerial map: {map_path}")
        self._score_map = np.full(self.image.shape[:2], np.nan, dtype=np.float32)

        state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
        ground_fc = _load_linear(state, "bev_net.fc_g.")
        ground_state = _substate(state, "bev_net.bev_encode.")
        bev_channels = ground_state["conv1.weight"].shape[1]
        ground_encoder = BevEncoder(bev_channels, ground_fc.in_features // self.cell_px**2)
        ground_encoder.load_state_dict(ground_state, strict=True)
        ground_encoder.eval().requires_grad_(False).to(self.device)
        ground_fc.to(self.device)
        with torch.inference_mode():
            zero = torch.zeros((1, bev_channels, self.cell_px, self.cell_px), device=self.device)
            self.anchor = F.normalize(ground_fc(ground_encoder(zero).flatten(1)), dim=-1)[0]

        prefix = "aero_bev.aero_net_coarse."
        stem_state = _substate(state, prefix + "encoder.encoder.embeddings.")
        channels, _, patch_px, _ = stem_state["patch_embeddings.projection.weight"].shape
        self.patch_px = patch_px
        source_tokens = stem_state["position_embeddings"].shape[1] - 1
        source_size = math.isqrt(source_tokens)
        if source_size**2 != source_tokens or patch_px != 14:
            raise ValueError("Expected the released DINOv2 encoder with a square 14 px patch grid")
        config = Dinov2Config(hidden_size=channels, patch_size=patch_px, image_size=source_size * patch_px)
        self.stem = Dinov2Embeddings(config)
        self.norm = nn.LayerNorm(channels, eps=config.layer_norm_eps)
        self.stem.load_state_dict(stem_state, strict=True)
        self.norm.load_state_dict(_substate(state, prefix + "encoder.encoder.layernorm."), strict=True)
        self.aerial_fc = _load_linear(state, prefix + "fc_a.")
        for layer in (self.stem, self.norm, self.aerial_fc):
            layer.eval().requires_grad_(False).to(self.device)

        self.mean = torch.tensor((0.485, 0.456, 0.406), device=self.device).reshape(1, 3, 1, 1)
        self.std = torch.tensor((0.229, 0.224, 0.225), device=self.device).reshape(1, 3, 1, 1)
        self.checkpoint_sha256 = _sha256(checkpoint)
        self.identity = {
            "checkpoint": str(Path(checkpoint).resolve()),
            "checkpoint_sha256": self.checkpoint_sha256,
            "map": str(Path(map_path).resolve()),
            "map_sha256": _sha256(map_path),
            "method": "released dinov2 stem, BGR 0–1 chips and zero-BEV query",
        }

    @torch.inference_mode()
    def _score_chips(self, centers):
        half = self.cell_px // 2
        chips = np.stack([self.image[y - half:y + half, x - half:x + half] for x, y in centers])
        images = torch.from_numpy(chips).to(self.device).permute(0, 3, 1, 2).float().div_(255)
        images = images.sub_(self.mean).div_(self.std)
        tokens = self.norm(self.stem(images))[:, 1:]
        sides = self.cell_px // self.patch_px
        channels_first = tokens.reshape(len(centers), sides, sides, -1).permute(0, 3, 1, 2).flatten(1)
        embedding = F.normalize(self.aerial_fc(channels_first), dim=-1)
        return (embedding @ self.anchor).cpu().numpy()

    def score(self, candidates_xy, valid):
        positions = np.asarray(candidates_xy)
        valid = np.asarray(valid, dtype=bool)
        if positions.shape != (*valid.shape, 2):
            raise ValueError("Released candidate coordinates and validity mask have different shapes")
        scores = np.full(valid.shape, -np.inf, dtype=np.float32)
        selected = positions[valid]
        if not len(selected):
            return scores

        rounded = np.rint(selected)
        height, width = self.image.shape[:2]
        half = self.cell_px // 2
        if (not np.isfinite(selected).all() or not np.allclose(rounded, selected, atol=1e-5, rtol=0)
                or ((rounded < half) | (rounded > np.array([width, height]) - half)).any()):
            raise ValueError("Released comparator requires valid candidate chips at in-map integer pixel centers")
        xy = rounded.astype(np.intp)
        xs, ys = xy.T
        uncached = np.unique(xy[np.isnan(self._score_map[ys, xs])], axis=0)
        for start in range(0, len(uncached), self.score_batch_size):
            batch = uncached[start:start + self.score_batch_size]
            xx, yy = batch.T
            self._score_map[yy, xx] = self._score_chips(batch)

        scores[valid] = self._score_map[ys, xs]
        return scores
