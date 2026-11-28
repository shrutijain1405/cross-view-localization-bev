import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np


_FORMAT_VERSION = 1
_MEAN_RGB = (0.485, 0.456, 0.406)
_STD_RGB = (0.229, 0.224, 0.225)
REGISTER_AERIAL_MODEL = "dinov2_vitb14_reg"
REGISTER_TILE_TOKENS = 48
REGISTER_HALO_TOKENS = 8


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_map(map_path, map_vrt):
    from PIL import Image

    with Image.open(map_path) as image:
        rgb = np.array(image.convert("RGB"))
    if map_vrt is not None:
        from osgeo import gdal

        dataset = gdal.Open(str(map_vrt))
        if dataset is None:
            raise ValueError(f"Cannot open map georeference {map_vrt}")
        height, width = rgb.shape[:2]
        if (dataset.RasterYSize, dataset.RasterXSize) != (height, width):
            raise ValueError("Aerial imagery and georeference dimensions differ")
        spatial_ref = dataset.GetSpatialRef()
        if spatial_ref is None or spatial_ref.GetAuthorityCode(None) != "32617":
            raise ValueError("Expected an EPSG:32617 aerial map")
        _, dx, xy, _, yx, dy = dataset.GetGeoTransform()
        if not np.allclose((dx, xy, yx, dy), (0.3, 0.0, 0.0, -0.3), rtol=0, atol=1e-6):
            raise ValueError("Expected a north-up map at 0.3 m/pixel")
    return rgb


def _tile_input(rgb, y0, y1, x0, x1, patch_size, scale, device):
    import torch
    import torch.nn.functional as functional

    ys = (torch.arange(y0 * patch_size, y1 * patch_size, device=device) + 0.5) / scale
    xs = (torch.arange(x0 * patch_size, x1 * patch_size, device=device) + 0.5) / scale
    sy0 = max(0, math.floor(y0 * patch_size / scale - 0.5))
    sx0 = max(0, math.floor(x0 * patch_size / scale - 0.5))
    sy1 = min(len(rgb), math.ceil(y1 * patch_size / scale + 0.5))
    sx1 = min(rgb.shape[1], math.ceil(x1 * patch_size / scale + 0.5))
    crop = torch.from_numpy(rgb[sy0:sy1, sx0:sx1].copy()).to(device)
    crop = crop.permute(2, 0, 1).unsqueeze(0).float().div_(255)
    y, x = torch.meshgrid(
        (ys - sy0) * (2.0 / (sy1 - sy0)) - 1,
        (xs - sx0) * (2.0 / (sx1 - sx0)) - 1,
        indexing="ij",
    )
    grid = torch.stack((x, y), dim=-1).unsqueeze(0)
    tile = functional.grid_sample(crop, grid, mode="bilinear", padding_mode="border", align_corners=False)
    mean = tile.new_tensor(_MEAN_RGB).view(1, 3, 1, 1)
    std = tile.new_tensor(_STD_RGB).view(1, 3, 1, 1)
    return tile.sub_(mean).div_(std)


def _save_stem_parameters(model, directory, patch_size, channels, device):
    import torch

    shape_example = torch.zeros((1, 5, channels), device=device)
    position = model.embeddings.interpolate_pos_encoding(shape_example, 2 * patch_size, 2 * patch_size)
    np.savez(
        directory / "stem_parameters.npz",
        position=position[0, 1:].cpu().numpy(),
        weight=model.layernorm.weight.cpu().numpy(),
        bias=model.layernorm.bias.cpu().numpy(),
        eps=model.layernorm.eps,
    )


def _load_register_model(revision, local_files_only):
    import torch

    repository = "facebookresearch/dinov2"
    if not local_files_only:
        if revision is not None:
            repository = f"{repository}:{revision}"
        return torch.hub.load(repository, REGISTER_AERIAL_MODEL, trust_repo=True)
    hub_dir = Path(torch.hub.get_dir())
    branch = (revision or "main").replace("/", "_")
    source = hub_dir / f"facebookresearch_dinov2_{branch}"
    weights = hub_dir / "checkpoints" / "dinov2_vitb14_reg4_pretrain.pth"
    if not (source / "hubconf.py").is_file() or not weights.is_file():
        raise FileNotFoundError(f"Expected cached DINOv2 source at {source} and weights at {weights}")
    model = torch.hub.load(str(source), REGISTER_AERIAL_MODEL, source="local", pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return model


def _produce_cache(directory, rgb, identity, device, local_files_only):
    import torch

    stage = identity["stage"]
    dev = torch.device(device)
    registers = identity["model_id"] == REGISTER_AERIAL_MODEL
    if registers:
        model = _load_register_model(identity["revision"], local_files_only)
        patch_size, channels = model.patch_size, model.embed_dim
        if (patch_size, channels, model.num_register_tokens) != (14, 768, 4):
            raise ValueError("Expected a DINOv2 ViT-B/14 model with four registers and 768 channels")
        resolved_revision = None
    else:
        from transformers import Dinov2Backbone

        model = Dinov2Backbone.from_pretrained(
            identity["model_id"],
            revision=identity["revision"],
            local_files_only=local_files_only,
            out_indices=[-1] if stage == "last" else [0],
        )
        patch_size, channels = model.config.patch_size, model.config.hidden_size
        resolved_revision = getattr(model.config, "_commit_hash", None)
    model.requires_grad_(False).eval().to(dev)
    height, width = rgb.shape[:2]
    scale = identity["image_scale"]
    token_height = math.ceil(height * scale / patch_size)
    token_width = math.ceil(width * scale / patch_size)
    features = np.lib.format.open_memmap(
        directory / "features.npy",
        mode="w+",
        dtype=np.float16,
        shape=(token_height, token_width, channels),
    )
    tile_tokens = identity.get("interior_tile_tokens", identity["tile_tokens"])
    halo_tokens = identity["halo_tokens"]
    with torch.inference_mode():
        if stage == "stem":
            _save_stem_parameters(model, directory, patch_size, channels, dev)
        for y0 in range(0, token_height, tile_tokens):
            y1 = min(token_height, y0 + tile_tokens)
            ry0, ry1 = max(0, y0 - halo_tokens), min(token_height, y1 + halo_tokens)
            for x0 in range(0, token_width, tile_tokens):
                x1 = min(token_width, x0 + tile_tokens)
                rx0, rx1 = max(0, x0 - halo_tokens), min(token_width, x1 + halo_tokens)
                tile = _tile_input(rgb, ry0, ry1, rx0, rx1, patch_size, scale, dev)
                if registers:
                    tokens = model.forward_features(tile)["x_norm_patchtokens"]
                    output = tokens.reshape(1, ry1 - ry0, rx1 - rx0, channels).permute(0, 3, 1, 2)
                elif stage == "last":
                    output = model(tile).feature_maps[0]
                else:
                    output = model.embeddings.patch_embeddings.projection(tile)
                interior = output[0, :, y0 - ry0:y1 - ry0, x0 - rx0:x1 - rx0]
                values = interior.permute(1, 2, 0).cpu().numpy().astype(np.float16)
                if not np.isfinite(values).all():
                    raise ValueError(f"Nonfinite aerial features at tile ({x0}, {y0})")
                features[y0:y1, x0:x1] = values
    features.flush()
    del features
    metadata = {
        **identity,
        "map_shape": [height, width],
        "token_shape": [token_height, token_width, channels],
        "patch_size_px": patch_size,
        "token_step_px": patch_size / scale,
        "pixel_size_m": 0.3 if identity["map_vrt_sha256"] is not None else None,
        "resolved_revision": resolved_revision,
    }
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def build_aerial_cache(
    map_path,
    cache_dir,
    *,
    map_vrt=None,
    stage="last",
    device="cpu",
    model_id="facebook/dinov2-base",
    revision=None,
    local_files_only=True,
    tile_tokens=None,
    halo_tokens=REGISTER_HALO_TOKENS,
):
    if stage not in {"last", "stem"}:
        raise ValueError("Aerial stage must be 'last' or 'stem'")
    registers = model_id == REGISTER_AERIAL_MODEL
    if tile_tokens is None:
        tile_tokens = REGISTER_TILE_TOKENS if registers else 32
    if tile_tokens < 1 or halo_tokens < 0:
        raise ValueError("Aerial tile size must be positive and halo size nonnegative")
    if registers and (stage != "last" or tile_tokens <= 2 * halo_tokens):
        raise ValueError("Register features require last-stage tiles with a positive interior")
    cache_dir = Path(cache_dir)
    identity = {
        "format_version": _FORMAT_VERSION,
        "map_sha256": _sha256(map_path),
        "map_vrt_sha256": _sha256(map_vrt) if map_vrt is not None else None,
        "model_id": str(model_id),
        "revision": revision,
        "stage": stage,
        "image_scale": 4 if stage == "last" else 1,
        "tile_tokens": tile_tokens,
        "halo_tokens": halo_tokens if stage == "last" else 0,
    }
    if registers:
        identity["interior_tile_tokens"] = tile_tokens - 2 * halo_tokens
    if not cache_dir.exists():
        rgb = _read_map(map_path, map_vrt)
        cache_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".aerial-", dir=cache_dir.parent) as temp_dir:
            directory = Path(temp_dir)
            _produce_cache(directory, rgb, identity, device, local_files_only)
            try:
                directory.rename(cache_dir)
            except OSError:
                if not cache_dir.is_dir():
                    raise
    cache = AerialFeatureCache(cache_dir)
    if any(cache.metadata.get(key) != value for key, value in identity.items()):
        raise ValueError(f"Aerial cache configuration differs at {cache_dir}")
    return cache


def _prefix_value(prefix, x, y):
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1 = np.minimum(x0 + 1, prefix.shape[1] - 1)
    y1 = np.minimum(y0 + 1, prefix.shape[0] - 1)
    tx = (x - x0).astype(np.float32)[:, None]
    ty = (y - y0).astype(np.float32)[:, None]
    top = prefix[y0, x0] * (1 - tx) + prefix[y0, x1] * tx
    bottom = prefix[y1, x0] * (1 - tx) + prefix[y1, x1] * tx
    return top * (1 - ty) + bottom * ty


def _pool_token_rows(tile, starts, stops):
    rows = np.empty((len(starts), *tile.shape[1:]), dtype=np.float32)
    for idx, (start, stop) in enumerate(zip(starts, stops)):
        lo, hi = math.floor(start), math.ceil(stop) - 1
        if lo == hi:
            rows[idx] = tile[lo]
        else:
            value = tile[lo + 1:hi].sum(axis=0, dtype=np.float32)
            value += np.multiply(tile[lo], lo + 1 - start, dtype=np.float32)
            value += np.multiply(tile[hi], stop - hi, dtype=np.float32)
            rows[idx] = value / (stop - start)
    return rows


class AerialFeatureCache:
    def __init__(self, cache_dir):
        self.cache_dir = Path(cache_dir)
        self.metadata = json.loads((self.cache_dir / "metadata.json").read_text(encoding="utf-8"))
        if self.metadata.get("format_version") != _FORMAT_VERSION:
            raise ValueError(f"Unsupported aerial cache format at {self.cache_dir}")
        self.map_shape = tuple(self.metadata["map_shape"])
        self.token_shape = tuple(self.metadata["token_shape"])
        self.token_step_px = self.metadata["token_step_px"]
        self.stage = self.metadata["stage"]
        self.channels = self.token_shape[-1] * (4 if self.stage == "stem" else 1)
        self._features = None
        self._stem = None

    @property
    def features(self):
        if self._features is None:
            values = np.load(self.cache_dir / "features.npy", mmap_mode="r", allow_pickle=False)
            if values.dtype != np.float16 or values.shape != self.token_shape:
                raise ValueError(f"Invalid aerial feature array at {self.cache_dir}")
            self._features = values
        return self._features

    def __getstate__(self):
        return {**vars(self), "_features": None}

    def valid(self, centers_xy, cell_px=32, *, heading_rad=None):
        x, y = np.moveaxis(np.asarray(centers_xy, dtype=np.float64), -1, 0)
        half = float(cell_px) / 2
        if not np.isfinite(half) or half <= 0:
            raise ValueError("Aerial cell size must be finite and positive")
        if heading_rad is not None:
            angle = np.broadcast_to(heading_rad, x.shape)
            half = half * (np.abs(np.cos(angle)) + np.abs(np.sin(angle)))
        height, width = self.map_shape
        return (x - half >= 0) & (x + half <= width) & (y - half >= 0) & (y + half <= height)

    def _axis_aligned(self, centers, cell_px):
        step = self.token_step_px
        base = np.floor((centers.min(axis=0) - cell_px / 2) / step).astype(int)
        end = np.ceil((centers.max(axis=0) + cell_px / 2) / step).astype(int)
        x0, y0 = base
        x1, y1 = end
        tile = self.features[y0:y1, x0:x1]
        x, xid = np.unique(centers[:, 0], return_inverse=True)
        y, yid = np.unique(centers[:, 1], return_inverse=True)
        if len(x) * len(y) <= 2 * len(centers):
            half = cell_px / 2
            rows = _pool_token_rows(tile, (y - half) / step - y0, (y + half) / step - y0)
            pooled = _pool_token_rows(rows.swapaxes(0, 1), (x - half) / step - x0, (x + half) / step - x0)
            return pooled[xid, yid]
        prefix = np.zeros((len(tile) + 1, tile.shape[1] + 1, tile.shape[2]), dtype=np.float32)
        prefix[1:, 1:] = tile
        np.cumsum(prefix, axis=0, out=prefix)
        np.cumsum(prefix, axis=1, out=prefix)
        lower = (centers - cell_px / 2) / step - base
        upper = (centers + cell_px / 2) / step - base
        lx, ly = lower.T
        ux, uy = upper.T
        result = _prefix_value(prefix, ux, uy)
        result -= _prefix_value(prefix, lx, uy)
        result -= _prefix_value(prefix, ux, ly)
        result += _prefix_value(prefix, lx, ly)
        return result * (step / cell_px) ** 2

    def _pool_axis_aligned(self, centers, cell_px):
        step = self.token_step_px
        if np.max(np.ptp(centers, axis=0)) <= (128 - cell_px / step) * step:
            return self._axis_aligned(centers, cell_px)
        blocks = (centers // (step * 100)).astype(np.int64)
        _, membership = np.unique(blocks, return_inverse=True, axis=0)
        result = np.empty((len(centers), self.channels), dtype=np.float32)
        for block in np.unique(membership):
            selected = membership == block
            result[selected] = self._axis_aligned(centers[selected], cell_px)
        return result

    def _interpolate(self, points):
        shape = np.asarray(self.token_shape[1::-1])
        xy = np.clip(points / self.token_step_px - 0.5, 0, shape - 1)
        x0, y0 = np.moveaxis(xy.astype(int), -1, 0)
        x1 = np.minimum(x0 + 1, shape[0] - 1)
        y1 = np.minimum(y0 + 1, shape[1] - 1)
        tx = (xy[..., 0] - x0).astype(np.float32)[..., None]
        ty = (xy[..., 1] - y0).astype(np.float32)[..., None]
        features = self.features
        top = features[y0, x0] * (1 - tx) + features[y0, x1] * tx
        bottom = features[y1, x0] * (1 - tx) + features[y1, x1] * tx
        return top * (1 - ty) + bottom * ty

    def _sample_oriented(self, centers, cell_px, angles, spatial_bins):
        subdivisions = max(1, math.ceil(cell_px / (spatial_bins * self.token_step_px)))
        count = spatial_bins * subdivisions
        offsets = ((np.arange(count) + 0.5) / count - 0.5) * cell_px
        if self.stage == "stem":
            count = spatial_bins = 2
            offsets = (np.arange(count) + 0.5) * self.token_step_px - cell_px / 2
        size = max(1, 2_000_000 // (count ** 2 * self.token_shape[-1]))
        result = np.empty((len(centers), self.token_shape[-1] * spatial_bins ** 2), dtype=np.float32)
        x, y = np.meshgrid(offsets, offsets)
        for start in range(0, len(centers), size):
            end = min(len(centers), start + size)
            c, s = np.cos(angles[start:end, None, None]), np.sin(angles[start:end, None, None])
            points = np.stack((c * x - s * y, s * x + c * y), axis=-1)
            values = self._interpolate(centers[start:end, None, None] + points)
            if self.stage == "stem":
                values = self._normalize_stem(values.reshape(end - start, 4, -1)).transpose(0, 2, 1)
            else:
                values = values.reshape(end - start, spatial_bins, subdivisions, spatial_bins, subdivisions, -1)
                values = values.mean(axis=(2, 4))
            result[start:end] = values.reshape(end - start, -1)
        return result

    def _normalize_stem(self, values):
        if self._stem is None:
            with np.load(self.cache_dir / "stem_parameters.npz", allow_pickle=False) as archive:
                self._stem = {key: archive[key] for key in ("position", "weight", "bias", "eps")}
        values += self._stem["position"]
        values -= values.mean(axis=-1, keepdims=True)
        values /= np.sqrt(np.square(values).mean(axis=-1, keepdims=True) + self._stem["eps"])
        return values * self._stem["weight"] + self._stem["bias"]

    def sample(self, centers_xy, cell_px=32, *, heading_rad=None, spatial_bins=1):
        centers = np.asarray(centers_xy, dtype=np.float64)
        if centers.ndim == 0 or centers.shape[-1] != 2:
            raise ValueError("Aerial candidate centers must have shape (..., 2)")
        if not isinstance(spatial_bins, int) or spatial_bins < 1:
            raise ValueError("Aerial spatial bins must be a positive integer")
        if self.stage == "stem" and (cell_px != 32 or spatial_bins != 1):
            raise ValueError("Released stem control expects 32 px cells and uses fixed 2×2 features")
        if not self.valid(centers, cell_px, heading_rad=heading_rad).all():
            raise ValueError("Aerial candidate cell extends outside the map")
        output_shape = centers.shape[:-1] + (self.channels * spatial_bins ** 2,)
        if centers.size == 0:
            return np.empty(output_shape, dtype=np.float32)
        points = centers.reshape(-1, 2)
        if heading_rad is None and self.stage == "last" and spatial_bins == 1:
            values = self._pool_axis_aligned(points, cell_px)
        else:
            angles = 0.0 if heading_rad is None else heading_rad
            angles = np.broadcast_to(angles, centers.shape[:-1]).reshape(-1)
            values = self._sample_oriented(points, cell_px, angles, spatial_bins)
        return values.reshape(output_shape)


def write_aerial_pca(cache_dir, output_path, *, long_side=512, sample_count=8192):
    from PIL import Image

    if long_side < 1 or sample_count < 3:
        raise ValueError("PCA image size must be positive and sample count at least three")
    cache = AerialFeatureCache(cache_dir)
    height, width, channels = cache.token_shape
    if min(height * width, channels) < 3:
        raise ValueError("PCA preview needs at least three tokens and three feature channels")
    features = cache.features
    ids = np.linspace(0, height * width - 1, min(sample_count, height * width), dtype=int)
    probe = np.asarray(features[ids // width, ids % width], dtype=np.float32)
    mean = probe.mean(axis=0)
    centered = probe - mean
    _, vectors = np.linalg.eigh(centered.T @ centered)
    basis = vectors[:, -3:][:, ::-1]
    projected_probe = centered @ basis
    p02, p98 = np.percentile(projected_probe, (2, 98), axis=0)
    scale = min(1.0, long_side / max(height, width))
    ys = np.linspace(0, height - 1, max(1, round(height * scale)), dtype=int)
    xs = np.linspace(0, width - 1, max(1, round(width * scale)), dtype=int)
    image = np.empty((len(ys), len(xs), 3), dtype=np.uint8)
    for start in range(0, len(ys), 8):
        end = min(len(ys), start + 8)
        tile = np.asarray(features[ys[start:end, None], xs[None, :]], dtype=np.float32)
        projected = (tile - mean) @ basis
        unit = (projected - p02) / np.maximum(p98 - p02, 1e-7)
        image[start:end] = (np.clip(unit, 0, 1) * 255).astype(np.uint8)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(output)
