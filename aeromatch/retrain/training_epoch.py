import numpy as np
import torch

from aeromatch.retrain.model import coarse_loss


@torch.inference_mode()
def joint_validation_losses(coarse, fine, index, windows, ground_dir, aerial, orientation, device,
                            batch_size, workers, config):
    from aeromatch.retrain.fine import _fine_loss
    from aeromatch.retrain.training import Crops, autocast, eval_offsets, make_loader

    coarse.eval()
    fine.eval()
    geometry = Crops(index, aerial, windows, orientation)
    seed = config["seed"]
    jitter = eval_offsets(windows, seed, geometry.radius)
    heading_errors = np.deg2rad(eval_offsets(windows, seed + 3, config["rotation_degrees"])[:, 0])
    negative_rng = np.random.default_rng((seed, 2))
    loader = make_loader(windows, ground_dir, batch_size, workers, device)
    totals = {}
    accuracy_sum = 0.0
    seen = 0
    for rows, bev in loader:
        indices = rows.numpy()
        rotation = torch.as_tensor(heading_errors[indices], device=device)
        features, candidates, targets, valid = geometry.sample(indices, jitter[indices], device)
        bev = bev.to(device)
        with autocast(device):
            ground_embedding, aerial_embedding = coarse(bev, features, rotation, normalize=False)
        losses = coarse_loss(
            ground_embedding, aerial_embedding, candidates, targets, valid, cell_px=geometry.cell,
            metres_per_pixel=geometry.mpp, temperature=config["temperature"], neighbor_mode=config["neighbors"],
            vicreg_weight=config["vicreg_weight"], objective=config["objective"], far_thresh_m=3.0,
            normalize_variance=index.get("protocol") == "v2",
        )
        fine_value, accuracy = _fine_loss(fine, coarse, windows, rows, bev, aerial, orientation, geometry.mpp,
                                         config["joint_fine_negatives"], negative_rng, device)
        losses.update(coarse=losses["loss"], fine=fine_value, loss=losses["loss"] + fine_value)
        values = {key: float(value) for key, value in losses.items()}
        accuracy = float(accuracy)
        if not np.isfinite([*values.values(), accuracy]).all():
            raise FloatingPointError("Non-finite joint validation loss or accuracy")
        count = len(rows)
        for key, value in values.items():
            totals[key] = totals.get(key, 0.0) + value * count
        accuracy_sum += accuracy * count
        seen += count
    if seen != len(windows) or not seen:
        raise ValueError("Joint validation losses require all selected validation windows")
    return {key: value / seen for key, value in totals.items()}, accuracy_sum / seen


@torch.inference_mode()
def joint_fine_matches(coarse, fine, index, train_windows, validation, ground_dir, aerial,
                       orientation, device, batch_size, workers, train_seed, validation_seed):
    from aeromatch.retrain.fine import _calibrate, _fine_report, _search_split

    coarse.eval()
    fine.eval()
    mpp = abs(float(index["map"]["resolution_xy"][0]))
    options = (ground_dir, aerial, orientation, device, batch_size, workers)
    validation_matches = _search_split(fine, coarse, index, validation, *options, validation_seed, top_k=5)
    calibration = _calibrate(validation, validation_matches, mpp)
    validation_report = _fine_report(validation, validation_matches, mpp, calibration)
    del validation_matches
    train_matches = _search_split(fine, coarse, index, train_windows, *options, train_seed, top_k=5)
    return _fine_report(train_windows, train_matches, mpp, calibration), validation_report
