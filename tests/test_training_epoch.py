import numpy as np
import torch

from aeromatch.retrain import fine, training, training_epoch


def test_joint_validation_losses_are_weighted_deterministic_and_inference_only(monkeypatch):
    windows = [{"id": str(i)} for i in range(3)]
    batches = [(torch.tensor([0, 1]), torch.zeros(2, 1)), (torch.tensor([2]), torch.zeros(1, 1))]
    draws = []

    class CropGeometry:
        cell = 32
        mpp = 0.3
        radius = 128

        def __init__(self, *args):
            pass

        def sample(self, indices, jitter, device):
            feature = torch.tensor(float(indices[0]))
            return feature, None, None, None

    class GroundMatcher(torch.nn.Module):
        def forward(self, bev, features, rotation, *, normalize):
            assert torch.is_inference_mode_enabled() and not self.training
            assert not normalize
            return features, features

    def coarse_loss(ground, aerial, candidates, targets, valid, **options):
        assert options["normalize_variance"] is True
        return {"loss": 2 + 1.5 * ground, "ground_to_aerial": 1 + ground}

    def fine_loss(fine, coarse, windows, rows, bev, aerial, orientation, mpp, negatives, rng, device):
        assert torch.is_inference_mode_enabled() and not fine.training and not coarse.training
        assert negatives == 24
        draws.append(float(rng.random()))
        return 3 + 3 * rows[0], 0.5 + 0.25 * rows[0]

    monkeypatch.setattr(training, "Crops", CropGeometry)
    monkeypatch.setattr(training, "make_loader", lambda *args: batches)
    monkeypatch.setattr(training_epoch, "coarse_loss", coarse_loss)
    monkeypatch.setattr(fine, "_fine_loss", fine_loss)
    config = {"seed": 3, "rotation_degrees": 15, "temperature": 0.07, "neighbors": "soft",
              "vicreg_weight": 0.1, "objective": "infonce", "joint_fine_negatives": 24}
    args = (GroundMatcher(), torch.nn.Identity(), {"protocol": "v2"}, windows, None, None,
            "north_up", torch.device("cpu"), 2, 0, config)
    first, second = (training_epoch.joint_validation_losses(*args) for _ in range(2))
    assert first == second == ({"loss": 8.0, "ground_to_aerial": 5 / 3, "coarse": 3.0, "fine": 5.0}, 2 / 3)
    assert draws[:2] == draws[2:]


def test_joint_match_reports_calibrate_on_validation_only(monkeypatch):
    train = [{"id": "train"}]
    validation = [{"id": "val"}]
    calls = []
    calibration = {"temperature": 0.5, "covariance_scale": 2, "fit_split": "val"}

    def search(fine, coarse, index, windows, ground_dir, aerial, orientation, device, batch_size, workers, seed, *, top_k):
        assert torch.is_inference_mode_enabled() and not fine.training and not coarse.training
        calls.append(("search", windows, seed, top_k))
        return windows

    def calibrate(windows, candidates, mpp):
        assert windows is validation and candidates is validation
        assert mpp == 0.3
        calls.append(("calibrate", windows))
        return calibration

    def report(windows, candidates, mpp, fitted):
        assert fitted is calibration and windows is candidates
        return {"name": windows[0]["id"]}

    monkeypatch.setattr(fine, "_search_split", search)
    monkeypatch.setattr(fine, "_calibrate", calibrate)
    monkeypatch.setattr(fine, "_fine_report", report)
    index = {"map": {"resolution_xy": [0.3, -0.3]}}
    result = training_epoch.joint_fine_matches(torch.nn.Identity(), torch.nn.Identity(), index, train, validation,
                                               None, None, "north_up", torch.device("cpu"), 2, 0, 17, 3)
    assert result == ({"name": "train"}, {"name": "val"})
    assert calls == [("search", validation, 3, 5), ("calibrate", validation), ("search", train, 17, 5)]


def test_fine_per_run_metrics_roundtrip_in_safe_checkpoint(tmp_path):
    windows = [{"run": "val-run", "ground_truth_px": [10, 11], "heading_rad": 0.0}]
    candidates = [(np.array([[10, 11, 0.0]]), np.array([0.75]))]
    calibration = {"temperature": 0.1, "covariance_scale": 1.0}
    report = fine._fine_report(windows, candidates, 0.3, calibration)
    path = tmp_path / "epoch.pt"
    torch.save({"metrics": report}, path)
    assert torch.load(path, map_location="cpu", weights_only=True)["metrics"] == report
