import pytest
import torch

from aeromatch.retrain.ground import (_pool_trilinear, _project_samples, _trilinear_plan,
                                      _trilinear_weights, build_ground_cache, pool_voxels, project_voxels)


def test_splat_at_center_matches_hard_assignment():
    grid_size = (2, 2, 2)
    coordinates = torch.tensor([[0.5, 1.5, 0.5]])
    sample_grid = torch.zeros((1, 2))
    feature = torch.tensor([[[2.0]], [[-3.0]]])
    hard_bev, hard_cells, hard_counts = pool_voxels(
        feature, sample_grid, torch.tensor([4]), grid_size, "mean", "max"
    )
    soft_bev, soft_cells, mass = _pool_trilinear(
        feature, sample_grid, _trilinear_plan(coordinates, grid_size), grid_size, "mean", "max"
    )
    torch.testing.assert_close(soft_bev, hard_bev)
    torch.testing.assert_close(soft_cells, hard_cells)
    torch.testing.assert_close(mass, hard_counts.float())


def test_trilinear_weights_interpolate_centers_on_three_axes():
    coordinates = torch.tensor([[1.0, 1.0, 1.0], [1.25, 0.75, 1.375]])
    neighbors, weights = _trilinear_weights(coordinates, (3, 3, 3))
    expected_ids = [0, 1, 9, 10, 3, 4, 12, 13]
    assert neighbors.tolist() == [expected_ids, expected_ids]
    torch.testing.assert_close(weights[0], torch.full((8,), 0.125))
    torch.testing.assert_close(weights[1, 5], torch.tensor(0.75 * 0.75 * 0.875))
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(2))


def test_edge_redistribution_preserves_point_mass_and_stock_point_filter():
    grid_shape = (2, 2, 2)
    voxel_shape = (1.0, 1.0, 1.0)
    depth = torch.tensor([[1.0, 1.0, 1.0, float("nan"), 0.0]])
    transform = torch.tensor([[0.0, 0.0, 0.0, 0.75], [1.0, 0.0, 0.0, -1.25], [0.0, 0.0, 0.0, 0.75]])
    grid, coordinates = _project_samples(depth, transform, 0.0, grid_shape, voxel_shape)
    hard_grid, hard_ids = project_voxels(depth, transform, 0.0, grid_shape, voxel_shape)
    torch.testing.assert_close(grid, hard_grid)
    torch.testing.assert_close(coordinates, torch.tensor([[0.75, 0.25, 1.75], [1.75, 0.25, 1.75]]))
    assert hard_ids.tolist() == [1, 3]
    voxels, mass, _ = _trilinear_plan(coordinates, grid_shape)
    assert voxels.tolist() == hard_ids.tolist()
    torch.testing.assert_close(mass[voxels], torch.tensor([0.75, 1.25]))
    torch.testing.assert_close(mass.sum(), torch.tensor(2.0))


def test_splat_weighted_pooling_precedes_height_pooling():
    grid_shape = (2, 2, 2)
    coordinates = torch.tensor([[0.5, 0.5, 0.5], [1.25, 0.5, 0.5], [0.5, 0.5, 1.5]])
    sample_grid = torch.tensor([[-2 / 3, 0.0], [0.0, 0.0], [2 / 3, 0.0]])
    features = torch.tensor([[[2.0, 6.0, 8.0]], [[-4.0, -2.0, -6.0]]])
    plan = _trilinear_plan(coordinates, grid_shape)

    max_bev, max_cells, max_mass = _pool_trilinear(features, sample_grid, plan, grid_shape, "mean", "max")
    mean_bev, mean_cells, mean_mass = _pool_trilinear(features, sample_grid, plan, grid_shape, "mean", "mean")
    log_bev, log_cells, log_mass = _pool_trilinear(features, sample_grid, plan, grid_shape, "log1p_sum", "max")

    assert max_cells.tolist() == mean_cells.tolist() == log_cells.tolist() == [0, 1]
    torch.testing.assert_close(max_mass, torch.tensor([2.25, 0.75]))
    torch.testing.assert_close(mean_mass, max_mass)
    torch.testing.assert_close(log_mass, max_mass)
    torch.testing.assert_close(max_bev, torch.tensor([[8.0, -3.6], [6.0, -2.0]]))
    torch.testing.assert_close(mean_bev, torch.tensor([[5.4, -4.8], [6.0, -2.0]]))
    expected_log_inputs = torch.tensor([[8.0, -4.5], [4.5, -1.5]])
    torch.testing.assert_close(log_bev, expected_log_inputs.sign() * expected_log_inputs.abs().log1p())


def test_cache_metadata_separates_assignments(tmp_path):
    index = {"splits": {"train": [], "val": [], "test": []}}
    settings = {
        "grid_size": [32, 32, 16],
        "voxel_size": [0.3, 0.3, 3.0],
        "sensor": {"min_depth": 2.5, "max_depth": 40, "bl_m": 0.21},
    }
    stock = build_ground_cache(index, settings, tmp_path / "stock", device="cpu")
    soft = build_ground_cache(index, settings, tmp_path / "soft", device="cpu", voxel_assignment="trilinear")
    assert stock["metadata"].keys().isdisjoint({"voxel_assignment", "sample_mass"})
    assert soft["metadata"]["voxel_assignment"] == "trilinear"
    assert soft["metadata"]["sample_mass"] == "sum of trilinear weights in each BEV cell"
    assert {key: soft["metadata"][key] for key in stock["metadata"]} == stock["metadata"]
    with pytest.raises(ValueError, match="Ground cache settings differ"):
        build_ground_cache(index, settings, tmp_path / "soft", device="cpu")
