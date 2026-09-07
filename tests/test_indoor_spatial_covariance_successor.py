import numpy as np
import pytest

from autorole.data.indoor_spatial_covariance_successor import (
    fit_factor_covariance, fit_models, run_successor_channel, spatial_factor_covariance,
)


def test_factor_em_recovers_heterogeneous_covariance_and_monotone_likelihood() -> None:
    loading = np.asarray([0.9, 0.7, 0.5, 1.2, 1.0])
    noise = np.asarray([0.01, 0.05, 0.2, 0.7, 0.1])
    expected = np.outer(loading, loading) + np.diag(noise)
    values = np.random.default_rng(7).multivariate_normal(np.zeros(5), expected, size=8000)
    fit = fit_factor_covariance(values, maximum_iterations=3000, tolerance=1e-9)
    assert fit["converged"]
    assert np.max(np.diff(fit["nll_trace"])) < 1e-9
    assert np.linalg.norm(np.asarray(fit["covariance"]) - expected) / np.linalg.norm(expected) < 0.06
    assert fit["noise"][3] > 20 * fit["noise"][0]


def test_spatial_extension_nests_factor_and_remains_positive() -> None:
    positions = np.random.default_rng(8).normal(size=(5, 2))
    loading = np.arange(5)[:, None] / 5 + 0.1
    noise = np.linspace(0.01, 1.0, 5)
    base = loading @ loading.T + np.diag(noise)
    np.testing.assert_allclose(spatial_factor_covariance(loading, noise, positions, fraction=0, length=2), base)
    for fraction in (0.25, 0.75, 0.9):
        covariance = spatial_factor_covariance(loading, noise, positions, fraction=fraction, length=2)
        assert np.linalg.eigvalsh(covariance).min() > 0
        np.testing.assert_allclose(np.diag(covariance), np.diag(base))


def test_model_fit_only_accepts_train_selection_and_has_equal_coordinate_grids() -> None:
    rng = np.random.default_rng(3)
    train = rng.normal(size=(500, 5)) + rng.normal(size=(500, 1))
    selection = rng.normal(size=(100, 5)) + rng.normal(size=(100, 1))
    config = {"factor_max_iterations": 3000, "factor_tolerance": 1e-8,
              "fractions": [0.0, 0.5], "lengths_m": [1.0, 3.0],
              "shrinkages": [0.01, 0.1, 1.0], "coordinate_seeds": [31, 32, 33]}
    result = fit_models(train, selection, rng.normal(size=(5, 2)), config)
    assert result["selected_nonspatial"] in {"factor", "empirical"}
    assert len(result["models"]["spatial_factor"]["candidates"]) == 4
    for seed in config["coordinate_seeds"]:
        assert len(result["models"][f"wrong_coordinates_{seed}"]["candidates"]) == 4
    for row in result["models"].values():
        assert np.linalg.eigvalsh(row["covariance"]).min() > 0


def test_factor_fit_rejects_invalid_data_and_keeps_nonconvergence_visible() -> None:
    with pytest.raises(ValueError):
        fit_factor_covariance(np.full((10, 3), np.nan))
    fit = fit_factor_covariance(np.random.default_rng(2).normal(size=(50, 3)), maximum_iterations=1)
    assert not fit["converged"]


def test_replication_changes_cannot_change_fitted_models_or_selected_baseline() -> None:
    from autorole.data.indoor_spatial_gaussian_calibration import run_channel
    rng = np.random.default_rng(12)
    train = rng.normal(size=(1000, 5)) + rng.normal(size=(1000, 1))
    replication = rng.normal(size=(200, 5)) + rng.normal(size=(200, 1))
    positions = rng.normal(size=(5, 2))
    config = {"factor_max_iterations": 3000, "factor_tolerance": 1e-8,
              "fractions": [0.0, 0.5], "lengths_m": [1.0], "shrinkages": [0.01, 0.1],
              "coordinate_seeds": [3], "node_coverage_range": [0.90, 0.99]}
    parent_config = {"rows_per_bin": 1, "day_block_steps": 50, "block_days": [1, 3],
                     "bootstrap_samples": 50, "bootstrap_seed": 4, "coordinate_seeds": [3],
                     "coverage_range": [0.90, 0.99], "grid": {"common_nuggets": [0.1, 1.0],
                     "common_weights": [0.5], "spatial_nuggets": [0.1], "lengths_m": [1.0]}}
    runs = []
    for view in (replication, replication * 5 + 7):
        parent = run_channel(train, view, positions, parent_config)
        runs.append(run_successor_channel(train, view, positions, parent, parent_config, config))
    assert runs[0]["selected_nonspatial"] == runs[1]["selected_nonspatial"]
    for name in runs[0]["models"]:
        assert runs[0]["models"][name]["fit"] == runs[1]["models"][name]["fit"]


def test_dry_run_never_opens_campaign_or_changes_retained_result(monkeypatch, capsys) -> None:
    import importlib.util
    from pathlib import Path
    import sys
    from autorole.data import indoor_spatial_patterns_loader
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts/data/run_indoor_spatial_covariance_successor.py"
    spec = importlib.util.spec_from_file_location("covariance_successor_cli", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def forbidden(*args, **kwargs):
        pytest.fail("dry-run opened source data")
    monkeypatch.setattr(indoor_spatial_patterns_loader, "load_development_campaign", forbidden)
    monkeypatch.setattr(sys, "argv", [str(script)])
    output = root / "outputs/p1r_indoor/indoor_spatial_covariance_successor_v1.json"
    before = output.read_bytes() if output.exists() else None
    assert module.main() == 0
    assert (output.read_bytes() if output.exists() else None) == before
    assert '"opens_source": false' in capsys.readouterr().out
