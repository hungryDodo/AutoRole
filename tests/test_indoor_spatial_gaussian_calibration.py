from __future__ import annotations

import numpy as np
import pytest

from autorole.data.indoor_spatial_gaussian_calibration import (
    conditional_operator,
    fit_candidates,
    kernel,
    paired_blocks,
    run_channel,
    split_and_bin,
)


def test_conditional_prediction_matches_schur_complement_and_excludes_self() -> None:
    covariance = np.asarray([[2.0, 0.7, 0.2], [0.7, 1.0, 0.3], [0.2, 0.3, 1.5]])
    weights, variance = conditional_operator(covariance)
    observations = np.asarray([[0.2, 0.7, -1.0]])
    for target in range(3):
        peers = np.asarray([node for node in range(3) if node != target])
        expected = np.linalg.solve(covariance[np.ix_(peers, peers)], covariance[peers, target])
        assert weights[target, target] == 0.0
        np.testing.assert_allclose(weights[target, peers], expected)
        assert variance[target] == pytest.approx(
            covariance[target, target] - covariance[target, peers] @ expected
        )
        changed = observations.copy()
        changed[0, target] += 100.0
        assert (changed @ weights.T)[0, target] == pytest.approx(
            (observations @ weights.T)[0, target]
        )


def test_kernels_are_positive_and_common_limit_ignores_coordinates() -> None:
    coordinates = np.random.default_rng(1).normal(size=(13, 2))
    for common in (0.0, 0.5, 1.0):
        covariance = kernel(coordinates, length=3.0, common=common, nugget=0.01)
        assert np.linalg.eigvalsh(covariance).min() > 0
        np.testing.assert_allclose(np.diag(covariance), 1.0)
    np.testing.assert_allclose(
        kernel(coordinates, length=3.0, common=1.0, nugget=0.01),
        kernel(coordinates[::-1], length=3.0, common=1.0, nugget=0.01),
    )


def test_raw_split_happens_before_binning() -> None:
    raw = np.zeros((305, 3))
    raw[len(raw) // 2:] = 10.0
    train, selection, counts = split_and_bin(raw, width=30)
    assert np.all(train == 0) and np.all(selection == 10)
    assert counts == {"split_raw_row": 152, "train_tail_dropped": 2, "selection_tail_dropped": 3}


def test_fit_is_deterministic_without_consumed_replication_input() -> None:
    rng = np.random.default_rng(3)
    train = rng.normal(size=(100, 3))
    selection = rng.normal(size=(40, 3))
    candidates = [{"common": 0.0, "nugget": 1.0, "length": 1.0}]
    fit = fit_candidates(train, selection, np.zeros((3, 2)), candidates)
    assert fit["selected"] == candidates[0]
    assert fit["selection_mse"] == pytest.approx(np.square(selection).mean())
    assert fit["amplitude"] == pytest.approx(np.square(train).mean())


def test_block_interval_is_paired_and_keeps_partial_block() -> None:
    baseline = np.full((11, 3), 2.0)
    candidate = np.full((11, 3), 0.5)
    result = paired_blocks(baseline, candidate, block_steps=4, samples=50, seed=2)
    assert result["block_counts"] == [12, 12, 9]
    assert result["absolute_mse_improvement"] == pytest.approx(1.5)
    assert result["relative_mse_improvement_percent"] == pytest.approx(75.0)
    np.testing.assert_allclose(result["absolute_95_interval"], [1.5, 1.5])


def test_nonfinite_and_nonpositive_covariances_are_rejected() -> None:
    with pytest.raises(ValueError):
        conditional_operator(np.asarray([[1.0, 2.0], [2.0, 1.0]]))
    with pytest.raises(ValueError):
        split_and_bin(np.full((300, 3), np.nan), width=30)


def test_known_gaussian_spatial_signal_and_replication_cannot_change_fit() -> None:
    rng = np.random.default_rng(12)
    positions = np.asarray([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0]])
    covariance = kernel(positions, length=2.0, common=0.0, nugget=0.1)
    fit = rng.multivariate_normal(np.zeros(3), covariance, size=3000)
    replication = rng.multivariate_normal(np.zeros(3), covariance, size=1000)
    config = {"rows_per_bin": 1, "day_block_steps": 100, "block_days": [1, 3],
              "bootstrap_samples": 100, "bootstrap_seed": 4, "coordinate_seeds": [5],
              "coverage_range": [0.90, 0.99],
              "grid": {"common_weights": [0.0], "spatial_nuggets": [0.1],
                       "lengths_m": [2.0], "common_nuggets": [0.1, 0.5, 1.0]}}
    first = run_channel(fit, replication, positions, config)
    changed = run_channel(fit, replication * 10 + 7, positions, config)
    for name in first["models"]:
        assert first["models"][name]["fit"] == changed["models"][name]["fit"]
    assert first["spatial_vs"]["common"]["1"]["relative_mse_improvement_percent"] > 15
    assert 0.90 < first["models"]["spatial"]["replication"]["coverage_95"] < 0.99


def test_dry_run_keeps_existing_result_and_does_not_decode_source(monkeypatch, capsys) -> None:
    import importlib.util
    from pathlib import Path
    import sys
    from autorole.data import indoor_spatial_patterns_loader

    root = Path(__file__).resolve().parents[1]
    script = root / "scripts/data/run_indoor_spatial_gaussian_calibration.py"
    spec = importlib.util.spec_from_file_location("gaussian_cli", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def forbidden(*args, **kwargs):
        pytest.fail("dry-run decoded the source")
    monkeypatch.setattr(indoor_spatial_patterns_loader, "load_development_campaign", forbidden)
    monkeypatch.setattr(sys, "argv", [str(script)])
    result = root / "outputs/p1r_indoor/indoor_spatial_gaussian_calibration_v1.json"
    before = result.read_bytes() if result.exists() else None
    assert module.main() == 0
    assert (result.read_bytes() if result.exists() else None) == before
    assert '"opens_source": false' in capsys.readouterr().out
