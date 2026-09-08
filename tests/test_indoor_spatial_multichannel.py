import numpy as np
import pytest

from autorole.data.indoor_spatial_multichannel import (
    blocked_operator, channel_block_diagonal, fit_joint_models, run_multichannel,
)
from autorole.data.indoor_spatial_gaussian_calibration import conditional_operator


def test_block_operator_excludes_both_target_channels_and_matches_direct_schur() -> None:
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(8, 8))
    covariance = matrix @ matrix.T + np.eye(8)
    weights, conditional = blocked_operator(covariance, channels=2)
    values = rng.normal(size=(20, 8))
    for node in range(4):
        target = np.arange(2 * node, 2 * node + 2)
        observed = np.asarray([x for x in range(8) if x not in target])
        expected = np.linalg.solve(covariance[np.ix_(observed, observed)], covariance[np.ix_(observed, target)]).T
        np.testing.assert_allclose(weights[np.ix_(target, observed)], expected, atol=1e-12)
        np.testing.assert_allclose(conditional[node], covariance[np.ix_(target, target)] - expected @ covariance[np.ix_(observed, target)], atol=1e-12)
        changed = values.copy()
        changed[:, target] += rng.normal(size=(20, 2)) * 100
        np.testing.assert_allclose((changed @ weights.T)[:, target], (values @ weights.T)[:, target], atol=1e-12)
        assert np.count_nonzero(weights[np.ix_(target, target)]) == 0


def test_independent_channel_blocks_reproduce_independent_predictors() -> None:
    covariances = [np.asarray([[2, 0.4, 0.2], [0.4, 1.0, 0.3], [0.2, 0.3, 1.5]]),
                   np.asarray([[1.0, 0.3, 0.2], [0.3, 2, 0.4], [0.2, 0.4, 0.8]])]
    covariance = channel_block_diagonal(covariances)
    weights, conditional = blocked_operator(covariance, channels=2)
    for channel in range(2):
        expected_weights, expected_variance = conditional_operator(covariances[channel])
        indices = np.arange(3) * 2 + channel
        np.testing.assert_allclose(weights[np.ix_(indices, indices)], expected_weights, atol=1e-12)
        np.testing.assert_allclose(conditional[:, channel, channel], expected_variance, atol=1e-12)
    assert np.count_nonzero(weights[0::2, 1::2]) == 0


def test_joint_and_separable_fitting_is_positive_and_selection_only() -> None:
    rng = np.random.default_rng(17)
    train = rng.normal(size=(400, 4, 2)) + rng.normal(size=(400, 1, 1))
    selection = rng.normal(size=(120, 4, 2)) + rng.normal(size=(120, 1, 1))
    fits = fit_joint_models(train, selection, shrinkages=[0.01, 0.1, 0.5])
    assert fits["selected"] in {"joint", "separable"}
    for row in fits["models"].values():
        assert len(row["candidates"]) == 3
        assert np.linalg.eigvalsh(row["covariance"]).min() > 0
        assert row["selection_mse"] >= 0


def test_invalid_node_channel_layout_and_covariance_are_rejected() -> None:
    with pytest.raises(ValueError):
        blocked_operator(np.eye(5), channels=2)
    with pytest.raises(ValueError):
        blocked_operator(np.asarray([[1.0, 2.0], [2.0, 1.0]]), channels=1)
    with pytest.raises(ValueError):
        channel_block_diagonal([np.eye(3), np.eye(4)])


def test_pure_separability_cancels_cross_channel_mean_weights_for_whole_node_masks() -> None:
    # For S tensor R and a whole-node mask, the R factors cancel in C_to C_oo^-1.
    # Nugget/shrinkage can break this identity; compression alone is not cross-channel information.
    spatial = np.asarray([[2.0, 0.7, 0.3], [0.7, 1.0, 0.4], [0.3, 0.4, 1.5]])
    channel = np.asarray([[1.0, -0.8], [-0.8, 1.2]])
    weights, _ = blocked_operator(np.kron(spatial, channel), channels=2)
    scalar, _ = conditional_operator(spatial)
    np.testing.assert_allclose(weights, np.kron(scalar, np.eye(2)), atol=1e-12)


def test_multichannel_legacy_equality_and_no_replication_fitting() -> None:
    from autorole.data.indoor_spatial_gaussian_calibration import _metrics
    rng = np.random.default_rng(33)
    names = ["temperature_c", "humidity_percent"]
    train = {name: rng.normal(size=(800, 4)) for name in names}
    first = {name: rng.normal(size=(200, 4)) for name in names}
    second = {name: values * 5 + 3 for name, values in first.items()}
    config = {"channels": names, "rows_per_bin": 1, "shrinkages": [0.01, 0.1],
              "day_block_steps": 50, "block_days": [1, 3], "bootstrap_samples": 40,
              "bootstrap_seed": 2, "coverage_range": [0.90, 0.99]}
    results = []
    for replication in (first, second):
        parent = {"channels": {}}
        for name in names:
            model = train[name][:400]
            mean, scale = model.mean(axis=0), model.std(axis=0)
            fit = {"covariance": np.eye(4).tolist()}
            metrics, _ = _metrics((replication[name] - mean) / scale, fit, scale, 50)
            parent["channels"][name] = {"train_mean": mean, "train_scale": scale,
                "models": {"empirical": {"fit": fit, "replication": metrics}}}
        results.append(run_multichannel(train, replication, parent, config))
    assert results[0]["fit"] == results[1]["fit"]
    assert results[0]["nodes"] == 4 and results[0]["matrix_features"] == 8
    assert results[0]["parent_marginal_metrics_reproduced"]


def test_dry_run_never_opens_campaign_or_changes_retained_result(monkeypatch, capsys) -> None:
    import importlib.util
    from pathlib import Path
    import sys
    from autorole.data import indoor_spatial_patterns_loader
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts/data/run_indoor_spatial_multichannel.py"
    spec = importlib.util.spec_from_file_location("multichannel_cli", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def forbidden(*args, **kwargs):
        pytest.fail("dry-run opened source data")
    monkeypatch.setattr(indoor_spatial_patterns_loader, "load_development_campaign", forbidden)
    monkeypatch.setattr(sys, "argv", [str(script)])
    output = root / "outputs/p1r_indoor/indoor_spatial_multichannel_v1.json"
    before = output.read_bytes() if output.exists() else None
    assert module.main() == 0
    assert (output.read_bytes() if output.exists() else None) == before
    assert '"opens_source": false' in capsys.readouterr().out
