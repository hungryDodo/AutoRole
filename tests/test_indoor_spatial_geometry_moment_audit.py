import numpy as np
import pytest

from autorole.data.indoor_spatial_geometry_moment_audit import (
    _fit_model_for_target, _fit_quadratic_covariance, linear_second_moment_risk,
    run_geometry_moment_audit,
)


def _inputs(n=8):
    rng = np.random.default_rng(7)
    positions = rng.normal(size=(n, 2)) + np.arange(n)[:, None] * .1
    factor = rng.normal(size=(n, 3))
    return factor @ factor.T + np.eye(n) * .2, positions


def test_second_moment_risk_matches_direct_expected_loss():
    samples = np.random.default_rng(3).normal(size=(29, 8))
    moment = samples.T @ samples / len(samples)
    model = moment + np.eye(len(moment)) * .3
    target, reporters = 2, (0, 3, 5)
    risk, weights = linear_second_moment_risk(moment, model, target, reporters)
    direct = np.mean((samples[:, target] - samples[:, reporters] @ weights) ** 2)
    assert direct == pytest.approx(risk, abs=1e-12)


@pytest.mark.parametrize('family', ['common', 'matern', 'quadratic'])
def test_target_moment_row_and_column_do_not_change_fitted_model(family):
    moment, positions = _inputs()
    baseline, _ = _fit_model_for_target(moment, positions, 3, family)
    changed = moment.copy()
    changed[3, :] = 1000
    changed[:, 3] = 1000
    changed[3, 3] = 1000
    altered, _ = _fit_model_for_target(changed, positions, 3, family)
    np.testing.assert_allclose(altered, baseline)


def test_base_models_are_psd_and_wrong_coordinates_are_reproducible():
    moment, positions = _inputs()
    result = run_geometry_moment_audit(moment, positions, wrong_coordinate_seed=9)
    repeated = run_geometry_moment_audit(moment, positions, wrong_coordinate_seed=9)
    assert result["wrong_coordinate_permutation"] == repeated["wrong_coordinate_permutation"]
    for family in ("common", "matern", "quadratic"):
        for target in range(len(moment)):
            model, _ = _fit_model_for_target(moment, positions, target, family)
            assert np.linalg.eigvalsh(model).min() >= -1e-9


def test_quadratic_covariance_recovers_known_feature_covariance():
    _, positions = _inputs()
    normalized = (positions - positions.mean(axis=0)) / positions.std(axis=0)
    phi = np.column_stack((np.ones(8), normalized[:, 0], normalized[:, 1], normalized[:, 0] ** 2,
                           normalized[:, 0] * normalized[:, 1], normalized[:, 1] ** 2))
    beta = np.diag((.7, .3, .2, .1, .15, .05))
    expected = phi @ beta @ phi.T + .02 * np.eye(8)
    fitted, details = _fit_quadratic_covariance(expected, positions, positions)
    np.testing.assert_allclose(fitted, expected, atol=1e-9)
    assert details["negative_eigenvalues_clipped"] == 0


def test_triplets_exclude_target_and_common_is_coordinate_invariant():
    moment, positions = _inputs()
    result = run_geometry_moment_audit(moment, positions)
    common = result["arms"]["common"]
    assert len(common["per_target"][0]["triplet_risks"]) == 35
    for row in common["per_target"]:
        assert all(row["target"] not in triplet["reporters"] for triplet in row["triplet_risks"])
    moved = positions * 12 + 4
    moved_result = run_geometry_moment_audit(moment, moved)
    assert common["per_target_mean_risk"] == pytest.approx(
        moved_result["arms"]["common"]["per_target_mean_risk"])


def test_rejects_non_psd_and_invalid_roster():
    moment, positions = _inputs()
    with pytest.raises(ValueError):
        run_geometry_moment_audit(np.eye(7), positions[:7])
    broken = moment.copy()
    broken[0, 1] = broken[1, 0] = 99
    with pytest.raises(ValueError):
        run_geometry_moment_audit(broken, positions)


def test_psd_but_singular_moment_is_a_supported_oracle_case():
    moment, positions = _inputs()
    singular = np.ones((8, 1)) @ np.ones((1, 8))
    result = run_geometry_moment_audit(singular, positions)
    assert result["arms"]["full_moment_oracle"]["pooled_mean_risk"] == pytest.approx(0.0)


@pytest.mark.parametrize('family', ['common', 'matern', 'quadratic'])
def test_fit_relabels_nodes_equivariantly(family):
    moment, positions = _inputs(13)
    permutation = np.random.default_rng(42).permutation(13)
    model, _ = _fit_model_for_target(moment, positions, 4, family)
    relabeled, _ = _fit_model_for_target(moment[np.ix_(permutation, permutation)], positions[permutation],
                                        int(np.flatnonzero(permutation == 4)[0]), family)
    np.testing.assert_allclose(relabeled, model[np.ix_(permutation, permutation)], atol=1e-10)


def test_runner_gate_does_not_read_moments_or_raw_data():
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    run = subprocess.run([sys.executable, str(root / 'scripts/data/run_indoor_spatial_geometry_moment_audit.py')],
                         cwd=root, text=True, capture_output=True, check=True)
    assert '"reads_parent": false' in run.stdout
    assert '"opens_raw_sources": false' in run.stdout
    assert '"writes_output": false' in run.stdout


@pytest.mark.parametrize('cost_abort', [False, True])
def test_runner_uses_saved_moments_not_raw_campaigns_and_honors_cost(monkeypatch, tmp_path, cost_abort):
    import importlib.util
    from pathlib import Path
    import autorole.data.indoor_spatial_geometry_moment_audit as audit
    import autorole.data.indoor_spatial_patterns_loader as loader
    directory = Path(__file__).resolve().parents[1] / 'scripts/data'
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location('geometry_runner', directory / 'run_indoor_spatial_geometry_moment_audit.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        monkeypatch.setenv(variable, '1')
    monkeypatch.setattr(loader, 'load_development_campaign', lambda *args: pytest.fail('raw campaign must not open'))
    parent = {'result': {'status': 'TEMPORAL_FULLQ_ATTRIBUTION_DEVELOPMENT_COMPLETE', 'fits': {
        name: {'residual_second_moment': (np.eye(13) * scale).tolist()}
        for name, scale in [('temperature_c', 2.), ('humidity_percent', 3.)]}}}
    monkeypatch.setattr(module, '_load_bound_result', lambda *args: (parent, {}))
    monkeypatch.setattr(module, '_inside_output', lambda *args: tmp_path / 'new.json')
    captured, seen = [], []
    monkeypatch.setattr(module, '_exclusive_json', lambda path, payload: captured.append(payload))
    def calculate(moment, positions, **kwargs):
        assert kwargs == {'reports': 3, 'wrong_coordinate_seed': 2026090801}
        seen.append(np.asarray(moment))
        return {'mocked_audit': True}
    monkeypatch.setattr(audit, 'run_geometry_moment_audit', calculate)
    clock = iter([0., 0., 100. if cost_abort else 1., 101. if cost_abort else 2.])
    monkeypatch.setattr(module.time, 'perf_counter', lambda: next(clock))
    assert module.main(['--actual']) == 0
    assert len(seen) == (1 if cost_abort else 3)
    assert captured[0]['result']['raw_sources_opened'] is False
    assert captured[0]['result']['held_opened'] is False
    assert bool(captured[0]['result']['channels']) is (not cost_abort)
    if not cost_abort:
        np.testing.assert_array_equal(seen[1], np.eye(13) * 2)
        np.testing.assert_array_equal(seen[2], np.eye(13) * 3)
