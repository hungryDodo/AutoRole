"""Small source-free checks for the post-hoc covariance-risk audit."""
import importlib.util
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel

SCRIPT = Path(__file__).parents[1] / 'scripts/data/audit_epa_aqs_pm25_covariance_risk.py'
SPEC = importlib.util.spec_from_file_location('covariance_risk_audit', SCRIPT)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def model(covariance):
    return GaussianWindowModel(np.array([1., 2., 3.]), covariance, .6, window=4)


def test_exact_risk_identity_under_full_and_independent_worlds():
    full = model(np.array([[2., .8, .3], [.8, 3., .4], [.3, .4, 4.]]))
    diagonal = model(np.diag(np.diag(full.spatial_covariance)))
    for world in ('full_covariance', 'diagonal_covariance'):
        row = audit.risk_row(full, diagonal, 2, 0, world)
        assert row['dominance_pass']
        assert row['wrong_minus_correct_mean_risk'] >= 0
        assert row['wrong_minus_correct_mean_risk'] == pytest.approx(row['weight_identity_mean_gap'])
    two = GaussianWindowModel(np.array([1., 2.]), np.array([[2., .5], [.5, 3.]]), .6, window=4)
    two_diagonal = GaussianWindowModel(two.mean, np.diag(np.diag(two.spatial_covariance)), .6, window=4)
    assert audit.risk_row(two, two_diagonal, 2, 0, 'diagonal_covariance')['dominance_pass']


def test_absolute_latent_risk_matches_one_hour_all_observed_closed_form():
    full = GaussianWindowModel(np.array([1., 2.]), np.array([[2., .5], [.5, 3.]]),
                               .6, window=1, nugget_fraction=.2)
    diagonal = replace(full, spatial_covariance=np.diag(np.diag(full.spatial_covariance)))
    row = audit.risk_row(full, diagonal, 2, 0, 'diagonal_covariance')
    # Independent scalar Gaussian conditioning: Var(X|X+noise) = v*e/(1+e).
    expected = np.mean(np.array([2., 3.]) * .2 / 1.2)
    assert row['diagonal_covariance_mean_node_risk'] == pytest.approx(expected, abs=1e-12)


def test_production_parity_and_readonly_prior_are_preserved():
    full = model(np.array([[2., .8, .3], [.8, 3., .4], [.3, .4, 4.]]))
    assert not full.mean.flags.writeable and not full.spatial_covariance.flags.writeable
    for phase in range(audit._phase_count(3, 2)):
        assert audit._parity(full, 2, phase) <= 1e-10


def test_risk_world_and_temporal_parameters_cannot_silently_change():
    full = model(np.array([[2., .8, .3], [.8, 3., .4], [.3, .4, 4.]]))
    diagonal = replace(full, spatial_covariance=np.diag(np.diag(full.spatial_covariance)))
    for other, world in ((replace(diagonal, rho=.5), 'full_covariance'),
                         (diagonal, 'not_a_declared_world')):
        with pytest.raises(ValueError, match='matched priors'):
            audit.risk_row(full, other, 2, 0, world)


def test_phase_masks_cover_actual_time_shifts_not_arbitrary_node_offsets():
    nodes, budget, hours = 8, 2, 24
    masks = []
    for phase in range(audit._phase_count(nodes, budget)):
        expected = np.zeros((hours, nodes), dtype=bool)
        selected = (budget * (np.arange(hours)[:, None] + phase) + np.arange(budget)) % nodes
        expected[np.arange(hours)[:, None], selected] = True
        actual = audit._mask(hours, nodes, budget, phase)
        np.testing.assert_array_equal(actual, expected)
        masks.append(actual.tobytes())
    assert len(set(masks)) == 4


def test_paid_mask_has_no_hidden_values_and_invalid_shapes_fail():
    mask = audit._mask(4, 3, 2, 0)
    assert np.all(mask.sum(axis=1) == 2)
    assert np.array_equal(np.flatnonzero(mask[-1]), np.array([0, 1]))
    with pytest.raises(ValueError, match='phase'):
        audit._phase_count(3, 4)
    with pytest.raises(ValueError, match='paid mask'):
        audit._mask(4, 3, 2, 3)
    with pytest.raises(ValueError, match='mask'):
        audit._weights(np.eye(2), np.eye(2), .5, 1e-6, np.zeros((0, 2), dtype=bool))


def test_dry_run_never_opens_parent_or_writes(monkeypatch, capsys):
    monkeypatch.setattr(audit, '_parent', lambda: pytest.fail('artifact opened'))
    assert audit.main([]) == 0
    assert json.loads(capsys.readouterr().out)['opens_E1'] is False


def test_artifact_hash_corruption_and_dirty_refusal_fail_closed(monkeypatch, tmp_path):
    artifact = tmp_path / 'e1.json'
    artifact.write_text('{}')
    monkeypatch.setattr(audit, 'E1', artifact)
    with pytest.raises(ValueError, match='hash or size'):
        audit._parent()
    monkeypatch.setattr(audit.runner, '_numerical_dirty', lambda: True)
    monkeypatch.setattr(audit, '_desktop_ready', lambda: pytest.fail('desktop reached'))
    with pytest.raises(RuntimeError, match='commit numerical'):
        audit.main(['--actual'])


def test_actual_failure_is_retained_without_publishing_a_scientific_result(monkeypatch, tmp_path):
    monkeypatch.setattr(audit.runner, '_numerical_dirty', lambda: False)
    monkeypatch.setattr(audit.runner, '_worker_limits', lambda: None)
    monkeypatch.setattr(audit, '_desktop_ready', lambda: None)
    for name in audit.guard.THREADS:
        monkeypatch.setenv(name, '1')
    monkeypatch.setattr(audit.guard, '_state', lambda: {'commit': 'fixture', 'status': ''})
    monkeypatch.setattr(audit.guard, '_output_path', lambda config: tmp_path / Path(config['output_json']).name)
    def fail():
        raise ValueError('injected identity failure')
    monkeypatch.setattr(audit, '_parent', fail)
    with pytest.raises(ValueError, match='injected'):
        audit.main(['--actual'])
    failures = list(tmp_path.glob('*.failed.*.json'))
    assert len(failures) == 1
    assert json.loads(failures[0].read_text())['status'] == 'FAILED_EXECUTION_NOT_SCIENTIFIC_NEGATIVE'
    assert not (tmp_path / Path(audit.OUTPUT).name).exists()
