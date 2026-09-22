"""Native-window attribution must reconstruct the frozen production cut exactly."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_partial_history import replay_window_policy
from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel, WindowPosterior

path = Path(__file__).resolve().parents[1] / 'scripts/data/audit_epa_aqs_pm25_native_windows.py'
spec = importlib.util.spec_from_file_location('native_window_audit', path)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


@pytest.fixture
def replay():
    model = GaussianWindowModel(np.arange(6) + 10., np.eye(6) * 4, .9)
    raw = 14 + np.sin(np.arange(72)[:, None] / 8 + np.arange(6)[None, :]) * 5
    raw[23:25, 2] = np.nan
    return model, raw


@pytest.mark.parametrize('policy', ['threshold_brier', 'public_periodic'])
def test_reconstruction_matches_production_and_retains_failed_attempts(replay, policy):
    model, raw = replay
    run = replay_window_policy(raw, model, policy=policy)
    row = {'policy': policy, 'attempted_node_bitmasks':
           (run.attempted * (1 << np.arange(6))).sum(axis=1).tolist(),
           'field_scores': run.field_scores.tolist()}
    for hour in (24, 37, 71):
        result = audit.inspect_window(model, raw, row, hour)
        assert result['saved_score_absolute_error'] < 1e-12
        assert result['saved_action_reproduced']
        assert len(result['nodes']) == 6
    masked = raw.copy()
    masked[~run.attempted] = -999.
    # Hidden values may change evaluator residuals, not the paid-view action/score.
    a, b = (audit.inspect_window(model, values, row, 37) for values in (raw, masked))
    assert a['risk_selected_given_history'] == b['risk_selected_given_history']
    assert a['saved_score_absolute_error'] == b['saved_score_absolute_error']


def test_future_and_unselected_cells_do_not_enter_reconstructed_view(replay):
    model, raw = replay
    run = replay_window_policy(raw, model, policy='public_periodic')
    original = audit.paid_view(raw, run.attempted, 24)
    changed = raw.copy()
    changed[~run.attempted] = 1e6
    changed[24:] = 1e6
    altered = audit.paid_view(changed, run.attempted, 24)
    np.testing.assert_array_equal(original.values, altered.values)
    assert original.attempted[23, 2] and np.isnan(original.values[23, 2])


def test_score_and_action_mismatch_fail_closed(replay):
    model, raw = replay
    run = replay_window_policy(raw, model, policy='threshold_brier')
    row = {'policy': 'threshold_brier', 'attempted_node_bitmasks':
           (run.attempted * (1 << np.arange(6))).sum(axis=1).tolist(),
           'field_scores': run.field_scores.tolist()}
    row['field_scores'][37] += .1
    with pytest.raises(ValueError, match='score'):
        audit.inspect_window(model, raw, row, 37)
    row['field_scores'][37] -= .1
    row['attempted_node_bitmasks'][37] = 63
    with pytest.raises(ValueError, match='budget'):
        audit.inspect_window(model, raw, row, 37)
    original = int((run.attempted[37] * (1 << np.arange(6))).sum())
    row['attempted_node_bitmasks'][37] = 15 if original != 15 else 60
    with pytest.raises(ValueError, match='action'):
        audit.inspect_window(model, raw, row, 37)


def test_joint_node_reversal_preserves_non_tied_physical_choice():
    model = GaussianWindowModel(np.full(6, 15.), np.diag(np.arange(1, 7)), .9)
    covariance = np.block([[np.eye(6), np.diag(np.arange(1, 7) / 10)],
                           [np.diag(np.arange(1, 7) / 10), np.eye(6)]])
    prior = WindowPosterior(np.full(12, 15.), covariance)
    result = audit.utility_review(model, prior)
    assert not result['risk_order_sensitive']
    assert result['risk_selected_given_history'] == [2, 3, 4, 5]
    far = WindowPosterior(np.full(12, -100.), covariance)
    result = audit.utility_review(model, far)
    assert result['risk_order_sensitive']
    assert result['risk_selected_given_history'] == [0, 1, 2, 3]
    assert result['reverse_order_physical_selection'] == [2, 3, 4, 5]
    assert all(step['utility_range'] == 0 for step in result['greedy_steps'])


def test_default_command_never_opens_native_sources(monkeypatch, capsys):
    monkeypatch.setattr(audit, '_native', lambda *args: pytest.fail('native access in dry run'))
    assert audit.main([]) == 0
    assert '"opens_native": false' in capsys.readouterr().out


def test_desktop_pressure_defers_launch(monkeypatch):
    monkeypatch.setattr(audit.guard, '_machine_ready', lambda: None)
    original = Path.read_text
    def read(path, *args, **kwargs):
        if str(path) == '/proc/pressure/memory':
            return 'some avg10=1.00 avg60=0.10 avg300=0.01 total=100\n'
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_text', read)
    with pytest.raises(RuntimeError, match='desktop memory pressure'):
        audit._desktop_ready()
