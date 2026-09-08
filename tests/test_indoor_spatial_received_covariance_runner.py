import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from autorole.data.indoor_spatial_received_covariance_experiment import _fullbank_shared_loss, _q_stats


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / 'scripts/data/run_indoor_spatial_received_covariance.py'


def _runner_module():
    spec = importlib.util.spec_from_file_location('received_covariance_runner', RUNNER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_no_source_gate_returns_without_writing_or_loading_campaign():
    completed = subprocess.run([sys.executable, str(RUNNER)], cwd=ROOT, text=True,
                               capture_output=True, check=True)
    assert '"opens_source": false' in completed.stdout
    assert '"writes_output": false' in completed.stdout


def test_invalid_fixed_gamma_is_rejected_before_source_access():
    module = _runner_module()
    config, *_ = module._load_config()
    config['gamma'] = .1
    with pytest.raises(ValueError, match='fixed source/method'):
        module._validate_config(config)


def test_latent_feedback_no_source_gate_and_fixed_bounds():
    completed = subprocess.run([sys.executable, str(RUNNER), '--latent-feedback'], cwd=ROOT,
                               text=True, capture_output=True, check=True)
    assert '"opens_source": false' in completed.stdout
    module = _runner_module()
    config, *_ = module._load_config(module.LATENT_CONFIG)
    flags = dict(pair_observation=True, roster_validation=True, structured=True, latent=True)
    module._validate_config(config, **flags)
    for key, value in [('reporter_copies', ['output_only']), ('schedules', ['adjacent_balanced_13']),
                       ('roster_seeds', [2026090801]), ('gamma', 0), ('held_opened', True),
                       ('modes', ['fixed']), ('maximum_projection_seconds', 181)]:
        with pytest.raises(ValueError, match='fixed source/method'):
            module._validate_config({**config, key: value}, **flags)


def test_innovation_calibration_requires_fixed_instrumentation_and_source_gate():
    module = _runner_module()
    config, *_ = module._load_config(module.CALIBRATION_CONFIG)
    flags = dict(pair_observation=True, roster_validation=True, structured=True, latent=True, calibration=True)
    module._validate_config(config, **flags)
    for key, value in [('innovation_diagnostics', False), ('pilot_steps', 128), ('day_block_steps', 12)]:
        with pytest.raises(ValueError, match='fixed source/method'):
            module._validate_config({**config, key: value}, **flags)
    completed = subprocess.run([sys.executable, str(RUNNER), '--innovation-calibration'], cwd=ROOT,
                               text=True, capture_output=True, check=True)
    assert '"opens_source": false' in completed.stdout
    assert '"writes_output": false' in completed.stdout


def test_noise_moment_gate_does_not_open_sources():
    completed = subprocess.run([sys.executable, str(RUNNER), '--noise-moments'], cwd=ROOT,
                               text=True, capture_output=True, check=True)
    assert '"opens_source": false' in completed.stdout
    assert '"writes_output": false' in completed.stdout


@pytest.mark.parametrize('cost_abort', [False, True])
def test_noise_moment_runner_uses_only_train_half_or_aborts_before_analysis(tmp_path, monkeypatch, cost_abort):
    import autorole.data.indoor_spatial_patterns_loader as loader
    import autorole.data.indoor_spatial_noise_moments as moments
    from autorole.data.indoor_spatial_patterns_reporting import bin_field
    module = _runner_module()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        monkeypatch.setenv(name, '1')
    train = np.sin(np.arange(600)[:, None] / 3 + np.arange(13)[None, :])
    source = np.concatenate([train, np.full_like(train, 100000.)])
    campaign = SimpleNamespace(local_timestamp_us=np.arange(1200) * 10_000_000,
                               temperature_c=source, humidity_percent=source * 2)
    opened = []
    def load(name):
        opened.append(name)
        return campaign
    monkeypatch.setattr(loader, 'load_development_campaign', load)
    monkeypatch.setattr(module, '_inside_output', lambda path: tmp_path / 'result.json')
    monkeypatch.setattr(module, '_load_bound_result', lambda *args: (
        {'result': {'status': 'RECEIVED_INNOVATION_CALIBRATION_DEVELOPMENT_COMPLETE'}}, {}))
    captured = []
    monkeypatch.setattr(module, '_exclusive_json', lambda path, value: captured.append(value))
    if cost_abort:
        clock = iter([0., 0., 100., 100., 200., 201.])
        monkeypatch.setattr(module.time, 'perf_counter', lambda: next(clock))
        def only_pilot(values, **kwargs):
            assert values.shape == (512, 13) and not values.any()
            return {}
        monkeypatch.setattr(moments, 'noise_moment_audit', only_pilot)
    assert module._noise_moments_main(SimpleNamespace(allow_source_check=True, out=None), []) == 0
    result = captured[0]['result']
    assert opened == ['Sample00']
    assert result['raw_split_row'] == 600
    if cost_abort:
        assert not result['native_evaluation_executed']
        assert result['channels'] == {}
    else:
        assert result['native_evaluation_executed']
        assert result['channels']['temperature_c']['30']['audit'] == moments.noise_moment_audit(
            bin_field(train, 30), lags=[1, 2, 3, 6, 12], block_steps=288)


def test_existing_output_refused_without_opening_source(tmp_path, monkeypatch):
    module = _runner_module()
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    existing = tmp_path / 'outputs' / 'received_covariance_runner_existing.json'
    existing.parent.mkdir(parents=True, exist_ok=True)
    existing.write_text('{}')
    with pytest.raises(FileExistsError):
        module._inside_output(existing)
    assert existing.read_text() == '{}'


def test_fullbank_loss_converts_old_channel_coordinates_to_common_coordinates():
    old_values = np.array([[[0., 0.], [0., 0.]], [[1., 2.], [3., 4.]], [[2., 4.], [6., 8.]]])
    old_base = np.array([[[2., 3.], [5., 7.]], [[4., 8.], [9., 12.]]])
    old_scale = np.array([[2., 10.], [3., 7.]])
    shared_scale = np.array([4., 5.])
    actual = _fullbank_shared_loss(old_base, old_values, old_scale, shared_scale)
    expected = (old_base - old_values[1:]) ** 2 * old_scale ** 2 / shared_scale ** 2
    np.testing.assert_allclose(actual, expected)
    assert actual.shape == old_base.shape
    assert actual[0, 0, 0] != actual[0, 0, 1]


def test_q_statistics_keep_per_channel_node_variance_at_nondefault_day_length():
    history = np.zeros((5, 2, 2, 2))
    for step in range(len(history)):
        history[step, :, :, 0] = np.eye(2) * (step + 1)
        history[step, :, :, 1] = np.eye(2) * (10 * (step + 1))
    stats = _q_stats(history, 2)
    assert stats['per_day_process_variance'][0] == [[1.5, 1.5], [15., 15.]]
    assert stats['per_day_process_variance'][2] == [[5., 5.], [50., 50.]]
