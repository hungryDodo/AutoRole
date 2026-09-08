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


@pytest.mark.parametrize('flag', ['--noise-moments', '--temporal-spectrum', '--shared-temporal-pilot',
                                '--received-temporal-state', '--temporal-fullq-attribution'])
def test_noise_moment_gate_does_not_open_sources(flag):
    completed = subprocess.run([sys.executable, str(RUNNER), flag], cwd=ROOT,
                               text=True, capture_output=True, check=True)
    assert '"opens_source": false' in completed.stdout
    assert '"writes_output": false' in completed.stdout


def test_fullq_runner_routes_bound_parent_and_only_consumed_sources(tmp_path, monkeypatch):
    import autorole.data.indoor_spatial_patterns_loader as loader
    import autorole.data.indoor_spatial_received_temporal_experiment as experiment
    module = _runner_module()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        monkeypatch.setenv(name, '1')
    opened, bound, captured = [], [], []
    values = np.zeros((60, 13))
    campaign = SimpleNamespace(local_timestamp_us=np.arange(60) * 10_000_000,
                               positions_m=np.column_stack((np.arange(13), np.zeros(13))),
                               temperature_c=values, humidity_percent=values)
    def load(name):
        opened.append(name)
        return campaign
    def parent(config, prefix):
        bound.append(prefix)
        return {'marker': prefix, 'result': {'status': 'COVARIANCE_FACTORIAL_DEVELOPMENT_COMPLETE'}}, {}
    def run(*args, **kwargs):
        assert args[7]['temporal_fullq_attribution'] is True
        assert args[7]['models'][-1] == 'ar2_full_q'
        assert kwargs['temporal_state_parent']['marker'] == 'temporal_state_parent'
        assert kwargs['latent_parent']['marker'] == 'latent_parent'
        return {'status': 'TEMPORAL_FULLQ_ATTRIBUTION_DEVELOPMENT_COMPLETE'}
    monkeypatch.setattr(loader, 'load_development_campaign', load)
    monkeypatch.setattr(module, '_load_bound_result', parent)
    monkeypatch.setattr(module, '_inside_output', lambda path: tmp_path / 'fullq.json')
    monkeypatch.setattr(module, '_exclusive_json', lambda path, value: captured.append(value))
    monkeypatch.setattr(experiment, 'run_received_temporal_state', run)
    assert module.main(['--temporal-fullq-attribution', '--allow-source-check']) == 0
    assert opened == ['Sample00', 'Sample01']
    assert bound[-1] == 'temporal_state_parent'
    assert captured[0]['id'] == 'indoor_spatial_temporal_fullq_attribution_v1'
    assert captured[0]['provenance']['source']['campaigns'] == opened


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


@pytest.mark.parametrize('cost_abort', [False, True])
def test_spectrum_runner_keeps_train_split_and_pilot_boundary(tmp_path, monkeypatch, cost_abort):
    import autorole.data.indoor_spatial_patterns_loader as loader
    import autorole.data.indoor_spatial_temporal_spectrum as spectrum
    from autorole.data.indoor_spatial_patterns_reporting import bin_field
    module = _runner_module()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        monkeypatch.setenv(name, '1')
    train = np.sin(np.arange(18000)[:, None] / 30 + np.arange(13)[None, :])
    source = np.concatenate([train, np.full_like(train, 100000.)])
    campaign = SimpleNamespace(local_timestamp_us=np.arange(36000) * 10_000_000,
                               temperature_c=source, humidity_percent=source * 2)
    opened, captured, analyzed = [], [], []
    def load(name):
        opened.append(name)
        return campaign
    monkeypatch.setattr(loader, 'load_development_campaign', load)
    monkeypatch.setattr(module, '_inside_output', lambda path: tmp_path / 'spectrum.json')
    monkeypatch.setattr(module, '_load_bound_result', lambda *args: (
        {'result': {'status': 'TRAIN_NOISE_MOMENTS_DEVELOPMENT_COMPLETE'}}, {}))
    monkeypatch.setattr(module, '_exclusive_json', lambda path, value: captured.append(value))
    def audit(values, *, period_seconds, block_seconds, period_range_seconds):
        assert block_seconds == 86400 and list(period_range_seconds) == [600, 7200]
        if len(analyzed) < 4:
            assert len(values) == 2 * block_seconds // period_seconds
            assert np.max(np.abs(values)) <= 1
        else:
            channel = 1 if len(analyzed) < 6 else 2
            np.testing.assert_array_equal(values, bin_field(train * channel, period_seconds // 10))
        analyzed.append((values.shape, period_seconds))
        return {'rows': len(values)}
    monkeypatch.setattr(spectrum, 'temporal_spectrum_audit', audit)
    if cost_abort:
        clock = iter([0., 0., 100., 100., 200., 201.])
        monkeypatch.setattr(module.time, 'perf_counter', lambda: next(clock))
    assert module._noise_moments_main(SimpleNamespace(allow_source_check=True, out=None), [], temporal=True) == 0
    result = captured[0]['result']
    assert opened == ['Sample00'] and result['raw_split_row'] == 18000
    assert result['native_evaluation_executed'] is (not cost_abort)
    assert len(analyzed) == (4 if cost_abort else 8)
    assert bool(result['channels']) is (not cost_abort)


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


@pytest.mark.parametrize('cost_abort', [False, True])
def test_shared_temporal_raw_inner_split_and_cost_abort(tmp_path, monkeypatch, cost_abort):
    import autorole.data.indoor_spatial_patterns_loader as loader
    import autorole.data.indoor_spatial_shared_temporal as temporal
    from autorole.data.indoor_spatial_patterns_reporting import bin_field
    module = _runner_module()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        monkeypatch.setenv(name, '1')
    raw = np.sin(np.arange(3803)[:, None] / 30 + np.arange(13)[None, :])
    outer, inner = 1901, 1267
    raw[outer:] = 100000.
    campaign = SimpleNamespace(local_timestamp_us=np.arange(3803) * 10_000_000,
                               temperature_c=raw, humidity_percent=raw * 2)
    opened, captured, calls = [], [], []
    def load(name):
        opened.append(name)
        return campaign
    def audit(train, evaluation, **options):
        assert options == {'horizons': [1, 2, 3, 4, 6, 8], 'primary_horizons': [2, 3, 4, 6], 'day_steps': 288}
        if len(calls) < 2:
            assert train.shape == evaluation.shape == (512, 13)
            assert np.max(np.abs(train)) <= 1 and np.max(np.abs(evaluation)) <= 1
        else:
            scale = len(calls) - 1
            np.testing.assert_array_equal(train, bin_field((raw * scale)[:inner], 30))
            np.testing.assert_array_equal(evaluation, bin_field((raw * scale)[inner:outer], 30))
        calls.append((len(train), len(evaluation)))
        return {'fit_rows': len(train), 'evaluation_rows': len(evaluation)}
    monkeypatch.setattr(loader, 'load_development_campaign', load)
    monkeypatch.setattr(temporal, 'run_shared_temporal_pilot', audit)
    monkeypatch.setattr(module, '_inside_output', lambda path: tmp_path / 'pilot.json')
    monkeypatch.setattr(module, '_load_bound_result', lambda *args: (
        {'result': {'status': 'TRAIN_TEMPORAL_SPECTRUM_DEVELOPMENT_COMPLETE'}}, {}))
    monkeypatch.setattr(module, '_exclusive_json', lambda path, value: captured.append(value))
    if cost_abort:
        clock = iter([0., 0., 10000., 10001.])
        monkeypatch.setattr(module.time, 'perf_counter', lambda: next(clock))
    assert module._shared_temporal_main(SimpleNamespace(allow_source_check=True, out=None), []) == 0
    result = captured[0]['result']
    assert opened == ['Sample00']
    assert result['raw_outer_split_row'] == outer and result['raw_inner_split_row'] == inner
    assert result['train_tail_dropped_raw_rows'] == 7
    assert result['evaluation_tail_dropped_raw_rows'] == 4
    assert result['native_evaluation_executed'] is (not cost_abort)
    assert len(calls) == (2 if cost_abort else 4)


@pytest.mark.parametrize('key,value', [('horizons', [1, 2]), ('held_opened', True),
                                    ('campaigns', ['Sample01']), ('models', ['rw', 'shared_ar2'])])
def test_shared_temporal_changed_design_rejected_before_source(tmp_path, monkeypatch, key, value):
    import yaml
    module = _runner_module()
    config = yaml.safe_load(module.SHARED_TEMPORAL_CONFIG.read_text())
    config[key] = value
    path = tmp_path / 'changed.yaml'
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(module, 'SHARED_TEMPORAL_CONFIG', path)
    with pytest.raises(ValueError, match='fixed source/method'):
        module._shared_temporal_main(SimpleNamespace(allow_source_check=False, out=None), [])


def test_q_statistics_keep_per_channel_node_variance_at_nondefault_day_length():
    history = np.zeros((5, 2, 2, 2))
    for step in range(len(history)):
        history[step, :, :, 0] = np.eye(2) * (step + 1)
        history[step, :, :, 1] = np.eye(2) * (10 * (step + 1))
    stats = _q_stats(history, 2)
    assert stats['per_day_process_variance'][0] == [[1.5, 1.5], [15., 15.]]
    assert stats['per_day_process_variance'][2] == [[5., 5.], [50., 50.]]
