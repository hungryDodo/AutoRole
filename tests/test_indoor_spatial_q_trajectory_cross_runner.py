import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / 'scripts/data/run_indoor_spatial_received_covariance.py'


def _runner_module():
    spec = importlib.util.spec_from_file_location('received_covariance_runner', RUNNER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_trajectory_cross_source_gate_has_no_source_or_output_access():
    completed = subprocess.run([sys.executable, str(RUNNER), '--trajectory-cross'], cwd=ROOT,
                               text=True, capture_output=True, check=True)
    assert '"opens_source": false' in completed.stdout
    assert '"writes_output": false' in completed.stdout


def test_trajectory_cross_rejects_invalid_cells_and_timecut_before_source_access():
    module = _runner_module()
    config, *_ = module._load_config(module.TRAJECTORY_CROSS_CONFIG)
    config['cross_cells'] = ['diagonal_variance']
    with pytest.raises(ValueError, match='fixed source/method'):
        module._validate_config(config, trajectory_cross=True)
    config, *_ = module._load_config(module.TRAJECTORY_CROSS_CONFIG)
    config['time_cut'] = 'current_Q'
    with pytest.raises(ValueError, match='fixed source/method'):
        module._validate_config(config, trajectory_cross=True)


def test_default_received_covariance_config_and_path_remain_unchanged():
    module = _runner_module()
    config, base_path, *_ = module._load_config()
    assert module.CONFIG.name == 'indoor_spatial_received_covariance.yaml'
    assert config['id'] == 'indoor_spatial_received_covariance_v1'
    assert base_path.name == 'indoor_spatial_covariance_factorial.yaml'


def test_pair_observation_gate_and_mutually_exclusive_modes():
    completed = subprocess.run([sys.executable, str(RUNNER), '--pair-observation'], cwd=ROOT,
                               text=True, capture_output=True, check=True)
    assert '"opens_source": false' in completed.stdout
    assert '"writes_output": false' in completed.stdout
    invalid = subprocess.run([sys.executable, str(RUNNER), '--pair-observation', '--trajectory-cross'],
                             cwd=ROOT, text=True, capture_output=True)
    assert invalid.returncode == 2


@pytest.mark.parametrize('field,value', [('cycle_steps', 13), ('node_count', 12),
    ('schedules', ['pair_balanced_13']), ('truncation', 'quality_selected_end'), ('gamma', .1)])
def test_pair_observation_rejects_protocol_changes_before_source(field, value):
    module = _runner_module()
    config, *_ = module._load_config(module.PAIR_OBSERVATION_CONFIG)
    module._validate_config(config, pair_observation=True)
    config[field] = value
    with pytest.raises(ValueError, match='fixed source/method'):
        module._validate_config(config, pair_observation=True)


def test_roster_validation_is_gated_and_rejects_unplanned_seeds():
    completed = subprocess.run([sys.executable, str(RUNNER), '--pair-roster-validation'],
                               cwd=ROOT, text=True, capture_output=True, check=True)
    assert '"opens_source": false' in completed.stdout
    assert '"writes_output": false' in completed.stdout
    module = _runner_module()
    config, *_ = module._load_config(module.PAIR_ROSTER_CONFIG)
    module._validate_config(config, pair_observation=True, roster_validation=True)
    config['roster_seeds'] = [1]
    with pytest.raises(ValueError, match='fixed source/method'):
        module._validate_config(config, pair_observation=True, roster_validation=True)


def test_structured_correlation_is_gated_and_rejects_different_methods():
    completed = subprocess.run([sys.executable, str(RUNNER), '--structured-correlation'],
                               cwd=ROOT, text=True, capture_output=True, check=True)
    assert '"opens_source": false' in completed.stdout
    assert '"writes_output": false' in completed.stdout
    module = _runner_module()
    for field, value in [('correlation_structure', 'rank_tuned'), ('gamma', .1),
                         ('modes', ['exchangeable']), ('roster_seeds', [1])]:
        config, *_ = module._load_config(module.STRUCTURED_CONFIG)
        module._validate_config(config, pair_observation=True, roster_validation=True, structured=True)
        config[field] = value
        with pytest.raises(ValueError, match='fixed source/method'):
            module._validate_config(config, pair_observation=True, roster_validation=True, structured=True)
    invalid = subprocess.run([sys.executable, str(RUNNER), '--structured-correlation', '--pair-roster-validation'],
                             cwd=ROOT, text=True, capture_output=True)
    assert invalid.returncode == 2
