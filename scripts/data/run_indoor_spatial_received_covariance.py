#!/usr/bin/env python3
"""Run the bounded received-only covariance development replay."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/tasks/indoor_spatial_received_covariance.yaml'
TRAJECTORY_CROSS_CONFIG = ROOT / 'configs/tasks/indoor_spatial_q_trajectory_cross.yaml'
PAIR_OBSERVATION_CONFIG = ROOT / 'configs/tasks/indoor_spatial_pair_observation.yaml'
PAIR_ROSTER_CONFIG = ROOT / 'configs/tasks/indoor_spatial_pair_roster_validation.yaml'
STRUCTURED_CONFIG = ROOT / 'configs/tasks/indoor_spatial_structured_correlation.yaml'
LATENT_CONFIG = ROOT / 'configs/tasks/indoor_spatial_latent_feedback.yaml'
CALIBRATION_CONFIG = ROOT / 'configs/tasks/indoor_spatial_received_innovation_calibration.yaml'
NOISE_CONFIG = ROOT / 'configs/tasks/indoor_spatial_noise_moments.yaml'
SPECTRUM_CONFIG = ROOT / 'configs/tasks/indoor_spatial_temporal_spectrum.yaml'
SHARED_TEMPORAL_CONFIG = ROOT / 'configs/tasks/indoor_spatial_shared_temporal_pilot.yaml'
RECEIVED_TEMPORAL_CONFIG = ROOT / 'configs/tasks/indoor_spatial_received_temporal_state.yaml'
TEMPORAL_FULLQ_CONFIG = ROOT / 'configs/tasks/indoor_spatial_temporal_fullq_attribution.yaml'


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inside_output(path: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(ROOT / 'outputs')
    except ValueError as exc:
        raise ValueError('output must be within outputs') from exc
    if resolved.exists() or resolved.is_symlink():
        raise FileExistsError('output must not already exist')
    return resolved


def _exclusive_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def _load_config(config_path: Path = CONFIG):
    import yaml
    overlay_bytes = config_path.read_bytes()
    overlay = yaml.safe_load(overlay_bytes)
    base_path = (ROOT / overlay['base_config']).resolve()
    base_bytes = base_path.read_bytes()
    config = {**yaml.safe_load(base_bytes), **overlay}
    return config, base_path, base_bytes, overlay_bytes


def _validate_config(config: dict, *, trajectory_cross: bool = False, pair_observation: bool = False,
                     roster_validation: bool = False, structured: bool = False, latent: bool = False,
                     calibration: bool = False) -> None:
    if (config['campaigns'] != ['Sample00', 'Sample01'] or config['held_opened'] is not False
            or config['channels'] != ['temperature_c', 'humidity_percent']
            or config['reports_per_step'] != 3
            or config['gamma'] != 1 / 288
            or config['modes'] != ['fixed', 'variance_only', 'full'] + (['exchangeable'] if structured else [])
            or (structured and config.get('correlation_structure') != 'exchangeable')
            or config['maximum_projection_seconds'] != 180
            or config['initialization'] != 'common_portable_random_walk_P0_Q_R_outertrain_only_identical_all_modes'
            or (trajectory_cross and config.get('cross_cells') != [
                'diagonal_variance__correlation_variance', 'diagonal_variance__correlation_full',
                'diagonal_full__correlation_variance', 'diagonal_full__correlation_full'])
            or (trajectory_cross and config.get('time_cut') != 'Q_t_minus_1')
            or (latent and config.get('reporter_copies') != ['state_and_output', 'output_only'])
            or (calibration and (config.get('innovation_diagnostics') is not True
                or config.get('pilot_steps') != 512 or config.get('day_block_steps') != 288))
            or (pair_observation and (config.get('schedules') !=
                (['pair_balanced_13'] if latent else ['pair_balanced_13', 'adjacent_balanced_13'])
                or config.get('cycle_steps') != 26 or config.get('node_count') != 13
                or config.get('truncation') != 'bootstrap_plus_whole26step_cycles_only_terminal_remainder'))
            or (roster_validation and config.get('roster_seeds') != [2026090801, 2026090802])):
        raise ValueError('received covariance fixed source/method bounds differ')
    json.dumps(config, allow_nan=False)
    if _sha(ROOT / config['source_boundary']) != config['source_boundary_sha256']:
        raise ValueError('source boundary identity changed')


def _load_bound_result(config: dict, prefix: str) -> tuple[dict, dict]:
    raw_path = ROOT / config[f'{prefix}_result']
    raw = raw_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != config[f'{prefix}_result_sha256']:
        raise ValueError(f'{prefix} result identity changed')
    result = json.loads(raw)
    config_path = ROOT / config[f'{prefix}_config']
    if _sha(config_path) != result['provenance']['config_sha256']:
        raise ValueError(f'{prefix} provenance configuration changed')
    return result, {'result': str(raw_path.relative_to(ROOT)), 'result_sha256': _sha(raw_path),
                    'config': str(config_path.relative_to(ROOT)), 'config_sha256': _sha(config_path)}


def _noise_moments_main(args, argv, *, temporal=False):
    """Audit training moments or spectra at two resolutions; never fit a predictor."""
    import yaml
    config_path = SPECTRUM_CONFIG if temporal else NOISE_CONFIG
    content = config_path.read_bytes()
    config = yaml.safe_load(content)
    fixed = {'campaigns': ['Sample00'], 'channels': ['temperature_c', 'humidity_percent'],
             'held_opened': False, 'bin_widths': [1, 30], 'native_period_seconds': 10,
             'node_count': 13, 'block_seconds': 86400, 'maximum_projection_seconds': 60,
             'raw_split': 'first_floor_half_before_binning'}
    fixed.update({'period_range_seconds': [600, 7200], 'pilot_blocks': 2} if temporal else
                 {'lags': [1, 2, 3, 6, 12], 'pilot_steps': 512})
    if any(config.get(key) != value for key, value in fixed.items()):
        raise ValueError('noise audit fixed source/method bounds differ')
    if _sha(ROOT / config['source_boundary']) != config['source_boundary_sha256']:
        raise ValueError('noise audit source boundary changed')
    if not args.allow_source_check:
        print(json.dumps({'ready': True, 'opens_source': False, 'writes_output': False, 'held_opened': False}))
        return 0
    if any(os.environ.get(name) != '1' for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')):
        raise ValueError('noise audit requires single numerical threads')
    output = _inside_output(ROOT / (args.out or config['output_json']))
    parent, bound = _load_bound_result(config, 'noise_parent' if temporal else 'calibration_parent')
    parent_status = ('TRAIN_NOISE_MOMENTS_DEVELOPMENT_COMPLETE' if temporal else
                     'RECEIVED_INNOVATION_CALIBRATION_DEVELOPMENT_COMPLETE')
    if parent['result']['status'] != parent_status:
        raise ValueError('training audit parent is incomplete')
    launch_head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    launch_status = subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True)
    started = time.perf_counter()
    import numpy as np
    from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
    from autorole.data.indoor_spatial_patterns_reporting import bin_field
    from autorole.data.indoor_spatial_noise_moments import noise_moment_audit
    if temporal:
        from autorole.data.indoor_spatial_temporal_spectrum import temporal_spectrum_audit

    def audit(values, width):
        if temporal:
            return temporal_spectrum_audit(values, period_seconds=10 * width,
                block_seconds=config['block_seconds'], period_range_seconds=config['period_range_seconds'])
        return noise_moment_audit(values, lags=config['lags'],
                                 block_steps=config['block_seconds'] // (10 * width))

    campaign = load_development_campaign('Sample00')
    if not np.all(np.diff(campaign.local_timestamp_us) == 10_000_000):
        raise ValueError('noise audit cadence differs')
    split = len(campaign.local_timestamp_us) // 2
    projected, pilots = 0., {}
    for width in config['bin_widths']:
        pilot_steps = (config['pilot_blocks'] * config['block_seconds'] // (10 * width)
                       if temporal else config['pilot_steps'])
        pilot = (np.sin(np.arange(pilot_steps)[:, None] * (10 * width) * 2 * np.pi / 1800
                        + np.arange(config['node_count'])[None, :] / config['node_count']) if temporal
                 else np.zeros((pilot_steps, config['node_count'])))
        stamp = time.perf_counter()
        for _ in config['channels']:
            audit(pilot, width)
        elapsed = time.perf_counter() - stamp
        projected += elapsed * (split // width) / pilot_steps
        pilots[str(width)] = elapsed
    status_prefix = 'TRAIN_TEMPORAL_SPECTRUM' if temporal else 'TRAIN_NOISE_MOMENTS'
    result = {'status': status_prefix + '_PILOT_COST_EXCEEDED', 'projected_seconds': projected,
              'pilot_seconds': pilots, 'held_opened': False, 'raw_split_row': split,
              'native_evaluation_executed': False, 'channels': {}}
    if projected <= config['maximum_projection_seconds']:
        result.update(status=status_prefix + '_DEVELOPMENT_COMPLETE', native_evaluation_executed=True)
        for name in config['channels']:
            train = getattr(campaign, name)[:split]
            if train.shape[1] != 13:
                raise ValueError('noise audit node roster differs')
            result['channels'][name] = {str(width): {
                'period_seconds': 10 * width, 'raw_train_tail_dropped': split % width,
                'audit': audit(bin_field(train, width), width)} for width in config['bin_widths']}
    if config_path.read_bytes() != content:
        raise RuntimeError('noise audit configuration changed during run')
    payload = {'schema': config['schema'], 'id': config['id'], 'config': config, 'result': result,
               'created_at': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': time.perf_counter() - started,
               'provenance': {'commit': launch_head, 'git_status_at_launch': launch_status,
                   'config_sha256': hashlib.sha256(content).hexdigest(), 'config': str(config_path.relative_to(ROOT)),
                   'parent': bound, 'numerical_threads': 1, 'numpy_version': np.__version__,
                   'command': list(sys.argv if argv is None else [sys.argv[0], *argv]),
                   'analysis_boundary': 'Sample00_first_raw_half_only;no_held_or_replication_analysis'}}
    json.dumps(payload, allow_nan=False)
    _exclusive_json(output, payload)
    print(json.dumps({'output': str(output), 'decision': result['status'], 'elapsed_seconds': payload['elapsed_seconds']}))
    return 0


def _shared_temporal_main(args, argv):
    """Fit only inside consumed outer training; evaluate recursive predictions."""
    import yaml
    config_path = SHARED_TEMPORAL_CONFIG
    content = config_path.read_bytes()
    config = yaml.safe_load(content)
    fixed = {'campaigns': ['Sample00'], 'channels': ['temperature_c', 'humidity_percent'],
             'held_opened': False, 'rows_per_bin': 30, 'native_period_seconds': 10,
             'node_count': 13, 'horizons': [1, 2, 3, 4, 6, 8], 'primary_horizons': [2, 3, 4, 6],
             'day_steps': 288, 'pilot_steps': 512, 'maximum_projection_seconds': 60,
             'models': ['rw', 'shared_ar1', 'shared_ar2', 'node_ar2'],
             'raw_split': 'outer_first_floor_half;inner_first_floor_two_thirds;split_before_each_binning'}
    if any(config.get(key) != value for key, value in fixed.items()):
        raise ValueError('shared temporal fixed source/method bounds differ')
    if _sha(ROOT / config['source_boundary']) != config['source_boundary_sha256']:
        raise ValueError('shared temporal source boundary changed')
    if not args.allow_source_check:
        print(json.dumps({'ready': True, 'opens_source': False, 'writes_output': False, 'held_opened': False}))
        return 0
    if any(os.environ.get(name) != '1' for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')):
        raise ValueError('shared temporal requires single numerical threads')
    output = _inside_output(ROOT / (args.out or config['output_json']))
    parent, bound = _load_bound_result(config, 'spectrum_parent')
    if parent['result']['status'] != 'TRAIN_TEMPORAL_SPECTRUM_DEVELOPMENT_COMPLETE':
        raise ValueError('shared temporal spectrum parent is incomplete')
    launch_head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    launch_status = subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True)
    started = time.perf_counter()
    import numpy as np
    from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
    from autorole.data.indoor_spatial_patterns_reporting import bin_field
    from autorole.data.indoor_spatial_shared_temporal import run_shared_temporal_pilot
    campaign = load_development_campaign('Sample00')
    if not np.all(np.diff(campaign.local_timestamp_us) == 10_000_000):
        raise ValueError('shared temporal cadence differs')
    outer = len(campaign.local_timestamp_us) // 2
    inner = 2 * outer // 3
    options = {key: config[key] for key in ('horizons', 'primary_horizons', 'day_steps')}
    steps = config['pilot_steps']
    pilot = np.sin(np.arange(2 * steps)[:, None] / 3 + np.arange(config['node_count'])[None, :])
    stamp = time.perf_counter()
    for _ in config['channels']:
        run_shared_temporal_pilot(pilot[:steps], pilot[steps:], **options)
    pilot_seconds = time.perf_counter() - stamp
    projected = pilot_seconds * (outer // config['rows_per_bin']) / (2 * steps)
    result = {'status': 'SHARED_TEMPORAL_PILOT_COST_EXCEEDED', 'projected_seconds': projected,
              'pilot_seconds': pilot_seconds, 'held_opened': False, 'raw_outer_split_row': outer,
              'raw_inner_split_row': inner, 'train_tail_dropped_raw_rows': inner % 30,
              'evaluation_tail_dropped_raw_rows': (outer - inner) % 30,
              'native_evaluation_executed': False, 'channels': {}}
    if projected <= config['maximum_projection_seconds']:
        for name in config['channels']:
            raw = getattr(campaign, name)
            if raw.shape != (len(campaign.local_timestamp_us), config['node_count']):
                raise ValueError('shared temporal source shape differs')
            result['channels'][name] = run_shared_temporal_pilot(
                bin_field(raw[:inner], 30), bin_field(raw[inner:outer], 30), **options)
        result.update(status='SHARED_TEMPORAL_PILOT_DEVELOPMENT_COMPLETE', native_evaluation_executed=True)
    if config_path.read_bytes() != content:
        raise RuntimeError('shared temporal configuration changed during run')
    payload = {'schema': config['schema'], 'id': config['id'], 'config': config, 'result': result,
               'created_at': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': time.perf_counter() - started,
               'provenance': {'commit': launch_head, 'git_status_at_launch': launch_status,
                   'config_sha256': hashlib.sha256(content).hexdigest(), 'config': str(config_path.relative_to(ROOT)),
                   'parent': bound, 'numerical_threads': 1, 'numpy_version': np.__version__,
                   'command': list(sys.argv if argv is None else [sys.argv[0], *argv]),
                   'analysis_boundary': 'Sample00_first_raw_half_only;inner_raw_split_before_binning;reused_training_exploratory'}}
    json.dumps(payload, allow_nan=False)
    _exclusive_json(output, payload)
    print(json.dumps({'output': str(output), 'decision': result['status'], 'elapsed_seconds': payload['elapsed_seconds']}))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-source-check', action='store_true',
                        help='explicitly allow access to the two consumed development campaigns')
    parser.add_argument('--out', help='new output path within outputs (default: configured path)')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--trajectory-cross', action='store_true',
                        help='run the predeclared Q diagonal/correlation trajectory attribution')
    mode.add_argument('--pair-observation', action='store_true',
                      help='compare pair-balanced and node-balanced reporting with frozen estimators')
    mode.add_argument('--pair-roster-validation', action='store_true',
                      help='test the two predeclared schedule-roster assignments without changing data/models')
    mode.add_argument('--structured-correlation', action='store_true',
                      help='test an exchangeable received-only correlation update against frozen roster controls')
    mode.add_argument('--latent-feedback', action='store_true',
                      help='compare posterior recurrence versus reporter-overwritten state on retained rosters')
    mode.add_argument('--innovation-calibration', action='store_true',
                      help='observe received residual calibration while exactly replaying the latent-feedback parent')
    mode.add_argument('--noise-moments', action='store_true',
                      help='audit training-only increment moments at native and averaged resolutions')
    mode.add_argument('--temporal-spectrum', action='store_true',
                      help='audit training-only daily spectra and cross-node phase at both resolutions')
    mode.add_argument('--shared-temporal-pilot', action='store_true',
                      help='test shared increment AR2 in chronological inner-training predictions')
    mode.add_argument('--received-temporal-state', action='store_true',
                      help='compare augmented received-only AR2 at original and train-refitted Q')
    mode.add_argument('--temporal-fullq-attribution', action='store_true',
                      help='replace only AR2 process Q by the retained train empirical residual moment')
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT / 'src'))
    if args.noise_moments:
        return _noise_moments_main(args, argv)
    if args.temporal_spectrum:
        return _noise_moments_main(args, argv, temporal=True)
    if args.shared_temporal_pilot:
        return _shared_temporal_main(args, argv)
    temporal_mode = args.received_temporal_state or args.temporal_fullq_attribution
    latent_mode = args.latent_feedback or args.innovation_calibration
    roster_mode = args.pair_roster_validation or args.structured_correlation or latent_mode
    pair_mode = args.pair_observation or roster_mode
    selected_config = (TEMPORAL_FULLQ_CONFIG if args.temporal_fullq_attribution else
                       RECEIVED_TEMPORAL_CONFIG if args.received_temporal_state else
                       CALIBRATION_CONFIG if args.innovation_calibration else
                       LATENT_CONFIG if args.latent_feedback else
                       STRUCTURED_CONFIG if args.structured_correlation else
                       PAIR_ROSTER_CONFIG if args.pair_roster_validation else
                       PAIR_OBSERVATION_CONFIG if args.pair_observation else
                       TRAJECTORY_CROSS_CONFIG if args.trajectory_cross else CONFIG)
    config, base_path, base_bytes, overlay_bytes = _load_config(selected_config)
    if temporal_mode:
        from autorole.data.indoor_spatial_received_temporal_experiment import require_design
        require_design(config)
        if _sha(ROOT / config['source_boundary']) != config['source_boundary_sha256']:
            raise ValueError('received temporal source boundary changed')
    else:
        _validate_config(config, trajectory_cross=args.trajectory_cross, pair_observation=pair_mode,
                         roster_validation=roster_mode, structured=args.structured_correlation or latent_mode,
                         latent=latent_mode, calibration=args.innovation_calibration)
    if not args.allow_source_check:
        print(json.dumps({'ready': True, 'opens_source': False, 'writes_output': False,
                          'held_opened': False, 'requires': '--allow-source-check'}, sort_keys=True))
        return 0
    if any(os.environ.get(name) != '1' for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')):
        raise ValueError('recorded CPU budget requires single numerical threads')
    output = _inside_output((ROOT / (args.out or config['output_json'])).resolve())
    parents, provenance = {}, {}
    prefixes = ('parent', 'bridge', 'portable_parent', 'factorial_parent')
    if args.trajectory_cross or pair_mode or temporal_mode:
        prefixes += ('received_parent',)
    if pair_mode:
        prefixes += ('cross_parent',)
    if roster_mode:
        prefixes += ('observation_parent',)
    if args.structured_correlation:
        prefixes += ('roster_parent',)
    if latent_mode:
        prefixes += ('structured_parent',)
    if args.innovation_calibration:
        prefixes += ('latent_parent',)
    if temporal_mode:
        prefixes += ('latent_parent', 'temporal_pilot_parent')
    if args.temporal_fullq_attribution:
        prefixes += ('temporal_state_parent',)
    for prefix in prefixes:
        parents[prefix], provenance[prefix] = _load_bound_result(config, prefix)
    if parents['factorial_parent']['result'].get('status') != 'COVARIANCE_FACTORIAL_DEVELOPMENT_COMPLETE':
        raise ValueError('factorial parent is not the declared frozen replay')
    launch_head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    launch_status = subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True)
    started = time.perf_counter()
    import numpy as np
    from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
    if temporal_mode:
        from autorole.data.indoor_spatial_received_temporal_experiment import run_received_temporal_state
    elif latent_mode:
        from autorole.data.indoor_spatial_latent_feedback import run_latent_feedback
    elif roster_mode:
        from autorole.data.indoor_spatial_pair_observation import run_pair_roster_validation
    elif args.pair_observation:
        from autorole.data.indoor_spatial_pair_observation import run_pair_observation
    elif args.trajectory_cross:
        from autorole.data.indoor_spatial_q_trajectory_cross import run_q_trajectory_cross
    else:
        from autorole.data.indoor_spatial_received_covariance_experiment import run_received_covariance
    fit = load_development_campaign('Sample00')
    replication = load_development_campaign('Sample01')
    for campaign in (fit, replication):
        if not np.all(np.diff(campaign.local_timestamp_us) == 10_000_000):
            raise ValueError('binning requires recorded 10-second cadence')
    np.testing.assert_array_equal(fit.positions_m, replication.positions_m)
    values = {name: getattr(fit, name) for name in config['channels']}
    replay_values = {name: getattr(replication, name) for name in config['channels']}
    if temporal_mode:
        result = run_received_temporal_state(values, replay_values, parents['parent'], parents['bridge'],
            parents['portable_parent'], parents['factorial_parent'], parents['received_parent'], config, fit.positions_m,
            latent_parent=parents['latent_parent'], temporal_pilot_parent=parents['temporal_pilot_parent'],
            temporal_state_parent=parents.get('temporal_state_parent'))
    elif latent_mode:
        result = run_latent_feedback(values, replay_values, parents['parent'], parents['bridge'],
            parents['portable_parent'], parents['factorial_parent'], parents['received_parent'], config, fit.positions_m,
            structured_parent=parents['structured_parent'], latent_parent=parents.get('latent_parent'))
    elif roster_mode:
        result = run_pair_roster_validation(values, replay_values, parents['parent'], parents['bridge'],
            parents['portable_parent'], parents['factorial_parent'], parents['received_parent'], config, fit.positions_m,
            roster_parent=parents.get('roster_parent'))
    elif args.pair_observation:
        result = run_pair_observation(values, replay_values, parents['parent'], parents['bridge'],
            parents['portable_parent'], parents['factorial_parent'], parents['received_parent'], config, fit.positions_m)
    elif args.trajectory_cross:
        result = run_q_trajectory_cross(values, replay_values, parents['parent'], parents['bridge'],
            parents['portable_parent'], parents['factorial_parent'], parents['received_parent'], config, fit.positions_m)
    else:
        result = run_received_covariance(values, replay_values, parents['parent'], parents['bridge'],
            parents['portable_parent'], parents['factorial_parent'], config, fit.positions_m)
    if selected_config.read_bytes() != overlay_bytes or base_path.read_bytes() != base_bytes:
        raise RuntimeError('configuration changed during computation')
    payload = {'schema': config['schema'], 'id': config['id'], 'config': config, 'result': result,
               'created_at': datetime.now(timezone.utc).isoformat(),
               'elapsed_seconds': time.perf_counter() - started,
               'provenance': {'commit': launch_head, 'git_status_at_launch': launch_status,
                                  'numpy_version': np.__version__, 'overlay_config': str(selected_config.relative_to(ROOT)),
                                  'overlay_config_sha256': hashlib.sha256(overlay_bytes).hexdigest(),
                                  'config_sha256': hashlib.sha256(overlay_bytes).hexdigest(),
                                  'base_config': str(base_path.relative_to(ROOT)),
                                  'base_config_sha256': hashlib.sha256(base_bytes).hexdigest(),
                                  'parents': provenance,
                                  'source': {'campaigns': ['Sample00', 'Sample01'],
                                             'boundary': config['source_boundary'],
                                             'boundary_sha256': _sha(ROOT / config['source_boundary'])},
                                  'command': list(sys.argv if argv is None else [sys.argv[0], *argv]),
                                  'numerical_threads': 1}}
    # Reject non-finite / non-serializable evidence before creating the output.
    json.dumps(payload, sort_keys=True, allow_nan=False)
    _exclusive_json(output, payload)
    print(json.dumps({'output': str(output), 'decision': result['status'],
                      'elapsed_seconds': payload['elapsed_seconds']}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
