#!/usr/bin/env python3
"""Replay existing temporal decoders on matched whole-node reporting schedules."""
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
CONFIG = ROOT / 'configs/tasks/indoor_spatial_grouped_causal_bridge.yaml'
REFRESH_CONFIG = ROOT / 'configs/tasks/indoor_spatial_bounded_refresh.yaml'
ATTRIBUTION_CONFIG = ROOT / 'configs/tasks/indoor_spatial_refresh_attribution.yaml'
INNOVATION_CONFIG = ROOT / 'configs/tasks/indoor_spatial_innovation_covariance.yaml'
COVERAGE_CONFIG = ROOT / 'configs/tasks/indoor_spatial_coverage_control.yaml'
DYNAMICS_CONFIG = ROOT / 'configs/tasks/indoor_spatial_crossnode_dynamics.yaml'
RANDOM_WALK_CONFIG = ROOT / 'configs/tasks/indoor_spatial_random_walk.yaml'
MODEL_WEIGHTS_CONFIG = ROOT / 'configs/tasks/indoor_spatial_model_identification.yaml'
LOCAL_ACCESS_CONFIG = ROOT / 'configs/tasks/indoor_spatial_local_access.yaml'
LOCAL_GUARD_CONFIG = ROOT / 'configs/tasks/indoor_spatial_local_access_guard.yaml'
COUNTERFACTUAL_CONFIG = ROOT / 'configs/tasks/indoor_spatial_counterfactual.yaml'
CROSS_UPDATE_CONFIG = ROOT / 'configs/tasks/indoor_spatial_cross_update.yaml'
ENSEMBLE_SCHEDULE_CONFIG = ROOT / 'configs/tasks/indoor_spatial_ensemble_schedule.yaml'
PREDICTIVE_RISK_CONFIG = ROOT / 'configs/tasks/indoor_spatial_predictive_risk.yaml'
SHARED_RESIDUAL_CONFIG = ROOT / 'configs/tasks/indoor_spatial_shared_residual.yaml'
RESIDUAL_AUDIT_CONFIG = ROOT / 'configs/tasks/indoor_spatial_residual_audit.yaml'
CENTERED_RESIDUAL_CONFIG = ROOT / 'configs/tasks/indoor_spatial_centered_residual.yaml'
EXACT_LINEAR_CONFIG = ROOT / 'configs/tasks/indoor_spatial_exact_linear.yaml'
TRAIN_MASK_CONFIG = ROOT / 'configs/tasks/indoor_spatial_train_mask_control.yaml'
AFFINE_SUPPORT_CONFIG = ROOT / 'configs/tasks/indoor_spatial_affine_support.yaml'
CHANNEL_CONTROL_CONFIG = ROOT / 'configs/tasks/indoor_spatial_channel_control.yaml'
RESIDUAL_REGIMES_CONFIG = ROOT / 'configs/tasks/indoor_spatial_residual_regimes.yaml'


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actual', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--refresh', action='store_true', help='run the declared bounded refresh successor')
    mode.add_argument('--attribution', action='store_true', help='run strong analytic and identity controls')
    mode.add_argument('--innovation', action='store_true', help='isolate fixed innovation covariance treatment')
    mode.add_argument('--coverage', action='store_true', help='test cyclic coverage and diagnose native residuals')
    mode.add_argument('--dynamics', action='store_true', help='test train-only full crossnode dynamics on frozen actions')
    mode.add_argument('--random-walk', action='store_true', help='isolate mean reversion with a fixed identity transition')
    mode.add_argument('--model-weights', action='store_true', help='test received-only identification of fixed statistical experts')
    mode.add_argument('--local-access', action='store_true', help='test grouped current/lagged local information and arbitration work')
    mode.add_argument('--local-guard', action='store_true', help='isolate a cyclic reserved slot under unchanged local priorities')
    mode.add_argument('--counterfactual', action='store_true', help='enumerate sampled one-step subsets along fixed coverage history')
    mode.add_argument('--cross-update', action='store_true', help='isolate same-action cross-node update effects at fixed-history probes')
    mode.add_argument('--ensemble-schedule', action='store_true', help='compare model-matched covariance schedules in closed loop')
    mode.add_argument('--predictive-risk', action='store_true', help='test pre-receipt expected loss of the unchanged ensemble decoder')
    mode.add_argument('--shared-residual', action='store_true', help='fit shared masked-set decoder residuals on train only')
    mode.add_argument('--residual-audit', action='store_true', help='restore learned models and audit residual alignment without fitting')
    mode.add_argument('--centered-residual', action='store_true', help='test received-history centering with matched saved raw-input controls')
    mode.add_argument('--exact-linear', action='store_true', help='solve train-only shared affine controls and audit optimization gap')
    mode.add_argument('--train-mask-control', action='store_true', help='isolate training report-history distribution at fixed affine capacity')
    mode.add_argument('--affine-support', action='store_true', help='audit saved affine feature support and train-mean age substitution without refit')
    mode.add_argument('--channel-control', action='store_true', help='test channel-separated and channel-tied affine models with matched native replay')
    mode.add_argument('--residual-regimes', action='store_true', help='attribute saved neural errors across exhaustive time/node/change partitions')
    mode.add_argument('--residual-calibration', action='store_true', help='compare train-only mean and worst-block correction strengths')
    mode.add_argument('--calibrated-information', action='store_true', help='attribute frozen calibrated gains to message content and geometry')
    mode.add_argument('--geometry-free', action='store_true', help='train matched residuals without coordinate inputs')
    mode.add_argument('--portable-bank', action='store_true', help='test shared-statistics field banks under frozen matched reports')
    mode.add_argument('--portable-components', action='store_true', help='attribute frozen portable components and fixed-covariance transition effects')
    mode.add_argument('--covariance-factorial', action='store_true', help='isolate all P0/Q/R covariance swaps under fixed identity dynamics')
    args = parser.parse_args()
    args.portable_components = args.portable_components or args.covariance_factorial
    args.portable_bank = args.portable_bank or args.portable_components
    args.residual_regimes = args.residual_regimes or args.residual_calibration or args.calibrated_information or args.geometry_free
    sys.path.insert(0, str(ROOT / 'src'))
    import yaml
    dynamics_family = args.dynamics or args.random_walk
    local_family = args.local_access or args.local_guard
    counter_family = args.counterfactual or args.cross_update or args.predictive_risk
    affine_family = args.exact_linear or args.train_mask_control or args.affine_support or args.channel_control
    residual_family = args.shared_residual or args.residual_audit or args.centered_residual or affine_family or args.residual_regimes
    expert_family = args.model_weights or local_family or counter_family or args.ensemble_schedule or residual_family or args.portable_bank
    successor = args.refresh or args.attribution or args.innovation or args.coverage or dynamics_family or expert_family
    risk_family = args.innovation or args.coverage or dynamics_family or expert_family
    config_path = (CROSS_UPDATE_CONFIG if args.cross_update else COUNTERFACTUAL_CONFIG if args.counterfactual else LOCAL_GUARD_CONFIG if args.local_guard else LOCAL_ACCESS_CONFIG if args.local_access else MODEL_WEIGHTS_CONFIG if args.model_weights else RANDOM_WALK_CONFIG if args.random_walk else DYNAMICS_CONFIG if args.dynamics else COVERAGE_CONFIG if args.coverage else INNOVATION_CONFIG if args.innovation else ATTRIBUTION_CONFIG if args.attribution
                   else REFRESH_CONFIG if args.refresh else CONFIG)
    if args.ensemble_schedule:
        config_path = ENSEMBLE_SCHEDULE_CONFIG
    if args.predictive_risk:
        config_path = PREDICTIVE_RISK_CONFIG
    if args.shared_residual:
        config_path = SHARED_RESIDUAL_CONFIG
    if args.residual_audit:
        config_path = RESIDUAL_AUDIT_CONFIG
    if args.centered_residual:
        config_path = CENTERED_RESIDUAL_CONFIG
    if args.exact_linear:
        config_path = EXACT_LINEAR_CONFIG
    if args.train_mask_control:
        config_path = TRAIN_MASK_CONFIG
    if args.affine_support:
        config_path = AFFINE_SUPPORT_CONFIG
    if args.channel_control:
        config_path = CHANNEL_CONTROL_CONFIG
    if args.residual_regimes:
        config_path = RESIDUAL_REGIMES_CONFIG
    if args.residual_calibration:
        config_path = ROOT / 'configs/tasks/indoor_spatial_residual_calibration.yaml'
    if args.calibrated_information:
        config_path = ROOT / 'configs/tasks/indoor_spatial_calibrated_information.yaml'
    if args.geometry_free:
        config_path = ROOT / 'configs/tasks/indoor_spatial_geometry_free.yaml'
    if args.portable_bank:
        config_path = ROOT / 'configs/tasks/indoor_spatial_portable_bank.yaml'
    if args.portable_components:
        config_path = ROOT / 'configs/tasks/indoor_spatial_portable_components.yaml'
    if args.covariance_factorial:
        config_path = ROOT / 'configs/tasks/indoor_spatial_covariance_factorial.yaml'
    config_bytes = config_path.read_bytes()
    config = yaml.safe_load(config_bytes)
    if args.portable_bank and (config.get('portable_families') != ['independent', 'common', 'matern']
            or config.get('portable_grid') != {'length_ratios': [.5, 1., 2.], 'common_weights': [0., .5, .9], 'nuggets': [.05, .2, .5, 1.]}):
        raise ValueError('portable fit design differs')
    if args.geometry_free and (config.get('geometry_free') is not True or config.get('history_centering') is not True
            or config.get('primary_arm') != 'nonlinear' or config.get('calibration_control') is not True):
        raise ValueError('geometry-free design differs')
    if args.calibrated_information and (config.get('coordinate_seed') != 2026090804
            or config.get('information_controls') != ['no_current', 'wrong_coordinates', 'remapped_innovation']):
        raise ValueError('information intervention design differs')
    if args.residual_calibration and (config.get('calibration_control') is not True
            or config.get('calibration_methods') != ['mean', 'worst_excess']
            or config.get('calibration_range') != [0., 1.]):
        raise ValueError('calibration design differs')
    json.dumps(config, allow_nan=False)  # Reject non-JSON YAML types before any source access.
    expected_schedules = (['coverage_anchor'] if counter_family else ['coverage', 'current', 'lagged', 'unguarded_current', 'unguarded_lagged'] if args.local_guard else ['coverage', 'current', 'lagged'] if args.local_access else ['coverage_legacy', 'refresh'] if args.model_weights else ['refresh', 'exact_legacy', 'coverage_legacy'] if dynamics_family
                          else ['refresh', 'exact_legacy', 'exact_empirical', 'age_error_index', 'coverage_legacy', 'coverage_empirical'] if args.coverage
                          else ['old_static', 'refresh', 'exact_legacy', 'exact_empirical'] if args.innovation
                          else ['old_static', 'refresh', 'nested_refresh', 'fixed_new_anchors', 'exact_covariance', 'age_error_index']
                          if args.attribution else ['static', 'rotating', 'bounded_refresh'] if args.refresh else ['static', 'rotating'])
    if args.ensemble_schedule:
        expected_schedules = ['coverage_legacy', 'ensemble_exact', 'ensemble_coverage']
    if residual_family or args.portable_bank:
        expected_schedules = ['coverage_legacy', 'ensemble_coverage']
    if (config['campaigns'] != ['Sample00', 'Sample01'] or config['held_opened'] is not False
            or config['channels'] != ['temperature_c', 'humidity_percent']
            or config['reports_per_step'] != 3
            or config['schedules'] != expected_schedules
            or (successor and config['refresh_anchor_count'] != 2)
            or config['decoders'] != (['full_received'] if risk_family else ['instantaneous', 'diagonal_received', 'full_received'])
            or (risk_family and config['innovation_variants'] != (['legacy', 'empirical', 'diagonal'] if args.innovation else ['legacy', 'empirical']))
            or (dynamics_family and config['dynamic_variants'] != (['legacy', 'empirical', 'rw_transition', 'rw_joint']
                                                                  if args.random_walk else ['legacy', 'empirical', 'var_transition', 'var_joint']))
            or (dynamics_family and config.get('dynamic_model', 'full_var1') != ('fixed_random_walk' if args.random_walk else 'full_var1'))
            or (expert_family and config['experts'] != ['diagonal', 'var', 'rw'])
            or (residual_family and (config['updates'] != 200 or config['hidden'] != 32
                or config['batch_size'] != 128 or config['learning_rate'] != .001 or config['device'] != 'cpu'
                or config['seeds'] != [2026090801, 2026090802] or config['mask_seed'] != 2026090803
                or config['train_schedules'] != ['coverage', 'rotation', 'random']))
            or (args.centered_residual and (config.get('history_centering') is not True or config.get('primary_arm') != 'nonlinear'))
            or (args.exact_linear and (config.get('svd_rcond') != 1e-10 or config.get('primary_arm') != 'centered'
                or config.get('representations') != ['absolute', 'centered', 'centered_no_current']))
            or (args.train_mask_control and (config.get('svd_rcond') != 1e-10 or config.get('primary_arm') != 'coverage'
                or config.get('representations') != ['coverage', 'rotation', 'random']))
            or (args.affine_support and config.get('imputed_feature') != 17)
            or (args.residual_regimes and (config.get('change_quantiles') != [.5, .9, .99] or config['day_block_steps'] != 288))
            or (args.channel_control and (config.get('channel_control') is not True or config.get('svd_rcond') != 1e-10
                or config.get('primary_arm') != 'separate' or config.get('representations') != ['separate', 'tied', 'separate_no_current']))
            or (local_family and config.get('coverage_guard', False) is not args.local_guard)
            or (counter_family and (config['probe_stride'] != 32 or config['probe_first_steady_bin'] != 1
                or config.get('copy_only_control', False) is not args.cross_update
                or config.get('predictive_risk_control', False) is not args.predictive_risk
                or config['day_block_steps'] != 288 or config['methods'] != (['coverage', 'local', 'receiver_error', 'receiver_displacement', 'nominal_covariance', 'hindsight']
                    + (['predictive_full', 'predictive_within'] if args.predictive_risk else []))
                or config['scopes'] != ['all286', 'reserved66']))
            or (args.model_weights and (config['weight_alphas'] != [1.0, .99] or config['weight_floor'] != .001 / 3))):
        raise ValueError('only the declared consumed paired source and matrix are supported')
    if not args.actual:
        print(json.dumps({'ready': True, 'opens_source': False, 'writes_output': False,
                          'held_opened': False, 'reports_per_step': 3, 'channels_per_report': 2}))
        return 0
    if any(os.environ.get(name) != '1' for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')):
        raise ValueError('recorded CPU budget requires single numerical threads')
    output = ROOT / config['output_json']
    if output.exists() or output.is_symlink() or not output.resolve().is_relative_to(ROOT / 'outputs'):
        raise ValueError('output must be new and within outputs')
    parent_bytes = (ROOT / config['parent_result']).read_bytes()
    if hashlib.sha256(parent_bytes).hexdigest() != config['parent_result_sha256']:
        raise ValueError('retained empirical result changed')
    parent = json.loads(parent_bytes)
    if hashlib.sha256((ROOT / config['parent_config']).read_bytes()).hexdigest() != parent['provenance']['config_sha256']:
        raise ValueError('parent configuration changed')
    if hashlib.sha256((ROOT / config['source_boundary']).read_bytes()).hexdigest() != config['source_boundary_sha256']:
        raise ValueError('source boundary changed')
    bridge_parent = None
    if successor:
        bridge_bytes = (ROOT / config['bridge_result']).read_bytes()
        if hashlib.sha256(bridge_bytes).hexdigest() != config['bridge_result_sha256']:
            raise ValueError('retained bridge result changed')
        bridge_parent = json.loads(bridge_bytes)
        if hashlib.sha256((ROOT / config['bridge_config']).read_bytes()).hexdigest() != bridge_parent['provenance']['config_sha256']:
            raise ValueError('retained bridge configuration changed')
    refresh_parent = None
    if args.attribution:
        refresh_bytes = (ROOT / config['refresh_result']).read_bytes()
        if hashlib.sha256(refresh_bytes).hexdigest() != config['refresh_result_sha256']:
            raise ValueError('retained refresh result changed')
        refresh_parent = json.loads(refresh_bytes)
        if hashlib.sha256((ROOT / config['refresh_config']).read_bytes()).hexdigest() != refresh_parent['provenance']['config_sha256']:
            raise ValueError('retained refresh configuration changed')
    attribution_parent = None
    if args.innovation:
        attribution_bytes = (ROOT / config['attribution_result']).read_bytes()
        if hashlib.sha256(attribution_bytes).hexdigest() != config['attribution_result_sha256']:
            raise ValueError('retained attribution result changed')
        attribution_parent = json.loads(attribution_bytes)
        if hashlib.sha256((ROOT / config['attribution_config']).read_bytes()).hexdigest() != attribution_parent['provenance']['config_sha256']:
            raise ValueError('retained attribution configuration changed')
    innovation_parent = None
    if args.coverage:
        innovation_bytes = (ROOT / config['innovation_result']).read_bytes()
        if hashlib.sha256(innovation_bytes).hexdigest() != config['innovation_result_sha256']:
            raise ValueError('retained innovation result changed')
        innovation_parent = json.loads(innovation_bytes)
        if hashlib.sha256((ROOT / config['innovation_config']).read_bytes()).hexdigest() != innovation_parent['provenance']['config_sha256']:
            raise ValueError('retained innovation configuration changed')
    coverage_parent = None
    if dynamics_family or expert_family:
        coverage_bytes = (ROOT / config['coverage_result']).read_bytes()
        if hashlib.sha256(coverage_bytes).hexdigest() != config['coverage_result_sha256']:
            raise ValueError('retained coverage result changed')
        coverage_parent = json.loads(coverage_bytes)
        if hashlib.sha256((ROOT / config['coverage_config']).read_bytes()).hexdigest() != coverage_parent['provenance']['config_sha256']:
            raise ValueError('retained coverage configuration changed')
    expert_parents = {'diagonal': coverage_parent}
    if expert_family:
        for expert in ('var', 'rw'):
            expert_bytes = (ROOT / config[expert + '_result']).read_bytes()
            if hashlib.sha256(expert_bytes).hexdigest() != config[expert + '_result_sha256']:
                raise ValueError('retained expert result changed')
            expert_parents[expert] = json.loads(expert_bytes)
            if hashlib.sha256((ROOT / config[expert + '_config']).read_bytes()).hexdigest() != expert_parents[expert]['provenance']['config_sha256']:
                raise ValueError('retained expert configuration changed')
    model_weights_parent = None
    if local_family or counter_family or args.ensemble_schedule:
        weights_bytes = (ROOT / config['model_weights_result']).read_bytes()
        if hashlib.sha256(weights_bytes).hexdigest() != config['model_weights_result_sha256']:
            raise ValueError('retained model weights result changed')
        model_weights_parent = json.loads(weights_bytes)
        if hashlib.sha256((ROOT / config['model_weights_config']).read_bytes()).hexdigest() != model_weights_parent['provenance']['config_sha256']:
            raise ValueError('retained model weights configuration changed')
    unguarded_parent = None
    if args.local_guard:
        unguarded_bytes = (ROOT / config['unguarded_result']).read_bytes()
        if hashlib.sha256(unguarded_bytes).hexdigest() != config['unguarded_result_sha256']:
            raise ValueError('retained unguarded result changed')
        unguarded_parent = json.loads(unguarded_bytes)
        if hashlib.sha256((ROOT / config['unguarded_config']).read_bytes()).hexdigest() != unguarded_parent['provenance']['config_sha256']:
            raise ValueError('retained unguarded configuration changed')
    counterfactual_parent = None
    if args.cross_update or args.predictive_risk:
        counter_bytes = (ROOT / config['counterfactual_result']).read_bytes()
        if hashlib.sha256(counter_bytes).hexdigest() != config['counterfactual_result_sha256']:
            raise ValueError('retained counterfactual result changed')
        counterfactual_parent = json.loads(counter_bytes)
        if hashlib.sha256((ROOT / config['counterfactual_config']).read_bytes()).hexdigest() != counterfactual_parent['provenance']['config_sha256']:
            raise ValueError('retained counterfactual config changed')
    decoder_parent = None
    if residual_family or args.portable_bank:
        decoder_bytes = (ROOT / config['decoder_parent_result']).read_bytes()
        if hashlib.sha256(decoder_bytes).hexdigest() != config['decoder_parent_result_sha256']:
            raise ValueError('retained decoder parent changed')
        decoder_parent = json.loads(decoder_bytes)
        if hashlib.sha256((ROOT / config['decoder_parent_config']).read_bytes()).hexdigest() != decoder_parent['provenance']['config_sha256']:
            raise ValueError('retained decoder parent configuration changed')
    learned_parent = None
    if args.residual_audit or args.centered_residual or affine_family:
        learned_bytes = (ROOT / config['learned_result']).read_bytes()
        if hashlib.sha256(learned_bytes).hexdigest() != config['learned_result_sha256']:
            raise ValueError('retained learned result changed')
        learned_parent = json.loads(learned_bytes)
        if hashlib.sha256((ROOT / config['learned_config']).read_bytes()).hexdigest() != learned_parent['provenance']['config_sha256']:
            raise ValueError('retained learned configuration changed')
    centered_parent = None
    if affine_family or args.residual_regimes:
        centered_bytes = (ROOT / config['centered_result']).read_bytes()
        if hashlib.sha256(centered_bytes).hexdigest() != config['centered_result_sha256']:
            raise ValueError('retained centered result changed')
        centered_parent = json.loads(centered_bytes)
        if hashlib.sha256((ROOT / config['centered_config']).read_bytes()).hexdigest() != centered_parent['provenance']['config_sha256']:
            raise ValueError('retained centered configuration changed')
    calibrated_parent = None
    if args.calibrated_information or args.geometry_free:
        calibrated_bytes = (ROOT / config['calibrated_result']).read_bytes()
        if hashlib.sha256(calibrated_bytes).hexdigest() != config['calibrated_result_sha256']:
            raise ValueError('retained calibration result changed')
        calibrated_parent = json.loads(calibrated_bytes)
        if hashlib.sha256((ROOT / config['calibrated_config']).read_bytes()).hexdigest() != calibrated_parent['provenance']['config_sha256']:
            raise ValueError('retained calibration config changed')
    mixture_parent = None
    if args.train_mask_control or args.affine_support or args.channel_control:
        mixture_bytes = (ROOT / config['mixture_result']).read_bytes()
        if hashlib.sha256(mixture_bytes).hexdigest() != config['mixture_result_sha256']:
            raise ValueError('retained mixture result changed')
        mixture_parent = json.loads(mixture_bytes)
        if hashlib.sha256((ROOT / config['mixture_config']).read_bytes()).hexdigest() != mixture_parent['provenance']['config_sha256']:
            raise ValueError('retained mixture configuration changed')
    mask_parent = None
    if args.affine_support:
        mask_bytes = (ROOT / config['mask_parent_result']).read_bytes()
        if hashlib.sha256(mask_bytes).hexdigest() != config['mask_parent_result_sha256']:
            raise ValueError('retained training-mask result changed')
        mask_parent = json.loads(mask_bytes)
        if hashlib.sha256((ROOT / config['mask_parent_config']).read_bytes()).hexdigest() != mask_parent['provenance']['config_sha256']:
            raise ValueError('retained training-mask configuration changed')
    portable_parent = None
    if args.portable_components:
        portable_bytes = (ROOT / config['portable_parent_result']).read_bytes()
        if hashlib.sha256(portable_bytes).hexdigest() != config['portable_parent_result_sha256']:
            raise ValueError('portable parent raw changed')
        portable_parent = json.loads(portable_bytes)
        if hashlib.sha256((ROOT / config['portable_parent_config']).read_bytes()).hexdigest() != portable_parent['provenance']['config_sha256']:
            raise ValueError('portable parent config changed')
    component_parent = None
    if args.covariance_factorial:
        component_bytes = (ROOT / config['component_parent_result']).read_bytes()
        if hashlib.sha256(component_bytes).hexdigest() != config['component_parent_result_sha256']:
            raise ValueError('component parent raw changed')
        component_parent = json.loads(component_bytes)
        if hashlib.sha256((ROOT / config['component_parent_config']).read_bytes()).hexdigest() != component_parent['provenance']['config_sha256']:
            raise ValueError('component parent config changed')
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True)
    started = time.perf_counter()
    import numpy as np
    from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
    from autorole.data.indoor_spatial_grouped_causal_bridge import run_bridge
    train = load_development_campaign('Sample00')
    replication = load_development_campaign('Sample01')
    for campaign in (train, replication):
        if not np.all(np.diff(campaign.local_timestamp_us) == 10_000_000):
            raise ValueError('binning requires recorded 10-second cadence')
    fit_values = {name: getattr(train, name) for name in config['channels']}
    replication_values = {name: getattr(replication, name) for name in config['channels']}
    if args.covariance_factorial:
        from autorole.data.indoor_spatial_covariance_factorial import run_factorial
        np.testing.assert_array_equal(train.positions_m, replication.positions_m)
        result = run_factorial(fit_values, replication_values, parent, bridge_parent, portable_parent,
            component_parent, config, train.positions_m)
    elif args.portable_components:
        from autorole.data.indoor_spatial_portable_components import run_components
        np.testing.assert_array_equal(train.positions_m, replication.positions_m)
        result = run_components(fit_values, replication_values, parent, bridge_parent, portable_parent, config, train.positions_m)
    elif args.portable_bank:
        from autorole.data.indoor_spatial_portable_bank import run_portable
        np.testing.assert_array_equal(train.positions_m, replication.positions_m)
        result = run_portable(fit_values, replication_values, parent, bridge_parent, decoder_parent, config, train.positions_m)
    elif args.geometry_free:
        from autorole.data.indoor_spatial_geometry_free import run_geometry_free
        np.testing.assert_array_equal(train.positions_m, replication.positions_m)
        result = run_geometry_free(fit_values, replication_values, parent, bridge_parent, decoder_parent,
            centered_parent, calibrated_parent, config, train.positions_m)
    elif args.calibrated_information:
        from autorole.data.indoor_spatial_calibrated_information import run_information
        np.testing.assert_array_equal(train.positions_m, replication.positions_m)
        result = run_information(fit_values, replication_values, parent, bridge_parent, centered_parent,
            calibrated_parent, config, train.positions_m)
    elif args.residual_regimes:
        from autorole.data.indoor_spatial_residual_regimes import run_residual_regimes
        np.testing.assert_array_equal(train.positions_m, replication.positions_m)
        result = run_residual_regimes(fit_values, replication_values, parent, bridge_parent, centered_parent, config, train.positions_m)
    elif args.affine_support:
        from autorole.data.indoor_spatial_affine_support import audit_affine_support
        np.testing.assert_array_equal(train.positions_m, replication.positions_m)
        result = audit_affine_support(fit_values, replication_values, parent, bridge_parent, learned_parent,
            mixture_parent, mask_parent, config, train.positions_m)
    elif affine_family:
        from autorole.data.indoor_spatial_exact_linear import run_exact_linear
        np.testing.assert_array_equal(train.positions_m, replication.positions_m)
        result = run_exact_linear(fit_values, replication_values, parent, bridge_parent,
            {'absolute': learned_parent, 'centered': centered_parent}, config, train.positions_m, mixture_parent)
    elif args.residual_audit:
        from autorole.data.indoor_spatial_shared_residual import audit_shared_residual
        np.testing.assert_array_equal(train.positions_m, replication.positions_m)
        result = audit_shared_residual(fit_values, replication_values, parent, bridge_parent, learned_parent, config, train.positions_m)
    elif args.shared_residual or args.centered_residual:
        from autorole.data.indoor_spatial_shared_residual import run_shared_residual
        np.testing.assert_array_equal(train.positions_m, replication.positions_m)
        result = run_shared_residual(fit_values, replication_values, parent, bridge_parent, decoder_parent, config,
            train.positions_m, learned_parent)
    elif args.ensemble_schedule:
        from autorole.data.indoor_spatial_ensemble_schedule import run_ensemble_schedule
        result = run_ensemble_schedule(fit_values, replication_values, parent, bridge_parent, model_weights_parent, config)
    elif counter_family:
        from autorole.data.indoor_spatial_counterfactual import run_counterfactual
        result = run_counterfactual(fit_values, replication_values, parent, bridge_parent, model_weights_parent, config, counterfactual_parent)
    elif local_family:
        from autorole.data.indoor_spatial_local_access import run_local_access
        result = run_local_access(fit_values, replication_values, parent, bridge_parent, model_weights_parent, config, unguarded_parent)
    elif args.model_weights:
        from autorole.data.indoor_spatial_model_identification import run_identification
        result = run_identification(fit_values, replication_values, parent, bridge_parent, expert_parents, config)
    elif dynamics_family:
        from autorole.data.indoor_spatial_crossnode_dynamics import run_dynamics
        result = run_dynamics(fit_values, replication_values, parent, bridge_parent, coverage_parent, config)
    elif args.coverage:
        from autorole.data.indoor_spatial_coverage_control import run_coverage
        result = run_coverage(fit_values, replication_values, parent, bridge_parent, innovation_parent, config)
    elif args.innovation:
        from autorole.data.indoor_spatial_innovation_covariance import run_innovation
        result = run_innovation(fit_values, replication_values, parent, bridge_parent, attribution_parent, config)
    elif args.attribution:
        from autorole.data.indoor_spatial_refresh_attribution import run_attribution
        result = run_attribution(fit_values, replication_values, parent, bridge_parent, refresh_parent, config)
    elif args.refresh:
        from autorole.data.indoor_spatial_bounded_refresh import run_refresh
        result = run_refresh(fit_values, replication_values, parent, bridge_parent, config)
    else:
        result = run_bridge(fit_values, replication_values, parent, config)
    payload = {'schema': config['schema'], 'id': config['id'], 'config': config, 'result': result,
               'created_at': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': time.perf_counter() - started,
               'provenance': {'commit': head, 'git_status_at_launch': status, 'numpy_version': np.__version__,
                              'config_sha256': hashlib.sha256(config_bytes).hexdigest(), 'command': sys.argv}}
    if config_path.read_bytes() != config_bytes:
        raise RuntimeError('configuration changed during computation')
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + '\n'
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        stream.write(serialized)
    print(json.dumps({'output': str(output), 'elapsed_seconds': payload['elapsed_seconds'],
                      'decision': result['status']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
