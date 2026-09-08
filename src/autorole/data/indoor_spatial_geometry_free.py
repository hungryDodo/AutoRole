"""Matched zero-geometry residual training; baseline spatial filters remain intact."""
from __future__ import annotations

import time
import numpy as np
import torch

from autorole.data.indoor_spatial_grouped_causal_bridge import _summary
from autorole.data.indoor_spatial_refresh_attribution import _contrast
from autorole.data.indoor_spatial_shared_residual import SharedResidual, residual_predictions, run_shared_residual


def geometry_contrasts(features, target, positions, trace, arm, corrections, raw_loss, gains,
                       reference, phase, schedule, scales, config):
    raw_reference, calibrated_reference, calibrated_new = [], [], []
    names = config['channels']
    centered, calibrated = reference['centered']['result'], reference['calibrated']['result']
    residual = target - features['base']
    for i, (saved, scalar, correction, gain) in enumerate(zip(centered['fits'][arm],
            calibrated['calibration_fits'][arm], corrections, gains, strict=True)):
        if saved['seed'] != scalar['seed'] or saved['seed'] != gain['seed']:
            raise ValueError('geometry control seed mismatch')
        model = SharedResidual(9, 2, hidden=config['hidden'], no_current=arm == 'no_current', center_history=True)
        model.load_state_dict({k: torch.tensor(v) for k, v in saved['weights'].items()})
        pred = residual_predictions(model.eval(), features, positions)
        error = (pred - target) ** 2
        calibrated_error = (residual - (pred - features['base']) * np.array(scalar['worst_excess'])) ** 2
        raw_expected = centered['phases'][phase][schedule]['arms'][arm]['per_seed_channels'][i]
        cal_expected = calibrated['phases'][phase][schedule]['arms'][arm]['calibrated']['worst_excess']['per_seed_channels'][i]
        for c, n in enumerate(names):
            if (_summary(error[:, :, c], trace.actions, scales[n]) != raw_expected[n]
                    or _summary(calibrated_error[:, :, c], trace.actions, scales[n]) != cal_expected[n]):
                raise ValueError('geometry reference replay differs')
        raw_reference.append(error)
        calibrated_reference.append(calibrated_error)
        calibrated_new.append((residual - correction * np.array(gain['worst_excess'])) ** 2)
    return {'raw_vs_geometry': _contrast(np.mean(raw_reference, axis=0), raw_loss, trace.actions, trace.actions, names, config),
        'calibrated_vs_geometry': _contrast(np.mean(calibrated_reference, axis=0), np.mean(calibrated_new, axis=0),
            trace.actions, trace.actions, names, config), 'reference_replay_exact': True}


def run_geometry_free(fit_native, rep_native, empirical, bridge, decoder, centered, calibrated, config, positions):
    from autorole.data.indoor_spatial_residual_regimes import run_residual_regimes

    if not config.get('geometry_free') or not config.get('history_centering'):
        raise ValueError('geometry-free control requires declared centered zero-geometry inputs')
    started = time.perf_counter()
    trained = run_shared_residual(fit_native, rep_native, empirical, bridge, decoder, config, positions)
    if trained['train_trace_hashes'] != centered['result']['train_trace_hashes']:
        raise ValueError('geometry control training masks differ')
    remaining = config['maximum_projection_seconds'] - (time.perf_counter() - started)
    if remaining <= 0:
        raise RuntimeError('geometry training consumed total pilot budget')
    analysis = run_residual_regimes(fit_native, rep_native, empirical, bridge, {'result': trained},
        dict(config, calibration_control=True, maximum_projection_seconds=remaining), positions,
        {'centered': centered, 'calibrated': calibrated})
    return {'status': 'MATCHED_GEOMETRY_FREE_TRAINING_COMPLETE', 'trained': trained, 'analysis': analysis,
        'geometry_free': True, 'training_masks_exact': True, 'reference_replay_exact': True,
        'inactive_geometry_coefficients_per_model': 3 * config['hidden'],
        'boundary': 'same_stored_parameters_and_training_budget;fewer_active_coefficients;baseline_geometry_unchanged',
        'held_opened': False, 'independent_reproduction': False, 'role_or_local_int8_claim': False}
