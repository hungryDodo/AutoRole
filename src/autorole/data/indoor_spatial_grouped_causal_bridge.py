"""Matched decoder attribution under whole-node, received-only vector reports.

Schedules are analytic controls, not candidate role policies. The existing scalar
temporal decoder is replayed independently on each channel with the SAME node mask.
"""
from __future__ import annotations

import hashlib
from itertools import combinations

import numpy as np

from autorole.data.indoor_spatial_gaussian_calibration import paired_blocks, split_and_bin
from autorole.data.indoor_spatial_patterns_reporting import (
    ActionTrace, bin_field, decode_action_trace, fit_field_model,
)


def subset_trace_cost(covariances: list[np.ndarray], subset: tuple) -> float:
    indices = np.asarray(subset)
    return sum(float(np.trace(c) - np.trace(
        c[:, indices] @ np.linalg.solve(c[np.ix_(indices, indices)], c[indices]))) for c in covariances)


def grouped_schedules(steps: int, covariances: list[np.ndarray], *, count: int) -> tuple[dict, tuple]:
    if not covariances or steps < 3:
        raise ValueError('invalid grouped schedule')
    nodes = len(covariances[0])
    if not 1 <= count < nodes or any(c.shape != (nodes, nodes) for c in covariances):
        raise ValueError('invalid grouped budget/covariances')
    for covariance in covariances:
        if not np.isfinite(covariance).all() or not np.allclose(covariance, covariance.T):
            raise ValueError('invalid grouped covariance')
        np.linalg.cholesky(covariance)
    # Exhaustive over fixed subsets, but only the train-fitted covariance objective.
    # This is NOT an empirical-loss-optimal temporal schedule.
    static = min(combinations(range(nodes), count), key=lambda s: (subset_trace_cost(covariances, s), s))
    result = {}
    for name in ('static', 'rotating'):
        actions = np.zeros((steps, nodes), dtype=bool)
        actions[0] = True
        for step in range(1, steps):
            chosen = static if name == 'static' else tuple(((step - 1) * count + i) % nodes for i in range(count))
            actions[step, list(chosen)] = True
        result[name] = ActionTrace(
            'information_static' if name == 'static' else 'periodic_round_robin', actions,
            None, None, static if name == 'static' else (),
            hashlib.sha256(np.packbits(actions, axis=None).tobytes()).hexdigest(),
        )
    return result, static


def vector_work(actions: np.ndarray, *, channels: int, bytes_per_channel: int, overhead: int) -> dict:
    if (actions.ndim != 2 or actions.dtype != bool or len(actions) < 2 or not actions[0].all()
            or min(channels, bytes_per_channel) < 1 or overhead < 0):
        raise ValueError('invalid vector packet accounting')
    reports = int(actions[1:].sum())
    payload = channels * bytes_per_channel
    ages = np.zeros(actions.shape[1], dtype=int)
    unreported_ages = []
    for selected in actions[1:]:
        ages += 1
        unreported_ages.extend(ages[~selected].tolist())
        ages[selected] = 0
    return {'physical_nodes': actions.shape[1], 'channels_per_packet': channels,
            'steady_steps': len(actions) - 1, 'steady_reports': reports,
            'steady_sensed_nodes': reports, 'steady_channel_samples': reports * channels,
            'steady_payload_bytes': reports * payload, 'steady_frame_bytes': reports * (payload + overhead),
            'bootstrap_reports': actions.shape[1],
            'bootstrap_frame_bytes': actions.shape[1] * (payload + overhead),
            'report_fraction': float(actions[1:].mean()),
            'selection_change_rate': float(np.logical_xor(actions[2:], actions[1:-1]).mean()),
            'unreported_age_mean': float(np.mean(unreported_ages)),
            'unreported_age_p95': float(np.quantile(unreported_ages, 0.95)),
            'packet_bytes_are_declared_proxy_not_measured_codec_or_radio': True}


def instantaneous_prediction(values: np.ndarray, covariance: np.ndarray, actions: np.ndarray) -> np.ndarray:
    if (values.ndim != 2 or values.shape != actions.shape or actions.dtype != bool
            or covariance.shape != (values.shape[1], values.shape[1]) or not np.isfinite(values).all()
            or not actions[0].all() or np.any(actions.sum(axis=1) == 0)):
        raise ValueError('invalid received-only instantaneous input')
    prediction = np.empty_like(values)
    prediction[0] = values[0]
    # Batched execution does not cross the information cut: rows are conditioned independently.
    masks, inverse = np.unique(actions[1:], axis=0, return_inverse=True)
    for index, mask in enumerate(masks):
        observed = np.flatnonzero(mask)
        rows = np.flatnonzero(inverse == index) + 1
        weights = np.linalg.solve(covariance[np.ix_(observed, observed)], covariance[observed]).T
        prediction[rows] = values[np.ix_(rows, observed)] @ weights.T
    prediction[actions] = values[actions]
    return prediction


def _summary(squared: np.ndarray, actions: np.ndarray, scale: np.ndarray) -> dict:
    selected = actions[1:]
    return {'full_normalized_mse': float(squared.mean()),
            'unreported_normalized_mse': float(squared[~selected].mean()),
            'reported_normalized_mse': float(squared[selected].mean()),
            'observed_cells': int(selected.sum()), 'unreported_cells': int((~selected).sum()),
            'per_node_normalized_mse': squared.mean(axis=0).tolist(),
            'per_node_physical_rmse': (np.sqrt(squared.mean(axis=0)) * scale).tolist(),
            'pooled_physical_rmse': float(np.sqrt((squared * scale ** 2).mean()))}


def decode_errors(values, model, covariance, trace, *, block_steps: int) -> dict:
    """One shared evaluator; returned losses exclude the charged all-node bootstrap."""
    prediction = instantaneous_prediction(values - model.mean, covariance, trace.actions) + model.mean
    prediction[trace.actions] = values[trace.actions]
    errors = {'instantaneous': (values[1:] - prediction[1:]) ** 2}
    for decoder in ('diagonal_received', 'full_received'):
        decoded = decode_action_trace(values, model, trace, decoder,
                                      block_steps=block_steps, retain_squared_error=True)
        errors[decoder] = decoded.squared_error
    return errors


def run_bridge(fit_native: dict, replication_native: dict, parent: dict, config: dict) -> dict:
    names = config['channels']
    fields, splits, covariances, scales, fits = {}, {}, [], {}, {}
    for name in names:
        train, selection, split = split_and_bin(fit_native[name], config['rows_per_bin'])
        retained = parent['channels'][name]
        mean, scale = np.asarray(retained['train_mean']), np.asarray(retained['train_scale'])
        np.testing.assert_allclose(train.mean(axis=0), mean, atol=1e-12, rtol=0)
        np.testing.assert_allclose(train.std(axis=0), scale, atol=1e-12, rtol=0)
        model = fit_field_model((train - mean) / scale, covariance_shrinkage=config['temporal_shrinkage'])
        fields[name], scales[name] = model, scale
        # Remove the tiny numerical training center consistently for all three decoders.
        covariance = np.asarray(retained['models']['empirical']['fit']['covariance'])
        covariances.append(covariance)
        replication = bin_field(replication_native[name], config['rows_per_bin'])
        splits[name] = {'selection': (selection - mean) / scale, 'replication': (replication - mean) / scale}
        fits[name] = {'train_mean': mean.tolist(), 'train_scale': scale.tolist(), 'split': split,
                     'alpha': model.alpha.tolist(), 'normalized_train_mean': model.mean.tolist(),
                     'initial_covariance': model.initial_covariance.tolist(),
                     'process_covariance': model.process_covariance.tolist(),
                     'measurement_variance': model.measurement_variance.tolist()}
    phases, all_transfer = {}, True
    for phase in ('selection', 'replication'):
        steps = len(splits[names[0]][phase])
        if any(len(splits[name][phase]) != steps for name in names):
            raise ValueError('channel cadence differs')
        schedules, static = grouped_schedules(steps, covariances, count=config['reports_per_step'])
        phases[phase] = {}
        for schedule, trace in schedules.items():
            channels, comparisons = {}, {}
            for index, name in enumerate(names):
                values, model = splits[name][phase], fields[name]
                errors = decode_errors(values, model, covariances[index], trace, block_steps=config['day_block_steps'])
                channels[name] = {key: _summary(error, trace.actions, scales[name]) for key, error in errors.items()}
                comparisons[name] = {}
                for baseline in ('instantaneous', 'diagonal_received'):
                    comparison = {str(days): paired_blocks(
                        errors[baseline], errors['full_received'], block_steps=config['day_block_steps'] * days,
                        samples=config['bootstrap_samples'], seed=config['bootstrap_seed'],
                    ) for days in config['block_days']}
                    comparisons[name]['full_vs_' + baseline] = comparison
                    if baseline == 'instantaneous':
                        all_transfer &= all(row['absolute_95_interval'][0] > 0 for row in comparison.values())
            phases[phase][schedule] = {'action_sha256': trace.action_sha256, 'channels': channels,
                'comparisons': comparisons, 'work': vector_work(trace.actions, channels=len(names),
                    bytes_per_channel=config['bytes_per_channel'], overhead=config['packet_overhead_bytes'])}
    return {'fits': fits, 'static_nodes_zero_based': list(static), 'phases': phases,
            'temporal_transfer_all_cells': bool(all_transfer),
            'status': 'TEMPORAL_TRANSFER_ALL_CELLS' if all_transfer else 'MIXED_OR_NEGATIVE_TEMPORAL_TRANSFER',
            'same_grouped_trace_for_all_channels_and_decoders': True, 'held_opened': False,
            'role_local_learner_calibration_or_system_claim': False}
