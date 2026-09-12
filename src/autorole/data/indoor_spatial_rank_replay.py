"""Received-only AR2 adapter for discrete rank-reduced square-root inference.

This host reference retains dense transition/setup matrices. Only persistent
belief factor size is reduced; this is not a deployed distributed filter.
"""
from __future__ import annotations

import numpy as np

from autorole.data.indoor_spatial_compact_q import compact_q
from autorole.data.indoor_spatial_rank_belief import rank_belief_step
from autorole.data.indoor_spatial_temporal_state import _validate_actions


def _prepare_replay(values, actions, coefficients, process_covariance,
                    initial_covariance, measurement_variance, rank):
    raw = np.asarray(values)
    if np.iscomplexobj(raw):
        raise ValueError('values must be real')
    source = np.asarray(raw, dtype=float)
    if source.ndim != 2 or min(source.shape) < 1 or len(source) < 2:
        raise ValueError('values must be time by node with at least two rows')
    if not np.isfinite(source[0]).all():
        raise ValueError('bootstrap must be finite')
    steps, nodes = len(source) - 1, source.shape[1]
    selected = _validate_actions(actions, steps, nodes)
    coeff = np.asarray(coefficients)
    measurement = np.asarray(measurement_variance)
    if (np.iscomplexobj(coeff) or coeff.shape != (2,) or not np.isfinite(coeff).all()
            or np.iscomplexobj(measurement) or measurement.shape != (nodes,)
            or not np.isfinite(measurement).all() or np.any(measurement <= 0)):
        raise ValueError('invalid coefficients or measurement variance')
    if isinstance(rank, (bool, np.bool_)) or not isinstance(rank, (int, np.integer)) or not 1 <= rank <= 3 * nodes:
        raise ValueError('invalid belief rank')
    if np.shape(process_covariance) != (nodes, nodes) or np.shape(initial_covariance) != (3 * nodes, 3 * nodes):
        raise ValueError('invalid covariance shapes')
    # Keep the full bootstrap prior until the first prediction so the only
    # approximation is the explicitly measured prediction truncation.
    factor = compact_q(initial_covariance, 3 * nodes).L
    process_root = compact_q(process_covariance, nodes).L
    identity, zeros = np.eye(nodes), np.zeros((nodes, nodes))
    a1, a2 = coeff
    transition = np.block([[identity, a1 * identity, a2 * identity],
                           [zeros, a1 * identity, a2 * identity],
                           [zeros, identity, zeros]])
    driving_root = np.vstack((process_root, process_root, np.zeros_like(process_root)))
    mean = np.r_[source[0], np.zeros(2 * nodes)]
    return source, selected, measurement, factor, transition, driving_root, mean


def replay_rank_belief(values, actions, coefficients, process_covariance,
                       initial_covariance, measurement_variance, *, rank):
    source, selected, measurement, factor, transition, driving_root, mean = _prepare_replay(
        values, actions, coefficients, process_covariance, initial_covariance, measurement_variance, rank)
    steps, nodes = len(source) - 1, source.shape[1]
    base = np.empty((steps, nodes))
    masks = np.zeros((steps, nodes), dtype=bool)
    discarded = np.empty(steps)
    for step, reporters in enumerate(selected):
        observed = source[step + 1, reporters]
        result = rank_belief_step(mean, factor, transition, driving_root,
                                 reporters, observed, measurement[reporters], rank)
        mean, factor = result.mean, result.factor
        discarded[step] = result.discarded_trace
        base[step] = mean[:nodes]
        base[step, reporters] = observed  # output only, never fed back
        masks[step, reporters] = True
    return {'base': base, 'report_mask': masks, 'final_state': mean,
            'final_factor': factor, 'discarded_trace': discarded,
            'work': {'steps': steps, 'state_dimension': 3 * nodes,
                     'belief_rank': int(rank), 'posterior_factor_scalars': int(factor.size),
                     'posterior_mean_scalars': int(mean.size),
                     'dense_transition_scalars': int(transition.size),
                     'driving_root_scalars': int(driving_root.size),
                     'bootstrap_factor_scalars': (3 * nodes) ** 2,
                     'total_peak_memory_measured': False,
                     'distributed_execution': False}}


def replay_residual_belief(values, actions, coefficients, process_covariance,
                           initial_covariance, measurement_variance, *, rank, residual_mode):
    """Dense attribution control retaining singleton or within-node residuals.

    AR2 block indices refer to [x, d, previous_d] layout, NOT contiguous triples.
    No posterior storage reduction is claimed for this implementation.
    """
    from autorole.data.indoor_spatial_residual_belief import residual_belief_step
    if residual_mode not in ('diagonal', 'node_block'):
        raise ValueError('residual_mode must be diagonal or node_block')
    source, selected, measurement, factor, transition, driving_root, mean = _prepare_replay(
        values, actions, coefficients, process_covariance, initial_covariance, measurement_variance, rank)
    steps, nodes = len(source) - 1, source.shape[1]
    covariance = np.asarray(initial_covariance, dtype=float).copy()
    groups = ([[i] for i in range(3 * nodes)] if residual_mode == 'diagonal'
              else [[i, i + nodes, i + 2 * nodes] for i in range(nodes)])
    base, masks = np.empty((steps, nodes)), np.zeros((steps, nodes), dtype=bool)
    diagnostics = []
    for step, reporters in enumerate(selected):
        observed = source[step + 1, reporters]
        result = residual_belief_step(mean, covariance, transition, driving_root,
                                     reporters, observed, measurement[reporters], rank, groups)
        mean, covariance = result['mean'], result['covariance']
        diagnostics.append(result['diagnostics'])
        base[step] = mean[:nodes]
        base[step, reporters] = observed
        masks[step, reporters] = True
    return {'base': base, 'report_mask': masks, 'final_state': mean,
            'final_covariance': covariance, 'projection_diagnostics': diagnostics,
            'work': {'steps': steps, 'state_dimension': 3 * nodes, 'rank': int(rank),
                     'residual_mode': residual_mode, 'posterior_covariance_scalars': int(covariance.size),
                     'posterior_mean_scalars': int(mean.size), 'dense_transition_scalars': int(transition.size),
                     'driving_root_scalars': int(driving_root.size), 'bootstrap_factor_scalars': int(factor.size),
                     'total_peak_memory_measured': False, 'distributed_execution': False,
                     'low_memory_implementation': False}}
