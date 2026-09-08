"""Pre-current analytic controls for grouped native observations.

The age-error index adapts Ramakanth/Tripathi/Modiano equation50 to stable AR
penalties and K vector reports. Their optimality guarantees do not cover this task.
"""
from __future__ import annotations

import hashlib
from itertools import combinations

import numpy as np

from autorole.data.indoor_spatial_bounded_refresh import refresh_trace
from autorole.data.indoor_spatial_grouped_causal_bridge import subset_trace_cost
from autorole.data.indoor_spatial_patterns_reporting import ActionTrace, FieldModel


def _trace(actions: np.ndarray, policy: str) -> ActionTrace:
    return ActionTrace(policy, actions, None, None, (),
                        hashlib.sha256(np.packbits(actions, axis=None).tobytes()).hexdigest())


def pair_design_schedule(steps: int, *, policy: str) -> ActionTrace:
    """Outcome-free N=13, K=3 observation-design controls, not a learned role.

    A 26-step steady cycle reports each node six times. Translating {0,1,4}
    and {0,2,7} modulo 13 covers each unordered pair once: their circular
    differences partition 1..6. The adjacent control visits {3t,3t+1,3t+2}
    modulo 13, keeping each node's inter-report gap at four or five steps.
    Counts match on full cycles; gaps do not, so this is not pure pair-count
    causal identification. Step zero is the separately charged full bootstrap.
    The burst4 variant repeats every pair-design triplet for four steps. Its
    104-step cycle matches four ordinary cycles' node and pair counts, but
    changes temporal coverage and staleness. It is not free extra sensing.
    """
    if (not isinstance(steps, (int, np.integer)) or steps < 3
            or policy not in ('pair_balanced_13', 'adjacent_balanced_13', 'pair_burst4_13')):
        raise ValueError('invalid fixed N13 K3 pair design')
    cycle = np.zeros((26, 13), dtype=bool)
    if policy in ('pair_balanced_13', 'pair_burst4_13'):
        for shift in range(13):
            for which, base in enumerate(((0, 1, 4), (0, 2, 7))):
                cycle[2 * shift + which, (np.asarray(base) + shift) % 13] = True
    else:
        for step in range(26):
            cycle[step, (3 * step + np.arange(3)) % 13] = True
    if policy == 'pair_burst4_13':
        cycle = np.repeat(cycle, 4, axis=0)
    actions = np.zeros((steps, 13), dtype=bool)
    actions[0] = True
    actions[1:] = cycle[np.arange(steps - 1) % len(cycle)]
    return _trace(actions, policy)


def posterior_reductions(covariances: list[np.ndarray], noises: list[np.ndarray], subsets: np.ndarray) -> np.ndarray:
    """Exact trace reductions for every K-node subset, summed over channels."""
    result = np.zeros(len(subsets))
    for covariance, noise in zip(covariances, noises, strict=True):
        innovation = covariance[subsets[:, :, None], subsets[:, None, :]].copy()
        diagonal = np.arange(subsets.shape[1])
        innovation[:, diagonal, diagonal] += noise[subsets]
        cross = covariance[subsets]
        solved = np.linalg.solve(innovation, cross)
        result += np.einsum('bkn,bkn->b', cross, solved)
    return result


def error_age_index(fields: list[FieldModel], *, maximum_age: int) -> np.ndarray:
    """I(h)=h*f(h)-sum_{k=0}^{h-1}f(k), f(h)=q*sum_{k=0}^{h-1}a^(2k)."""
    if not fields or maximum_age < 1:
        raise ValueError('invalid age index dimensions')
    result = np.zeros((fields[0].node_count, maximum_age + 1))
    for model in fields:
        penalty, prefix = np.zeros(model.node_count), np.zeros(model.node_count)
        for age in range(1, maximum_age + 1):
            # Recurrence avoids cancellation near a=1; no observed outcomes or fitted test values.
            prefix += penalty
            penalty = np.diag(model.process_covariance) + model.alpha ** 2 * penalty
            result[:, age] += age * penalty - prefix
    return result


def covariance_schedule(steps: int, fields: list[FieldModel], *, count: int, policy: str) -> ActionTrace:
    if (not fields or steps < 3 or not 1 <= count < fields[0].node_count
            or policy not in ('exact_covariance', 'age_error_index', 'coverage_covariance')
            or any(m.node_count != fields[0].node_count for m in fields)):
        raise ValueError('invalid analytic schedule')
    nodes = fields[0].node_count
    actions = np.zeros((steps, nodes), dtype=bool)
    actions[0] = True
    if policy == 'age_error_index':
        table = error_age_index(fields, maximum_age=steps)
        age = np.zeros(nodes, dtype=int)
        for step in range(1, steps):
            age += 1
            scores = table[np.arange(nodes), age]
            selected = np.lexsort((np.arange(nodes), -scores))[:count]
            actions[step, selected] = True
            age[selected] = 0
        return _trace(actions, policy)
    subsets = np.asarray(list(combinations(range(nodes), count)))
    covariance = [m.initial_covariance.copy() for m in fields]
    noise = [m.measurement_variance for m in fields]
    for step in range(1, steps):
        covariance = [m.predict_covariance(c, diagonal=False) for c, m in zip(covariance, fields, strict=True)]
        candidates = (subsets[np.any(subsets == (step - 1) % nodes, axis=1)]
                      if policy == 'coverage_covariance' else subsets)
        selected = candidates[int(np.argmax(posterior_reductions(covariance, noise, candidates)))]
        actions[step, selected] = True
        for index, (c, r) in enumerate(zip(covariance, noise, strict=True)):
            innovation = c[np.ix_(selected, selected)] + np.diag(r[selected])
            posterior = c - c[:, selected] @ np.linalg.solve(innovation, c[selected])
            covariance[index] = (posterior + posterior.T) * 0.5
    return _trace(actions, policy)


def identity_controls(steps: int, covariances: list[np.ndarray], *, old_static: tuple,
                      new_anchors: tuple) -> tuple[dict, dict]:
    nodes = len(covariances[0])
    if len(old_static) != 3 or len(new_anchors) != 2:
        raise ValueError('identity controls require fixed3 and anchor2')
    nested = min(combinations(old_static, 2), key=lambda s: (subset_trace_cost(covariances, s), s))
    fixed = min((tuple(sorted((*new_anchors, n))) for n in range(nodes) if n not in new_anchors),
                key=lambda s: (subset_trace_cost(covariances, s), s))
    refreshed, _ = refresh_trace(steps, covariances, anchor_count=2, anchors=nested)
    actions = np.zeros((steps, nodes), dtype=bool)
    actions[0] = True
    actions[:, list(fixed)] = True
    return {'nested_refresh': refreshed, 'fixed_new_anchors': _trace(actions, 'information_static')}, {
        'nested_anchors': list(nested), 'fixed_new_anchors': list(fixed)}
