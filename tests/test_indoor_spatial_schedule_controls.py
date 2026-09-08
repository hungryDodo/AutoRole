from itertools import combinations

import numpy as np
import pytest

from autorole.data.indoor_spatial_patterns_reporting import FieldModel
from autorole.data.indoor_spatial_schedule_controls import (
    covariance_schedule, error_age_index, identity_controls, posterior_reductions, pair_design_schedule,
)


def fields():
    return [FieldModel(np.zeros(5), np.linspace(0.8, 0.97, 5), np.eye(5) + 0.4,
                       np.diag(np.linspace(0.02, 0.1, 5)) + 0.01 * c,
                       np.ones(5) * 1e-5) for c in (1, 2)]


def test_pair_design_matches_cycle_node_budget_but_changes_pair_support():
    pair = pair_design_schedule(27, policy='pair_balanced_13').actions
    adjacent = pair_design_schedule(27, policy='adjacent_balanced_13').actions
    for policy, mask in [('pair_balanced_13', pair), ('adjacent_balanced_13', adjacent)]:
        assert mask[0].all()
        np.testing.assert_array_equal(mask[1:].sum(axis=1), np.full(26, 3))
        np.testing.assert_array_equal(mask[1:].sum(axis=0), np.full(13, 6))
        longer = pair_design_schedule(81, policy=policy).actions
        np.testing.assert_array_equal(longer[:27], mask)
        np.testing.assert_array_equal(longer[1:27], longer[27:53])
    pair_counts = pair[1:].astype(int).T @ pair[1:].astype(int)
    adjacent_counts = adjacent[1:].astype(int).T @ adjacent[1:].astype(int)
    upper = np.triu_indices(13, 1)
    np.testing.assert_array_equal(pair_counts[upper], np.ones(78))
    assert np.count_nonzero(adjacent_counts[upper] == 0) == 52
    assert adjacent_counts[upper].sum() == pair_counts[upper].sum() == 78
    for node in range(13):
        visits = np.flatnonzero(adjacent[1:, node])
        assert set(np.diff(np.r_[visits, visits[0] + 26])) == {4, 5}
    with pytest.raises(ValueError, match='N13'):
        pair_design_schedule(27, policy='outcome_selected')


def test_burst4_matches_node_pair_budget_but_exposes_consecutive_ar2_history():
    ordinary = pair_design_schedule(105, policy='pair_balanced_13').actions
    burst = pair_design_schedule(105, policy='pair_burst4_13').actions
    np.testing.assert_array_equal(ordinary[1:].sum(0), np.full(13, 24))
    np.testing.assert_array_equal(burst[1:].sum(0), ordinary[1:].sum(0))
    np.testing.assert_array_equal(burst[1:].sum(1), np.full(104, 3))
    pairs = [a[1:].astype(int).T @ a[1:].astype(int) for a in (ordinary, burst)]
    np.testing.assert_array_equal(*pairs)
    np.testing.assert_array_equal(pairs[0][np.triu_indices(13, 1)], np.full(78, 4))
    coverage = [np.lib.stride_tricks.sliding_window_view(a, 4, axis=0).all(-1).sum(0)
                for a in (ordinary, burst)]
    np.testing.assert_array_equal(coverage[0], np.zeros(13))
    assert coverage[1].min() >= 6
    longer = pair_design_schedule(209, policy='pair_burst4_13').actions
    np.testing.assert_array_equal(longer[:105], burst)
    np.testing.assert_array_equal(longer[105:], burst[1:])


def test_batch_posterior_reduction_matches_scalar_schur_for_every_subset() -> None:
    models = fields()
    subsets = np.asarray(list(combinations(range(5), 3)))
    covariance = [m.predict_covariance(m.initial_covariance, diagonal=False) for m in models]
    reductions = posterior_reductions(covariance, [m.measurement_variance for m in models], subsets)
    expected = []
    for subset in subsets:
        value = 0
        for c, m in zip(covariance, models):
            innovation = c[np.ix_(subset, subset)] + np.diag(m.measurement_variance[subset])
            gain = c[:, subset] @ np.linalg.inv(innovation)
            posterior = c - gain @ c[subset]
            value += np.trace(c) - np.trace(posterior)
        expected.append(value)
    np.testing.assert_allclose(reductions, expected, atol=1e-12)


@pytest.mark.parametrize('policy', ['exact_covariance', 'age_error_index', 'coverage_covariance'])
def test_model_only_schedules_have_exact_budget_and_prefix_causality(policy) -> None:
    first = covariance_schedule(30, fields(), count=3, policy=policy)
    longer = covariance_schedule(45, fields(), count=3, policy=policy)
    np.testing.assert_array_equal(first.actions, longer.actions[:30])
    assert first.actions[0].all()
    assert np.all(first.actions[1:].sum(axis=1) == 3)
    assert first.actions.shape[1] == 5


def test_coverage_constraint_is_exact_conditional_choice_and_bounds_age():
    models = fields()
    trace = covariance_schedule(45, models, count=3, policy='coverage_covariance')
    covariance = [m.initial_covariance.copy() for m in models]
    age = np.zeros(5, dtype=int)
    for step, mask in enumerate(trace.actions[1:], 1):
        reserve = (step - 1) % 5
        assert mask[reserve]
        age += 1
        age[mask] = 0
        assert age.max() <= 4
        covariance = [m.predict_covariance(p, diagonal=False) for m, p in zip(models, covariance)]
        subsets = np.asarray([s for s in combinations(range(5), 3) if reserve in s])
        scores = posterior_reductions(covariance, [m.measurement_variance for m in models], subsets)
        selected = subsets[np.argmax(scores)]
        np.testing.assert_array_equal(np.flatnonzero(mask), selected)
        for i, (p, m) in enumerate(zip(covariance, models)):
            covariance[i] = p - p[:, selected] @ np.linalg.solve(
                p[np.ix_(selected, selected)] + np.diag(m.measurement_variance[selected]), p[selected])
            covariance[i] = (covariance[i] + covariance[i].T) / 2


def test_error_age_index_matches_explicit_geometric_penalty_sum() -> None:
    models = fields()
    table = error_age_index(models, maximum_age=20)
    expected = np.zeros_like(table)
    for node in range(5):
        for age in range(1, 21):
            for model in models:
                q = model.process_covariance[node, node]
                a = model.alpha[node]
                penalty = lambda h: q * sum(a ** (2 * k) for k in range(h))
                expected[node, age] += age * penalty(age) - sum(penalty(k) for k in range(age))
    np.testing.assert_allclose(table, expected, atol=1e-12)
    assert np.min(np.diff(table, axis=1)) >= -1e-12


def test_identity_controls_hold_anchor_rosters_fixed() -> None:
    traces, rosters = identity_controls(30, [m.initial_covariance for m in fields()],
                                         old_static=(0, 1, 2), new_anchors=(3, 4))
    assert set(rosters['nested_anchors']).issubset({0, 1, 2})
    assert set(rosters['fixed_new_anchors']).issuperset({3, 4})
    for trace in traces.values():
        assert np.all(trace.actions[1:].sum(axis=1) == 3)
    assert traces['fixed_new_anchors'].actions[:, [3, 4]].all()


def test_invalid_control_budget_and_policy_are_rejected() -> None:
    with pytest.raises(ValueError):
        covariance_schedule(20, fields(), count=5, policy='exact_covariance')
    with pytest.raises(ValueError):
        covariance_schedule(20, fields(), count=3, policy='future_oracle')


def test_mixed_expert_schedule_is_prefix_causal_and_replays_legacy():
    from autorole.data.indoor_spatial_crossnode_dynamics import LinearFieldModel
    from autorole.data.indoor_spatial_ensemble_schedule import matched_schedules, schedule_work
    names = ['first', 'second']
    models = {name: {'legacy': model} for name, model in zip(names, fields())}
    bank = {}
    for name in names:
        base = models[name]['legacy']
        with pytest.raises(ValueError, match='unstable'):
            LinearFieldModel(base.mean, np.eye(5) * .8 + .05, base.initial_covariance,
                base.process_covariance, base.measurement_variance)
        var = LinearFieldModel(base.mean, np.eye(5) * .8 + .02, base.initial_covariance,
            base.process_covariance, base.measurement_variance)
        rw = LinearFieldModel(base.mean, np.eye(5), base.initial_covariance,
            base.process_covariance, base.measurement_variance, fixed_random_walk=True)
        bank[name] = [base, var, rw]
    short, _ = matched_schedules(30, models, bank, names)
    long, _ = matched_schedules(40, models, bank, names)
    legacy = covariance_schedule(30, [models[n]['legacy'] for n in names], count=3, policy='coverage_covariance')
    assert short['coverage_legacy'].action_sha256 == legacy.action_sha256
    for arm, trace in short.items():
        np.testing.assert_array_equal(trace.actions, long[arm].actions[:30])
        assert np.all(trace.actions[1:].sum(axis=1) == 3)
        if arm != 'ensemble_exact':
            assert all(trace.actions[t, (t - 1) % 5] for t in range(1, 30))
    work = schedule_work(short['ensemble_coverage'].actions,
        {'channels': names, 'bytes_per_channel': 4, 'packet_overhead_bytes': 9})
    assert sum(work['per_node_report_counts']) == 87
    assert work['steady_frame_bytes'] == 87 * 17 and work['bootstrap_frame_bytes'] == 5 * 17
