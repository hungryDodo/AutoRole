import numpy as np
import pytest

from autorole.data.indoor_spatial_local_access import local_scores, local_rank_trace, access_work
from autorole.data.indoor_spatial_patterns_reporting import fit_field_model, decode_action_trace


def fixture():
    rng = np.random.default_rng(33)
    fields = [fit_field_model(rng.normal(size=(200, 13))) for _ in range(2)]
    return rng.normal(size=(40, 13, 2)), fields


def test_score_has_own_node_information_only_and_charged_representation():
    x, fields = fixture()
    age = np.arange(13)
    score = local_scores(x[3], x[0], age, fields)
    expected = sum((x[3, :, c] - m.local_center(x[0, :, c], age)) ** 2 for c, m in enumerate(fields))
    np.testing.assert_array_equal(score, expected.astype(np.float32))
    changed = x[3].copy()
    changed[5] += 100
    other = local_scores(changed, x[0], age, fields)
    np.testing.assert_array_equal(score[np.arange(13) != 5], other[np.arange(13) != 5])
    assert score[5] != other[5]
    with pytest.raises(ValueError):
        local_scores(x[3], x[0], -age, fields)


@pytest.mark.parametrize('lag', [0, 1])
def test_rank_trace_is_causal_fixed_budget_and_prefix_invariant(lag):
    x, fields = fixture()
    trace = local_rank_trace(x, fields, count=3, lag=lag)
    assert np.all(trace.actions[0]) and np.all(trace.actions[1:].sum(axis=1) == 3)
    prefix = local_rank_trace(x[:12], fields, count=3, lag=lag)
    np.testing.assert_array_equal(prefix.actions, trace.actions[:12])
    modified = x.copy()
    modified[-1] += np.arange(13)[:, None] * 100
    other = local_rank_trace(modified, fields, count=3, lag=lag)
    if lag:
        np.testing.assert_array_equal(trace.actions, other.actions)
    else:
        np.testing.assert_array_equal(trace.actions[:-1], other.actions[:-1])
        assert not np.array_equal(trace.actions[-1], other.actions[-1])


def test_star_priority_work_is_dominated_by_all_reporting_before_any_quality_claim():
    x, fields = fixture()
    trace = local_rank_trace(x, fields, count=3, lag=0)
    work = access_work(trace.actions, ranked=True)
    steps = len(x) - 1
    assert work['total_tx_frame_bytes'] == steps * (13 * 13 + 11 + 3 * 17)
    assert work['total_rx_endpoint_bytes'] == steps * (13 * 13 + 13 * 11 + 3 * 17)
    assert work['full_reporting_tx_frame_bytes'] == steps * 13 * 17
    assert work['steady_sensed_nodes'] == steps * 13
    assert work['steady_channel_samples'] == steps * 26
    assert work['star_tx_exceeds_full_reporting']
    assert work['bootstrap_frame_bytes'] == 13 * 17
    scheduled = access_work(trace.actions, ranked=False)
    assert scheduled['total_tx_frame_bytes'] == steps * 3 * 17
    assert scheduled['steady_sensed_nodes'] == steps * 3


@pytest.mark.parametrize('lag', [0, 1])
def test_coverage_guard_reserves_one_slot_and_bounds_delivery_age(lag):
    x, fields = fixture()
    trace = local_rank_trace(x, fields, count=3, lag=lag, reserve_coverage=True)
    age = np.zeros(13, dtype=int)
    for step, mask in enumerate(trace.actions[1:], 1):
        assert mask[(step - 1) % 13] and mask.sum() == 3
        age += 1
        age[mask] = 0
        assert age.max() <= 12
    prefix = local_rank_trace(x[:12], fields, count=3, lag=lag, reserve_coverage=True)
    np.testing.assert_array_equal(prefix.actions, trace.actions[:12])


def test_ranked_predictions_do_not_read_hidden_values_or_claim_gaussian_likelihood():
    x, fields = fixture()
    trace = local_rank_trace(x, fields, count=3, lag=0)
    source = x[:, :, 0].copy()
    out = decode_action_trace(source, fields[0], trace, 'full_received', block_steps=10, retain_predictions=True)
    source[~trace.actions] += 999
    changed = decode_action_trace(source, fields[0], trace, 'full_received', block_steps=10, retain_predictions=True)
    np.testing.assert_array_equal(out.predictions, changed.predictions)
    assert out.received_log_density is None
    assert not out.predictions.flags.writeable
    with pytest.raises(ValueError):
        decode_action_trace(source, fields[0], trace, 'full_received', block_steps=10, retain_predictive_diagnostics=True)
    with pytest.raises(ValueError):
        decode_action_trace(source, fields[0], trace, 'full_censored', block_steps=10)
