from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import autorole.data.intel_receiver_polling as polling_module
from autorole.data.intel_directed_link import (
    PUBLIC_AGGREGATE_SCOPE,
    SelectedPrrMatrix,
    tree_from_parents,
)
from autorole.data.intel_event_mechanisms import TriggerCalibration
from autorole.data.intel_event_model import IntelEventModel
from autorole.data.intel_receiver_polling import (
    POLLING_MODES,
    receiver_covariance_marginal,
    run_receiver_polling,
)


def _model() -> IntelEventModel:
    initial = np.asarray([
        [1.1, .7, .4, .3], [.7, 1.2, .6, .4],
        [.4, .6, .9, .5], [.3, .4, .5, 1.0],
    ])
    process = np.asarray([
        [.20, .10, .04, .03], [.10, .19, .07, .04],
        [.04, .07, .16, .06], [.03, .04, .06, .17],
    ])
    return IntelEventModel(
        "identity", 0.0, 1.0, .79, .02, initial, process,
        np.asarray((.03, .04, .05, .04)), .15, 160, (120, 140),
    )


def _fixture() -> dict:
    time = np.arange(12, dtype=np.float64)
    latent = .25 * np.sin(time / 1.7) + .06 * time
    values = np.column_stack((
        latent + .16 * np.cos(time / 1.2),
        .85 * latent + .21 * np.sin(time / 1.1) + .1,
        1.1 * latent - .13 * np.cos(time / 1.4) - .1,
        .92 * latent + .08 * np.cos(time / 1.8) + .2,
    ))
    matrix = SelectedPrrMatrix(
        ("1", "2", "3", "4"),
        (
            (None, .48, .42, .38), (.50, None, .46, .44),
            (.49, .52, None, .55), (.45, .47, .58, None),
        ),
        PUBLIC_AGGREGATE_SCOPE,
    )
    tree = tree_from_parents(
        matrix, "4", .3, 2, {"1": "3", "2": "4", "3": "4"},
    )
    return {
        "raw_values": values,
        "observed": np.ones_like(values, dtype=bool),
        "model": _model(),
        "calibration": TriggerCalibration(
            {.10: 1., .16: 1., .20: 1.}, {.10: .1, .16: .16, .20: .2}, 100,
        ),
        "indices": np.arange(12, dtype=np.int64),
        "tree": tree,
        "node_ids": ("1", "2", "3", "4"),
        "fit_availability": np.asarray((.92, .94, .90, .98)),
        "delivery_probabilities": np.asarray((.55, .69, .63, 1.0)),
        "expected_work_weights": np.asarray((18., 10., 11., 0.)),
        "budget_count": 2,
        "lease_steps": 1,
        "transport_seed": 7,
        "outcome_namespace": "synthetic-receiver-polling",
        "block_steps": 4,
    }


def _run(mode: str, **changes):
    values = _fixture()
    values.update(changes)
    return run_receiver_polling(mode=mode, **values)


def test_covariance_marginal_matches_full_field_trace_formula() -> None:
    model = _model()
    covariance = model.initial_covariance.copy()
    node, probability = 1, .61
    column = covariance[:, node]
    expected = (
        probability * model.alpha**2 * float(column @ column)
        / (covariance[node, node] + model.measurement_variance[node])
    )

    assert receiver_covariance_marginal(
        covariance, node, model, probability,
    ) == pytest.approx(expected)


@pytest.mark.parametrize("mode", POLLING_MODES)
def test_polling_is_unpriced_ceiling_with_exact_transport_and_prediction_replay(
    mode: str,
) -> None:
    result = _run(mode)

    assert result.schedule_before_sense
    assert not result.current_remote_availability_visible
    assert not result.grant_charged
    assert result.privileged and not result.admission_eligible
    assert result.prediction_replay_max_abs_error <= 1e-9
    assert result.network["transport_key_schema"] == "edge_v2"
    assert result.scheduled_sensing_attempts == 3 * 11
    assert result.remote_sensing_attempts == 2 * 11
    assert result.source_trace.sensing_ops == result.scheduled_sensing_attempts
    assert result.network["requested_network_reports"] == sum(
        len(row.observed_nonroot) for row in result.step_rows
    )
    for row, selected in zip(result.step_rows, result.decoded.selected):
        visible = set(row.delivered_nonroot)
        if row.root_observed:
            visible.add(3)
        assert visible == set(np.flatnonzero(selected))


def test_current_availability_cannot_change_same_cut_schedule() -> None:
    clean = _run("receiver_age_covariance")
    node = clean.step_rows[3].scheduled_nonroot[0]
    mask = _fixture()["observed"].copy()
    mask[3, node] = False
    changed = _run("receiver_age_covariance", observed=mask)

    assert clean.step_rows[3].scheduled_nonroot == changed.step_rows[3].scheduled_nonroot
    assert node not in changed.step_rows[3].observed_nonroot
    assert changed.missing_sensing_attempts == 1
    assert changed.scheduled_sensing_attempts == clean.scheduled_sensing_attempts
    assert changed.network["requested_network_reports"] + 1 == clean.network[
        "requested_network_reports"
    ]


@pytest.mark.parametrize("mode", ("receiver_covariance", "receiver_age_covariance"))
def test_current_and_future_values_never_enter_schedule(mode: str) -> None:
    fixture = _fixture()
    poisoned = fixture["raw_values"].copy()
    poisoned[4:] += np.asarray((900., -700., 500., -300.))
    clean = _run(mode)
    changed = _run(mode, raw_values=poisoned)

    assert clean.schedule_sha256 == changed.schedule_sha256
    assert tuple(row.scheduled_nonroot for row in clean.step_rows) == tuple(
        row.scheduled_nonroot for row in changed.step_rows
    )


def _seed_pair_with_delivery_difference():
    results = [_run("receiver_age_covariance", transport_seed=seed) for seed in range(16)]
    for left_index, left in enumerate(results):
        for right in results[left_index + 1:]:
            left_rows = tuple(row.delivered_nonroot for row in left.step_rows)
            right_rows = tuple(row.delivered_nonroot for row in right.step_rows)
            if left_rows != right_rows:
                return left, right
    raise AssertionError("synthetic polling transport seeds did not vary")


def test_delivery_outcome_can_change_only_a_later_schedule() -> None:
    left, right = _seed_pair_with_delivery_difference()
    difference = next(
        index for index, (a, b) in enumerate(zip(left.step_rows, right.step_rows))
        if a.delivered_nonroot != b.delivered_nonroot
    )

    assert tuple(row.scheduled_nonroot for row in left.step_rows[:difference + 1]) == tuple(
        row.scheduled_nonroot for row in right.step_rows[:difference + 1]
    )


def test_lease_holds_roles_between_predeclared_refresh_cuts() -> None:
    result = _run("receiver_age_covariance", lease_steps=4)

    assert result.role_updates == 3
    for row, previous in zip(result.step_rows[1:], result.step_rows[:-1]):
        assert row.schedule_refreshed == (row.ordinal % 4 == 0)
        if not row.schedule_refreshed:
            assert row.scheduled_nonroot == previous.scheduled_nonroot


def test_static_schedule_never_changes_and_periodic_is_transport_independent() -> None:
    static = _run("static_covariance", lease_steps=4)
    periodic_left = _run("periodic", lease_steps=4, transport_seed=2)
    periodic_right = _run("periodic", lease_steps=4, transport_seed=11)

    assert len({row.scheduled_nonroot for row in static.step_rows}) == 1
    assert periodic_left.schedule_sha256 == periodic_right.schedule_sha256


def test_batch_transport_poison_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    original = polling_module.simulate_directed_aggregate_v2

    def poisoned(tree, packets, **kwargs):
        rows = tuple(packets)
        result = original(tree, rows, **kwargs)
        if len(rows) > 3:
            return replace(
                result, totals=replace(result.totals, tx_bytes=result.totals.tx_bytes + 1),
            )
        return result

    monkeypatch.setattr(polling_module, "simulate_directed_aggregate_v2", poisoned)
    with pytest.raises(AssertionError, match="transport drifted"):
        _run("receiver_age_covariance")


def test_invalid_budget_and_noncontiguous_cut_fail_closed() -> None:
    with pytest.raises(ValueError, match="input"):
        _run("periodic", budget_count=4)
    with pytest.raises(ValueError, match="input"):
        _run("periodic", indices=np.asarray((0, 1, 3, 4)))
