from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import autorole.data.intel_hybrid_push_pull as hybrid_module
from autorole.data.intel_directed_link import (
    PUBLIC_AGGREGATE_SCOPE,
    SelectedPrrMatrix,
    tree_from_parents,
)
from autorole.data.intel_event_mechanisms import TriggerCalibration
from autorole.data.intel_event_model import IntelEventModel
from autorole.data.intel_hybrid_push_pull import (
    HYBRID_PULL_MODES,
    choose_receiver_pull,
    receiver_material_risk_reduction,
    run_hybrid_push_pull,
)


def _model() -> IntelEventModel:
    initial = np.asarray([
        [1.10, .72, .35, .28], [.72, 1.25, .63, .38],
        [.35, .63, .92, .54], [.28, .38, .54, 1.02],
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
    time = np.arange(15, dtype=np.float64)
    latent = .25 * np.sin(time / 1.7) + .055 * time
    values = np.column_stack((
        latent + .16 * np.cos(time / 1.2),
        .85 * latent + .21 * np.sin(time / 1.1) + .1,
        1.1 * latent - .13 * np.cos(time / 1.4) - .1,
        .92 * latent + .08 * np.cos(time / 1.8) + .2,
    ))
    matrix = SelectedPrrMatrix(
        ("1", "2", "3", "4"),
        (
            (None, .38, .32, .28), (.40, None, .36, .34),
            (.39, .42, None, .45), (.35, .37, .48, None),
        ),
        PUBLIC_AGGREGATE_SCOPE,
    )
    tree = tree_from_parents(
        matrix, "4", .25, 2, {"1": "3", "2": "4", "3": "4"},
    )
    return {
        "raw_values": values,
        "observed": np.ones_like(values, dtype=bool),
        "model": _model(),
        "calibration": TriggerCalibration(
            {.10: 1., .16: 1.5, .20: 2.0},
            {.10: .1, .16: .16, .20: .2}, 100,
        ),
        "indices": np.arange(15, dtype=np.int64),
        "tree": tree,
        "node_ids": ("1", "2", "3", "4"),
        "fit_availability": np.asarray((.92, .94, .90, .98)),
        "delivery_probabilities": np.asarray((.45, .58, .52, 1.0)),
        "expected_work_weights": np.asarray((18., 10., 11., 0.)),
        "event_threshold_multipliers": np.asarray((1.0, 1.2, .9, 1.0)),
        "material_tolerance_c": .20,
        "transport_seed": 7,
        "outcome_namespace": "synthetic-hybrid-push-pull",
        "receiver_age_threshold": 3,
        "block_steps": 4,
    }


def _run(mode: str, **changes):
    values = _fixture()
    values.update(changes)
    return run_hybrid_push_pull(mode=mode, **values)


def test_material_risk_is_positive_age_weighted_and_delivery_adjusted() -> None:
    model = _model()
    covariance = model.initial_covariance.copy()
    ages = np.asarray((2, 5, 3, 1))
    base = receiver_material_risk_reduction(
        covariance, ages, 1, model, .6, .2,
    )
    older = receiver_material_risk_reduction(
        covariance, ages * 2, 1, model, .6, .2,
    )
    absent = receiver_material_risk_reduction(
        covariance, ages, 1, model, 0.0, .2,
    )

    assert base > 0.0
    assert older > base
    assert absent == pytest.approx(0.0, abs=1e-12)


def test_pull_choice_has_explicit_age_gate_and_deterministic_tie_break() -> None:
    model = _model()
    no_pull = choose_receiver_pull(
        mode="receiver_age_covariance", covariance=model.initial_covariance,
        latest_delivery=np.asarray((0, 0, 0, 0)), ordinal=2,
        candidates=(0, 1, 2), model=model,
        delivery_probabilities=np.asarray((.5, .5, .5, 1.0)),
        receiver_age_threshold=3, tolerance_c=.2,
    )
    pull = choose_receiver_pull(
        mode="receiver_age_covariance", covariance=model.initial_covariance,
        latest_delivery=np.asarray((-1, 0, -1, 0)), ordinal=2,
        candidates=(0, 1, 2), model=model,
        delivery_probabilities=np.asarray((.5, .5, .5, 1.0)),
        receiver_age_threshold=3, tolerance_c=.2,
    )

    assert no_pull == (None, None, None)
    assert pull[0] in (0, 2)
    assert pull[1] == 3
    assert pull[2] is not None and pull[2] > 0.0


@pytest.mark.parametrize("mode", HYBRID_PULL_MODES)
def test_hybrid_is_unpriced_precurrent_ceiling_with_exact_batch_replay(mode: str) -> None:
    result = _run(mode)

    assert result.pull_is_pre_current
    assert not result.current_remote_availability_visible_to_pull
    assert not result.downstream_grant_charged
    assert result.pull_updates_local_push_cache
    assert result.privileged and not result.admission_eligible
    assert result.pull_requests > 0
    assert result.requested_network_reports == result.network[
        "requested_network_reports"
    ]
    assert result.prediction_replay_max_abs_error <= 1e-9
    assert result.network["transport_key_schema"] == "edge_v2"
    assert result.linked.summary["boundaries"][
        "source_actions_are_open_loop_with_respect_to_transport_feedback"
    ] is False
    assert result.linked.summary["boundaries"][
        "pull_is_frozen_before_current_remote_values_and_availability"
    ] is True
    for row, selected in zip(result.step_rows, result.decoded.selected):
        visible = set(row.delivered_nonroot)
        if row.root_local_used:
            visible.add(3)
        assert visible == set(np.flatnonzero(selected))
        assert set(row.local_push_nonroot) <= set(row.selected_nonroot)


@pytest.mark.parametrize("mode", HYBRID_PULL_MODES)
def test_current_value_cannot_change_same_cut_pull(mode: str) -> None:
    clean = _run(mode)
    row = next(item for item in clean.step_rows if item.pull_requested is not None)
    values = _fixture()["raw_values"].copy()
    values[row.current_step] += np.asarray((800., -600., 400., -200.))
    changed = _run(mode, raw_values=values)

    assert changed.step_rows[row.ordinal].pull_requested == row.pull_requested
    assert changed.step_rows[row.ordinal].pull_receiver_age == row.pull_receiver_age


@pytest.mark.parametrize("mode", HYBRID_PULL_MODES)
def test_current_availability_cannot_change_same_cut_pull(mode: str) -> None:
    clean = _run(mode)
    row = next(item for item in clean.step_rows
               if item.pull_requested is not None and item.pull_observed)
    mask = _fixture()["observed"].copy()
    mask[row.current_step, row.pull_requested] = False
    changed = _run(mode, observed=mask)
    changed_row = changed.step_rows[row.ordinal]

    assert changed_row.pull_requested == row.pull_requested
    assert not changed_row.pull_observed
    assert row.pull_requested not in changed_row.selected_nonroot


def _seed_pair_with_delivery_difference(mode: str):
    results = [_run(mode, transport_seed=seed) for seed in range(16)]
    for left_index, left in enumerate(results):
        for right in results[left_index + 1:]:
            deliveries = tuple(row.delivered_nonroot for row in left.step_rows)
            other = tuple(row.delivered_nonroot for row in right.step_rows)
            if deliveries != other:
                return left, right
    raise AssertionError("synthetic hybrid transport seeds did not vary")


@pytest.mark.parametrize("mode", HYBRID_PULL_MODES)
def test_delivery_outcome_can_change_only_a_later_pull(mode: str) -> None:
    left, right = _seed_pair_with_delivery_difference(mode)
    difference = next(
        index for index, (a, b) in enumerate(zip(left.step_rows, right.step_rows))
        if a.delivered_nonroot != b.delivered_nonroot
    )

    assert tuple(row.pull_requested for row in left.step_rows[:difference + 1]) == tuple(
        row.pull_requested for row in right.step_rows[:difference + 1]
    )


@pytest.mark.parametrize("mode", HYBRID_PULL_MODES)
def test_future_values_cannot_change_action_prefix(mode: str) -> None:
    values = _fixture()["raw_values"]
    poisoned = values.copy()
    poisoned[8:] += np.asarray((900., -700., 500., -300.))
    clean = _run(mode, raw_values=values)
    changed = _run(mode, raw_values=poisoned)

    assert tuple(step.selected for step in clean.source_trace.steps[:8]) == tuple(
        step.selected for step in changed.source_trace.steps[:8]
    )
    assert tuple(row.pull_requested for row in clean.step_rows[:8]) == tuple(
        row.pull_requested for row in changed.step_rows[:8]
    )


def test_observed_nonduplicate_pull_updates_sender_attempt_cache() -> None:
    result = _run("receiver_age_covariance")
    row = next(item for item in result.step_rows
               if item.pull_observed and not item.pull_duplicate_local
               and item.ordinal + 1 < len(result.step_rows))
    following = result.step_rows[row.ordinal + 1]

    assert row.pull_requested in row.selected_nonroot
    assert row.pull_requested not in following.local_push_nonroot


def test_push_and_pull_can_keep_independent_sender_caches() -> None:
    coupled = _run("receiver_age_covariance")
    independent = _run(
        "receiver_age_covariance", pull_updates_local_push_cache=False,
    )

    assert not independent.pull_updates_local_push_cache
    assert independent.source_trace.action_sha256 != coupled.source_trace.action_sha256
    assert independent.local_push_reports >= coupled.local_push_reports


def test_batch_transport_poison_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    original = hybrid_module.simulate_directed_aggregate_v2

    def poisoned(tree, packets, **kwargs):
        rows = tuple(packets)
        result = original(tree, rows, **kwargs)
        if len(rows) > 5:
            return replace(
                result, totals=replace(result.totals, tx_bytes=result.totals.tx_bytes + 1),
            )
        return result

    monkeypatch.setattr(hybrid_module, "simulate_directed_aggregate_v2", poisoned)
    with pytest.raises(AssertionError, match="transport drifted"):
        _run("receiver_age_covariance")


def test_batch_prediction_poison_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    original = hybrid_module.run_link_mechanism

    def poisoned(**kwargs):
        linked = original(**kwargs)
        predictions = linked.decoded.predictions.copy()
        predictions[0, 0] += 1e-4
        return replace(linked, decoded=replace(linked.decoded, predictions=predictions))

    monkeypatch.setattr(hybrid_module, "run_link_mechanism", poisoned)
    with pytest.raises(AssertionError, match="prediction replay drifted"):
        _run("receiver_material_risk")


def test_invalid_cut_and_nonidentity_material_proxy_fail_closed() -> None:
    with pytest.raises(ValueError, match="input"):
        _run("receiver_age_covariance", indices=np.asarray((0, 1, 3, 4)))
    model = replace(_model(), transform="log1p")
    with pytest.raises(ValueError, match="material-risk"):
        _run("receiver_material_risk", model=model)
