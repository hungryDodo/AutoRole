from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from autorole.data.beijing_pm25_active_access import AccessCondition, run_active_access_arm
from autorole.data.beijing_pm25_hybrid_sampling import freeze_hybrid_actions
from autorole.data.beijing_pm25_loss import LossSpec
from autorole.data.beijing_pm25_persistence_hazard import (
    PROBABILITY_CUTOFF,
    PersistenceHazardModel,
    _auc,
    fit_persistence_hazard,
    freeze_future_next_report_oracle,
    freeze_hazard_actions,
    run_hazard_arm,
    run_persistence_oracle_arm,
)

from test_beijing_pm25_hybrid_sampling import _graph, _model, _trace, _trigger


def _fitted():
    trace = _trace()
    trigger = _trigger(trace)
    source = freeze_hybrid_actions(
        trace,
        trigger,
        _graph(),
        trace.timestamps[45],
        trace.timestamps[90],
        policy="local_burst1",
        threshold_scale=0.2,
    )
    severity = fit_persistence_hazard(trace, trigger, source, mode="severity_only")
    recurrent = fit_persistence_hazard(trace, trigger, source, mode="severity_run")
    return trace, trigger, source, severity, recurrent


def test_tied_auc_uses_average_ranks() -> None:
    labels = np.asarray([0.0, 1.0, 0.0, 1.0])
    probabilities = np.asarray([0.2, 0.2, 0.8, 0.8])
    assert _auc(labels, probabilities) == pytest.approx(0.5)


def test_hazard_fit_is_deterministic_fit_only_and_mode_specific() -> None:
    trace, trigger, source, severity, recurrent = _fitted()
    assert severity.probability_cutoff == recurrent.probability_cutoff == PROBABILITY_CUTOFF
    assert severity.fit_examples == recurrent.fit_examples > 100
    assert severity.sha256 != recurrent.sha256
    assert recurrent.fit_auc > severity.fit_auc
    assert fit_persistence_hazard(
        trace, trigger, source, mode="severity_run",
    ) == recurrent

    values = trace.values.copy()
    values[100:, :] = 1.0e9
    values.setflags(write=False)
    poisoned = replace(trace, values=values)
    assert fit_persistence_hazard(
        poisoned, trigger, source, mode="severity_run",
    ) == recurrent


def test_inactive_current_value_cannot_change_hazard_actions() -> None:
    trace, trigger, _, _, model = _fitted()
    actions = freeze_hazard_actions(
        trace, trigger, model, trace.timestamps[90], trace.timestamps[150],
        threshold_scale=0.2,
    )
    position = next(
        offset for offset, step in enumerate(actions.steps[2:-1], start=2)
        if set(range(12)) - set(step.active)
    )
    node = min(set(range(12)) - set(actions.steps[position].active))
    values = trace.values.copy()
    values[actions.steps[position].current_index, node] = 1.0e9
    values.setflags(write=False)
    poisoned = freeze_hazard_actions(
        replace(trace, values=values), trigger, model,
        trace.timestamps[90], trace.timestamps[150], threshold_scale=0.2,
    )
    assert poisoned == actions


def test_active_current_value_changes_reporting_then_only_next_cut_roster() -> None:
    trace, trigger, _, _, model = _fitted()
    actions = freeze_hazard_actions(
        trace, trigger, model, trace.timestamps[90], trace.timestamps[150],
        threshold_scale=0.2,
    )
    position = next(
        offset for offset, step in enumerate(actions.steps[2:-1], start=2)
        if step.silent
    )
    node = actions.steps[position].silent[0]
    values = trace.values.copy()
    values[actions.steps[position].current_index, node] = 1.0e6
    values.setflags(write=False)
    changed = freeze_hazard_actions(
        replace(trace, values=values), trigger, model,
        trace.timestamps[90], trace.timestamps[150], threshold_scale=0.2,
    )
    assert changed.steps[position].active == actions.steps[position].active
    assert node in changed.steps[position].measurements
    assert node in changed.steps[position + 1].active
    assert changed.steps[position - 1] == actions.steps[position - 1]


def test_hazard_has_periodic_floor_and_no_implicit_bootstrap_lease() -> None:
    trace, trigger, _, _, model = _fitted()
    actions = freeze_hazard_actions(
        trace, trigger, model, trace.timestamps[90], trace.timestamps[150],
        threshold_scale=0.2,
    )
    assert actions.steps[0].active == tuple(range(12))
    assert actions.steps[1].active == tuple(node for node in range(12) if (1 + node) % 4 == 0)
    for position, step in enumerate(actions.steps[1:], start=1):
        periodic = {node for node in range(12) if (position + node) % 4 == 0}
        assert periodic <= set(step.active)


def test_future_report_oracle_preserves_reports_and_removes_only_wasted_wakes() -> None:
    trace, trigger, _, _, _ = _fitted()
    fixed = freeze_hybrid_actions(
        trace, trigger, _graph(), trace.timestamps[90], trace.timestamps[150],
        policy="local_burst1", threshold_scale=0.2,
    )
    oracle = freeze_future_next_report_oracle(trace, trigger, fixed)
    assert not oracle.admission_eligible and oracle.privileged
    assert tuple(step.measurements for step in oracle.steps) == tuple(
        step.measurements for step in fixed.steps
    )
    assert all(set(left.active) <= set(right.active) for left, right in zip(oracle.steps, fixed.steps))
    assert sum(len(step.active) for step in oracle.steps) < sum(len(step.active) for step in fixed.steps)


def test_future_report_oracle_is_an_ineligible_same_cut_ceiling() -> None:
    trace, trigger, _, _, _ = _fitted()
    fixed = freeze_hybrid_actions(
        trace, trigger, _graph(), trace.timestamps[90], trace.timestamps[150],
        policy="local_burst1", threshold_scale=0.2,
    )
    oracle = freeze_future_next_report_oracle(trace, trigger, fixed)
    position = next(
        offset for offset, step in enumerate(fixed.steps[2:-1], start=2)
        if step.silent and step.silent[0] not in {
            node for node in range(12) if (offset + node) % 4 == 0
        }
    )
    node = fixed.steps[position].silent[0]
    values = trace.values.copy()
    values[fixed.steps[position].current_index, node] = 1.0e6
    values.setflags(write=False)
    changed_fixed = freeze_hybrid_actions(
        replace(trace, values=values), trigger, _graph(),
        trace.timestamps[90], trace.timestamps[150],
        policy="local_burst1", threshold_scale=0.2,
    )
    changed = freeze_future_next_report_oracle(replace(trace, values=values), trigger, changed_fixed)
    assert node not in oracle.steps[position].active
    assert node in changed.steps[position].active


def test_future_report_oracle_received_only_replays_fixed_measurements_exactly() -> None:
    trace, trigger, _, _, _ = _fitted()
    fixed = freeze_hybrid_actions(
        trace, trigger, _graph(), trace.timestamps[90], trace.timestamps[150],
        policy="local_burst1", threshold_scale=0.2,
    )
    oracle = freeze_future_next_report_oracle(trace, trigger, fixed)
    condition = AccessCondition("dedicated", LossSpec(0.9, 1))
    oracle_row, _ = run_persistence_oracle_arm(
        trace, _model(), trigger, oracle, condition, "received_only",
        transport_seed=7, outcome_namespace="oracle-test-v1",
    )
    source_row, _ = run_active_access_arm(
        trace, _model(), trigger, fixed, condition, "received_only",
        transport_seed=7, outcome_namespace="oracle-test-v1",
    )
    assert oracle_row["full_field_mse"] == source_row["full_field_mse"]
    assert oracle_row["measurement_frames_requested"] == source_row["measurement_frames_requested"]
    assert oracle_row["sensing_attempts"] < source_row["sensing_attempts"]
    assert oracle_row["admission_eligible"] is False


def test_probability_cutoff_is_inclusive_and_not_swept() -> None:
    model = PersistenceHazardModel(
        "severity_only", (0.0, 0.0), (0.0,), (1.0,), 0.01,
        PROBABILITY_CUTOFF, 100, 0.5, 0.5, 0.25, "0" * 64,
    )
    assert model.probability(1.0, 0) == 0.5
    trace, trigger = _trace(), _trigger(_trace())
    actions = freeze_hazard_actions(
        trace, trigger, model, trace.timestamps[90], trace.timestamps[150],
        threshold_scale=0.2,
    )
    assert actions.hazard_decisions == actions.wake_decisions > 0


def test_decoder_factor_preserves_action_transport_and_work() -> None:
    trace, trigger, _, _, model = _fitted()
    actions = freeze_hazard_actions(
        trace, trigger, model, trace.timestamps[90], trace.timestamps[150],
        threshold_scale=0.2,
    )
    rows = [
        run_hazard_arm(
            trace, _model(), trigger, actions,
            AccessCondition("dedicated", LossSpec(0.9, 1)), decoder,
            transport_seed=91, outcome_namespace="hazard-test-v1",
        )[0]
        for decoder in ("received_only", "naive_silence", "loss_label_oracle")
    ]
    exact = (
        "action_sha256", "transport_sha256", "sensing_attempts", "successful_senses",
        "measurement_frames_requested", "status_frames_requested", "total_tx_bytes",
        "total_rx_bytes", "total_listener_slot_node_units", "maximum_endpoint_tx_bytes",
        "maximum_endpoint_rx_bytes", "hazard_model_sha256", "hazard_decisions",
        "wake_decisions", "mean_hazard_probability",
    )
    for field in exact:
        assert len({str(row[field]) for row in rows}) == 1
    assert rows[0]["admission_eligible"] is rows[1]["admission_eligible"] is True
    assert rows[2]["admission_eligible"] is False


def test_invalid_hazard_inputs_fail_closed() -> None:
    trace, trigger, source, _, _ = _fitted()
    with pytest.raises(ValueError, match="fit request"):
        fit_persistence_hazard(trace, trigger, source, mode="future")
    with pytest.raises(ValueError, match="local-burst1"):
        fit_persistence_hazard(
            trace, trigger, replace(source, policy="local_burst2"), mode="severity_run",
        )
    with pytest.raises(ValueError, match="event domain"):
        PersistenceHazardModel(
            "severity_only", (0.0, 1.0), (0.0,), (1.0,), 0.01,
            PROBABILITY_CUTOFF, 100, 0.5, 0.5, 0.25, "0" * 64,
        ).probability(0.9, 0)
