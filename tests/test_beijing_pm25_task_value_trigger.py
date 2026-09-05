from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from autorole.data.beijing_pm25_active_access import AccessCondition
from autorole.data.beijing_pm25_hybrid_sampling import freeze_hybrid_actions
from autorole.data.beijing_pm25_loss import LossSpec
from autorole.data.beijing_pm25_task_value_trigger import (
    CALIBRATION_BLOCK_STEPS,
    FEATURE_NAMES,
    MODEL_MODES,
    fit_robust_wake_cutoff,
    fit_wake_value_model,
    freeze_wake_value_actions,
    run_wake_value_arm,
)

from test_beijing_pm25_hybrid_sampling import _graph, _model, _trace, _trigger


def _fitted():
    trace = _trace()
    trigger = _trigger(trace)
    source = freeze_hybrid_actions(
        trace, trigger, _graph(), trace.timestamps[45], trace.timestamps[90],
        policy="local_burst1", threshold_scale=0.2,
    )
    models = {
        mode: fit_wake_value_model(trace, trigger, _model(), source, mode=mode)
        for mode in MODEL_MODES
    }
    return trace, trigger, source, models


def test_models_are_deterministic_fit_only_and_bind_task_value() -> None:
    trace, trigger, source, models = _fitted()
    context, task = models["contextual_report"], models["task_value_weighted"]
    assert len(FEATURE_NAMES) == 21
    assert context.fit_examples == task.fit_examples > 100
    assert context.mean_positive_weight == 1.0
    assert task.mean_positive_weight > 1.0
    assert task.positive_value_median > 0
    assert 0 < task.fit_task_value_positive_fraction < task.fit_positive_fraction
    assert 0 < task.positive_label_nonpositive_value_fraction < 1
    assert context.sha256 != task.sha256
    assert fit_wake_value_model(
        trace, trigger, _model(), source, mode="task_value_weighted",
    ) == task

    values = trace.values.copy()
    values[100:, :] = 1.0e9
    values.setflags(write=False)
    assert fit_wake_value_model(
        replace(trace, values=values), trigger, _model(), source,
        mode="task_value_weighted",
    ) == task


@pytest.mark.parametrize("mode", MODEL_MODES)
def test_fit_only_block_calibration_is_deterministic_and_respects_every_block(mode: str) -> None:
    trace, trigger, source, models = _fitted()
    args = (
        trace, trigger, models[mode], source,
        trace.timestamps[45], trace.timestamps[90],
    )
    calibration, actions = fit_robust_wake_cutoff(
        *args, threshold_scale=0.2, sensing_ratio_cap=0.85,
        block_steps=10, quantile_count=20,
    )
    repeated, repeated_actions = fit_robust_wake_cutoff(
        *args, threshold_scale=0.2, sensing_ratio_cap=0.85,
        block_steps=10, quantile_count=20,
    )
    assert calibration == repeated
    assert actions == repeated_actions
    assert calibration.maximum_block_sensing_ratio <= 0.85
    assert calibration.action_sha256 == actions.action_sha256
    assert 0 < calibration.overall_fit_sensing_ratio <= 0.85


def test_inactive_current_value_is_outside_causal_wake_policy() -> None:
    trace, trigger, _, models = _fitted()
    actions = freeze_wake_value_actions(
        trace, trigger, models["contextual_report"],
        trace.timestamps[90], trace.timestamps[150],
        threshold_scale=0.2, wake_cutoff=0.5,
    )
    position = next(
        offset for offset, step in enumerate(actions.steps[2:-1], start=2)
        if set(range(12)) - set(step.active)
    )
    node = min(set(range(12)) - set(actions.steps[position].active))
    values = trace.values.copy()
    values[actions.steps[position].current_index, node] = 1.0e9
    values.setflags(write=False)
    changed = freeze_wake_value_actions(
        replace(trace, values=values), trigger, models["contextual_report"],
        trace.timestamps[90], trace.timestamps[150],
        threshold_scale=0.2, wake_cutoff=0.5,
    )
    assert changed == actions


def test_wake_action_has_periodic_floor_and_no_bootstrap_lease() -> None:
    trace, trigger, _, models = _fitted()
    actions = freeze_wake_value_actions(
        trace, trigger, models["task_value_weighted"],
        trace.timestamps[90], trace.timestamps[150],
        threshold_scale=0.2, wake_cutoff=0.5,
    )
    assert actions.steps[0].active == tuple(range(12))
    assert actions.steps[1].active == tuple(node for node in range(12) if (1 + node) % 4 == 0)
    for position, step in enumerate(actions.steps[1:], start=1):
        assert {node for node in range(12) if (position + node) % 4 == 0} <= set(step.active)


def test_decoder_pair_preserves_actions_transport_and_work() -> None:
    trace, trigger, _, models = _fitted()
    actions = freeze_wake_value_actions(
        trace, trigger, models["task_value_weighted"],
        trace.timestamps[90], trace.timestamps[150],
        threshold_scale=0.2, wake_cutoff=0.5,
    )
    rows = [
        run_wake_value_arm(
            trace, _model(), trigger, actions,
            AccessCondition("dedicated", LossSpec(0.9, 1)), decoder,
            transport_seed=11, outcome_namespace="wake-value-test-v1",
        )[0]
        for decoder in ("received_only", "naive_silence")
    ]
    exact = (
        "action_sha256", "transport_sha256", "sensing_attempts", "successful_senses",
        "measurement_frames_requested", "status_frames_requested", "total_tx_bytes",
        "total_rx_bytes", "total_listener_slot_node_units", "maximum_endpoint_tx_bytes",
        "maximum_endpoint_rx_bytes", "wake_model_sha256", "wake_cutoff",
        "scored_reports", "extra_wakes",
    )
    for field in exact:
        assert rows[0][field] == rows[1][field]
    assert rows[0]["admission_eligible"] is rows[1]["admission_eligible"] is True


def test_invalid_model_calibration_and_action_requests_fail_closed() -> None:
    trace, trigger, source, models = _fitted()
    with pytest.raises(ValueError, match="fit request"):
        fit_wake_value_model(trace, trigger, _model(), source, mode="future")
    with pytest.raises(ValueError, match="calibration request"):
        fit_robust_wake_cutoff(
            trace, trigger, models["contextual_report"], source,
            trace.timestamps[45], trace.timestamps[90], threshold_scale=0.2,
            sensing_ratio_cap=1.0,
        )
    shifted = freeze_hybrid_actions(
        trace, trigger, _graph(), trace.timestamps[90], trace.timestamps[135],
        policy="local_burst1", threshold_scale=0.2,
    )
    with pytest.raises(ValueError, match="not paired"):
        fit_robust_wake_cutoff(
            trace, trigger, models["contextual_report"], shifted,
            trace.timestamps[45], trace.timestamps[90], threshold_scale=0.2,
            sensing_ratio_cap=0.85, block_steps=10, quantile_count=20,
        )
    with pytest.raises(ValueError, match="action request"):
        freeze_wake_value_actions(
            trace, trigger, models["contextual_report"],
            trace.timestamps[90], trace.timestamps[150],
            threshold_scale=0.2, wake_cutoff=1.1,
        )
    assert CALIBRATION_BLOCK_STEPS == 672
