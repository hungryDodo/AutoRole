from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from autorole.data.beijing_pm25_active_access import AccessCondition, run_active_access_arm
from autorole.data.beijing_pm25_hybrid_attribution import (
    freeze_periodic_event_actions,
    freeze_report_all_view,
)
from autorole.data.beijing_pm25_hybrid_sampling import freeze_hybrid_actions
from autorole.data.beijing_pm25_loss import LossSpec

from test_beijing_pm25_hybrid_sampling import _graph, _model, _trace, _trigger


def _actions():
    trace = _trace()
    trigger = _trigger(trace)
    start, stop = trace.timestamps[90], trace.timestamps[150]
    no_burst = freeze_periodic_event_actions(
        trace, trigger, start, stop, threshold_scale=0.4,
    )
    burst = freeze_hybrid_actions(
        trace, trigger, _graph(), start, stop,
        policy="local_burst1", threshold_scale=0.4,
    )
    report_all = freeze_report_all_view(trace, burst)
    return trace, trigger, no_burst, burst, report_all


def test_no_burst_uses_exact_periodic_floor_and_never_reads_inactive_current() -> None:
    trace, trigger, actions, _, _ = _actions()
    for position, step in enumerate(actions.steps[1:], start=1):
        assert step.active == tuple(node for node in range(12) if (position + node) % 4 == 0)
    step = actions.steps[5]
    inactive = sorted(set(range(12)) - set(step.active))
    values = trace.values.copy()
    values[step.current_index, inactive] = 1.0e9
    values.setflags(write=False)
    changed = freeze_periodic_event_actions(
        replace(trace, values=values), trigger,
        trace.timestamps[90], trace.timestamps[150], threshold_scale=0.4,
    )
    assert changed == actions


def test_report_all_preserves_burst_roster_and_binds_source_action() -> None:
    trace, _, _, burst, report_all = _actions()
    assert report_all.source_action_sha256 == burst.action_sha256
    assert tuple(step.active for step in report_all.steps) == tuple(step.active for step in burst.steps)
    assert any(step.silent for step in burst.steps)
    for step in report_all.steps:
        assert not step.silent
        assert step.measurements == tuple(
            node for node in step.active if trace.observed[step.current_index, node]
        )


def test_event_decoders_share_exact_action_transport_and_work() -> None:
    trace, trigger, actions, _, _ = _actions()
    rows = []
    for decoder in ("received_only", "naive_silence", "loss_label_oracle"):
        row, _ = run_active_access_arm(
            trace, _model(), trigger, actions,
            AccessCondition("dedicated", LossSpec(0.9, 1)), decoder,
            transport_seed=9, outcome_namespace="hybrid-attribution-test-v1",
        )
        rows.append(row)
    exact = (
        "action_sha256", "transport_sha256", "sensing_attempts", "successful_senses",
        "measurement_frames_requested", "status_frames_requested", "measurement_tx_attempts",
        "status_tx_attempts", "retry_attempts", "failed_frames", "total_tx_bytes",
        "total_rx_bytes", "total_listener_slot_node_units", "maximum_endpoint_tx_bytes",
        "maximum_endpoint_rx_bytes",
    )
    for field in exact:
        assert len({str(row[field]) for row in rows}) == 1
    assert rows[2]["admission_eligible"] is False
    assert rows[0]["admission_eligible"] is rows[1]["admission_eligible"] is True


def test_report_all_is_received_only_and_pays_for_every_available_active_sample() -> None:
    trace, trigger, _, burst, report_all = _actions()
    row, _ = run_active_access_arm(
        trace, _model(), trigger, report_all,
        AccessCondition("dedicated", LossSpec(1.0, 0)), "received_only",
        transport_seed=1, outcome_namespace="hybrid-attribution-test-v1",
    )
    assert row["measurement_frames_requested"] == sum(
        len(step.measurements) for step in report_all.steps
    )
    assert row["measurement_frames_requested"] > sum(len(step.measurements) for step in burst.steps)
    with pytest.raises(ValueError, match="decoder"):
        run_active_access_arm(
            trace, _model(), trigger, report_all,
            AccessCondition("dedicated", LossSpec(1.0, 0)), "naive_silence",
            transport_seed=1, outcome_namespace="hybrid-attribution-test-v1",
        )


def test_report_all_rejects_unbound_or_ineligible_source() -> None:
    trace, _, no_burst, _, _ = _actions()
    with pytest.raises(ValueError, match="local-burst1"):
        freeze_report_all_view(trace, no_burst)
