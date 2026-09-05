from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import pytest

from autorole.data.beijing_pm25 import BeijingPM25Trace, STATIONS
from autorole.data.beijing_pm25_access import fit_shared_trigger, run_access_arm
from autorole.data.beijing_pm25_loss import (
    LossSpec,
    freeze_event_actions,
    freeze_periodic_actions,
    run_lossy_arm,
)
from autorole.data.beijing_pm25_state_space import ForecastModel


def _model() -> ForecastModel:
    weights = np.eye(12) * 0.72 + (np.ones((12, 12)) - np.eye(12)) * 0.018
    return ForecastModel(
        mean=np.ones(12) * 30.0,
        scale=np.ones(12) * 10.0,
        weights=weights,
        bias=np.zeros(12),
        diagonal_weights=np.ones(12) * 0.76,
        diagonal_bias=np.zeros(12),
        leverage=np.sum(weights**2, axis=1),
        process_covariance=np.eye(12) * 0.08 + 0.01,
        measurement_variance=np.ones(12) * 0.01,
        local_residual_variance=np.ones(12) * 0.12,
        fit_pairs=500,
    )


def _trace(hours: int = 120) -> BeijingPM25Trace:
    start = datetime(2020, 1, 1)
    time = np.arange(hours, dtype=float)[:, None]
    node = np.arange(12, dtype=float)[None, :]
    values = (
        np.sin(time * 0.17) + 0.35 * np.cos(time * 0.043)
        + 0.15 * np.sin(time * 0.11 + node * 0.41) + node * 0.015
    )
    observed = np.ones_like(values, dtype=bool)
    observed[51, 2] = False
    observed[74:77, 7] = False
    values[~observed] = np.nan
    values.setflags(write=False)
    observed.setflags(write=False)
    return BeijingPM25Trace(
        tuple(start + timedelta(hours=offset) for offset in range(hours)),
        STATIONS, values, observed, {"synthetic_fixture": True},
    )


def _trigger(trace: BeijingPM25Trace):
    return fit_shared_trigger(
        trace, trace.timestamps[0], trace.timestamps[35],
        trace.timestamps[35], trace.timestamps[70], ridge=0.01,
    )


def _window(trace: BeijingPM25Trace) -> tuple[datetime, datetime]:
    return trace.timestamps[70], trace.timestamps[115]


@pytest.mark.parametrize("probability", [-0.1, 1.1])
def test_loss_spec_rejects_invalid_probability(probability: float) -> None:
    with pytest.raises(ValueError, match="probability"):
        LossSpec(probability, 0)


def test_event_actions_are_frozen_before_transport_and_prefix_causal() -> None:
    trace = _trace()
    start, stop = _window(trace)
    original = freeze_event_actions(trace, _trigger(trace), start, stop)
    poison = trace.values.copy()
    poison[100:] = 1.0e9
    poison[~trace.observed] = np.nan
    poison.setflags(write=False)
    changed = replace(trace, values=poison)
    other = freeze_event_actions(changed, _trigger(trace), start, stop)
    assert original.steps[:29] == other.steps[:29]
    assert original.action_sha256 != other.action_sha256
    for spec in (LossSpec(0.0, 0), LossSpec(0.9, 0), LossSpec(1.0, 1)):
        row, _ = run_lossy_arm(
            trace, _model(), _trigger(trace), original, "received_only", spec,
            transport_seed=17, outcome_namespace="fixture-v1",
        )
        assert row["action_sha256"] == original.action_sha256


@pytest.mark.parametrize(
    "decoder,parent_arm",
    [
        ("naive_silence", "shared_r25_status_slots"),
        ("loss_label_oracle", "shared_r25_status_slots"),
        ("received_only", "shared_r25_status_received_slots"),
    ],
)
def test_reliable_event_replay_matches_parent_decoder(
    decoder: str, parent_arm: str,
) -> None:
    trace, model = _trace(), _model()
    trigger = _trigger(trace)
    start, stop = _window(trace)
    actions = freeze_event_actions(trace, trigger, start, stop)
    row, daily = run_lossy_arm(
        trace, model, trigger, actions, decoder, LossSpec(1.0, 0),
        transport_seed=5, outcome_namespace="fixture-v1",
    )
    parent, parent_daily = run_access_arm(
        trace, model, trigger, start, stop, parent_arm, (0, 4, 8),
    )
    assert row["full_field_mse"] == pytest.approx(parent["full_field_mse"], abs=1e-14)
    assert row["unreported_cell_mse"] == pytest.approx(
        parent["unreported_cell_mse"], abs=1e-14,
    )
    assert daily == pytest.approx(parent_daily, abs=1e-14)
    assert row["sensor_tx_bytes"] == parent["tx_frame_bytes"]
    assert row["sink_rx_bytes"] == parent["rx_frame_bytes"]
    assert row["sink_listen_slots"] == parent["sink_listen_slots"]


def test_reliable_periodic_replay_matches_parent() -> None:
    trace, model = _trace(), _model()
    trigger = _trigger(trace)
    start, stop = _window(trace)
    actions = freeze_periodic_actions(trace, start, stop)
    row, daily = run_lossy_arm(
        trace, model, trigger, actions, "received_only", LossSpec(1.0, 0),
        transport_seed=5, outcome_namespace="fixture-v1",
    )
    parent, parent_daily = run_access_arm(
        trace, model, trigger, start, stop, "periodic_k3_slots", (0, 4, 8),
    )
    assert row["full_field_mse"] == pytest.approx(parent["full_field_mse"], abs=1e-14)
    assert daily == pytest.approx(parent_daily, abs=1e-14)
    assert row["sensor_tx_bytes"] == parent["tx_frame_bytes"]


def test_decoder_variants_share_exact_action_and_transport_tapes() -> None:
    trace, model = _trace(), _model()
    trigger = _trigger(trace)
    actions = freeze_event_actions(trace, trigger, *_window(trace))
    rows = [
        run_lossy_arm(
            trace, model, trigger, actions, decoder, LossSpec(0.73, 1),
            transport_seed=912, outcome_namespace="paired-v1",
        )[0]
        for decoder in ("naive_silence", "received_only", "loss_label_oracle")
    ]
    assert len({row["action_sha256"] for row in rows}) == 1
    assert len({row["transport_sha256"] for row in rows}) == 1
    for field in (
        "measurement_frames_requested", "status_frames_requested",
        "measurement_tx_attempts", "status_tx_attempts", "retry_attempts",
        "failed_frames", "sensor_tx_bytes", "sink_rx_bytes",
        "sink_ack_tx_bytes", "sensor_ack_rx_bytes", "sink_listen_slots",
        "sensor_ack_listen_slots", "maximum_node_tx_attempts",
    ):
        assert len({row[field] for row in rows}) == 1
    assert rows[2]["privileged_loss_label"] is True
    assert rows[2]["admission_eligible"] is False


def test_complete_loss_exposes_silence_state_ambiguity() -> None:
    trace, model = _trace(), _model()
    trigger = _trigger(trace)
    actions = freeze_event_actions(trace, trigger, *_window(trace))
    rows = {
        decoder: run_lossy_arm(
            trace, model, trigger, actions, decoder, LossSpec(0.0, 0),
            transport_seed=1, outcome_namespace="all-lost-v1",
        )[0]
        for decoder in ("naive_silence", "received_only", "loss_label_oracle")
    }
    assert rows["naive_silence"]["full_field_mse"] == rows["received_only"]["full_field_mse"]
    assert rows["loss_label_oracle"]["full_field_mse"] != rows["received_only"]["full_field_mse"]
    assert rows["received_only"]["reports_received"] == 0
    assert rows["received_only"]["failed_frames"] > 0


def test_retry_accounting_is_explicit_at_zero_success() -> None:
    trace, model = _trace(), _model()
    trigger = _trigger(trace)
    actions = freeze_periodic_actions(trace, *_window(trace))
    row, _ = run_lossy_arm(
        trace, model, trigger, actions, "received_only", LossSpec(0.0, 1),
        transport_seed=9, outcome_namespace="all-lost-v1",
    )
    logical = row["measurement_frames_requested"] + row["status_frames_requested"]
    assert row["measurement_tx_attempts"] + row["status_tx_attempts"] == 2 * logical
    assert row["retry_attempts"] == logical
    assert row["failed_frames"] == logical
    assert row["sink_ack_tx_bytes"] == row["sensor_ack_rx_bytes"] == 0
    assert row["sensor_ack_listen_slots"] == 2 * logical


def test_semantic_loss_key_is_arm_order_independent() -> None:
    trace, model = _trace(), _model()
    trigger = _trigger(trace)
    actions = freeze_event_actions(trace, trigger, *_window(trace))
    args = dict(transport_seed=991, outcome_namespace="order-v1")
    first = run_lossy_arm(
        trace, model, trigger, actions, "naive_silence", LossSpec(0.81, 1), **args,
    )[0]
    _ = run_lossy_arm(
        trace, model, trigger, freeze_periodic_actions(trace, *_window(trace)),
        "received_only", LossSpec(0.81, 1), **args,
    )
    second = run_lossy_arm(
        trace, model, trigger, actions, "loss_label_oracle", LossSpec(0.81, 1), **args,
    )[0]
    assert first["transport_sha256"] == second["transport_sha256"]
    assert first["action_sha256"] == second["action_sha256"]
