from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from autorole.data.indoor_spatial_patterns_active_roles import (
    ActiveRoleSpec,
    build_active_role_trace,
    decode_active_role_trace,
    fit_active_role_model,
)
from autorole.data.indoor_spatial_patterns_reporting import fit_field_model


def _field(rows: int = 360, nodes: int = 13) -> np.ndarray:
    time = np.arange(rows, dtype=np.float64)
    common = 21.0 + 1.2 * np.sin(time / 37.0) + 0.4 * np.sin(time / 11.0)
    values = np.empty((rows, nodes), dtype=np.float64)
    for node in range(nodes):
        values[:, node] = (
            common
            + 0.08 * node
            + 0.25 * np.sin(time / (8.0 + node * 0.2) + node)
        )
    return values


def _inputs() -> tuple[np.ndarray, object, ActiveRoleSpec, object]:
    values = _field()
    field = fit_field_model(values[:200])
    spec = ActiveRoleSpec(node_count=13, active_count=8, epoch_steps=12)
    model = fit_active_role_model(values[:200], field, spec)
    return values, field, spec, model


def test_fit_model_freezes_q7_and_static_priority_parameters() -> None:
    _, field, spec, model = _inputs()
    assert model.field is field
    assert model.q7_scale.shape == (13,)
    assert model.static_gain.shape == (13, 13)
    assert model.priority_weight.shape == (13,)
    assert model.priority_codec.upper_scale > model.priority_codec.lower_scale > 0
    assert len(model.fit_static_nodes) == 8
    assert np.all(model.q7_scale > 0)
    assert not model.q7_scale.flags.writeable
    expected = spec.gain_damping * field.initial_covariance / (
        np.diag(field.initial_covariance) + field.measurement_variance
    )[None, :]
    np.testing.assert_allclose(model.static_gain, expected)


@pytest.mark.parametrize(
    ("role_policy", "report_policy"),
    [
        ("persistent_covariance", "local_voi"),
        ("persistent_covariance", "local_voi_timer2"),
        ("persistent_covariance", "local_voi_timer4"),
        ("persistent_covariance", "local_voi_timer8"),
        ("persistent_covariance", "covariance_greedy"),
        ("covariance_no_hysteresis", "local_voi"),
        ("periodic_rotation", "local_voi"),
        ("fit_static", "local_voi"),
        ("persistent_covariance", "periodic"),
        ("persistent_covariance", "oldest"),
    ],
)
def test_all_frozen_role_and_report_factors_are_exact_and_replayable(
    role_policy: str, report_policy: str
) -> None:
    values, _, spec, model = _inputs()
    trace = build_active_role_trace(
        values, model, spec, role_policy=role_policy, report_policy=report_policy
    )
    result = decode_active_role_trace(values, model, spec, trace, block_steps=24)
    assert trace.actions.shape == values.shape
    assert np.all(trace.active[1:].sum(axis=1) == 8)
    assert all(
        int(trace.actions[step].sum()) == spec.reports_at(step)
        for step in range(1, len(values))
    )
    assert result.summary["full_n"] == (len(values) - 1) * 13
    assert result.summary["reported_n"] + result.summary["unreported_n"] == result.summary[
        "full_n"
    ]
    assert result.summary["steady_reports"] == int(trace.actions[1:].sum())
    assert result.summary["active_sensing_node_bins"] == (len(values) - 1) * 8
    assert result.summary["report_frame_bytes"] == int(trace.actions[1:].sum()) * 11


def test_inactive_current_values_are_never_read_by_action_builder() -> None:
    values, _, spec, model = _inputs()
    trace = build_active_role_trace(
        values,
        model,
        spec,
        role_policy="persistent_covariance",
        report_policy="local_voi",
    )
    poisoned = values.copy()
    poisoned[1:][~trace.active[1:]] = np.nan
    repeated = build_active_role_trace(
        poisoned,
        model,
        spec,
        role_policy="persistent_covariance",
        report_policy="local_voi",
    )
    np.testing.assert_array_equal(repeated.active, trace.active)
    np.testing.assert_array_equal(repeated.actions, trace.actions)
    np.testing.assert_array_equal(repeated.sync_state_q7, trace.sync_state_q7)
    assert repeated.trace_sha256 == trace.trace_sha256


@pytest.mark.parametrize("report_policy", ["covariance_greedy", "periodic", "oldest"])
def test_scheduled_controls_read_only_selected_current_values(report_policy: str) -> None:
    values, _, spec, model = _inputs()
    trace = build_active_role_trace(
        values,
        model,
        spec,
        role_policy="persistent_covariance",
        report_policy=report_policy,
    )
    poisoned = values.copy()
    poisoned[1:][~trace.actions[1:]] = np.nan
    repeated = build_active_role_trace(
        poisoned,
        model,
        spec,
        role_policy="persistent_covariance",
        report_policy=report_policy,
    )
    np.testing.assert_array_equal(repeated.actions, trace.actions)
    result = decode_active_role_trace(values, model, spec, trace, block_steps=24).summary
    assert result["minimum_required_sensing_node_bins"] == result["steady_reports"]
    assert result["padded_factorial_sensing_node_bins"] > result[
        "minimum_required_sensing_node_bins"
    ]


def test_sync_happens_before_current_sample_and_uses_only_prior_reports() -> None:
    values, _, spec, model = _inputs()
    baseline = build_active_role_trace(
        values,
        model,
        spec,
        role_policy="persistent_covariance",
        report_policy="local_voi",
    )
    epoch_step = 1 + spec.epoch_steps * 3
    changed = values.copy()
    target = int(
        np.flatnonzero(
            baseline.active[epoch_step] & ~baseline.actions[epoch_step]
        )[0]
    )
    changed[epoch_step, target] += 500.0
    alternate = build_active_role_trace(
        changed,
        model,
        spec,
        role_policy="persistent_covariance",
        report_policy="local_voi",
    )
    np.testing.assert_array_equal(
        alternate.active[: epoch_step + 1], baseline.active[: epoch_step + 1]
    )
    np.testing.assert_array_equal(
        alternate.sync_state_q7[epoch_step], baseline.sync_state_q7[epoch_step]
    )
    assert alternate.actions[epoch_step, target]
    assert not baseline.actions[epoch_step, target]


def test_q7_sync_is_bounded_and_local_state_does_not_require_peer_updates() -> None:
    values, _, spec, model = _inputs()
    trace = build_active_role_trace(
        values,
        model,
        spec,
        role_policy="persistent_covariance",
        report_policy="local_voi",
    )
    assert trace.sync_state_q7.dtype == np.int8
    assert np.all(trace.sync_state_q7[~trace.sync_mask] == 0)
    assert trace.q7_saturations == 0
    assert trace.role_replacements >= 0
    result = decode_active_role_trace(values, model, spec, trace, block_steps=24)
    assert result.summary["candidate_role_sync_payload_bytes"] == result.summary[
        "role_bitmap_payload_bytes"
    ] + result.summary["q7_state_sync_payload_bytes"]
    assert result.summary["ideal_priority_contention_node_slots"] == (
        len(values) - 1
    ) * 8
    assert "no_radio_latency_energy" in result.summary["claim_boundary"]


def test_timer_policy_records_explicit_priority_access_work() -> None:
    values, _, spec, model = _inputs()
    trace = build_active_role_trace(
        values,
        model,
        spec,
        role_policy="persistent_covariance",
        report_policy="local_voi_timer4",
    )
    result = decode_active_role_trace(values, model, spec, trace, block_steps=24).summary
    assert result["priority_evaluations"] == (len(values) - 1) * 8
    assert result["priority_timer_elapsed_minislots"] > 0
    assert result["priority_timer_listening_node_minislots"] > result[
        "priority_timer_elapsed_minislots"
    ]
    assert result["priority_bucket_ties"] > 0
    assert result["priority_grant_frames"] == result["steady_reports"]
    assert result["priority_grant_frame_bytes"] == result["steady_reports"] * 10
    assert result["priority_grant_rx_frame_bytes"] > result["priority_grant_frame_bytes"]


def test_trace_tampering_fails_closed() -> None:
    values, _, spec, model = _inputs()
    trace = build_active_role_trace(
        values,
        model,
        spec,
        role_policy="persistent_covariance",
        report_policy="local_voi",
    )
    changed = trace.actions.copy()
    changed[2, 0] = ~changed[2, 0]
    with pytest.raises(ValueError, match="trace digest"):
        replace(trace, actions=changed)


def test_bad_spec_and_nonfinite_active_value_fail_closed() -> None:
    values, _, spec, model = _inputs()
    with pytest.raises(ValueError, match="specification"):
        ActiveRoleSpec(node_count=13, active_count=13, epoch_steps=12)
    broken = values.copy()
    broken[1] = np.nan
    with pytest.raises(ValueError, match="active node"):
        build_active_role_trace(
            broken,
            model,
            spec,
            role_policy="persistent_covariance",
            report_policy="local_voi",
        )
