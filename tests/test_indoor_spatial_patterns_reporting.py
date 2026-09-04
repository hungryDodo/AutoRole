from __future__ import annotations

import numpy as np
import pytest

from autorole.data.indoor_spatial_patterns_loader import POSITIONS_M
from autorole.data.indoor_spatial_patterns_reporting import (
    bin_field,
    build_action_trace,
    calibrate_event_threshold,
    common_unreported_comparison,
    decode_action_trace,
    fit_field_model,
    geometry_kcenter_nodes,
    information_nodes,
)


def _field(steps: int = 800) -> np.ndarray:
    time = np.arange(steps, dtype=np.float64)
    common = 22.0 + 1.2 * np.sin(time / 55.0) + 0.35 * np.sin(time / 9.0)
    positions = POSITIONS_M["LAB1"]
    offsets = 0.08 * positions[:, 0] - 0.04 * positions[:, 1]
    local = 0.12 * np.sin(time[:, None] / (13.0 + np.arange(13)[None, :]))
    values = common[:, None] + offsets[None, :] + local
    values[310:340, 4] += np.linspace(0.0, 2.0, 30)
    return values


def _model_and_values():
    values = _field()
    model = fit_field_model(values[:400])
    return model, values


def test_binning_uses_complete_source_native_windows_only() -> None:
    values = np.arange(21 * 13, dtype=np.float64).reshape(21, 13)
    binned = bin_field(values, 5)
    assert binned.shape == (4, 13)
    np.testing.assert_array_equal(binned[0], values[:5].mean(axis=0))
    np.testing.assert_array_equal(binned[-1], values[15:20].mean(axis=0))
    assert not binned.flags.writeable


def test_field_model_and_static_selectors_are_fit_only_deterministic() -> None:
    model, _ = _model_and_values()
    geometry = geometry_kcenter_nodes(POSITIONS_M["LAB1"], 3)
    information = information_nodes(model, 3)
    assert geometry == geometry_kcenter_nodes(POSITIONS_M["LAB1"], 3)
    assert information == information_nodes(model, 3)
    assert len(set(geometry)) == len(set(information)) == 3
    assert np.all((0 <= model.alpha) & (model.alpha <= 0.9999))
    assert np.linalg.eigvalsh(model.process_covariance).min() > 0


def test_reference_schedules_have_exact_twenty_percent_five_step_work() -> None:
    model, values = _model_and_values()
    evaluation = values[400:]
    periodic = build_action_trace(evaluation, model, "periodic_round_robin")
    static = build_action_trace(
        evaluation,
        model,
        "geometry_static",
        static_nodes=geometry_kcenter_nodes(POSITIONS_M["LAB1"], 3),
    )
    complete = ((len(evaluation) - 1) // 5) * 5
    assert periodic.actions[1 : complete + 1].sum() == complete * 13 / 5
    assert static.actions[1 : complete + 1].sum() == complete * 13 / 5
    assert np.all(periodic.actions[1 : complete + 1].sum(axis=0) == complete / 5)


@pytest.mark.parametrize(
    ("selector", "maximum_silence"),
    [("send_on_delta", None), ("model_innovation", None), ("model_innovation_heartbeat", 12)],
)
def test_event_thresholds_are_fit_calibrated_and_prefix_causal(
    selector: str, maximum_silence: int | None
) -> None:
    model, values = _model_and_values()
    calibration = values[200:400]
    threshold, achieved = calibrate_event_threshold(
        calibration,
        model,
        selector,
        target_rate=0.2,
        maximum_silence_steps=maximum_silence,
    )
    assert threshold >= 0
    assert 0.15 <= achieved <= 0.2001

    original = build_action_trace(
        values[400:],
        model,
        selector,
        threshold=threshold,
        maximum_silence_steps=maximum_silence,
    )
    poisoned = values[400:].copy()
    poisoned[120:] += 1000.0
    changed = build_action_trace(
        poisoned,
        model,
        selector,
        threshold=threshold,
        maximum_silence_steps=maximum_silence,
    )
    np.testing.assert_array_equal(original.actions[:120], changed.actions[:120])
    if maximum_silence is not None:
        for node in range(13):
            reports = np.flatnonzero(original.actions[:, node])
            assert np.diff(reports).max() <= maximum_silence


def test_all_decoders_replay_one_frozen_event_trace_and_full_denominator() -> None:
    model, values = _model_and_values()
    calibration = values[200:400]
    evaluation = values[400:]
    threshold, _ = calibrate_event_threshold(
        calibration, model, "model_innovation", target_rate=0.2
    )
    trace = build_action_trace(
        evaluation, model, "model_innovation", threshold=threshold
    )
    rows = [
        decode_action_trace(
            evaluation,
            model,
            trace,
            decoder,
            block_steps=40,
            retain_squared_error=True,
        )
        for decoder in ("diagonal_received", "full_received", "full_censored")
    ]
    assert {row.summary["action_sha256"] for row in rows} == {trace.action_sha256}
    assert {row.summary["full_n"] for row in rows} == {(len(evaluation) - 1) * 13}
    assert all(np.isfinite(row.summary["full_mse"]) for row in rows)
    assert rows[0].summary["scheduled_receive_opportunities"] == (len(evaluation) - 1) * 13


def test_common_unreported_metric_uses_identical_cells() -> None:
    model, values = _model_and_values()
    evaluation = values[400:]
    threshold, _ = calibrate_event_threshold(
        values[200:400], model, "send_on_delta", target_rate=0.2
    )
    candidate_trace = build_action_trace(
        evaluation, model, "send_on_delta", threshold=threshold
    )
    reference_trace = build_action_trace(evaluation, model, "periodic_round_robin")
    candidate = decode_action_trace(
        evaluation, model, candidate_trace, "diagonal_received", block_steps=40,
        retain_squared_error=True,
    )
    reference = decode_action_trace(
        evaluation, model, reference_trace, "diagonal_received", block_steps=40,
        retain_squared_error=True,
    )
    comparison = common_unreported_comparison(
        candidate, reference, candidate_trace, reference_trace
    )
    expected = int((~candidate_trace.actions[1:] & ~reference_trace.actions[1:]).sum())
    assert comparison["n"] == expected
    assert np.isfinite(comparison["relative_gain"])


def test_censored_decoder_is_rejected_for_non_event_schedule() -> None:
    model, values = _model_and_values()
    trace = build_action_trace(values[400:], model, "periodic_round_robin")
    with pytest.raises(ValueError, match="decoder input"):
        decode_action_trace(
            values[400:], model, trace, "full_censored", block_steps=40
        )
