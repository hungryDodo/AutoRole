from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from room_climate_test_support import _measurement

from autorole.data.room_climate import RoomClimateMeasurement
from autorole.data.room_climate_causal_decoder import (
    build_multiscale_history_trace,
    fit_history_decoder,
    fit_markov_event_model,
    load_causal_decoder_config,
    predict_markov_event,
    transition_region_mask,
)
from autorole.data.room_climate_causal_decoder_diagnostics import (
    trace_transition_diagnostic,
)
from autorole.data.room_climate_causal_decoder_evaluation import (
    run_causal_decoder_matrix,
)
from autorole.data.room_climate_event_code import load_event_code_config
from autorole.data.room_climate_event_code_evaluation import run_event_code_matrix
from autorole.data.room_climate_reporting import (
    fit_reporting_dynamics,
    load_reporting_config,
)
from autorole.data.room_climate_reporting_evaluation import split_measurements
from autorole.data.room_climate_timing_content import sparse_trace_from_reports
from autorole.data.room_climate_timing_content_evaluation import _fit_local_evidence


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/room_climate_causal_decoder_factorial.yaml"
EVENT_CONFIG = ROOT / "configs/tasks/room_climate_event_code_selector_factorial.yaml"
REPORTING_CONFIG = ROOT / "configs/tasks/room_climate_native_reporting_matrix.yaml"


def _roster() -> tuple[RoomClimateMeasurement, ...]:
    return tuple(
        [_measurement("A", value) for value in range(1, 61)]
        + [_measurement("B", value) for value in range(1, 45)]
    )


def _sparse(rows: int = 80):
    item = _measurement("A", 41, rows)
    reports = np.arange(rows) % 4 == 3
    state = np.where(item.occupancy, 1.0, -1.0)
    direction = np.zeros(rows)
    direction[1:] = np.sign(np.diff(state))
    return sparse_trace_from_reports(
        item,
        reports=reports,
        selector_scores=np.linspace(0.0, 1.0, rows),
        payload_values=np.column_stack((state, direction)),
        payload_bytes_per_report=1,
    )


def test_config_freezes_parent_trace_decoder_roster_and_no_C() -> None:
    config = load_causal_decoder_config(CONFIG)
    json.dumps(config, allow_nan=False)
    assert config["source"]["held_location_C_opened"] is False
    assert len(config["mechanisms"]["selectable_decoders"]) == 8
    assert config["model"]["transition_row_weights"] == [2.0, 4.0, 8.0]
    raw = (ROOT / config["parent"]["result"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == config["parent"]["sha256"]


def test_multiscale_history_hides_suppressed_identity_value_and_future() -> None:
    config = load_causal_decoder_config(CONFIG)
    trace = _sparse()
    original = build_multiscale_history_trace(trace, config)
    nodes = np.array(trace.native_node_id, copy=True)
    nodes[~trace.reports] = np.roll(nodes[~trace.reports], 1)
    hidden_changed = replace(trace, native_node_id=nodes)
    rebuilt = build_multiscale_history_trace(hidden_changed, config)
    assert np.array_equal(original.sink_features, rebuilt.sink_features)
    future_payload = np.array(trace.payload_values, copy=True)
    future_payload[40:, 0] *= -1.0
    changed = replace(trace, payload_values=future_payload)
    future = build_multiscale_history_trace(changed, config)
    assert np.array_equal(original.sink_features[:40], future.sink_features[:40])


def test_timing_only_is_mark_invariant_and_mark_reversal_preserves_work() -> None:
    config = load_causal_decoder_config(CONFIG)
    trace = _sparse()
    timing = build_multiscale_history_trace(trace, config, timing_only=True)
    reversed_timing = build_multiscale_history_trace(
        trace, config, timing_only=True, reverse_marks_within_node=True
    )
    marked = build_multiscale_history_trace(trace, config)
    reversed_marked = build_multiscale_history_trace(
        trace, config, reverse_marks_within_node=True
    )
    assert np.array_equal(timing.sink_features, reversed_timing.sink_features)
    assert not np.array_equal(marked.sink_features, reversed_marked.sink_features)
    assert marked.report_count == reversed_marked.report_count
    assert marked.payload_bytes == reversed_marked.payload_bytes


def test_history_models_are_finite_and_transition_objective_changes_fit() -> None:
    config = load_causal_decoder_config(CONFIG)
    traces = tuple(
        build_multiscale_history_trace(_sparse(80 + value), config)
        for value in range(4)
    )
    uniform = fit_history_decoder(traces, config)
    weighted = fit_history_decoder(traces, config, transition_weight=4.0)
    gate = fit_history_decoder(traces, config, transition_target=True)
    for model in (uniform, weighted, gate):
        probabilities = model.predict(
            traces[0].sink_features, tuple(config["model"]["probability_clip"])
        )
        assert np.isfinite(probabilities).all()
    assert not np.array_equal(uniform.coefficients, weighted.coefficients)
    assert np.any(transition_region_mask(traces[0], 60.0))


def test_markov_filters_are_causal_finite_and_mechanistically_distinct() -> None:
    config = load_causal_decoder_config(CONFIG)
    traces = tuple(_sparse(80 + value) for value in range(4))
    predictions = []
    for mode in ("mark", "point", "timing"):
        model = fit_markov_event_model(traces, config, mode=mode)
        probability = predict_markov_event(traces[0], model)
        assert np.isfinite(probability).all()
        assert np.all((probability > 0.0) & (probability < 1.0))
        predictions.append(probability)
    assert not np.array_equal(predictions[0], predictions[1])
    changed_payload = np.array(traces[0].payload_values, copy=True)
    changed_payload[40:, 0] *= -1.0
    changed = replace(traces[0], payload_values=changed_payload)
    model = fit_markov_event_model(traces, config, mode="point")
    assert np.array_equal(
        predict_markov_event(traces[0], model)[:40],
        predict_markov_event(changed, model)[:40],
    )


def test_transition_diagnostic_keeps_full_transition_denominator() -> None:
    row = trace_transition_diagnostic((_sparse(),), 60.0)
    assert row["transitions"] > 0
    assert 0.0 <= row["report_coverage"] <= 1.0
    assert sum(sum(values) for values in row["mark_counts_by_regime"].values()) == _sparse().report_count


def test_small_parallel_matrix_reproduces_trace_work_and_keeps_diagnostics_ineligible() -> None:
    config = load_causal_decoder_config(CONFIG)
    event_config = load_event_code_config(EVENT_CONFIG)
    reporting = load_reporting_config(REPORTING_CONFIG)
    measurements = _roster()
    parts = split_measurements(measurements)
    dynamics = fit_reporting_dynamics(parts["model_fit"], minimum_variance=1.0e-4)
    local = _fit_local_evidence(parts["model_fit"], dynamics, event_config)
    parent = run_event_code_matrix(
        measurements, event_config, {"local_evidence_model": local.manifest()}, reporting
    )
    parent["selected_adaptive_on_A31_40"] = {
        rate: f"innovation_event_code__rate_{rate}" for rate in ("0.10", "0.16", "0.25")
    }
    result = run_causal_decoder_matrix(
        measurements, config, parent, event_config, reporting
    )
    assert result["held_location_C_opened"] is False
    assert len(result["selected_on_A31_40"]) == 3
    assert result["boundaries"]["suppressed_native_opportunities_hidden"] is True
    for rate in ("0.10", "0.16", "0.25"):
        suffix = f"__rate_{rate}"
        selectable = [f"{name}{suffix}" for name in config["mechanisms"]["selectable_decoders"]]
        for split in ("mechanism_select", "validation", "development_transfer"):
            work = [result["results"][split][name]["requested_work"] for name in selectable]
            assert all(value == work[0] for value in work)
        assert f"timing_only_point_process{suffix}" not in result["all_arm_consumed_AB_gates"][rate]
        assert f"within_node_mark_reversal{suffix}" not in result["all_arm_consumed_AB_gates"][rate]


def test_runner_dry_run_is_nonwriting() -> None:
    output = ROOT / "outputs/p1r_room_climate/room_climate_causal_decoder_factorial_v1.json"
    before = output.read_bytes() if output.exists() else None
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_room_climate_causal_decoder.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    value = json.loads(completed.stdout)
    assert value["ready"] is True
    assert value["scientific_run"] is False
    assert value["writes_output"] is False
    assert value["held_location_C_opened"] is False
    assert before is None and not output.exists() or output.read_bytes() == before
