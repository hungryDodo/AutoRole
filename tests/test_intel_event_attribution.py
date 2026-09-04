from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from autorole.data.intel_event_attribution import (
    EVENT_DECODERS,
    REFERENCE_DECODERS,
    build_action_trace,
    common_mask_comparison,
    decode_action_trace,
    phasewise_node_circular_shift,
)
from autorole.data.intel_event_attribution_frontier import (
    _run_rows,
    load_intel_event_attribution_config,
    run_intel_event_attribution_frontier,
)
from autorole.data.intel_event_mechanisms import fit_trigger_calibration
from autorole.data.intel_event_model import fit_intel_event_model, greedy_covariance_nodes


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/intel_event_selector_decoder_attribution.yaml"


def _series(steps: int = 1000, nodes: int = 20) -> tuple[np.ndarray, np.ndarray]:
    generator = np.random.default_rng(20260904)
    time = np.arange(steps, dtype=np.float64)[:, None]
    loading = np.linspace(0.65, 1.35, nodes)[None, :]
    common = np.sin(time / 31.0) + 0.4 * np.sin(time / 7.0)
    local = np.sin(time / (13.0 + np.arange(nodes)[None, :]))
    values = 21.0 + 2.0 * common * loading + 0.25 * local
    values += generator.normal(0.0, 0.12, size=values.shape)
    observed = generator.random(values.shape) > 0.015
    return values, observed


def _fitted():
    values, observed = _series()
    model = fit_intel_event_model(
        values, observed, range(300), transform="identity"
    )
    normalized = model.normalize(values, observed)
    calibration = fit_trigger_calibration(
        normalized, observed, range(300, 500), model
    )
    static = greedy_covariance_nodes(
        model.initial_covariance, model.measurement_variance, range(20), 4
    )
    return values, observed, model, normalized, calibration, static


def test_contract_freezes_parent_matrix_and_decision(tmp_path: Path) -> None:
    config = load_intel_event_attribution_config(CONFIG)
    assert config["matrix"]["expected_rows_per_horizon_and_control"] == 22
    assert config["limits"]["maximum_matrix_rows"] == 88
    changed = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    changed["decision"]["minimum_relative_full_gain"] = 0.149
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="decision boundary"):
        load_intel_event_attribution_config(path)


def test_all_decoders_share_one_frozen_event_action_trace() -> None:
    values, observed, model, normalized, calibration, static = _fitted()
    trace = build_action_trace(
        normalized, observed, range(500, 900), model, calibration, static, "event_r20"
    )
    rows = [
        decode_action_trace(values, observed, model, trace, decoder, block_steps=20)
        for decoder in EVENT_DECODERS
    ]
    assert len({row.summary["action_sha256"] for row in rows}) == 1
    assert len({row.summary["steady_reports"] for row in rows}) == 1
    assert rows[0].predictions.shape == (399, 20)


def test_reference_decoder_does_not_change_covariance_selector_actions() -> None:
    values, observed, model, normalized, calibration, static = _fitted()
    trace = build_action_trace(
        normalized,
        observed,
        range(500, 900),
        model,
        calibration,
        static,
        "covariance_available_k4",
    )
    rows = [
        decode_action_trace(values, observed, model, trace, decoder, block_steps=20)
        for decoder in REFERENCE_DECODERS
    ]
    assert rows[0].summary["action_sha256"] == rows[1].summary["action_sha256"]
    assert rows[0].summary["denominators"] == rows[1].summary["denominators"]


def test_future_target_change_cannot_backfill_frozen_actions() -> None:
    values, observed, model, normalized, calibration, static = _fitted()
    trace = build_action_trace(
        normalized, observed, range(500, 900), model, calibration, static, "event_r16"
    )
    original = decode_action_trace(
        values, observed, model, trace, "full_silence", block_steps=20
    )
    changed = values.copy()
    changed[899] += 3.0
    changed_row = decode_action_trace(
        changed, observed, model, trace, "full_silence", block_steps=20
    )
    assert original.summary["action_sha256"] == changed_row.summary["action_sha256"]
    assert original.summary["full_mse"] != changed_row.summary["full_mse"]


def test_heartbeat_is_event_only_and_bounds_attempt_age() -> None:
    values, observed, model, normalized, calibration, static = _fitted()
    ordinary = build_action_trace(
        normalized, observed, range(500, 900), model, calibration, static, "event_r10"
    )
    heartbeat = build_action_trace(
        normalized,
        observed,
        range(500, 900),
        model,
        calibration,
        static,
        "event_r10",
        heartbeat_max_age=4,
    )
    assert heartbeat.steady_reports > ordinary.steady_reports
    with pytest.raises(ValueError, match="action input"):
        build_action_trace(
            normalized,
            observed,
            range(500, 900),
            model,
            calibration,
            static,
            "periodic_k4",
            heartbeat_max_age=4,
        )


def test_event_threshold_multipliers_only_suppress_local_triggered_reports() -> None:
    values, observed, model, normalized, calibration, static = _fitted()
    ordinary = build_action_trace(
        normalized, observed, range(500, 900), model, calibration, static, "event_r20"
    )
    penalized = build_action_trace(
        normalized,
        observed,
        range(500, 900),
        model,
        calibration,
        static,
        "event_r20",
        event_threshold_multipliers=np.full(model.node_count, 2.0),
    )
    assert penalized.steady_reports < ordinary.steady_reports
    with pytest.raises(ValueError, match="action input"):
        build_action_trace(
            normalized,
            observed,
            range(500, 900),
            model,
            calibration,
            static,
            "periodic_k4",
            event_threshold_multipliers=np.ones(model.node_count),
        )


def test_common_unreported_metrics_use_identical_masks() -> None:
    values, observed, model, normalized, calibration, static = _fitted()
    event_trace = build_action_trace(
        normalized, observed, range(500, 900), model, calibration, static, "event_r20"
    )
    reference_trace = build_action_trace(
        normalized, observed, range(500, 900), model, calibration, static, "periodic_k4"
    )
    candidate = decode_action_trace(
        values, observed, model, event_trace, "diagonal_received", block_steps=20
    )
    reference = decode_action_trace(
        values, observed, model, reference_trace, "diagonal_received", block_steps=20
    )
    metrics = common_mask_comparison(candidate, reference, values, observed, model)
    assert metrics["intersection_unreported"]["n"] > 0
    assert np.isfinite(metrics["intersection_unreported"]["relative_gain"])


def test_phasewise_shift_never_moves_values_across_phase_boundaries() -> None:
    values = np.arange(120 * 20, dtype=np.float64).reshape(120, 20)
    observed = np.ones_like(values, dtype=bool)
    phases = (range(0, 60), range(60, 120))
    shifted, shifted_mask, offsets = phasewise_node_circular_shift(
        values, observed, phases, steps_per_day=24
    )
    assert offsets[1] == 13
    assert set(shifted[:60, 1]) == set(values[:60, 1])
    assert set(shifted[60:, 1]) == set(values[60:, 1])
    assert np.all(shifted_mask)


def test_small_parallel_matrix_selects_whole_arms() -> None:
    values, observed = _series(1300)
    config = load_intel_event_attribution_config(CONFIG)
    ranges = {
        "model_fit": np.arange(0, 350),
        "trigger_fit": np.arange(350, 600),
        "mechanism_select": np.arange(600, 900),
        "consumed_audit": np.arange(900, 1300),
    }
    row = _run_rows(values, observed, ranges, config, minutes=15)
    assert len(row["audit_arms"]) == 22
    assert row["selection"]["reference"] in row["audit_arms"]
    assert row["selection"]["candidate"] in row["audit_arms"]
    assert row["temporal_route_checks"]["same_actions_across_each_decoder_family"] is True


def test_full_frontier_preserves_expected_control_and_horizon_roster() -> None:
    config = load_intel_event_attribution_config(CONFIG)
    timestamps = pd.date_range(
        "2004-02-28T01:00:00", "2004-03-15T15:55:00", freq="5min"
    )
    nodes = tuple(map(int, config["task"]["expected_node_roster"]))
    rows = []
    for offset, timestamp in enumerate(timestamps):
        common = np.sin(offset / 37.0)
        for node_offset, node in enumerate(nodes):
            rows.append({
                "timestamp": timestamp,
                "moteid": node,
                "temperature": 20.0 + common * (0.7 + node_offset / 40.0)
                + 0.1 * np.sin(offset / (5.0 + node_offset)),
            })
    result = run_intel_event_attribution_frontier(pd.DataFrame(rows), config)
    assert len(result["cells"]) == 4
    assert {(row["data_control"], row["bin_minutes"]) for row in result["cells"]} == {
        ("native", 5),
        ("native", 15),
        ("phasewise_node_circular_shift", 5),
        ("phasewise_node_circular_shift", 15),
    }
    assert all(len(row["audit_arms"]) == 22 for row in result["cells"])


def test_runner_dry_run_is_non_writing() -> None:
    output = ROOT / "outputs/p1r_intel/intel_event_selector_decoder_attribution_v1.json"
    before = output.exists()
    result = subprocess.run(
        [sys.executable, "scripts/data/run_intel_event_selector_decoder_attribution.py"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["matrix_rows"] == 88
    assert payload["scientific_run"] is False
    assert payload["writes_output"] is False
    assert output.exists() is before
