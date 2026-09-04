from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.data.indoor_spatial_patterns_development import _select, run_development_view
from autorole.data.indoor_spatial_patterns_loader import POSITIONS_M
from autorole.data.indoor_spatial_patterns_matrix_config import (
    DEFAULT_CONFIG,
    load_development_matrix_config,
)
from autorole.data.indoor_spatial_patterns_reporting import DecodeResult


ROOT = Path(__file__).resolve().parents[1]


def _native(steps: int, phase: float) -> np.ndarray:
    time = np.arange(steps, dtype=np.float64)
    common = 22.0 + 1.5 * np.sin(time / 700.0 + phase) + 0.3 * np.sin(time / 83.0)
    positions = POSITIONS_M["LAB1"]
    spatial = 0.07 * positions[:, 0] - 0.03 * positions[:, 1]
    local = 0.16 * np.sin(time[:, None] / (170.0 + 11.0 * np.arange(13)[None, :]))
    values = common[:, None] + spatial[None, :] + local
    values[7000:7600, 5] += np.linspace(0.0, 1.5, 600)
    return values


def test_matrix_config_pins_source_split_factorial_and_gate() -> None:
    config = load_development_matrix_config()
    assert config["source"]["fit_campaign"] == "Sample00"
    assert config["source"]["validation_campaign"] == "Sample01"
    assert config["source"]["held_opened"] is False
    assert config["matrix"]["gate_reference_selectors"] == [
        "periodic_round_robin",
        "geometry_static",
    ]
    assert config["matrix"]["event_selectors"] == [
        "send_on_delta",
        "model_innovation",
        "model_innovation_heartbeat",
    ]
    assert config["decision"]["minimum_full_field_gain"] == 0.15


def test_matrix_config_rejects_mutated_budget_or_boundary(tmp_path: Path) -> None:
    config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    config["matrix"]["target_report_rate"] = 0.21
    changed = tmp_path / "changed.yaml"
    changed.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="matrix roster"):
        load_development_matrix_config(changed)

    config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    config["source"]["boundary_sha256"] = "0" * 64
    changed.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="source boundary"):
        load_development_matrix_config(changed)


def test_parallel_view_uses_fit_only_selection_and_full_validation_denominator() -> None:
    config = load_development_matrix_config()
    fit = _native(15_000, 0.0)
    validation = _native(75_000, 0.7)
    result = run_development_view(
        fit, validation, POSITIONS_M["LAB1"], config, "five_minute"
    )

    assert len(result["fit_selection"]["rows"]) == 15
    assert len(result["validation"]["rows"]) == 15
    assert result["fit_selection"]["reference"].split("__", 1)[0] in {
        "periodic_round_robin",
        "geometry_static",
    }
    assert "information_static__full_received" in result["fit_selection"]["rows"]
    expected = (len(validation) // 30 - 1) * 13
    assert {
        row["full_n"] for row in result["validation"]["rows"].values()
    } == {expected}
    assert set(result["validation"]["root_cause_controls"]) == {
        "independent_node_circular_time_shift",
        "fixed_node_value_remap",
    }
    comparison = result["validation"]["comparison"]
    assert comparison["candidate"] == result["fit_selection"]["candidate"]
    assert comparison["reference"] == result["fit_selection"]["reference"]
    assert comparison["report_ratio"] <= 1.0


def test_no_budget_feasible_event_arm_is_retained_as_a_fail_closed_negative() -> None:
    rows = {
        "periodic_round_robin__diagonal_received": DecodeResult(
            {"full_mse": 2.0, "steady_reports": 100}
        ),
        "geometry_static__diagonal_received": DecodeResult(
            {"full_mse": 3.0, "steady_reports": 100}
        ),
        "send_on_delta__diagonal_received": DecodeResult(
            {"full_mse": 1.0, "steady_reports": 101}
        ),
        "model_innovation__diagonal_received": DecodeResult(
            {"full_mse": 0.5, "steady_reports": 120}
        ),
    }
    candidate, reference, feasible = _select(rows)
    assert candidate == "model_innovation__diagonal_received"
    assert reference == "periodic_round_robin__diagonal_received"
    assert feasible == ()


def test_dry_runner_is_source_and_write_free() -> None:
    process = subprocess.run(
        [sys.executable, "scripts/data/run_indoor_spatial_patterns_development.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(process.stdout)
    assert payload["ready"] is True
    assert payload["actual"] is False
    assert payload["opens_source"] is False
    assert payload["writes_output"] is False
    assert payload["held_opened"] is False
    assert payload["matrix_rows_per_phase_and_view"] == 15
