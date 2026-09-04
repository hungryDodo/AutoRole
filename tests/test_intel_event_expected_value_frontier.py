from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from autorole.data.intel_event_expected_value_config import (
    EXPECTED_CANONICAL_SHA256,
    canonical_config_sha256,
    load_intel_event_expected_value_config,
)
from autorole.data.intel_event_expected_value_frontier import (
    CONFIRMATION_MECHANISMS,
    DESIGN_MECHANISMS,
    PRIMARY_CANDIDATE,
    PRIMARY_REFERENCE,
    _aggregate,
    _mechanism,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/intel_event_expected_value_frontier.yaml"
RUNNER = ROOT / "scripts/data/run_intel_event_expected_value_frontier.py"


def test_contract_freezes_disjoint_design_and_confirmation_cohorts(tmp_path: Path) -> None:
    config = load_intel_event_expected_value_config(CONFIG)
    assert canonical_config_sha256(config) == EXPECTED_CANONICAL_SHA256
    design = tuple(config["transport_outcomes"]["design_seeds"])
    confirmation = tuple(config["transport_outcomes"]["sealed_confirmation_seeds"])
    assert len(design) == len(confirmation) == 8
    assert set(design).isdisjoint(confirmation)
    assert config["design_matrix"]["expected_design_rows"] == 352
    assert config["confirmation"]["expected_rows"] == 32
    assert config["limits"]["total_expected_rows"] == 384

    changed = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    changed["transport_outcomes"]["sealed_confirmation_seeds"][0] = design[0]
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="canonical config"):
        load_intel_event_expected_value_config(path)


def test_mechanism_rosters_are_exact_and_transport_legal() -> None:
    assert len(DESIGN_MECHANISMS) == 11
    assert CONFIRMATION_MECHANISMS == (PRIMARY_REFERENCE, PRIMARY_CANDIDATE)
    assert len(set(DESIGN_MECHANISMS)) == len(DESIGN_MECHANISMS)
    for name in DESIGN_MECHANISMS:
        row = _mechanism(name)
        assert row.max_retries == 1
        assert row.silence_mode == "received"
        assert row.source_trace_id.startswith("event_r20") == name.startswith("event_r20")


def _summary(mse: float, work: int, failures: int, failure_rate: float) -> dict:
    axes = {
        "requested_network_reports": work,
        "logical_payload_bytes": work,
        "data_frame_bytes": work,
        "ack_frame_bytes": work,
        "tx_bytes": work,
        "rx_bytes": work,
        "hop_attempts": work,
        "retries": work,
        "listener_opportunity_units": work,
    }
    return {
        "full_mse": mse,
        "native_rmse": mse ** 0.5,
        "sensing_ops": 100,
        "denominators": {"full": 100},
        "network": {
            **axes,
            "deadline_failures": failures,
            "deadline_failure_rate": failure_rate,
            "maximum_source_deadline_failure_rate": failure_rate + 0.1,
            "maximum_per_node": {"tx_bytes": work, "rx_bytes": work},
        },
    }


def test_expected_risk_aggregation_keeps_conditional_failure_diagnostic() -> None:
    config = load_intel_event_expected_value_config(CONFIG)
    rows = []
    for seed in (1, 2):
        rows.extend((
            {
                "transport_seed": seed,
                "mechanism": PRIMARY_REFERENCE,
                "summary": _summary(4.0, 100, 40, 0.40),
                "intersection_unreported_vs_periodic": {
                    "n": 50, "candidate_mse": 4.0, "reference_mse": 4.0,
                },
            },
            {
                "transport_seed": seed,
                "mechanism": PRIMARY_CANDIDATE,
                "summary": _summary(2.0, 80, 35, 0.44),
                "intersection_unreported_vs_periodic": {
                    "n": 50, "candidate_mse": 2.0, "reference_mse": 4.0,
                },
            },
        ))
    result = _aggregate(
        rows, PRIMARY_CANDIDATE, PRIMARY_REFERENCE, (1, 2), config["decision"]
    )
    assert result["relative_full_gain"] == pytest.approx(0.5)
    assert result["relative_common_unreported_gain"] == pytest.approx(0.5)
    assert result["all_mean_work_axes_nonincrease"] is True
    assert result["mean_absolute_deadline_failures"]["nonincrease"] is True
    assert result["conditional_failure_diagnostics"]["candidate_mean_rate"] > result[
        "conditional_failure_diagnostics"
    ]["reference_mean_rate"]
    with pytest.raises(ValueError, match="incomplete or duplicated"):
        _aggregate(
            rows[:-1], PRIMARY_CANDIDATE, PRIMARY_REFERENCE, (1, 2), config["decision"]
        )


def test_runner_default_is_nonwriting_dry_run() -> None:
    completed = subprocess.run(
        [sys.executable, str(RUNNER)], cwd=ROOT, text=True,
        capture_output=True, check=True,
    )
    result = json.loads(completed.stdout)
    assert result == {
        "aggregate_iid_sensitivity": True,
        "design_rows": 352,
        "hardware": False,
        "ready": True,
        "scientific_run": False,
        "sealed_transport_confirmation_rows": 32,
        "training": False,
        "writes_output": False,
    }


def test_runner_captures_repository_state_before_project_imports() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert source.index("LAUNCH_STATE = _repository_state()") < source.index(
        "from autorole.data.intel import"
    )
    spec = importlib.util.spec_from_file_location("expected_value_runner", RUNNER)
    assert spec is not None and spec.loader is not None
