from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys

import pytest
import yaml

from autorole.data.intel_event_ack_age import ack_age_mechanisms
from autorole.data.intel_event_load_feedback_config import (
    EXPECTED_CANONICAL_SHA256,
    canonical_config_sha256,
    load_intel_event_load_feedback_config,
    load_intel_event_load_feedback_config_bytes,
)
from autorole.data.intel_event_load_feedback_frontier import (
    ROUTE_FACTORS,
    _load_result_key,
    _select,
    reference_mechanisms,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/intel_event_load_feedback_frontier.yaml"


def _summary(mse: float, work: float) -> dict[str, object]:
    names = (
        "requested_network_reports", "logical_payload_bytes", "data_frame_bytes",
        "ack_frame_bytes", "tx_bytes", "rx_bytes", "hop_attempts", "retries",
        "listener_opportunity_units", "maximum_source_deadline_failure_rate",
    )
    network = {name: work for name in names}
    network.update({
        "deadline_failure_rate": work,
        "p95_censored_latency_us": work,
        "maximum_per_node": {"tx_bytes": work, "rx_bytes": work},
    })
    return {"full_mse": mse, "network": network}


def test_frozen_config_and_factorial_counts_are_exact(tmp_path: Path) -> None:
    config = load_intel_event_load_feedback_config(CONFIG)

    assert canonical_config_sha256(config) == EXPECTED_CANONICAL_SHA256
    assert tuple(config["routing"]["factors"]) == ROUTE_FACTORS
    assert len(reference_mechanisms()) == 6
    assert len(ack_age_mechanisms()) == 11
    assert config["matrix"]["expected_total_rows"] == (
        2 * 2 * len(ROUTE_FACTORS) * (6 + 11)
    )

    changed = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    changed["routing"]["load_tree_beam_widths"] = [2048, 4096]
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="canonical config changed"):
        load_intel_event_load_feedback_config(path)
    assert load_intel_event_load_feedback_config_bytes(CONFIG.read_bytes()) == config
    with pytest.raises(ValueError, match="UTF-8"):
        load_intel_event_load_feedback_config_bytes(b"\xff")


def test_multibeam_selection_uses_completed_objective_then_width() -> None:
    weak_wide = SimpleNamespace(
        maximum_expected_node_tx_bytes=2.0,
        total_expected_tx_bytes=3.0,
        total_bidirectional_etx=4.0,
        canonical_parent_vector=(1, 2),
        beam_width=4096,
    )
    strong_narrow = SimpleNamespace(
        maximum_expected_node_tx_bytes=1.0,
        total_expected_tx_bytes=9.0,
        total_bidirectional_etx=9.0,
        canonical_parent_vector=(2, 1),
        beam_width=1024,
    )
    exact_tie_narrow = SimpleNamespace(**{
        **weak_wide.__dict__, "beam_width": 1024,
    })

    assert min((weak_wide, strong_narrow), key=_load_result_key) is strong_narrow
    assert min((weak_wide, exact_tie_narrow), key=_load_result_key) is exact_tie_narrow


def test_selection_uses_one_whole_route_mechanism_row() -> None:
    references = reference_mechanisms()
    candidates = ack_age_mechanisms()
    rows = {
        route: {
            row.id: SimpleNamespace(summary=_summary(3.0, 3.0))
            for row in (*references, *candidates)
        }
        for route in ROUTE_FACTORS
    }
    reference_name = "periodic_k4__retry1__full"
    candidate_name = "event_r20_confirmed_h4__full"
    rows["minimum_total_etx_h4"][reference_name] = SimpleNamespace(
        summary=_summary(1.0, 1.0)
    )
    rows["validation_rate_reliability35_load_h4"][candidate_name] = SimpleNamespace(
        summary=_summary(0.5, 0.5)
    )
    config = load_intel_event_load_feedback_config(CONFIG)

    selected = _select(rows, config)

    assert selected["reference_route"] == "minimum_total_etx_h4"
    assert selected["reference"] == reference_name
    assert selected["candidate_route"] == "validation_rate_reliability35_load_h4"
    assert selected["candidate"] == candidate_name
    assert selected["selected_candidate_was_validation_work_feasible"]


def test_cost_and_moment_controls_cannot_enter_admission_selection() -> None:
    excluded = {row.id for row in ack_age_mechanisms() if not row.admission_eligible}

    assert excluded == {
        "event_r20_attempt_h4_receipt_cost__full",
        "event_r20_attempt_h4_receipt_cost__diagonal",
        "event_r20_confirmed_h4__loss_weighted_negative",
    }


def test_cli_default_is_nonwriting_readiness() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_intel_event_load_feedback_frontier.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert '"matrix_rows": 204' in completed.stdout
    assert '"scientific_run": false' in completed.stdout
    assert '"writes_output": false' in completed.stdout
