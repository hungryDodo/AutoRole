from __future__ import annotations

import inspect
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from autorole.data.exathlon import ExathlonCase, ExathlonData, ExathlonInterval
from autorole.data.exathlon_robust_quantile import (
    _evaluate_case,
    _gate,
    run_exathlon_robust_quantile,
)
from autorole.data.exathlon_robust_quantile_calibration import (
    commissioning_node_scores,
    legal_calibration_trace,
    privileged_label_excluded_trace,
)
from autorole.data.exathlon_robust_quantile_config import (
    LEGAL_MECHANISMS,
    PRIVILEGED_MECHANISMS,
    load_exathlon_robust_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/exathlon_robust_quantile_exploratory.yaml"


def _case(case_id: str = "case_0", *, shift: float = 0.0) -> ExathlonCase:
    timestamps = np.arange(800, dtype=np.int64)
    cpu = np.empty((800, 4), dtype=np.float64)
    for node in range(4):
        cpu[:, node] = 80.0 + node + np.sin(np.arange(800) / (17.0 + node))
    cpu[300:] += shift
    cpu[500:550, 0] -= 35.0
    commissioning = timestamps < 300
    target = (timestamps >= 500) & (timestamps <= 549)
    unknown = (timestamps >= 350) & (timestamps <= 360)
    evaluation = ~commissioning & ~unknown
    return ExathlonCase(
        case_id=case_id,
        trace_name=f"trace_{case_id}",
        timestamps_s=timestamps,
        cpu_idle_percent=cpu,
        commissioning_mask=commissioning,
        target_mask=target,
        unknown_mask=unknown,
        evaluation_mask=evaluation,
        target_intervals=(ExathlonInterval("executor_failure", 500, 549),),
        archive_sha256="0" * 64,
        missing_sentinel_count=0,
        timestamp_gap_count=0,
    )


def _config() -> dict:
    return load_exathlon_robust_config(CONFIG)


def test_every_legal_mechanism_uses_only_prior_scores() -> None:
    config = _config()
    case = _case()
    scores, _ = commissioning_node_scores(case)
    poisoned = scores.copy()
    poisoned[300, 0] = 1_000_000.0
    for mechanism in LEGAL_MECHANISMS:
        base = legal_calibration_trace(scores, case.commissioning_mask, mechanism, config)
        changed = legal_calibration_trace(poisoned, case.commissioning_mask, mechanism, config)
        np.testing.assert_array_equal(base.thresholds[300], changed.thresholds[300])
        assert changed.normalized_scores[300, 0] >= base.normalized_scores[300, 0]


def test_stochastic_per_node_update_is_magnitude_independent_and_local() -> None:
    config = _config()
    case = _case()
    scores, _ = commissioning_node_scores(case)
    low = scores.copy()
    high = scores.copy()
    low[300, 0] = 100.0
    high[300, 0] = 1000.0
    mechanism = "battledim_frozen_stochastic_per_node_q99_eta020_p1"
    low_trace = legal_calibration_trace(low, case.commissioning_mask, mechanism, config)
    high_trace = legal_calibration_trace(high, case.commissioning_mask, mechanism, config)

    assert low_trace.normalized_scores[300, 0] != high_trace.normalized_scores[300, 0]
    np.testing.assert_array_equal(low_trace.thresholds[301], high_trace.thresholds[301])
    np.testing.assert_array_equal(low_trace.thresholds[:, 1:], high_trace.thresholds[:, 1:])


def test_global_stochastic_update_is_node_order_invariant() -> None:
    config = _config()
    case = _case()
    scores, _ = commissioning_node_scores(case)
    mechanism = "battledim_frozen_stochastic_global_q99_eta005_p1"
    direct = legal_calibration_trace(scores, case.commissioning_mask, mechanism, config)
    permuted = legal_calibration_trace(
        scores[:, [2, 0, 3, 1]], case.commissioning_mask, mechanism, config
    )

    np.testing.assert_allclose(direct.thresholds[:, 0], permuted.thresholds[:, 0])


def test_hard_reject_and_winsor_are_distinct_bounded_controls() -> None:
    config = _config()
    case = _case()
    scores, _ = commissioning_node_scores(case)
    scores[300, 0] = 1000.0
    hard = legal_calibration_trace(
        scores, case.commissioning_mask, "hard_reject_per_node_512_q99", config
    )
    winsor = legal_calibration_trace(
        scores, case.commissioning_mask, "winsor_per_node_512_q99_cap2", config
    )

    assert hard.rejected_updates > 0
    assert winsor.rejected_updates == 0
    assert hard.calibration_updates < winsor.calibration_updates


def test_legal_calibrator_signature_cannot_receive_labels() -> None:
    legal = inspect.signature(legal_calibration_trace).parameters
    privileged = inspect.signature(privileged_label_excluded_trace).parameters

    assert "labels" not in legal and "excluded_updates" not in legal
    assert "excluded_updates" in privileged


def test_parallel_matrix_retains_all_mechanisms_cases_and_root_causes() -> None:
    config = _config()
    cases = tuple(_case(f"case_{index}", shift=0.05 * index) for index in range(6))
    result = run_exathlon_robust_quantile(
        ExathlonData(cases, {"source_page": "fixture"}), config
    )

    assert len(result["case_rows"]) == 6 * 8
    assert len(result["aggregate_rows"]) == 8
    assert len(result["time_block_rows"]) == 6 * 8 * 4
    assert {row["mechanism"] for row in result["case_rows"]} == {
        *LEGAL_MECHANISMS,
        *PRIVILEGED_MECHANISMS,
    }
    assert len(result["case_profiles"]) == 6
    assert len(result["contamination_diagnostics"]) == 6


def test_time_block_with_no_healthy_denominator_serializes_as_null() -> None:
    config = _config()
    base = _case()
    timestamps = base.timestamps_s.copy()
    cpu = base.cpu_idle_percent.copy()
    target = (timestamps >= 425) & (timestamps <= 549)
    unknown = base.unknown_mask.copy()
    evaluation = ~base.commissioning_mask & ~unknown
    case = ExathlonCase(
        case_id="all_target_block",
        trace_name="all_target_block",
        timestamps_s=timestamps,
        cpu_idle_percent=cpu,
        commissioning_mask=base.commissioning_mask.copy(),
        target_mask=target,
        unknown_mask=unknown,
        evaluation_mask=evaluation,
        target_intervals=(ExathlonInterval("executor_failure", 425, 549),),
        archive_sha256="0" * 64,
        missing_sentinel_count=0,
        timestamp_gap_count=0,
    )
    scores, _ = commissioning_node_scores(case)
    trace = legal_calibration_trace(
        scores,
        case.commissioning_mask,
        "rolling_per_node_512_q99",
        config,
    )

    _, blocks = _evaluate_case(case, trace)
    zero_denominator = [row for row in blocks if row["healthy_observations"] == 0]

    assert len(zero_denominator) == 1
    assert zero_denominator[0]["false_positive_observation_rate"] is None
    json.dumps(blocks, allow_nan=False)


def _row(mechanism: str, case_id: str, ap: float) -> dict:
    return {
        "mechanism": mechanism,
        "case_id": case_id,
        "system_auprc": ap,
        "interval_recall": 1.0,
        "mean_censored_detection_delay_seconds": 1.0,
        "false_positive_observation_rate": 0.001,
    }


def _aggregate(mechanism: str, ap: float) -> dict:
    return {
        "mechanism": mechanism,
        "mean_case_system_auprc": ap,
        "interval_recall": 1.0,
        "mean_censored_detection_delay_seconds": 1.0,
        "pooled_false_positive_observation_rate": 0.001,
    }


def test_gate_requires_five_case_wins_against_both_whole_references() -> None:
    config = _config()
    candidate = config["decision"]["candidate"]
    references = config["decision"]["strong_references"]
    rows = []
    for index in range(6):
        case_id = f"case_{index}"
        for mechanism in (*LEGAL_MECHANISMS, *PRIVILEGED_MECHANISMS):
            if mechanism == candidate:
                ap = 0.80 if index == 0 else 0.54
            elif mechanism in references:
                ap = 0.50
            elif mechanism == "full_trace_non_anomalous_robust_scale":
                ap = 0.80
            else:
                ap = 0.40
            rows.append(_row(mechanism, case_id, ap))
    aggregates = [
        _aggregate(
            mechanism,
            0.60 if mechanism == candidate else (0.50 if mechanism in references else 0.80),
        )
        for mechanism in (*LEGAL_MECHANISMS, *PRIVILEGED_MECHANISMS)
    ]

    gate = _gate(rows, aggregates, config)

    assert gate["source_signal_supported"]
    assert gate["aggregate_gate_met"]
    assert gate["cases_passing"] == 1
    assert not gate["passed"]


def test_cli_dry_run_is_non_writing_and_reports_parallel_matrix() -> None:
    output = ROOT / "outputs/p1r_exathlon/exathlon_robust_quantile_exploratory_v1.json"
    before = output.read_bytes() if output.exists() else None
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_exathlon_robust_quantile.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads(completed.stdout) == {
        "cases": 6,
        "fresh_confirmation": False,
        "hardware": False,
        "learner": False,
        "legal_mechanisms": 6,
        "privileged_diagnostics": 2,
        "ready": True,
        "scientific_run": False,
        "writes_output": False,
    }
    after = output.read_bytes() if output.exists() else None
    assert after == before
