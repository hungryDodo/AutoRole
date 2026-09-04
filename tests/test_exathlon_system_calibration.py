from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.exathlon import ExathlonCase, ExathlonData, ExathlonInterval
from autorole.data.exathlon_cpu_contention import representation_scores
from autorole.data.exathlon_system_calibration import (
    new_calibration_trace,
    run_exathlon_system_calibration_matrix,
)
from autorole.data.exathlon_system_calibration_config import (
    ALL_MECHANISMS,
    CONFIG_SHA256,
    NEW_MECHANISMS,
    REPRESENTATIONS,
    load_exathlon_system_calibration_config,
    load_exathlon_system_calibration_config_text,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/exathlon_system_robust_calibration_development.yaml"


def _config() -> dict:
    return load_exathlon_system_calibration_config(CONFIG)


def _case(case_id: str, *, target_node: int) -> ExathlonCase:
    timestamps = np.arange(900, dtype=np.int64)
    cpu = np.empty((900, 4), dtype=np.float64)
    for node in range(4):
        cpu[:, node] = 78.0 + node + 0.6 * np.sin(np.arange(900) / (17.0 + node))
    cpu[500:650, target_node] -= 60.0
    commissioning = timestamps < 60
    target = (timestamps >= 500) & (timestamps <= 649)
    unknown = (timestamps >= 100) & (timestamps <= 110)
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
        target_intervals=(ExathlonInterval("cpu_contention", 500, 649),),
        archive_sha256="0" * 64,
        missing_sentinel_count=0,
        timestamp_gap_count=0,
    )


def test_config_freezes_parallel_mechanisms_and_system_error_identity() -> None:
    config = _config()

    assert CONFIG_SHA256 == "4bd5868897922f2e8798b49a78d3f5de8d25f9d217cbb4a1b01e35b03d76f056"
    assert tuple(config["representations"]["parallel"]) == REPRESENTATIONS
    assert tuple(config["parallel_mechanisms"]["new_families"]) == NEW_MECHANISMS
    assert len(ALL_MECHANISMS) == 9
    node_quantile = config["calibration"]["familywise_per_node_quantile"]
    assert 1.0 - node_quantile**4 == pytest.approx(0.01, abs=1e-15)
    assert config["boundaries"]["unopened_large_trace_values_must_not_be_acquired_before_candidate_freeze"]


def test_config_rejects_byte_or_familywise_mutation() -> None:
    text = CONFIG.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="config bytes changed"):
        load_exathlon_system_calibration_config_text(text.replace("0.997490", "0.997491", 1))


def test_system_calibrators_use_one_common_threshold_and_no_future() -> None:
    config = _config()
    case = _case("app3_cpu81_crash", target_node=2)
    scores = representation_scores(case, "one_sided_low_idle_level")[0]
    changed = scores.copy()
    changed[400:, 1] += 50.0

    for mechanism in ("rolling_system_max_512_q99", "stochastic_system_max_q99_eta005"):
        before = new_calibration_trace(scores, case.commissioning_mask, mechanism, config)
        after = new_calibration_trace(changed, case.commissioning_mask, mechanism, config)
        np.testing.assert_array_equal(before.thresholds[:401], after.thresholds[:401])
        np.testing.assert_array_equal(before.normalized_scores[:400], after.normalized_scores[:400])
        finite = np.isfinite(before.thresholds[:, 0])
        np.testing.assert_array_equal(
            before.thresholds[finite],
            np.repeat(before.thresholds[finite, :1], 4, axis=1),
        )


def test_peer_protection_excludes_own_current_score_from_own_threshold() -> None:
    config = _config()
    case = _case("app3_cpu81_crash", target_node=2)
    scores = representation_scores(case, "one_sided_low_idle_level")[0]
    changed = scores.copy()
    changed[400:, 2] += 100.0
    mechanism = "peer_protected_familywise_stochastic_q997491_eta005"

    before = new_calibration_trace(scores, case.commissioning_mask, mechanism, config)
    after = new_calibration_trace(changed, case.commissioning_mask, mechanism, config)

    np.testing.assert_array_equal(before.thresholds[:, 2], after.thresholds[:, 2])
    np.testing.assert_array_equal(before.normalized_scores[:400], after.normalized_scores[:400])
    assert not np.array_equal(before.thresholds[402:, 0], after.thresholds[402:, 0])


def test_peer_protection_prevents_single_node_self_normalization() -> None:
    config = _config()
    case = _case("app3_cpu81_crash", target_node=2)
    scores = representation_scores(case, "one_sided_low_idle_level")[0]
    peer = new_calibration_trace(
        scores,
        case.commissioning_mask,
        "peer_protected_familywise_stochastic_q997491_eta005",
        config,
    )
    from autorole.data.exathlon_robust_quantile_calibration import legal_calibration_trace

    self_updated = legal_calibration_trace(
        scores,
        case.commissioning_mask,
        "battledim_frozen_stochastic_per_node_q99_eta020_p1",
        {
            "calibration": {
                "target_quantile": 0.99,
                "rolling_window_observations": 512,
                "stochastic_per_node_eta": 0.20,
            }
        },
    )
    assert self_updated.thresholds[640, 2] > self_updated.thresholds[500, 2] * 5.0
    assert peer.thresholds[640, 2] < peer.thresholds[500, 2] * 1.5


def test_page_statistic_is_frozen_causal_and_accumulates_persistent_shift() -> None:
    config = _config()
    case = _case("app3_cpu81_crash", target_node=2)
    scores = representation_scores(case, "one_sided_low_idle_level")[0]
    changed = scores.copy()
    changed[700:, 0] += 20.0
    mechanism = "frozen_page_cusum_q75_system_q99"

    before = new_calibration_trace(scores, case.commissioning_mask, mechanism, config)
    after = new_calibration_trace(changed, case.commissioning_mask, mechanism, config)

    np.testing.assert_array_equal(before.node_scores[:700], after.node_scores[:700])
    np.testing.assert_array_equal(before.thresholds, after.thresholds)
    assert before.node_scores[640, 2] > before.node_scores[500, 2]


def test_matrix_retains_all_parallel_rows_and_separates_node_system_fpr() -> None:
    config = _config()
    data = ExathlonData(
        (_case("app3_cpu81_crash", target_node=2), _case("app5_cpu82_delay", target_node=1)),
        {"source_page": "fixture"},
    )

    result = run_exathlon_system_calibration_matrix(data, config)

    assert len(result["case_rows"]) == 2 * 2 * 9
    assert len(result["aggregate_rows"]) == 2 * 9
    assert len(result["time_block_rows"]) == 2 * 2 * 9 * 4
    assert len(result["mechanism_diagnostics"]) == 2 * 2 * 9
    assert {
        (row["case_id"], row["representation"], row["mechanism"])
        for row in result["case_rows"]
    } == {
        (case_id, representation, mechanism)
        for case_id in ("app3_cpu81_crash", "app5_cpu82_delay")
        for representation in REPRESENTATIONS
        for mechanism in ALL_MECHANISMS
    }
    assert all("node_false_positive_rate" in row for row in result["case_rows"])
    assert result["calibration_identity"][
        "parent_node_q99_independence_implied_system_false_positive_rate"
    ] == pytest.approx(1.0 - 0.99**4)
    assert result["selection"]["development_selection_only"]


def test_selection_fails_closed_when_no_new_family_qualifies() -> None:
    config = _config()
    weak_a = _case("app3_cpu81_crash", target_node=2)
    weak_b = _case("app5_cpu82_delay", target_node=1)
    cpu_a = weak_a.cpu_idle_percent.copy()
    cpu_b = weak_b.cpu_idle_percent.copy()
    cpu_a[500:650, 2] += 60.0
    cpu_b[500:650, 1] += 60.0

    def replace_values(case: ExathlonCase, values: np.ndarray) -> ExathlonCase:
        return ExathlonCase(
            case_id=case.case_id,
            trace_name=case.trace_name,
            timestamps_s=case.timestamps_s.copy(),
            cpu_idle_percent=values,
            commissioning_mask=case.commissioning_mask.copy(),
            target_mask=case.target_mask.copy(),
            unknown_mask=case.unknown_mask.copy(),
            evaluation_mask=case.evaluation_mask.copy(),
            target_intervals=case.target_intervals,
            archive_sha256=case.archive_sha256,
            missing_sentinel_count=0,
            timestamp_gap_count=0,
        )

    result = run_exathlon_system_calibration_matrix(
        ExathlonData((replace_values(weak_a, cpu_a), replace_values(weak_b, cpu_b)), {}),
        config,
    )
    assert result["selection"]["selected"] is None
    assert result["decision"] == "PIVOT_TO_ROBUST_MULTIVARIATE_SEQUENTIAL_DETECTION"


def test_cli_dry_run_is_non_writing_and_reports_parallel_families() -> None:
    output = ROOT / "outputs/p1r_exathlon/exathlon_system_robust_calibration_development_v1.json"
    before = output.read_bytes() if output.exists() else None
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_exathlon_system_calibration.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads(completed.stdout) == {
        "cases": 2,
        "fresh_confirmation": False,
        "hardware": False,
        "learner": False,
        "mechanisms": 9,
        "new_mechanism_families": 4,
        "ready": True,
        "representations": 2,
        "scientific_run": False,
        "unopened_large_trace_values_acquired": False,
        "writes_output": False,
    }
    after = output.read_bytes() if output.exists() else None
    assert after == before
