from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.exathlon import ExathlonCase, ExathlonData, ExathlonInterval
from autorole.data.exathlon_sequential_root_cause import (
    CASE_IDS,
    DEVELOPMENT_IDS,
    DIAGNOSTIC_IDS,
    REFERENCE_IDS,
    _bounded_quantile_trace,
    _page_trace,
    _rank_e_trace,
    load_exathlon_sequential_config,
    run_exathlon_sequential_root_cause,
    validate_exathlon_sequential_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/exathlon_sequential_root_cause_development.yaml"


def _config() -> dict:
    return load_exathlon_sequential_config(CONFIG)


def _case(case_id: str, phase: float) -> ExathlonCase:
    timestamps = np.arange(900, dtype=np.int64)
    values = np.empty((900, 4), dtype=np.float64)
    for node in range(4):
        values[:, node] = 82.0 + node + 0.35 * np.sin(
            np.arange(900) / (13.0 + node) + phase
        )
    target_node = CASE_IDS.index(case_id) % 4
    values[320:430, target_node] -= 62.0
    values[650:740, (target_node + 1) % 4] -= 54.0
    commissioning = timestamps < 60
    target = ((timestamps >= 320) & (timestamps <= 429)) | (
        (timestamps >= 650) & (timestamps <= 739)
    )
    unknown = (timestamps >= 190) & (timestamps <= 195)
    return ExathlonCase(
        case_id=case_id,
        trace_name=f"fixture_{case_id}",
        timestamps_s=timestamps,
        cpu_idle_percent=values,
        commissioning_mask=commissioning,
        target_mask=target,
        unknown_mask=unknown,
        evaluation_mask=~commissioning & ~unknown,
        target_intervals=(
            ExathlonInterval("cpu_contention", 320, 429),
            ExathlonInterval("cpu_contention", 650, 739),
        ),
        archive_sha256=f"{CASE_IDS.index(case_id) + 1:064x}",
        missing_sentinel_count=0,
        timestamp_gap_count=0,
    )


def _data() -> ExathlonData:
    return ExathlonData(
        tuple(_case(case_id, 0.13 * index) for index, case_id in enumerate(CASE_IDS)),
        {"source_page": "fixture"},
    )


def test_config_freezes_three_families_and_consumed_boundary() -> None:
    config = _config()

    assert tuple(row["case_id"] for row in config["cases"]) == CASE_IDS
    assert DEVELOPMENT_IDS == CASE_IDS[:2]
    assert DIAGNOSTIC_IDS == CASE_IDS[2:]
    assert tuple(row["arm_id"] for row in config["references"]) == REFERENCE_IDS
    assert set(config["parallel_mechanisms"]) == {
        "reset_page",
        "bounded_quantile",
        "rank_e_cusum",
    }
    assert config["boundaries"][
        "all_six_trace_values_and_labels_are_consumed_development_data"
    ]
    assert not config["parallel_mechanisms"]["rank_e_cusum"][
        "theoretical_guarantee_claimed"
    ]


def test_config_rejects_roster_grid_and_boundary_changes() -> None:
    config = _config()
    changed = copy.deepcopy(config)
    changed["cases"][0]["case_id"] = "replacement"
    with pytest.raises(ValueError, match="case roster"):
        validate_exathlon_sequential_config(changed)
    changed = copy.deepcopy(config)
    changed["parallel_mechanisms"]["reset_page"]["threshold_grid"][1] = 7.0
    with pytest.raises(ValueError, match="reset-Page grid"):
        validate_exathlon_sequential_config(changed)
    changed = copy.deepcopy(config)
    changed["boundaries"][
        "all_six_trace_values_and_labels_are_consumed_development_data"
    ] = False
    with pytest.raises(ValueError, match="consumed-data boundary"):
        validate_exathlon_sequential_config(changed)


def test_page_reset_is_evaluation_local_and_prevents_unbounded_carry() -> None:
    scores = np.ones((20, 2), dtype=np.float64)
    scores[8:, 0] = 4.0
    commissioning = np.arange(20) < 6
    reset, reset_meta = _page_trace(
        scores,
        commissioning,
        threshold=2.0,
        reset_after_alarm=True,
        name="reset",
    )
    unreset, unreset_meta = _page_trace(
        scores,
        commissioning,
        threshold=2.0,
        reset_after_alarm=False,
        name="unreset",
    )

    assert np.all(reset.normalized_scores[:6] == 0.0)
    assert reset_meta["system_alarm_resets"] > 0
    assert unreset_meta["system_alarm_resets"] == 0
    assert np.max(unreset.normalized_scores[-1]) > np.max(reset.normalized_scores[-1])


def test_all_new_mechanisms_are_prefix_causal() -> None:
    rng = np.random.default_rng(17)
    scores = np.maximum(0.0, rng.normal(1.0, 0.3, size=(120, 4)))
    changed = scores.copy()
    changed[90:] += 20.0
    commissioning = np.arange(120) < 20

    page_before = _page_trace(
        scores, commissioning, threshold=8.0, reset_after_alarm=True, name="page"
    )[0]
    page_after = _page_trace(
        changed, commissioning, threshold=8.0, reset_after_alarm=True, name="page"
    )[0]
    bounded_before = _bounded_quantile_trace(
        scores, commissioning, cap=16, quantile=0.99, eta=0.05
    )[0]
    bounded_after = _bounded_quantile_trace(
        changed, commissioning, cap=16, quantile=0.99, eta=0.05
    )[0]
    rank_before = _rank_e_trace(
        scores, commissioning, window=32, power=0.05, threshold=100.0
    )[0]
    rank_after = _rank_e_trace(
        changed, commissioning, window=32, power=0.05, threshold=100.0
    )[0]

    for before, after in (
        (page_before, page_after),
        (bounded_before, bounded_after),
        (rank_before, rank_after),
    ):
        assert np.array_equal(before.normalized_scores[:90], after.normalized_scores[:90])


def test_matrix_retains_every_case_variant_block_and_diagnostic() -> None:
    result = run_exathlon_sequential_root_cause(_data(), _config())

    assert len(result["case_rows"]) == 6 * (3 + 4 + 4 + 4)
    assert len(result["aggregate_rows"]) == 3 + 4 + 4 + 4
    assert len(result["time_block_rows"]) == 6 * (3 + 4 + 4 + 4) * 4
    assert len(result["mechanism_diagnostics"]) == 6 * (4 + 4 + 4 + 1)
    assert {
        (row["case_id"], row["arm_id"]) for row in result["case_rows"]
    } == {
        (case_id, arm_id)
        for case_id in CASE_IDS
        for arm_id in {row["arm_id"] for row in result["case_rows"]}
    }
    if result["page_selection"]["selected"] is not None:
        assert len(result["page_factorial_rows"]) == 6 * 4
        assert len(result["page_factorial_aggregates"]) == 4
        assert result["consumed_transfer_diagnostic"] is not None
        for comparison in result["consumed_transfer_diagnostic"]["case_comparisons"]:
            assert tuple(comparison["reference_checks"]) == REFERENCE_IDS
        assert not result["consumed_transfer_diagnostic"]["confirmation_claim_allowed"]


def test_cli_dry_run_reads_no_values_and_writes_no_output() -> None:
    output = ROOT / "outputs/p1r_exathlon/exathlon_sequential_root_cause_development_v1.json"
    before = output.read_bytes() if output.exists() else None
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_exathlon_sequential_root_cause.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads(completed.stdout) == {
        "all_values_consumed": True,
        "cases": 6,
        "fresh_confirmation": False,
        "hardware": False,
        "learner": False,
        "parallel_mechanism_families": 3,
        "ready": True,
        "scientific_run": False,
        "writes_output": False,
    }
    after = output.read_bytes() if output.exists() else None
    assert after == before
