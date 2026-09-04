from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.exathlon import ExathlonCase, ExathlonData, ExathlonInterval
from autorole.data.exathlon_cpu_contention import (
    representation_scores,
    run_exathlon_cpu_contention_matrix,
)
from autorole.data.exathlon_cpu_contention_config import (
    CONFIG_SHA256,
    REPRESENTATIONS,
    load_exathlon_cpu_contention_config,
    load_exathlon_cpu_contention_config_text,
)
from autorole.data.exathlon_robust_quantile_config import (
    LEGAL_MECHANISMS,
    PRIVILEGED_MECHANISMS,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/exathlon_cpu_contention_signal_matrix.yaml"


def _case(case_id: str, *, target_node: int) -> ExathlonCase:
    timestamps = np.arange(900, dtype=np.int64)
    cpu = np.empty((900, 4), dtype=np.float64)
    for node in range(4):
        cpu[:, node] = 76.0 + node + 0.8 * np.sin(np.arange(900) / (19.0 + node))
    cpu[500:650, target_node] -= 65.0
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


def _config() -> dict:
    return load_exathlon_cpu_contention_config(CONFIG)


def test_config_is_exact_and_freezes_parallel_axes() -> None:
    config = _config()

    assert CONFIG_SHA256 == "0c21512ac428944a8402bdbd0ad2239bd0afba380185d6bdd4f26ebbf268e43e"
    assert tuple(config["representations"]["parallel"]) == REPRESENTATIONS
    assert tuple(config["parallel_mechanisms"]["legal"]) == LEGAL_MECHANISMS
    assert tuple(config["parallel_mechanisms"]["privileged_diagnostics"]) == PRIVILEGED_MECHANISMS
    assert config["boundaries"]["exploratory_after_parent_labels_and_task_signal_were_inspected"]


def test_config_rejects_any_byte_mutation() -> None:
    text = CONFIG.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="config bytes changed"):
        load_exathlon_cpu_contention_config_text(text.replace("alpha010", "alpha011", 1))


def test_all_representations_are_finite_and_expose_distinct_structure() -> None:
    case = _case("case_a", target_node=2)
    scores = {name: representation_scores(case, name)[0] for name in REPRESENTATIONS}

    assert all(value.shape == (900, 4) for value in scores.values())
    assert all(np.all(np.isfinite(value)) and np.all(value >= 0.0) for value in scores.values())
    assert scores["one_sided_low_idle_level"][550, 2] > 20.0
    assert scores["peer_median_deficit_all_node"][550, 2] > 20.0
    assert scores["causal_ewma_low_idle_alpha010"][550, 2] > 10.0
    assert scores["absolute_first_difference_per_second"][550, 2] < 1.0
    assert not np.array_equal(scores["absolute_level"], scores["one_sided_low_idle_level"])


def test_causal_representations_do_not_backfill_past_scores() -> None:
    original = _case("case_a", target_node=2)
    changed_cpu = original.cpu_idle_percent.copy()
    changed_cpu[400, 1] -= 30.0
    changed = ExathlonCase(
        case_id=original.case_id,
        trace_name=original.trace_name,
        timestamps_s=original.timestamps_s.copy(),
        cpu_idle_percent=changed_cpu,
        commissioning_mask=original.commissioning_mask.copy(),
        target_mask=original.target_mask.copy(),
        unknown_mask=original.unknown_mask.copy(),
        evaluation_mask=original.evaluation_mask.copy(),
        target_intervals=original.target_intervals,
        archive_sha256=original.archive_sha256,
        missing_sentinel_count=0,
        timestamp_gap_count=0,
    )
    for representation in REPRESENTATIONS:
        before = representation_scores(original, representation)[0]
        after = representation_scores(changed, representation)[0]
        np.testing.assert_array_equal(before[:400], after[:400])


def test_parallel_matrix_crosses_every_representation_mechanism_and_case() -> None:
    config = _config()
    data = ExathlonData(
        (_case("app3_cpu81_crash", target_node=2), _case("app5_cpu82_delay", target_node=1)),
        {"source_page": "fixture"},
    )

    result = run_exathlon_cpu_contention_matrix(data, config)

    assert len(result["case_rows"]) == 2 * 5 * 8
    assert len(result["aggregate_rows"]) == 5 * 8
    assert len(result["time_block_rows"]) == 2 * 5 * 8 * 4
    assert len(result["case_profiles"]) == 2 * 5
    assert len(result["contamination_diagnostics"]) == 2 * 5
    assert {
        (row["case_id"], row["representation"], row["mechanism"])
        for row in result["case_rows"]
    } == {
        (case_id, representation, mechanism)
        for case_id in ("app3_cpu81_crash", "app5_cpu82_delay")
        for representation in REPRESENTATIONS
        for mechanism in (*LEGAL_MECHANISMS, *PRIVILEGED_MECHANISMS)
    }
    assert result["paired_gate"]["task_signal_supported"]


def test_normalized_auprc_lift_uses_full_case_prevalence() -> None:
    config = _config()
    data = ExathlonData(
        (_case("app3_cpu81_crash", target_node=2), _case("app5_cpu82_delay", target_node=1)),
        {"source_page": "fixture"},
    )

    result = run_exathlon_cpu_contention_matrix(data, config)
    for row in result["case_rows"]:
        expected = (row["system_auprc"] - row["class_prevalence"]) / (
            1.0 - row["class_prevalence"]
        )
        assert row["normalized_auprc_lift"] == pytest.approx(expected)


def test_cli_dry_run_is_non_writing_and_reports_both_parallel_axes() -> None:
    output = ROOT / "outputs/p1r_exathlon/exathlon_cpu_contention_signal_matrix_v1.json"
    before = output.read_bytes() if output.exists() else None
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_exathlon_cpu_contention_matrix.py"],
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
        "legal_mechanisms": 6,
        "privileged_diagnostics": 2,
        "ready": True,
        "representations": 5,
        "scientific_run": False,
        "writes_output": False,
    }
    after = output.read_bytes() if output.exists() else None
    assert after == before
