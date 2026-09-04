from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.battledim_reporter_dropout import (
    aggregate_arm_rows,
    current_tail_skip_indices,
    round_robin_skip_indices,
    select_fit_spares,
    select_validation_diagnostics,
)
from autorole.data.battledim_reporter_dropout_config import (
    ARM_ROSTER,
    LEGAL_ARMS,
    PRIVILEGED_ARMS,
    load_reporter_dropout_config,
    load_reporter_dropout_config_text,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/battledim_reporter_dropout_opportunity.yaml"


def _summary(delay: float, *, false_positives: int = 1) -> dict[str, object]:
    return {
        "event_rows": [{"detection_delay_steps": delay} for _ in range(6)],
        "mean_censored_detection_delay_steps": delay,
        "mean_censored_localization_hops": 2.0,
        "true_positives": 6,
        "false_positives": false_positives,
        "redundant_alarms": 0,
        "false_negatives": 0,
    }


def _point(fit_delay: float, validation_delay: float, *, fp: int = 1) -> dict[str, object]:
    return {
        "grid_index": 0,
        "fit": _summary(fit_delay, false_positives=fp),
        "validation": _summary(validation_delay, false_positives=fp),
    }


def _arm(name: str, delay: float, *, fp: int = 1) -> dict[str, object]:
    return {
        "arm": name,
        "delay_gain_vs_no_replacement_k3": 1.0 - delay / 100.0,
        "validation": _summary(delay, false_positives=fp),
    }


def test_config_freezes_faults_parallel_arms_and_consumed_boundary() -> None:
    config = load_reporter_dropout_config(CONFIG)

    assert config["fault"]["affected_reporter_indices"] == [9, 11, 19, 32]
    assert tuple(config["matrix"]["arms"]) == ARM_ROSTER
    assert tuple(config["matrix"]["legal_arms"]) == LEGAL_ARMS
    assert tuple(config["matrix"]["privileged_arms"]) == PRIVILEGED_ARMS
    assert config["boundaries"]["evaluation_2019_opened"] is False
    assert config["boundaries"]["task_opportunity_does_not_establish_paid_resource_admission"]


def test_config_rejects_fault_roster_or_post_validation_promotion_mutation() -> None:
    text = CONFIG.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="fault changed"):
        load_reporter_dropout_config_text(text.replace("[9, 11, 19, 32]", "[9, 11, 19, 31]"))
    with pytest.raises(ValueError, match="matrix changed"):
        load_reporter_dropout_config_text(
            text.replace("validation_oracle_is_post_outcome_and_never_selectable: true", "validation_oracle_is_post_outcome_and_never_selectable: false")
        )


def test_parallel_dynamic_selectors_exclude_failed_reporter_at_exact_budget() -> None:
    round_robin = round_robin_skip_indices(20, 7, 4, failed=3)
    assert round_robin.shape == (20, 4)
    assert np.all(np.sum(round_robin == 3, axis=1) == 0)
    assert np.all([len(set(row)) == 4 for row in round_robin.tolist()])
    assert np.array_equal(round_robin, round_robin_skip_indices(20, 7, 4, failed=3))

    scores = np.tile(np.arange(7, dtype=np.float64), (20, 1))
    current = current_tail_skip_indices(scores, 4, failed=6)
    assert np.all(current == np.asarray([2, 3, 4, 5]))


def test_fit_spare_selection_cannot_read_validation_and_stability_is_distinct() -> None:
    points = {
        4: _point(10.0, 1.0),
        5: _point(12.0, 100.0),
        6: _point(20.0, 0.5),
    }
    points[4]["fit"]["event_rows"] = [
        {"detection_delay_steps": value} for value in (1, 1, 1, 1, 19, 19, 19, 19)
    ]
    points[5]["fit"]["event_rows"] = [
        {"detection_delay_steps": 12} for _ in range(8)
    ]
    points[6]["fit"]["event_rows"] = [
        {"detection_delay_steps": 20} for _ in range(8)
    ]
    selected = select_fit_spares(points, nuisance_cap=16)
    poisoned = deepcopy(points)
    poisoned[4]["validation"] = _summary(100_000.0)
    poisoned[5]["validation"] = _summary(-100_000.0)

    assert selected == {"fit_task_spare": 4, "fit_split_stable_spare": 5}
    assert select_fit_spares(poisoned, nuisance_cap=16) == selected


def test_validation_diagnostics_separate_fast_tradeoff_from_strict_spare() -> None:
    reference = _point(10.0, 100.0, fp=2)
    points = {
        4: _point(10.0, 10.0, fp=50),
        5: _point(10.0, 80.0, fp=2),
    }
    selected = select_validation_diagnostics(points, reference)

    assert selected == {"validation_task_spare": 4, "validation_strict_spare": 5}


def test_aggregate_gate_uses_full_paired_denominator_and_whole_metrics() -> None:
    config = load_reporter_dropout_config(CONFIG)
    cases = [
        {"arms": [_arm("no_replacement_k3", 100.0), _arm("fit_task_spare", 80.0)]}
        for _ in range(4)
    ]
    rows = {row["arm"]: row for row in aggregate_arm_rows(cases, config)}
    assert rows["fit_task_spare"]["event_cases"] == 24
    assert rows["fit_task_spare"]["passes"] is True

    poisoned = deepcopy(cases)
    for case in poisoned:
        case["arms"][1]["validation"]["false_positives"] = 2
    bad = {row["arm"]: row for row in aggregate_arm_rows(poisoned, config)}
    assert bad["fit_task_spare"]["checks"]["false_positives"] is False
    assert bad["fit_task_spare"]["passes"] is False


def test_cli_dry_run_declares_matrix_without_opening_source_data() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_battledim_reporter_dropout_opportunity.py"],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    payload = json.loads(completed.stdout)

    assert payload["ready"] is True
    assert payload["fault_cases"] == 4
    assert payload["parallel_arms"] == 9
    assert payload["retained_alarm_grid_cells"] == 128
    assert payload["retained_alarm_grid_rows"] == 3072
    assert payload["scientific_run"] is False
    assert payload["opens_source_data"] is False
    assert payload["writes_output"] is False
    assert payload["hardware"] is False
