from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.data.fog_star import FIT_SUBJECTS, NODE_NAMES
from autorole.train.fogstar_calibrated_late_fusion import (
    run_outer_subject_calibrated_fusion,
)
from autorole.train.fogstar_calibrated_late_fusion_contract import (
    load_config as load_parent_config,
)
from autorole.train.fogstar_event_features import (
    FEATURE_NAMES, ROUTER_FEATURE_NAMES, FogStarWindows,
)
from autorole.train.fogstar_robust_raw_pooling import (
    CANDIDATES, _available_reduce, _disagreement, run_robust_raw_pooling,
)
from autorole.train.fogstar_robust_raw_pooling_contract import (
    load_config, load_config_text,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/fogstar_robust_raw_pooling_diagnostic.yaml"
PARENT_CONFIG = ROOT / "configs/tasks/fogstar_calibrated_late_fusion_pilot.yaml"
OUTPUT = ROOT / "outputs/p1r_fogstar/fogstar_robust_raw_pooling_diagnostic_v1.json"


def _windows(*, steps: int = 8) -> FogStarWindows:
    rich_rows, low_rows = [], []
    labels, subjects, segments, positions = [], [], [], []
    zero_positive = {8, 6, 18}
    for subject in FIT_SUBJECTS:
        for step in range(steps):
            label = 0 if subject in zero_positive else int(step >= steps // 2)
            signal = 1.0 if label else -1.0
            rich = np.zeros((len(NODE_NAMES), len(FEATURE_NAMES)), dtype=np.float32)
            low = np.zeros(
                (len(NODE_NAMES), len(ROUTER_FEATURE_NAMES)), dtype=np.float32,
            )
            for node in range(len(NODE_NAMES)):
                offset = 0.07 * node + 0.015 * (subject % 4) + 0.004 * step
                rich[node, 0] = signal * (0.45 + 0.12 * node) + offset
                rich[node, 1] = offset
                low[node, 0] = signal * (0.35 + 0.08 * node) + offset
            rich_rows.append(rich)
            low_rows.append(low)
            labels.append(label)
            subjects.append(subject)
            segments.append(subject)
            positions.append(step)
    count = len(labels)
    return FogStarWindows(
        features=np.stack(rich_rows), router_features=np.stack(low_rows),
        labels=np.asarray(labels, dtype=np.int8),
        subjects=np.asarray(subjects, dtype=np.int16),
        sessions=np.ones(count, dtype=np.int16), tasks=np.ones(count, dtype=np.int8),
        segment_ids=np.asarray(segments, dtype=np.int32),
        window_in_segment=np.asarray(positions, dtype=np.int32),
        end_timestamps=np.asarray(positions, dtype=np.float64) * 0.5,
        activities=np.ones(count, dtype=np.int8),
        severity=np.asarray(labels, dtype=np.int8),
        available=np.ones((count, len(NODE_NAMES)), dtype=bool),
        history_complete_fraction=np.ones((count, len(NODE_NAMES)), dtype=np.float32),
        target_complete_fraction=np.ones((count, len(NODE_NAMES)), dtype=np.float32),
        discarded_short_segments=0,
    )


def _parent_result(windows: FogStarWindows) -> dict[str, object]:
    result = run_outer_subject_calibrated_fusion(
        windows, load_parent_config(PARENT_CONFIG),
    )
    return {
        **result,
        "decision": "CLOSE_FOGSTAR_LATE_FUSION_ADAPTATION_AND_PIVOT_REAL_TASK",
        "reference": {
            "arm": "calibrated_fixed_ankleR",
            "no_per_subject_or_metric_stitching": True,
        },
    }


@pytest.fixture(scope="module")
def parent_result() -> dict[str, object]:
    return _parent_result(_windows())


@pytest.fixture(scope="module")
def result(parent_result: dict[str, object]) -> dict[str, object]:
    return run_robust_raw_pooling(_windows(), load_config(CONFIG), parent_result)


def _arm(result: dict[str, object], name: str) -> dict[str, object]:
    return next(row for row in result["arms"] if row["arm"] == name)


def _subject(result: dict[str, object], arm: str, subject: int) -> dict[str, object]:
    return next(
        row for row in _arm(result, arm)["per_subject"] if row["subject"] == subject
    )


def test_contract_freezes_bounded_raw_family_and_consumed_source_boundary() -> None:
    config = load_config(CONFIG)

    assert config["evaluation"]["post_outcome_exploratory"] is True
    assert config["arms"]["raw_safe_convex_shrinkage"]["alpha_grid"] == [
        0.0, 0.25, 0.5, 0.75, 1.0,
    ]
    assert config["arms"]["disagreement_gated_fixed_fallback"][
        "threshold_quantile_grid"
    ] == [0.0, 0.5, 0.75, 0.9, 1.0]
    assert config["boundaries"]["all_fogstar_outcomes_consumed_for_method_development"]
    assert config["boundaries"]["nonfit_outcomes_decoded_by_runner"] is False

    changed = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    changed["arms"]["disagreement_gated_fixed_fallback"][
        "threshold_quantile_grid"
    ].append(0.95)
    with pytest.raises(ValueError, match="arms changed"):
        load_config_text(yaml.safe_dump(changed))


def test_available_robust_reducers_and_disagreement_are_deterministic() -> None:
    probabilities = np.asarray([
        [0.1, 0.2, 0.8, 0.9], [0.2, 0.4, 0.6, 0.8],
    ])
    available = np.asarray([
        [True, True, False, False], [False, False, False, False],
    ])
    ranking = (2, 0, 1, 3)

    median = _available_reduce(
        probabilities, available, ranking, kind="median",
        probability_clip=(1e-6, 0.999999),
    )
    logits = _available_reduce(
        probabilities, available, ranking, kind="logit_mean",
        probability_clip=(1e-6, 0.999999),
    )
    ranges, deviations, counts = _disagreement(probabilities, available)

    assert median.tolist() == pytest.approx([0.15, 0.6])
    assert logits[0] == pytest.approx(1 / (1 + np.exp(-np.mean([
        np.log(0.1 / 0.9), np.log(0.2 / 0.8),
    ]))))
    assert logits[1] == pytest.approx(0.6)
    assert ranges.tolist() == pytest.approx([0.1, 0.0])
    assert deviations.tolist() == pytest.approx([0.05, 0.0])
    assert counts.tolist() == [2, 0]


def test_result_reproduces_parent_raw_mean_and_keeps_complete_rosters(
    result: dict[str, object], parent_result: dict[str, object],
) -> None:
    assert result["parent_raw_mean_exactly_reproduced"] is True
    assert result["window_counts"] == {"fit": 88, "positive": 32, "subjects": 11}
    assert len(result["outer_folds"]) == 11
    assert [fold["held_subject"] for fold in result["outer_folds"]] == list(
        FIT_SUBJECTS
    )
    assert {row["arm"] for row in result["arms"]} == {
        "uncalibrated_probability_mean", *CANDIDATES,
    }
    raw = _arm(result, "uncalibrated_probability_mean")
    parent_raw = next(
        row for row in parent_result["arms"]
        if row["arm"] == "uncalibrated_probability_mean"
    )
    assert raw["prediction_sha256"] == parent_raw["prediction_sha256"]
    assert [row["threshold_sha256"] for row in raw["per_subject"]] == [
        row["threshold_sha256"] for row in parent_raw["per_subject"]
    ]


def test_all_candidates_use_identical_payload_and_are_admission_ineligible(
    result: dict[str, object],
) -> None:
    payloads = set()
    for row in result["arms"]:
        assert row["admission_eligible"] is False
        assert row["full_primary_subject_denominator"] is True
        assert row["event_bearing_subject_count"] == 8
        assert len(row["per_subject"]) == 11
        payloads.add(row["work"]["cross_node_payload_bytes"])
    assert payloads == {88 * 12}
    assert set(result["gates"]) == set(CANDIDATES)
    for gate in result["gates"].values():
        assert gate["macro_interval"]["subjects"] == 11
        assert set(gate["checks"]) >= {
            "macro_not_worse_than_raw_mean",
            "maximum_subject_regret_below_raw_mean",
            "paired_macro_interval_lower_above_zero",
        }
    json.dumps(result, allow_nan=False)


def test_held_subject_labels_cannot_change_predictions_or_inner_choices(
    parent_result: dict[str, object],
) -> None:
    windows = _windows()
    original = run_robust_raw_pooling(windows, load_config(CONFIG), parent_result)
    held_subject = FIT_SUBJECTS[0]
    labels = windows.labels.copy()
    labels[windows.subjects == held_subject] = 1 - labels[windows.subjects == held_subject]
    poisoned_windows = replace(windows, labels=labels)
    poisoned = run_robust_raw_pooling(
        poisoned_windows, load_config(CONFIG), _parent_result(poisoned_windows),
    )

    for arm in ("uncalibrated_probability_mean", *CANDIDATES):
        before, after = (
            _subject(value, arm, held_subject) for value in (original, poisoned)
        )
        assert before["prediction_sha256"] == after["prediction_sha256"]
        assert before["threshold_sha256"] == after["threshold_sha256"]
    before_fold = next(
        row for row in original["outer_folds"] if row["held_subject"] == held_subject
    )
    after_fold = next(
        row for row in poisoned["outer_folds"] if row["held_subject"] == held_subject
    )
    assert before_fold == after_fold


def test_diagnostics_are_same_cut_and_preserve_every_subject(
    result: dict[str, object],
) -> None:
    diagnostics = result["diagnostics"]
    assert diagnostics["same_cut_observables_only"] is True
    assert diagnostics["post_outcome_exploratory"] is True
    assert len(diagnostics["per_subject"]) == 11
    for row in diagnostics["per_subject"]:
        assert row["windows"] > 0
        assert 0.0 <= row["fallback_fraction"] <= 1.0
        assert 0.0 <= row["mean_available_nodes"] <= len(NODE_NAMES)
        assert row["mean_probability_range"] >= 0.0


def test_robust_pooling_cli_is_nonwriting_by_default() -> None:
    before = OUTPUT.read_bytes() if OUTPUT.exists() else None
    process = subprocess.run(
        [sys.executable, "scripts/data/run_fogstar_robust_raw_pooling.py"],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )

    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout) == {
        "candidate_arms": 4, "candidate_arms_admission_eligible": False,
        "decoded_subjects": list(FIT_SUBJECTS), "hardware_used": False,
        "nonfit_outcomes_decoded": False, "post_outcome_exploratory": True,
        "ready": True, "scientific_run": False, "writes_output": False,
    }
    assert (OUTPUT.read_bytes() if OUTPUT.exists() else None) == before
