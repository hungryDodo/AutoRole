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
from autorole.train.fogstar_event_features import (
    FEATURE_NAMES, ROUTER_FEATURE_NAMES, FogStarWindows,
)
from autorole.train.fogstar_task_fusion import (
    load_config, load_config_text, run_outer_subject_task_fusion,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/fogstar_direct_task_fusion_pilot.yaml"
OUTPUT = ROOT / "outputs/p1r_fogstar/fogstar_direct_task_fusion_pilot_v1.json"


def _windows(*, steps: int = 16) -> FogStarWindows:
    rich_rows, low_rows = [], []
    labels, subjects, segments, positions = [], [], [], []
    zero_positive = {8, 6, 18}
    for subject in FIT_SUBJECTS:
        for step in range(steps):
            label = 0 if subject in zero_positive else int(step % 8 >= 4)
            signal = 1.0 if label else -1.0
            rich = np.zeros((len(NODE_NAMES), len(FEATURE_NAMES)), dtype=np.float32)
            low = np.zeros(
                (len(NODE_NAMES), len(ROUTER_FEATURE_NAMES)), dtype=np.float32,
            )
            for node in range(len(NODE_NAMES)):
                offset = 0.11 * node + 0.01 * (subject % 5) + 0.005 * step
                rich[node, 0] = signal * (0.7 + node * 0.1) + offset
                rich[node, 1] = offset
                low[node, 0] = signal * (0.5 + node * 0.08) + offset
                low[node, 1] = offset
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


def _arm(result: dict[str, object], name: str) -> dict[str, object]:
    return next(row for row in result["arms"] if row["arm"] == name)


def _subject_row(result: dict[str, object], arm: str, subject: int) -> dict[str, object]:
    return next(
        row for row in _arm(result, arm)["per_subject"] if row["subject"] == subject
    )


def test_config_freezes_task_level_fusion_and_consumed_nonfit_boundary() -> None:
    config = load_config(CONFIG)

    assert config["arms"]["all_node_low_rate_direct"]["admission_eligible"] is False
    assert config["controls"]["all_models_use_same_labels_weighting_solver_and_threshold_grid"]
    assert config["evaluation"]["zero_positive_subjects_retained_for_primary_metrics"] == [
        8, 6, 18,
    ]
    assert config["boundaries"]["nonfit_outcomes_decoded_by_runner"] is False

    changed = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    changed["evaluation"]["threshold_fit"] = "held_subject"
    with pytest.raises(ValueError, match="evaluation changed"):
        load_config_text(yaml.safe_dump(changed))


def test_outer_subject_task_fusion_is_complete_and_keeps_full_primary_denominator() -> None:
    result = run_outer_subject_task_fusion(_windows(), load_config(CONFIG))
    names = {row["arm"] for row in result["arms"]}

    assert len(result["outer_folds"]) == len(FIT_SUBJECTS)
    assert [row["held_subject"] for row in result["outer_folds"]] == list(FIT_SUBJECTS)
    assert names == {
        *(f"fixed_rich_{name}" for name in NODE_NAMES),
        "round_robin_single_rich", "train_ranked_availability_single_rich",
        "train_selected_whole_control", "available_probability_mean",
        "all_node_low_rate_direct", "all_node_rich_direct",
    }
    for row in result["arms"]:
        assert row["windows"] == len(_windows().labels)
        assert row["full_primary_subject_denominator"] is True
        assert len(row["per_subject"]) == 11
        assert row["event_bearing_subject_count"] == 8
    assert _arm(result, "all_node_low_rate_direct")["admission_eligible"] is False
    assert _arm(result, "all_node_rich_direct")["work"]["cross_node_payload_bytes"] > (
        _arm(result, "available_probability_mean")["work"]["cross_node_payload_bytes"]
    )
    assert result["reference"]["arm"] in names
    json.dumps(result, allow_nan=False)


def test_held_subject_labels_cannot_change_legal_predictions_or_thresholds() -> None:
    windows = _windows()
    original = run_outer_subject_task_fusion(windows, load_config(CONFIG))
    subject = FIT_SUBJECTS[0]
    labels = windows.labels.copy()
    labels[windows.subjects == subject] = 1 - labels[windows.subjects == subject]
    poisoned = run_outer_subject_task_fusion(
        replace(windows, labels=labels), load_config(CONFIG),
    )

    for arm in (
        "fixed_rich_ankleL", "train_selected_whole_control",
        "available_probability_mean", "all_node_low_rate_direct",
        "all_node_rich_direct",
    ):
        before = _subject_row(original, arm, subject)
        after = _subject_row(poisoned, arm, subject)
        assert before["prediction_sha256"] == after["prediction_sha256"]
        assert before["threshold_sha256"] == after["threshold_sha256"]


def test_peer_features_affect_fusion_but_not_unrelated_fixed_node() -> None:
    windows = _windows()
    original = run_outer_subject_task_fusion(windows, load_config(CONFIG))
    subject = FIT_SUBJECTS[0]
    held = windows.subjects == subject
    rich = windows.features.copy()
    low = windows.router_features.copy()
    rich[held, 1, 0] += 20.0
    low[held, 1, 0] += 20.0
    poisoned = run_outer_subject_task_fusion(
        replace(windows, features=rich, router_features=low), load_config(CONFIG),
    )

    assert _subject_row(
        original, "fixed_rich_ankleL", subject,
    )["prediction_sha256"] == _subject_row(
        poisoned, "fixed_rich_ankleL", subject,
    )["prediction_sha256"]
    assert _subject_row(
        original, "all_node_low_rate_direct", subject,
    )["prediction_sha256"] != _subject_row(
        poisoned, "all_node_low_rate_direct", subject,
    )["prediction_sha256"]
    assert _subject_row(
        original, "all_node_rich_direct", subject,
    )["prediction_sha256"] != _subject_row(
        poisoned, "all_node_rich_direct", subject,
    )["prediction_sha256"]


def test_fusion_gates_use_one_whole_reference_and_exact_subject_interval() -> None:
    result = run_outer_subject_task_fusion(_windows(), load_config(CONFIG))

    assert set(result["gates"]) == {
        "available_probability_mean", "all_node_low_rate_direct",
        "all_node_rich_direct",
    }
    for gate in result["gates"].values():
        assert gate["macro_interval"]["subjects"] == 11
        assert gate["checks"]["full_primary_denominator"] is True
        assert gate["checks"]["exact_event_bearing_onset_denominator"] is True
    assert result["reference"]["no_per_subject_or_metric_stitching"] is True


def test_task_fusion_cli_is_nonwriting_by_default() -> None:
    before = OUTPUT.read_bytes() if OUTPUT.exists() else None
    process = subprocess.run(
        [sys.executable, "scripts/data/run_fogstar_task_fusion.py"],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )

    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout) == {
        "decoded_subjects": list(FIT_SUBJECTS),
        "fusion_arms_admission_eligible": False, "hardware_used": False,
        "nonfit_outcomes_decoded": False, "outer_folds": len(FIT_SUBJECTS),
        "ready": True, "scientific_run": False, "writes_output": False,
    }
    assert (OUTPUT.read_bytes() if OUTPUT.exists() else None) == before
