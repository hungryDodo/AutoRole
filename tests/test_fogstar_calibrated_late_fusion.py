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
    load_config, load_config_text,
)
from autorole.train.fogstar_event_features import (
    FEATURE_NAMES, ROUTER_FEATURE_NAMES, FogStarWindows,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/fogstar_calibrated_late_fusion_pilot.yaml"
OUTPUT = ROOT / "outputs/p1r_fogstar/fogstar_calibrated_late_fusion_pilot_v1.json"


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


@pytest.fixture(scope="module")
def result() -> dict[str, object]:
    return run_outer_subject_calibrated_fusion(_windows(), load_config(CONFIG))


def _arm(result: dict[str, object], name: str) -> dict[str, object]:
    return next(row for row in result["arms"] if row["arm"] == name)


def _subject_row(result: dict[str, object], arm: str, subject: int) -> dict[str, object]:
    return next(
        row for row in _arm(result, arm)["per_subject"] if row["subject"] == subject
    )


def test_contract_freezes_nested_oof_calibration_and_no_nonfit_access() -> None:
    config = load_config(CONFIG)

    assert config["evaluation"]["inner_folds_per_outer"] == 10
    assert config["calibration"]["fitted_on"] == "inner_subject_oof_predictions_only"
    assert config["arms"]["minimax_safe_convex_shrinkage"]["alpha_grid"] == [
        0.0, 0.25, 0.5, 0.75, 1.0,
    ]
    assert config["boundaries"]["nonfit_outcomes_decoded_by_runner"] is False

    changed = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    changed["calibration"]["fitted_on"] = "outer_held_subject"
    with pytest.raises(ValueError, match="calibration changed"):
        load_config_text(yaml.safe_dump(changed))


def test_calibrated_fusion_has_complete_nested_roster_and_model_provenance(
    result: dict[str, object],
) -> None:
    assert len(result["outer_folds"]) == 11
    assert [fold["held_subject"] for fold in result["outer_folds"]] == list(
        FIT_SUBJECTS
    )
    for fold in result["outer_folds"]:
        assert fold["inner_folds"] == 10
        assert len(fold["train_subjects"]) == 10
        assert fold["inner_oof_windows"] + fold["held_windows"] == len(_windows().labels)
        for key in (
            "inner_node_model_bundle_sha256", "outer_node_model_bundle_sha256",
            "calibrator_bundle_sha256", "stacker_sha256",
        ):
            assert len(fold[key]) == 64
        assert [row["alpha"] for row in fold["shrinkage_candidates"]] == [
            0.0, 0.25, 0.5, 0.75, 1.0,
        ]


def test_every_arm_keeps_all_subjects_and_fusion_is_explicitly_unaccounted(
    result: dict[str, object],
) -> None:
    names = {row["arm"] for row in result["arms"]}
    assert len(names) == 14
    for row in result["arms"]:
        assert row["full_primary_subject_denominator"] is True
        assert row["event_bearing_subject_count"] == 8
        assert len(row["per_subject"]) == 11
        assert np.isfinite(row["subject_balanced_log_loss"])
        assert 0.0 <= row["subject_balanced_ece_10_equal_width"] <= 1.0
    for name in (
        "uncalibrated_probability_mean", "calibrated_probability_mean",
        "oof_logistic_stacker", "minimax_safe_convex_shrinkage",
    ):
        row = _arm(result, name)
        assert row["admission_eligible"] is False
        assert row["work"]["cross_node_payload_bytes"] == len(_windows().labels) * 12
    json.dumps(result, allow_nan=False)
    assert set(result["late_fusion_diagnostics"]) == {"uncalibrated", "calibrated"}


def test_held_subject_outcomes_do_not_change_its_predictions_or_meta_choices() -> None:
    windows = _windows()
    original = run_outer_subject_calibrated_fusion(windows, load_config(CONFIG))
    subject = FIT_SUBJECTS[0]
    labels = windows.labels.copy()
    labels[windows.subjects == subject] = 1 - labels[windows.subjects == subject]
    poisoned = run_outer_subject_calibrated_fusion(
        replace(windows, labels=labels), load_config(CONFIG),
    )

    for arm in (
        "raw_fixed_ankleR", "calibrated_fixed_ankleR",
        "train_selected_calibrated_fixed", "calibrated_probability_mean",
        "oof_logistic_stacker", "minimax_safe_convex_shrinkage",
    ):
        before, after = (
            _subject_row(value, arm, subject) for value in (original, poisoned)
        )
        assert before["prediction_sha256"] == after["prediction_sha256"]
        assert before["threshold_sha256"] == after["threshold_sha256"]
    before_fold = next(
        fold for fold in original["outer_folds"] if fold["held_subject"] == subject
    )
    after_fold = next(
        fold for fold in poisoned["outer_folds"] if fold["held_subject"] == subject
    )
    assert before_fold == after_fold


def test_gates_use_one_whole_fixed_reference_and_subject_intervals(
    result: dict[str, object],
) -> None:
    assert result["reference"]["arm"].startswith((
        "raw_fixed_", "calibrated_fixed_", "train_selected_",
    ))
    assert result["reference"]["no_per_subject_or_metric_stitching"] is True
    assert set(result["gates"]) == {
        "uncalibrated_probability_mean", "calibrated_probability_mean",
        "oof_logistic_stacker", "minimax_safe_convex_shrinkage",
    }
    for gate in result["gates"].values():
        assert gate["macro_interval"]["subjects"] == 11
        assert gate["checks"]["full_primary_denominator"] is True
        assert gate["checks"]["exact_event_bearing_onset_denominator"] is True
    assert "safe_worst_subject_macro" in result["gates"][
        "minimax_safe_convex_shrinkage"
    ]["checks"]


def test_calibrated_fusion_cli_is_nonwriting_by_default() -> None:
    before = OUTPUT.read_bytes() if OUTPUT.exists() else None
    process = subprocess.run(
        [sys.executable, "scripts/data/run_fogstar_calibrated_late_fusion.py"],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )

    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout) == {
        "decoded_subjects": list(FIT_SUBJECTS),
        "fusion_arms_admission_eligible": False, "hardware_used": False,
        "inner_folds_per_outer": len(FIT_SUBJECTS) - 1,
        "nonfit_outcomes_decoded": False, "outer_folds": len(FIT_SUBJECTS),
        "ready": True, "scientific_run": False, "writes_output": False,
    }
    assert (OUTPUT.read_bytes() if OUTPUT.exists() else None) == before
