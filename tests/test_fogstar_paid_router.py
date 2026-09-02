from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.data.fog_star import FIT_SUBJECTS, NODE_NAMES, TUNE_SUBJECTS
from autorole.train.fogstar_event_features import (
    FEATURE_NAMES, ROUTER_FEATURE_NAMES, FogStarWindows,
)
from autorole.train.fogstar_paid_router import fit_ridge_risk, run_fogstar_paid_router


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/fogstar_paid_router_pilot.yaml"
OUTPUT = ROOT / "outputs/p1r_fogstar/fogstar_paid_router_pilot_v3.json"


def _windows() -> FogStarWindows:
    features = []
    router = []
    labels = []
    subjects = []
    segments = []
    steps = []
    for subject in (*FIT_SUBJECTS, *TUNE_SUBJECTS):
        for step in range(32):
            label = int(step % 8 >= 4)
            good = (step // 2 + subject) % len(NODE_NAMES)
            rich_row = np.zeros((len(NODE_NAMES), len(FEATURE_NAMES)), dtype=np.float32)
            rich_row[:, 1] = 1.0
            rich_row[good, 0] = 4.0 if label else -4.0
            rich_row[good, 1] = 0.0
            router_row = np.zeros(
                (len(NODE_NAMES), len(ROUTER_FEATURE_NAMES)), dtype=np.float32,
            )
            router_row[:, 0] = 1.0
            router_row[good, 0] = 0.0
            features.append(rich_row)
            router.append(router_row)
            labels.append(label)
            subjects.append(subject)
            segments.append(subject)
            steps.append(step)
    count = len(labels)
    return FogStarWindows(
        features=np.stack(features), router_features=np.stack(router),
        labels=np.asarray(labels, dtype=np.int8),
        subjects=np.asarray(subjects, dtype=np.int16),
        sessions=np.ones(count, dtype=np.int16), tasks=np.ones(count, dtype=np.int8),
        segment_ids=np.asarray(segments, dtype=np.int32),
        window_in_segment=np.asarray(steps, dtype=np.int32),
        end_timestamps=np.asarray(steps, dtype=np.float64) * 0.5,
        activities=np.ones(count, dtype=np.int8),
        severity=np.asarray(labels, dtype=np.int8),
        available=np.ones((count, len(NODE_NAMES)), dtype=bool),
        history_complete_fraction=np.ones((count, len(NODE_NAMES)), dtype=np.float32),
        target_complete_fraction=np.ones((count, len(NODE_NAMES)), dtype=np.float32),
        discarded_short_segments=0,
    )


def _config() -> dict[str, object]:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_ridge_risk_fits_subject_balanced_multioutput_targets() -> None:
    x = np.linspace(-2.0, 2.0, 80)[:, None]
    targets = np.concatenate((x, -x), axis=1)
    subjects = np.repeat(np.arange(8), 10)
    model = fit_ridge_risk(x, targets, subjects, ridge=1.0)
    predicted = model.predict(x)

    assert predicted.shape == targets.shape
    assert np.corrcoef(predicted[:, 0], targets[:, 0])[0, 1] > 0.99
    assert np.corrcoef(predicted[:, 1], targets[:, 1])[0, 1] > 0.99


def test_paid_local_bid_router_uses_loso_targets_and_whole_matched_work() -> None:
    result = run_fogstar_paid_router(_windows(), _config())
    arms = {row["arm"]: row for row in result["arms"]}
    candidate = arms["paid_local_bid_router"]
    reference = arms[result["gate"]["whole_reference_arm"]]

    assert result["decision"] == "GO_PERSISTENT_ROUTING_STATE_PILOT"
    assert result["gate"]["passed"] is True
    assert result["gate"]["subject_wins"] == 5
    assert len(result["models"]["rich_fit_loso_folds"]) == len(FIT_SUBJECTS)
    assert {row["held_subject"] for row in result["models"]["rich_fit_loso_folds"]} == set(FIT_SUBJECTS)
    assert candidate["work"] == reference["work"]
    assert arms["paid_global_direct_diagnostic"]["work"]["global_feature_payload_bytes"] > candidate["work"]["bid_payload_bytes"]
    assert result["boundaries"]["all_node_sensing_identical"] is True
    assert result["boundaries"]["sensing_savings_claim"] is False
    assert result["boundaries"]["global_direct_admission_eligible"] is False
    assert all(sum(row["selected_node_counts"].values()) == len(TUNE_SUBJECTS) * 32 for row in result["arms"])


def test_tune_labels_cannot_change_paid_router_or_global_direct_actions() -> None:
    windows = _windows()
    original = run_fogstar_paid_router(windows, _config())
    poisoned_labels = windows.labels.copy()
    tune = np.isin(windows.subjects, TUNE_SUBJECTS)
    poisoned_labels[tune] = 1 - poisoned_labels[tune]
    poisoned = run_fogstar_paid_router(replace(windows, labels=poisoned_labels), _config())
    before = {row["arm"]: row["action_sha256"] for row in original["arms"]}
    after = {row["arm"]: row["action_sha256"] for row in poisoned["arms"]}

    assert before["paid_local_bid_router"] == after["paid_local_bid_router"]
    assert before["paid_global_direct_diagnostic"] == after["paid_global_direct_diagnostic"]
    assert before["outcome_oracle"] != after["outcome_oracle"]


def test_paid_router_cli_is_nonwriting_by_default() -> None:
    before = OUTPUT.read_bytes() if OUTPUT.exists() else None
    process = subprocess.run(
        [sys.executable, "scripts/data/run_fogstar_paid_router.py"],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )

    assert process.returncode == 0, process.stderr
    payload = json.loads(process.stdout)
    assert payload == {
        "all_node_sensing_identical": True,
        "fit_subjects": list(FIT_SUBJECTS),
        "hardware_used": False,
        "ready": True,
        "scientific_run": False,
        "test_outcomes_opened": False,
        "tune_subjects": list(TUNE_SUBJECTS),
        "writes_output": False,
    }
    assert (OUTPUT.read_bytes() if OUTPUT.exists() else None) == before


def test_paid_router_cli_rejects_changed_gate(tmp_path: Path) -> None:
    config = _config()
    config["gate"]["minimum_relative_brier_gain"] = 0.01
    changed = tmp_path / "changed.yaml"
    changed.write_text(yaml.safe_dump(config), encoding="utf-8")
    process = subprocess.run(
        [sys.executable, "scripts/data/run_fogstar_paid_router.py", "--config", str(changed)],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )

    assert process.returncode == 2
    assert "protocol or gate changed" in process.stderr


def test_fogstar_windows_reject_missing_router_features() -> None:
    windows = _windows()
    with pytest.raises(ValueError, match="router feature tensor"):
        replace(windows, router_features=np.empty((len(windows.labels), 4, 1)))
