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
from autorole.train.fogstar_event_features import FEATURE_NAMES, ROUTER_FEATURE_NAMES, FogStarWindows
from autorole.train.fogstar_paid_router import run_fogstar_paid_router
from autorole.train.fogstar_persistent_router import (
    _cadence_actions, _risk_loso_codes, run_fogstar_persistent_router,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/fogstar_persistent_router_pilot.yaml"
PARENT_CONFIG = ROOT / "configs/tasks/fogstar_paid_router_pilot.yaml"
OUTPUT = ROOT / "outputs/p1r_fogstar/fogstar_persistent_router_pilot_v4.json"


def _windows() -> FogStarWindows:
    features, router, labels, subjects, segments, steps = [], [], [], [], [], []
    for subject in (*FIT_SUBJECTS, *TUNE_SUBJECTS):
        for step in range(32):
            label = int(step % 8 >= 4)
            good = (step // 4 + subject) % len(NODE_NAMES)
            rich = np.zeros((len(NODE_NAMES), len(FEATURE_NAMES)), dtype=np.float32)
            rich[:, 1] = 1.0
            rich[good, 0] = 4.0 if label else -4.0
            rich[good, 1] = 0.0
            low = np.zeros((len(NODE_NAMES), len(ROUTER_FEATURE_NAMES)), dtype=np.float32)
            low[:, 0] = 1.0
            low[good, 0] = 0.0
            features.append(rich)
            router.append(low)
            labels.append(label)
            subjects.append(subject)
            segments.append(subject)
            steps.append(step)
    count = len(labels)
    return FogStarWindows(
        features=np.stack(features), router_features=np.stack(router),
        labels=np.asarray(labels, dtype=np.int8), subjects=np.asarray(subjects, dtype=np.int16),
        sessions=np.ones(count, dtype=np.int16), tasks=np.ones(count, dtype=np.int8),
        segment_ids=np.asarray(segments, dtype=np.int32),
        window_in_segment=np.asarray(steps, dtype=np.int32),
        end_timestamps=np.asarray(steps, dtype=np.float64) * 0.5,
        activities=np.ones(count, dtype=np.int8), severity=np.asarray(labels, dtype=np.int8),
        available=np.ones((count, len(NODE_NAMES)), dtype=bool),
        history_complete_fraction=np.ones((count, len(NODE_NAMES)), dtype=np.float32),
        target_complete_fraction=np.ones((count, len(NODE_NAMES)), dtype=np.float32),
        discarded_short_segments=0,
    )


def _load(path: Path) -> dict[str, object]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _run(windows: FogStarWindows) -> dict[str, object]:
    parent = run_fogstar_paid_router(windows, _load(PARENT_CONFIG))
    return run_fogstar_persistent_router(windows, _load(CONFIG), parent)


def test_cadence_holds_state_and_reset_ablation_uses_same_update_cut() -> None:
    scores = np.asarray([
        [0, 3, 2, 1], [3, 0, 2, 1], [3, 0, 2, 1], [3, 0, 2, 1],
        [2, 1, 0, 3], [2, 1, 0, 3],
    ], dtype=np.uint8)
    available = np.ones_like(scores, dtype=bool)
    segments = np.asarray([0, 0, 0, 0, 1, 1])
    steps = np.asarray([0, 1, 2, 3, 0, 1])
    held, held_updates = _cadence_actions(
        scores, available, segments, steps, 4, (0, 1, 2, 3), hold_state=True,
    )
    reset, reset_updates = _cadence_actions(
        scores, available, segments, steps, 4, (0, 1, 2, 3), hold_state=False,
    )

    assert held.tolist() == [0, 0, 0, 0, 2, 2]
    assert reset.tolist() == [0, 0, 0, 0, 2, 0]
    assert held_updates.tolist() == reset_updates.tolist() == [True, False, False, False, True, False]


def test_fit_only_cadence_and_parent_direct_are_exact() -> None:
    result = _run(_windows())
    arms = {row["arm"]: row for row in result["arms"]}

    assert result["fit_cadence_selection"][0]["cadence_windows"] == 1
    assert result["gate"]["selected_cadence_windows"] == 4
    assert result["parent_reproduction"]["verified"] is True
    assert arms["persistent_held_reporter"]["work"] == arms["reset_state_between_updates"]["work"]
    assert arms["persistent_held_reporter"]["work"]["bid_payload_bytes"] < arms["direct_bid_every_window"]["work"]["bid_payload_bytes"]
    assert result["boundaries"]["test_outcomes_opened"] is False
    assert result["boundaries"]["persistent_role_claim"] is False


def test_tune_outcome_poison_cannot_change_cadence_or_actions() -> None:
    windows = _windows()
    original = _run(windows)
    labels = windows.labels.copy()
    labels[np.isin(windows.subjects, TUNE_SUBJECTS)] ^= 1
    poisoned_windows = replace(windows, labels=labels)
    poisoned_parent = run_fogstar_paid_router(poisoned_windows, _load(PARENT_CONFIG))
    # The poison is allowed to change the parent's scientific decision, but not its route.
    # Restore only the expected retained-decision marker; all direct-arm metrics remain poisoned
    # and are still checked field-for-field by the successor.
    poisoned_parent["decision"] = _load(CONFIG)["parent"]["expected_decision"]
    poisoned = run_fogstar_persistent_router(
        poisoned_windows, _load(CONFIG), poisoned_parent,
    )
    before = {row["arm"]: row["action_sha256"] for row in original["arms"]}
    after = {row["arm"]: row["action_sha256"] for row in poisoned["arms"]}

    assert original["gate"]["selected_cadence_windows"] == poisoned["gate"]["selected_cadence_windows"]
    assert before == after


def test_outer_held_fit_labels_do_not_enter_their_risk_codes() -> None:
    windows = _windows()
    config = _load(CONFIG)
    fit_rows = np.flatnonzero(np.isin(windows.subjects, FIT_SUBJECTS))
    original, folds = _risk_loso_codes(
        windows, fit_rows, config["models"]["rich"], config["models"]["risk"],
        config["cadence_selection"],
    )
    held_subject = FIT_SUBJECTS[0]
    held = windows.subjects == held_subject
    labels = windows.labels.copy()
    labels[held] ^= 1
    poisoned, _ = _risk_loso_codes(
        replace(windows, labels=labels), fit_rows,
        config["models"]["rich"], config["models"]["risk"],
        config["cadence_selection"],
    )

    assert len(folds) == len(FIT_SUBJECTS)
    assert len(folds[0]["inner_rich_folds"]) == len(FIT_SUBJECTS) - 1
    np.testing.assert_array_equal(original[held], poisoned[held])


def test_changed_parent_direct_is_rejected() -> None:
    windows = _windows()
    parent = run_fogstar_paid_router(windows, _load(PARENT_CONFIG))
    candidate = next(row for row in parent["arms"] if row["arm"] == "paid_local_bid_router")
    candidate["action_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="parent direct reproduction"):
        run_fogstar_persistent_router(windows, _load(CONFIG), parent)


def test_persistent_router_cli_is_nonwriting_by_default() -> None:
    before = OUTPUT.read_bytes() if OUTPUT.exists() else None
    process = subprocess.run(
        [sys.executable, "scripts/data/run_fogstar_persistent_router.py"],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )

    assert process.returncode == 0, process.stderr
    payload = json.loads(process.stdout)
    assert payload == {
        "cadence_candidates": [1, 2, 4, 8],
        "ready": True,
        "scientific_run": False,
        "simulator_or_hardware_used": False,
        "test_outcomes_opened": False,
        "writes_output": False,
    }
    assert (OUTPUT.read_bytes() if OUTPUT.exists() else None) == before


def test_persistent_router_cli_rejects_changed_gate(tmp_path: Path) -> None:
    config = _load(CONFIG)
    config["gate"]["minimum_bid_work_reduction"] = 0.1
    changed = tmp_path / "changed.yaml"
    changed.write_text(yaml.safe_dump(config), encoding="utf-8")
    process = subprocess.run(
        [sys.executable, "scripts/data/run_fogstar_persistent_router.py", "--config", str(changed)],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )

    assert process.returncode == 2
    assert "scientific gate changed" in process.stderr
