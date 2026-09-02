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
from autorole.train.fogstar_event_triggered_router import (
    _event_trigger_schedule, run_fogstar_event_triggered_router,
)
from autorole.train.fogstar_paid_router import run_fogstar_paid_router
from autorole.train.fogstar_persistent_router import run_fogstar_persistent_router


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/fogstar_event_triggered_router_pilot.yaml"
PAID_CONFIG = ROOT / "configs/tasks/fogstar_paid_router_pilot.yaml"
PERSISTENT_CONFIG = ROOT / "configs/tasks/fogstar_persistent_router_pilot.yaml"
OUTPUT = ROOT / "outputs/p1r_fogstar/fogstar_event_triggered_router_pilot_v5.json"


def _load(path: Path) -> dict[str, object]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _windows() -> FogStarWindows:
    features, router, labels, subjects, segments, steps = [], [], [], [], [], []
    for subject in (*FIT_SUBJECTS, *TUNE_SUBJECTS):
        for step in range(32):
            label = int(step % 8 >= 4)
            good = (step // 8 + subject) % len(NODE_NAMES)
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


def _parent(windows: FogStarWindows) -> dict[str, object]:
    paid = run_fogstar_paid_router(windows, _load(PAID_CONFIG))
    paid["decision"] = _load(PERSISTENT_CONFIG)["parent"]["expected_decision"]
    persistent = run_fogstar_persistent_router(windows, _load(PERSISTENT_CONFIG), paid)
    persistent["decision"] = _load(CONFIG)["parent"]["expected_decision"]
    return persistent


def _run(windows: FogStarWindows) -> dict[str, object]:
    return run_fogstar_event_triggered_router(windows, _load(CONFIG), _parent(windows))


def test_local_trigger_uses_delta_age_availability_and_segment_reset() -> None:
    codes = np.asarray([
        [10, 20, 30, 40], [12, 20, 30, 40], [15, 20, 30, 40], [15, 20, 30, 40],
        [15, 20, 30, 40], [15, 20, 30, 40],
    ], dtype=np.uint8)
    available = np.ones_like(codes, dtype=bool)
    available[3, 2] = False
    segments = np.asarray([0, 0, 0, 0, 0, 1])
    _, sent = _event_trigger_schedule(
        codes, available, segments, 4, 3, (0, 1, 2, 3), use_cache=True,
    )

    assert sent[0].tolist() == [True, True, True, True]
    assert sent[1].tolist() == [False, False, False, False]
    assert sent[2].tolist() == [True, False, False, False]
    assert sent[3].tolist() == [False, True, True, True]
    assert sent[5].tolist() == [True, True, True, True]


def test_cache_and_no_cache_share_messages_but_not_hidden_state() -> None:
    codes = np.asarray([[5, 10, 30, 40], [6, 11, 30, 40]], dtype=np.uint8)
    available = np.ones_like(codes, dtype=bool)
    segments = np.zeros(2, dtype=np.int8)
    cached, sent = _event_trigger_schedule(
        codes, available, segments, 10, 4, (1, 0, 2, 3), use_cache=True,
    )
    no_cache, same_sent = _event_trigger_schedule(
        codes, available, segments, 10, 4, (1, 0, 2, 3), use_cache=False,
    )

    np.testing.assert_array_equal(sent, same_sent)
    assert cached.tolist() == [0, 0]
    assert no_cache.tolist() == [0, 1]


def test_each_node_trigger_is_independent_of_unsent_peer_values() -> None:
    codes = np.asarray([
        [5, 10, 30, 40], [8, 11, 31, 41], [12, 12, 32, 42], [13, 13, 33, 43],
    ], dtype=np.uint8)
    changed_peer = codes.copy()
    changed_peer[:, 1] = [200, 10, 220, 20]
    available = np.ones_like(codes, dtype=bool)
    segments = np.zeros(len(codes), dtype=np.int8)
    _, original = _event_trigger_schedule(
        codes, available, segments, 4, 8, (0, 1, 2, 3), use_cache=True,
    )
    _, changed = _event_trigger_schedule(
        changed_peer, available, segments, 4, 8, (0, 1, 2, 3), use_cache=True,
    )

    np.testing.assert_array_equal(original[:, 0], changed[:, 0])


def test_fit_only_trigger_and_parent_arms_are_exact() -> None:
    result = _run(_windows())
    arms = {row["arm"]: row for row in result["arms"]}

    assert len(result["fit_grid"]) == 20
    assert result["fit_selection"]["qualifies_task_tolerance"] is True
    assert result["parent_reproduction"]["verified"] is True
    assert (
        arms["event_triggered_persistent_cache"]["transmission_sha256"]
        == arms["same_transmissions_no_cache"]["transmission_sha256"]
    )
    assert (
        arms["event_triggered_persistent_cache"]["work"]
        == arms["same_transmissions_no_cache"]["work"]
    )
    assert result["boundaries"]["test_outcomes_opened"] is False
    assert result["boundaries"]["communication_reduction_only"] is True


def test_tune_label_poison_cannot_change_trigger_or_actions() -> None:
    windows = _windows()
    original = _run(windows)
    labels = windows.labels.copy()
    labels[np.isin(windows.subjects, TUNE_SUBJECTS)] ^= 1
    poisoned_windows = replace(windows, labels=labels)
    poisoned = _run(poisoned_windows)
    before = {
        row["arm"]: (row["action_sha256"], row["transmission_sha256"])
        for row in original["arms"]
    }
    after = {
        row["arm"]: (row["action_sha256"], row["transmission_sha256"])
        for row in poisoned["arms"]
    }

    assert original["fit_selection"] == poisoned["fit_selection"]
    assert before == after


def test_changed_parent_action_is_rejected() -> None:
    windows = _windows()
    parent = _parent(windows)
    arm = next(row for row in parent["arms"] if row["arm"] == "direct_bid_every_window")
    arm["action_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="parent reproduction"):
        run_fogstar_event_triggered_router(windows, _load(CONFIG), parent)


def test_event_trigger_cli_is_nonwriting_by_default() -> None:
    before = OUTPUT.read_bytes() if OUTPUT.exists() else None
    process = subprocess.run(
        [sys.executable, "scripts/data/run_fogstar_event_triggered_router.py"],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )

    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout) == {
        "ready": True,
        "scientific_run": False,
        "simulator_or_hardware_used": False,
        "test_outcomes_opened": False,
        "trigger_grid_cells": 20,
        "writes_output": False,
    }
    assert (OUTPUT.read_bytes() if OUTPUT.exists() else None) == before


def test_event_trigger_cli_rejects_changed_gate(tmp_path: Path) -> None:
    config = _load(CONFIG)
    config["gate"]["minimum_bid_work_reduction"] = 0.1
    changed = tmp_path / "changed.yaml"
    changed.write_text(yaml.safe_dump(config), encoding="utf-8")
    process = subprocess.run(
        [sys.executable, "scripts/data/run_fogstar_event_triggered_router.py", "--config", str(changed)],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )

    assert process.returncode == 2
    assert "scientific gate changed" in process.stderr
