from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.data.fog_star import (
    FIT_SUBJECTS, NODE_NAMES, TEST_SUBJECTS, TUNE_SUBJECTS,
)
from autorole.train.fogstar_event_features import (
    FEATURE_NAMES, ROUTER_FEATURE_NAMES, FogStarWindows,
)
from autorole.train.fogstar_paid_router import run_fogstar_paid_router
from autorole.train.fogstar_paid_router_confirmation import (
    combine_fit_test_windows, load_confirmation_config,
    load_confirmation_config_text,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/fogstar_paid_router_test_confirmation.yaml"
PARENT_CONFIG = ROOT / "configs/tasks/fogstar_paid_router_pilot.yaml"
OUTPUT = ROOT / "outputs/p1r_fogstar/fogstar_paid_router_test_confirmation_v1.json"


def _windows(subject_roster: tuple[int, ...], *, steps: int = 16) -> FogStarWindows:
    features = []
    router = []
    labels = []
    subjects = []
    segments = []
    window_steps = []
    for subject in subject_roster:
        for step in range(steps):
            label = int(step % 8 >= 4)
            good = (step // 2 + subject) % len(NODE_NAMES)
            rich_row = np.zeros((len(NODE_NAMES), len(FEATURE_NAMES)), dtype=np.float32)
            rich_row[:, 1] = 1.0
            rich_row[good, 0] = 4.0 if label else -4.0
            rich_row[good, 1] = 0.0
            router_row = np.ones(
                (len(NODE_NAMES), len(ROUTER_FEATURE_NAMES)), dtype=np.float32,
            )
            router_row[good] = 0.0
            features.append(rich_row)
            router.append(router_row)
            labels.append(label)
            subjects.append(subject)
            segments.append(subject)
            window_steps.append(step)
    count = len(labels)
    return FogStarWindows(
        features=np.stack(features), router_features=np.stack(router),
        labels=np.asarray(labels, dtype=np.int8),
        subjects=np.asarray(subjects, dtype=np.int16),
        sessions=np.ones(count, dtype=np.int16), tasks=np.ones(count, dtype=np.int8),
        segment_ids=np.asarray(segments, dtype=np.int32),
        window_in_segment=np.asarray(window_steps, dtype=np.int32),
        end_timestamps=np.asarray(window_steps, dtype=np.float64) * 0.5,
        activities=np.ones(count, dtype=np.int8),
        severity=np.asarray(labels, dtype=np.int8),
        available=np.ones((count, len(NODE_NAMES)), dtype=bool),
        history_complete_fraction=np.ones((count, len(NODE_NAMES)), dtype=np.float32),
        target_complete_fraction=np.ones((count, len(NODE_NAMES)), dtype=np.float32),
        discarded_short_segments=0,
    )


def _parent_config() -> dict[str, object]:
    return yaml.safe_load(PARENT_CONFIG.read_text(encoding="utf-8"))


def test_confirmation_config_freezes_parent_split_method_and_gate() -> None:
    config = load_confirmation_config(CONFIG)

    assert config["split"]["test_subjects"] == list(TEST_SUBJECTS)
    assert config["split"]["tune_refit_or_selection"] is False
    assert config["evaluation"]["minimum_subject_wins"] == 5
    assert config["boundaries"]["test_outcomes_are_decoded_once_by_actual_runner"] is True

    changed = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    changed["method"]["bid_bytes_per_node_window"] = 2
    with pytest.raises(ValueError, match="method changed"):
        load_confirmation_config_text(yaml.safe_dump(changed))


def test_combined_windows_exclude_tune_and_keep_test_segments_distinct() -> None:
    development = _windows(FIT_SUBJECTS + TUNE_SUBJECTS, steps=2)
    test = _windows(TEST_SUBJECTS, steps=2)
    combined = combine_fit_test_windows(development, test)

    assert set(combined.subjects.tolist()) == set(FIT_SUBJECTS + TEST_SUBJECTS)
    assert not set(combined.subjects.tolist()) & set(TUNE_SUBJECTS)
    fit_segments = set(combined.segment_ids[np.isin(combined.subjects, FIT_SUBJECTS)])
    test_segments = set(combined.segment_ids[np.isin(combined.subjects, TEST_SUBJECTS)])
    assert fit_segments.isdisjoint(test_segments)


def test_six_subject_confirmation_actions_do_not_depend_on_test_labels() -> None:
    fit = _windows(FIT_SUBJECTS, steps=16)
    test = _windows(TEST_SUBJECTS, steps=16)
    combined = combine_fit_test_windows(
        _windows(FIT_SUBJECTS + TUNE_SUBJECTS, steps=16), test,
    )
    assert len(fit.labels) + len(test.labels) == len(combined.labels)
    kwargs = {
        "evaluation_subjects": TEST_SUBJECTS,
        "evaluation_name": "test",
        "minimum_subject_wins": 5,
        "test_outcomes_opened": True,
    }
    original = run_fogstar_paid_router(combined, _parent_config(), **kwargs)
    labels = combined.labels.copy()
    test_rows = np.isin(combined.subjects, TEST_SUBJECTS)
    labels[test_rows] = 1 - labels[test_rows]
    poisoned = run_fogstar_paid_router(
        replace(combined, labels=labels), _parent_config(), **kwargs,
    )
    before = {row["arm"]: row["action_sha256"] for row in original["arms"]}
    after = {row["arm"]: row["action_sha256"] for row in poisoned["arms"]}

    assert original["window_counts"]["test"] == len(test.labels)
    assert len(next(row for row in original["arms"] if row["arm"] == "paid_local_bid_router")["per_subject"]) == 6
    assert before["paid_local_bid_router"] == after["paid_local_bid_router"]
    assert before["paid_global_direct_diagnostic"] == after["paid_global_direct_diagnostic"]
    assert before["outcome_oracle"] != after["outcome_oracle"]
    assert original["models"]["rich_parameter_sha256"] == poisoned["models"]["rich_parameter_sha256"]
    assert original["models"]["local_risk_parameter_sha256"] == poisoned["models"]["local_risk_parameter_sha256"]


def test_confirmation_cli_dry_run_does_not_open_test_or_write() -> None:
    before = OUTPUT.read_bytes() if OUTPUT.exists() else None
    process = subprocess.run(
        [sys.executable, "scripts/data/run_fogstar_paid_router_confirmation.py"],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )

    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout) == {
        "hardware_used": False,
        "decodes_test_outcomes": False,
        "parent_reproduction_required_before_test_opening": True,
        "ready": True,
        "scientific_run": False,
        "test_subjects": list(TEST_SUBJECTS),
        "writes_output": False,
    }
    assert (OUTPUT.read_bytes() if OUTPUT.exists() else None) == before


def test_confirmation_cli_rejects_changed_parent_identity(tmp_path: Path) -> None:
    changed = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    changed["parent"]["result_sha256"] = "0" * 64
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(changed), encoding="utf-8")
    process = subprocess.run(
        [sys.executable, "scripts/data/run_fogstar_paid_router_confirmation.py", "--config", str(path)],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )

    assert process.returncode == 2
    assert "confirmation parent changed" in process.stderr
