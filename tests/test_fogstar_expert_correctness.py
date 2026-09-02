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
from autorole.train.fogstar_expert_correctness import (
    load_config, load_config_text, run_outer_subject_ova,
)
from autorole.train.fogstar_expert_correctness_metrics import (
    choose_highest, fit_expert_models, fit_stable_ridge_logistic,
    fit_weighted_logistic, predict_expert_models,
)
from autorole.train.fogstar_event_opportunity import fit_ridge_logistic
from autorole.train.fogstar_paid_router import _placement_design


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/fogstar_outer_subject_ova_router_pilot.yaml"
PARENT = ROOT / "configs/tasks/fogstar_paid_router_pilot.yaml"
OUTPUT = ROOT / "outputs/p1r_fogstar/fogstar_outer_subject_ova_router_pilot_v1.json"


def _windows(*, steps: int = 24) -> FogStarWindows:
    features = []
    router = []
    labels = []
    subjects = []
    segments = []
    positions = []
    for subject in FIT_SUBJECTS:
        for step in range(steps):
            label = int(step % 8 >= 4)
            good = (step // 2 + subject) % len(NODE_NAMES)
            rich = np.zeros((len(NODE_NAMES), len(FEATURE_NAMES)), dtype=np.float32)
            rich[:, 1] = 1.0
            rich[good, 0] = 4.0 if label else -4.0
            rich[good, 1] = 0.0
            low = np.ones(
                (len(NODE_NAMES), len(ROUTER_FEATURE_NAMES)), dtype=np.float32,
            )
            low[good] = 0.0
            features.append(rich)
            router.append(low)
            labels.append(label)
            subjects.append(subject)
            segments.append(subject)
            positions.append(step)
    count = len(labels)
    return FogStarWindows(
        features=np.stack(features), router_features=np.stack(router),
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


def _parent() -> dict[str, object]:
    return yaml.safe_load(PARENT.read_text(encoding="utf-8"))


def _arm(result: dict[str, object], name: str) -> dict[str, object]:
    return next(row for row in result["arms"] if row["arm"] == name)


def _subject_action(result: dict[str, object], arm: str, subject: int) -> str:
    row = _arm(result, arm)
    return next(value for value in row["per_subject"] if value["subject"] == subject)[
        "action_sha256"
    ]


def test_config_freezes_expert_interactions_and_no_fresh_fogstar_claim() -> None:
    config = load_config(CONFIG)
    assert config["routers"]["ova_event_balanced_global"]["input"].endswith(
        "expert_specific_head"
    )
    assert config["boundaries"]["all_fogstar_nonfit_outcomes_already_consumed"] is True
    assert config["boundaries"]["nonfit_outcomes_decoded_by_runner"] is False
    assert config["parent"]["nested_rich_solver"]["family"] == (
        "damped_newton_armijo_backtracking"
    )
    assert config["controls"]["conservative_gate_reference"].endswith(
        "frozen_squared_loss_local"
    )

    changed = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    changed["routers"]["ova_event_balanced_local"]["input"] = "shared_slope"
    with pytest.raises(ValueError, match="router recipe changed"):
        load_config_text(yaml.safe_dump(changed))


def test_weighted_logistic_fits_signal_and_handles_constant_expert() -> None:
    values = np.linspace(-2.0, 2.0, 80)[:, None]
    weights = np.ones(80)
    model = fit_weighted_logistic(
        values, (values[:, 0] > 0).astype(np.int8), weights,
        ridge=1.0, maximum_iterations=40, tolerance=1e-8,
    )
    constant = fit_weighted_logistic(
        values, np.ones(80, dtype=np.int8), weights,
        ridge=1.0, maximum_iterations=40, tolerance=1e-8,
    )

    assert model.predict(np.asarray([[-1.0], [1.0]])).tolist()[0] < 0.5
    assert model.predict(np.asarray([[-1.0], [1.0]])).tolist()[1] > 0.5
    assert constant.iterations == 0
    assert np.all(constant.predict(values) > 0.99)


def test_damped_rich_solver_matches_parent_objective_when_full_newton_converges() -> None:
    windows = _windows(steps=16)
    features = _placement_design(windows.features)
    labels = np.repeat(windows.labels, len(NODE_NAMES))
    subjects = np.repeat(windows.subjects, len(NODE_NAMES))
    old = fit_ridge_logistic(
        features, labels, subjects, ridge=1.0,
        maximum_iterations=40, tolerance=1e-8,
    )
    stable = fit_stable_ridge_logistic(
        features, labels, subjects, ridge=1.0,
        maximum_iterations=40, tolerance=1e-8,
        armijo=1e-4, minimum_step=2.0 ** -30,
    )

    assert old.converged is True
    assert np.allclose(stable.coefficients, old.coefficients, rtol=0.0, atol=1e-10)


def test_global_expert_heads_change_ranking_with_causal_context() -> None:
    values = np.linspace(-2.0, 2.0, 80)[:, None]
    correctness = np.stack((
        values[:, 0] > 0, values[:, 0] <= 0,
        np.zeros(80, dtype=bool), np.ones(80, dtype=bool),
    ), axis=1).astype(np.int8)
    models = fit_expert_models(
        values, correctness, np.ones(80), ridge=1.0,
        maximum_iterations=40, tolerance=1e-8,
    )
    scores = predict_expert_models(models, np.asarray([[-1.0], [1.0]]))

    assert scores[0, 1] > scores[0, 0]
    assert scores[1, 0] > scores[1, 1]


def test_highest_choice_respects_fold_ranking_when_all_nodes_available() -> None:
    ranking = (2, 0, 3, 1)
    scores = np.broadcast_to(
        np.asarray([-ranking.index(node) for node in range(4)]), (3, 4),
    )
    available = np.ones((3, 4), dtype=bool)
    available[1, 2] = False

    assert choose_highest(scores, available, ranking).tolist() == [2, 0, 2]


def test_outer_subject_pilot_is_complete_matched_and_conservative() -> None:
    result = run_outer_subject_ova(_windows(), _parent(), load_config(CONFIG))
    local = _arm(result, "ova_event_balanced_local")
    reference = _arm(result, result["references"]["gate_reference"])
    global_row = _arm(result, "ova_event_balanced_global")

    assert len(result["outer_folds"]) == len(FIT_SUBJECTS)
    assert [row["held_subject"] for row in result["outer_folds"]] == list(FIT_SUBJECTS)
    assert all(len(row["train_subjects"]) == len(FIT_SUBJECTS) - 1 for row in result["outer_folds"])
    assert local["work"] == reference["work"]
    assert global_row["work"]["global_risk_model_macs"] > local["work"]["local_risk_model_macs"]
    assert result["references"]["no_per_subject_or_metric_stitching"] is True
    assert result["references"]["gate_reference"] == "frozen_squared_loss_local"
    assert all(row["full_subject_transition_denominator"] for row in result["arms"])
    assert all(sum(row["selected_node_counts"].values()) == len(_windows().labels)
               for row in result["arms"])
    json.dumps(result, allow_nan=False)


def test_held_subject_labels_cannot_change_legal_held_actions() -> None:
    windows = _windows()
    original = run_outer_subject_ova(windows, _parent(), load_config(CONFIG))
    subject = FIT_SUBJECTS[0]
    labels = windows.labels.copy()
    labels[windows.subjects == subject] = 1 - labels[windows.subjects == subject]
    poisoned = run_outer_subject_ova(
        replace(windows, labels=labels), _parent(), load_config(CONFIG),
    )

    for arm in (
        "frozen_squared_loss_local", "ova_subject_local",
        "ova_event_balanced_local", "ova_event_balanced_global",
    ):
        assert _subject_action(original, arm, subject) == _subject_action(poisoned, arm, subject)
    assert _subject_action(original, "outcome_correctness_oracle", subject) != _subject_action(
        poisoned, "outcome_correctness_oracle", subject,
    )


def test_expert_correctness_cli_is_nonwriting_by_default() -> None:
    before = OUTPUT.read_bytes() if OUTPUT.exists() else None
    process = subprocess.run(
        [sys.executable, "scripts/data/run_fogstar_expert_correctness.py"],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )

    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout) == {
        "decoded_subjects": list(FIT_SUBJECTS), "hardware_used": False,
        "inner_folds_per_outer": len(FIT_SUBJECTS) - 1,
        "nonfit_outcomes_decoded": False, "outer_folds": len(FIT_SUBJECTS),
        "ready": True, "scientific_run": False, "writes_output": False,
    }
    assert (OUTPUT.read_bytes() if OUTPUT.exists() else None) == before
