from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.train.daphnet_prefix_conditioned_teacher import (
    RiskSequence,
    build_paid_prefix_features,
    parameter_budget,
    predict_risk_sequences,
    split_risk_sequences,
    train_risk_model,
    validate_prefix_teacher_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/daphnet_prefix_conditioned_teacher.yaml"
RUNNER = ROOT / "scripts/data/run_daphnet_prefix_conditioned_teacher.py"


def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_config_freezes_same_cut_nested_model_budget() -> None:
    config = validate_prefix_teacher_config(_config())
    assert config["information_cut"]["train_targets"] == "inner_loso_remainder_counterfactual_site_risk"
    assert config["models"]["seeds"] == [31627, 31643, 31649]
    assert config["scientific_boundary"]["same_cut_causal_task_policy"]
    assert not config["scientific_boundary"]["network_admission_eligible"]


@pytest.mark.parametrize(
    "section,field,value,match",
    [
        ("data", "opened_subjects", [1], "roster"),
        ("data", "block_epochs", 2, "timing"),
        ("information_cut", "prefix_epochs", 2, "information cut"),
        ("models", "train_epochs", 10, "model budget"),
        ("gate", "minimum_task_subject_wins", 4, "subject gate"),
    ],
)
def test_config_rejects_post_design_mutation(section, field, value, match) -> None:
    config = deepcopy(_config())
    config[section][field] = value
    with pytest.raises(ValueError, match=match):
        validate_prefix_teacher_config(config)


def test_direct_and_recurrent_parameter_budgets_are_matched() -> None:
    budget = parameter_budget(138, direct_hidden=52, recurrent_hidden=16)
    assert budget["ratio"] <= 1.05


def test_split_sequences_resets_at_segment_boundaries() -> None:
    class Blocks:
        segment_ids = np.asarray([10, 10, 20, 20])
    features = np.arange(12, dtype=np.float32).reshape(4, 3)
    targets = np.arange(12, dtype=np.float32).reshape(4, 3)
    sequences = split_risk_sequences(
        features, targets, np.asarray([0, 1, 2, 3]), Blocks())
    assert [row.segment_id for row in sequences] == [10, 20]
    assert [len(row.features) for row in sequences] == [2, 2]


def test_paid_prefix_features_ignore_unacquired_current_and_future_rich_values() -> None:
    class Features:
        sentinel = np.arange(24, dtype=np.float32).reshape(4, 6)
        rich = np.arange(60, dtype=np.float32).reshape(4, 3, 5)

    class Blocks:
        epoch_indices = np.asarray([[0, 1, 2, 3]])
        block_in_segment = np.asarray([0])

    predictions = np.arange(32, dtype=np.float64).reshape(4, 8)
    before = build_paid_prefix_features(
        Features(), Blocks(), np.asarray([0]), 2, predictions)
    poisoned_rich = Features.rich.copy()
    poisoned_rich[1:] = 1e9
    poisoned_rich[0, 0] = -1e9
    poisoned_rich[0, 2] = 1e9

    class PoisonedFeatures:
        sentinel = Features.sentinel.copy()
        rich = poisoned_rich

    after = build_paid_prefix_features(
        PoisonedFeatures(), Blocks(), np.asarray([0]), 2, predictions)
    np.testing.assert_array_equal(before, after)


def test_tiny_training_is_deterministic_and_causal_by_sequence() -> None:
    sequences = [
        RiskSequence(1, np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
                     np.asarray([[0.0, 1.0, 2.0], [2.0, 1.0, 0.0]], dtype=np.float32),
                     np.asarray([0, 1])),
        RiskSequence(2, np.asarray([[0.5, 0.5]], dtype=np.float32),
                     np.asarray([[1.0, 0.0, 1.0]], dtype=np.float32), np.asarray([2])),
    ]
    first = train_risk_model(
        sequences, kind="recurrent", direct_hidden=3, recurrent_hidden=2,
        epochs=5, learning_rate=0.01, weight_decay=0.0, seed=7)
    second = train_risk_model(
        sequences, kind="recurrent", direct_hidden=3, recurrent_hidden=2,
        epochs=5, learning_rate=0.01, weight_decay=0.0, seed=7)
    np.testing.assert_array_equal(
        predict_risk_sequences(first, sequences), predict_risk_sequences(second, sequences))
    poisoned = [
        RiskSequence(row.segment_id, row.features, row.targets + 10_000.0, row.block_indices)
        for row in sequences
    ]
    np.testing.assert_array_equal(
        predict_risk_sequences(first, sequences), predict_risk_sequences(first, poisoned))


def test_runner_dry_run_is_write_free() -> None:
    config = _config()
    output = ROOT / config["output_json"]
    before = output.read_bytes() if output.exists() else None
    completed = subprocess.run(
        [sys.executable, str(RUNNER), "--config", str(CONFIG)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["ready"] and not payload["scientific_run"] and not payload["writes_output"]
    assert payload["same_cut_causal_task_policy"]
    assert not payload["network_admission_eligible"]
    assert payload["reserved_subjects_opened"] == []
    after = output.read_bytes() if output.exists() else None
    assert before == after
