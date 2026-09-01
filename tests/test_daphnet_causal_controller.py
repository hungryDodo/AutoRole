from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.data.daphnet import DaphnetData, DaphnetEpochs
from autorole.train import daphnet_causal_controller as dc
from autorole.train.daphnet_temporal_allocation import DecisionBlocks, ModeFeatures


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/daphnet_prior_block_event_controller.yaml"
RUNNER = ROOT / "scripts/data/run_daphnet_causal_controller.py"


def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_config_freezes_prior_only_cut_and_matched_state_comparison() -> None:
    config = dc.validate_controller_config(_config())
    boundary = config["information_boundary"]
    assert not boundary["current_block_values_or_labels_in_action"]
    assert not boundary["future_or_hidden_outcomes_in_action"]
    assert boundary["centralized_prior_low_rate_union"]
    assert not boundary["network_admission_eligible"]
    assert config["controller"]["persistent_lease_blocks"] == 2
    assert config["controller"]["matched_direct_lease_blocks"] == 1


@pytest.mark.parametrize(
    "section,field,value,match",
    [
        ("data", "opened_subjects", [1, 2], "roster"),
        ("data", "block_epochs", 2, "timing"),
        ("value_model", "threshold_quantiles", [0.5], "threshold"),
        ("controller", "credit_capacity", 99, "state recipe"),
        ("gate", "minimum_subject_wins", 1, "win gate"),
    ],
)
def test_config_rejects_post_design_mutation(section, field, value, match) -> None:
    config = deepcopy(_config())
    config[section][field] = value
    with pytest.raises(ValueError, match=match):
        dc.validate_controller_config(config)


def test_persistent_lease_changes_only_future_action_after_trigger() -> None:
    scores = np.asarray([-np.inf, -np.inf, -np.inf, -np.inf, -np.inf, 1.0, -np.inf])
    segments = np.zeros(len(scores), dtype=np.int16)
    persistent = dc.controller_schedule(
        scores, segments, threshold=0.5, credit_capacity=6, lease_blocks=2)
    direct = dc.controller_schedule(
        scores, segments, threshold=0.5, credit_capacity=6, lease_blocks=1)
    np.testing.assert_array_equal(persistent[:6], direct[:6])
    assert persistent[5] == direct[5] == 7
    assert persistent[6] == 7 and direct[6] == 0
    assert int(sum(value.bit_count() for value in persistent)) <= len(scores)


def test_source_reset_clears_credit_and_lease() -> None:
    scores = np.asarray([-np.inf, -np.inf, -np.inf, -np.inf, -np.inf, 1.0, -np.inf])
    segments = np.asarray([1, 1, 1, 1, 1, 1, 2])
    actions = dc.controller_schedule(
        scores, segments, threshold=0.5, credit_capacity=6, lease_blocks=2)
    assert actions[5] == 7
    assert actions[6] == 0


def _toy_prior_inputs() -> tuple[ModeFeatures, DecisionBlocks, np.ndarray, np.ndarray, np.ndarray]:
    sentinel = np.arange(12 * 2, dtype=np.float64).reshape(12, 2)
    features = ModeFeatures(
        sentinel=sentinel,
        rich=np.zeros((12, 3, 1), dtype=np.float64),
        labels=np.asarray([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0], dtype=np.float64),
    )
    blocks = DecisionBlocks(
        epoch_indices=np.arange(12).reshape(3, 4),
        subjects=np.ones(3, dtype=np.int16),
        segment_ids=np.ones(3, dtype=np.int16),
        block_in_segment=np.arange(3, dtype=np.int16),
        discarded_epochs=0,
    )
    predictions = np.zeros((12, 8), dtype=np.float64)
    predictions[:, 0] = np.linspace(0.1, 0.9, 12)
    predictions[:, 7] = 0.5
    return features, blocks, np.arange(3), predictions, np.ones(12)


def test_current_block_values_cannot_change_its_action_feature() -> None:
    features, blocks, held, predictions, weights = _toy_prior_inputs()
    freeze_indices = np.zeros((3, 3), dtype=np.float64)
    original, _, local = dc._prior_value_rows(
        features, blocks, held, predictions, weights, freeze_indices)
    changed = ModeFeatures(features.sentinel.copy(), features.rich, features.labels)
    changed.sentinel[4:8] += 10_000
    updated, _, updated_local = dc._prior_value_rows(
        changed, blocks, held, predictions, weights, freeze_indices)
    np.testing.assert_array_equal(local, updated_local)
    np.testing.assert_array_equal(original[0], updated[0])
    assert not np.array_equal(original[1], updated[1])


def test_freeze_index_separates_freezing_and_locomotion_bands() -> None:
    time = np.arange(256, dtype=np.float64) / 64.0
    values = np.zeros((256, 3, 3), dtype=np.float32)
    values[:, 0, 1] = np.sin(2 * np.pi * 5.0 * time)
    values[:, 1, 1] = np.sin(2 * np.pi * 1.0 * time)
    data = DaphnetData(
        values=values, labels=np.ones(256, dtype=np.int8),
        subjects=np.ones(256, dtype=np.int16), recording_ids=np.ones(256, dtype=np.int16),
        segment_ids=np.ones(256, dtype=np.int32), segment_steps=np.arange(256, dtype=np.int32),
        opened_members=(),
    )
    epochs = DaphnetEpochs(
        row_starts=np.asarray([0, 64, 128, 192]), subjects=np.ones(4, dtype=np.int16),
        recording_ids=np.ones(4, dtype=np.int16), segment_ids=np.ones(4, dtype=np.int32),
        epoch_in_segment=np.arange(4, dtype=np.int32), freeze_samples=np.zeros(4, dtype=np.int16),
        discarded_tail_samples=0,
    )
    blocks = DecisionBlocks(
        epoch_indices=np.asarray([[0, 1, 2, 3]]), subjects=np.ones(1, dtype=np.int16),
        segment_ids=np.ones(1, dtype=np.int32), block_in_segment=np.zeros(1, dtype=np.int16),
        discarded_epochs=0,
    )
    index = dc.block_freeze_indices(data, epochs, blocks)
    assert index.shape == (1, 3)
    assert index[0, 0] > index[0, 1] + 10.0


def test_runner_dry_run_is_write_free() -> None:
    config = _config()
    output = ROOT / config["output_json"]
    before = output.read_bytes() if output.exists() else None
    completed = subprocess.run(
        [sys.executable, str(RUNNER), "--config", str(CONFIG)],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["ready"] and not payload["scientific_run"]
    assert payload["action_cut"] == "previous_completed_block_only"
    assert not payload["network_admission_eligible"]
    assert payload["reserved_subjects_opened"] == []
    after = output.read_bytes() if output.exists() else None
    assert before == after
