from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.train import daphnet_temporal_allocation as dt


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/daphnet_temporal_high_rate_allocation_ceiling.yaml"
RUNNER = ROOT / "scripts/data/run_daphnet_temporal_allocation.py"


def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def _blocks(segment_lengths: tuple[int, ...]) -> tuple[dt.DecisionBlocks, np.ndarray]:
    epoch_rows = []
    subjects = []
    segments = []
    block_numbers = []
    epoch = 0
    for segment, length in enumerate(segment_lengths):
        for block in range(length):
            epoch_rows.append(list(range(epoch, epoch + 4)))
            epoch += 4
            subjects.append(1)
            segments.append(segment)
            block_numbers.append(block)
    value = dt.DecisionBlocks(
        epoch_indices=np.asarray(epoch_rows), subjects=np.asarray(subjects),
        segment_ids=np.asarray(segments), block_in_segment=np.asarray(block_numbers),
        discarded_epochs=0,
    )
    return value, np.arange(sum(segment_lengths))


def test_config_freezes_illegal_ceiling_and_exact_work() -> None:
    config = dt.validate_config(_config())
    assert config["information_boundary"]["oracle_is_admission_eligible"] is False
    assert config["information_boundary"]["oracle_uses_current_fog_labels"] is True
    assert config["budget"]["oracle"] == "exact_same_total_within_each_source_segment"
    assert config["data"]["reserved_subjects"] == [7, 8, 9, 10]


@pytest.mark.parametrize(
    "path,value,match",
    [
        (("schema",), "wrong", "schema"),
        (("data", "opened_subjects"), [1, 2, 3], "roster"),
        (("data", "block_epochs"), 8, "timing"),
        (("model", "ridge"), 0.0, "ridge"),
        (("gate", "minimum_subject_wins"), 1, "win gate"),
    ],
)
def test_config_rejects_task_or_gate_mutation(path, value, match) -> None:
    config = deepcopy(_config())
    cursor = config
    for field in path[:-1]:
        cursor = cursor[field]
    cursor[path[-1]] = value
    with pytest.raises(ValueError, match=match):
        dt.validate_config(config)


def test_all_control_families_use_exact_per_subject_budget() -> None:
    blocks, held = _blocks((1, 2, 5, 8))
    schedules = dt._control_schedules(blocks, held)
    assert len(schedules) >= 12
    for schedule in schedules.values():
        assert int(np.sum(dt.ACTION_COSTS[schedule])) == len(held)
        for segment in np.unique(blocks.segment_ids):
            local = blocks.segment_ids == segment
            assert int(np.sum(dt.ACTION_COSTS[schedule[local]])) == int(np.count_nonzero(local))


def test_exact_oracle_banks_quiet_budget_for_valuable_blocks() -> None:
    losses = np.full((4, 8), 1.0)
    losses[:, 0] = 0.4
    losses[0, 7] = 0.0
    losses[1:, 7] = 2.0
    chosen = dt._exact_budget_oracle(losses, np.zeros(4, dtype=np.int16))
    assert chosen[0] == 7
    assert int(np.sum(dt.ACTION_COSTS[chosen])) == 4
    assert sum(action != 0 for action in chosen[1:]) == 1


def test_exact_oracle_never_banks_across_source_reset() -> None:
    losses = np.full((4, 8), 10.0)
    losses[:, 0] = 1.0
    losses[0, 7] = 0.0
    losses[2, 7] = 0.0
    chosen = dt._exact_budget_oracle(losses, np.asarray([1, 1, 2, 2]))
    assert int(np.sum(dt.ACTION_COSTS[chosen[:2]])) == 2
    assert int(np.sum(dt.ACTION_COSTS[chosen[2:]])) == 2


def test_schedule_metrics_keep_failures_in_onset_denominator() -> None:
    blocks, held = _blocks((2,))
    predictions = np.zeros((8, 8), dtype=np.float64)
    labels = np.asarray([0, 1, 1, 0, 0, 1, 0, 0], dtype=np.float64)
    predictions[2, 1] = 1.0
    schedule = np.ones(2, dtype=np.int8)
    metrics = dt._schedule_metrics(
        schedule, held, blocks, predictions, labels, np.ones(8))
    assert metrics["fog_onsets"] == 2
    assert metrics["mean_onset_delay_epochs"] == 1.5
    assert metrics["high_rate_node_blocks"] == 2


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
    assert not payload["admission_eligible"] and payload["current_label_oracle"]
    assert payload["reserved_subjects_opened"] == []
    after = output.read_bytes() if output.exists() else None
    assert before == after
