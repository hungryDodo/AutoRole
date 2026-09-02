from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.train.daphnet_active_probe_controller import (
    probe_burst_schedule,
    validate_active_probe_config,
)
from autorole.train.daphnet_temporal_allocation import ACTION_COSTS, DecisionBlocks


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/daphnet_paid_probe_event_controller.yaml"
RUNNER = ROOT / "scripts/data/run_daphnet_active_probe.py"


def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def _blocks(segment_lengths: tuple[int, ...]) -> tuple[np.ndarray, DecisionBlocks, np.ndarray]:
    count = sum(segment_lengths)
    segments = np.concatenate([
        np.full(length, index + 1, dtype=np.int32)
        for index, length in enumerate(segment_lengths)
    ])
    numbers = np.concatenate([np.arange(length, dtype=np.int16) for length in segment_lengths])
    blocks = DecisionBlocks(
        epoch_indices=np.arange(count * 4, dtype=np.int64).reshape(count, 4),
        subjects=np.ones(count, dtype=np.int16),
        segment_ids=segments,
        block_in_segment=numbers,
        discarded_epochs=0,
    )
    return np.arange(count, dtype=np.int64), blocks, np.zeros((count, 3), dtype=np.float64)


def test_config_freezes_paid_probe_cut_and_exact_work() -> None:
    config = validate_active_probe_config(_config())
    assert config["trigger"]["statistic"] == "previous_paid_vertical_freeze_index"
    assert config["controller"]["persistent_burst_blocks"] == 2
    assert config["controller"]["matched_direct_burst_blocks"] == 1
    assert config["controller"]["exact_high_rate_node_blocks_per_segment"]
    assert config["information_boundary"]["freeze_index_visible_only_after_paid_probe_or_burst"]
    assert not config["information_boundary"]["network_admission_eligible"]


@pytest.mark.parametrize(
    "section,field,value,match",
    [
        ("data", "opened_subjects", [1, 2], "roster"),
        ("data", "block_epochs", 2, "timing"),
        ("trigger", "threshold_quantiles", [0.5], "trigger recipe"),
        ("controller", "persistent_burst_blocks", 3, "controller recipe"),
        ("gate", "minimum_subject_wins", 1, "win gate"),
    ],
)
def test_config_rejects_post_design_mutation(section, field, value, match) -> None:
    config = deepcopy(_config())
    config[section][field] = value
    with pytest.raises(ValueError, match=match):
        validate_active_probe_config(config)


def test_trigger_uses_previous_paid_probe_and_repays_exactly() -> None:
    held, blocks, freeze = _blocks((9,))
    freeze[0, 1] = 5.0
    actions = probe_burst_schedule(
        held, blocks, freeze, probe_site=1, threshold=1.0, burst_blocks=2)
    np.testing.assert_array_equal(actions[:7], np.asarray([2, 7, 7, 0, 0, 0, 0]))
    assert int(np.sum(ACTION_COSTS[actions])) == len(actions)


def test_current_freeze_index_cannot_change_current_action() -> None:
    held, blocks, freeze = _blocks((8,))
    original = probe_burst_schedule(
        held, blocks, freeze, probe_site=0, threshold=1.0, burst_blocks=1)
    freeze[3, 0] = 10.0
    changed = probe_burst_schedule(
        held, blocks, freeze, probe_site=0, threshold=1.0, burst_blocks=1)
    np.testing.assert_array_equal(original[:4], changed[:4])
    assert changed[4] == 7 and original[4] == 1


def test_segment_reset_and_tail_guard_prevent_unrepaid_burst() -> None:
    held, blocks, freeze = _blocks((4, 2))
    freeze[:, 2] = 10.0
    actions = probe_burst_schedule(
        held, blocks, freeze, probe_site=2, threshold=1.0, burst_blocks=1)
    np.testing.assert_array_equal(actions, np.asarray([4, 7, 0, 0, 4, 4]))
    for segment in (1, 2):
        local = np.flatnonzero(blocks.segment_ids == segment)
        assert int(np.sum(ACTION_COSTS[actions[local]])) == len(local)


def test_persistent_and_direct_have_same_cut_but_different_burst_length() -> None:
    held, blocks, freeze = _blocks((12,))
    freeze[0, 1] = 10.0
    persistent = probe_burst_schedule(
        held, blocks, freeze, probe_site=1, threshold=1.0, burst_blocks=2)
    direct = probe_burst_schedule(
        held, blocks, freeze, probe_site=1, threshold=1.0, burst_blocks=1)
    assert persistent[0] == direct[0] == 2
    assert persistent[1] == direct[1] == 7
    assert persistent[2] == 7 and direct[2] == 0
    assert int(np.sum(ACTION_COSTS[persistent])) == int(np.sum(ACTION_COSTS[direct])) == 12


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
    assert payload["action_cut"] == "previous_paid_probe_only"
    assert payload["exact_per_segment_high_rate_work"]
    assert payload["reserved_subjects_opened"] == []
    after = output.read_bytes() if output.exists() else None
    assert before == after
