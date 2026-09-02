from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.train.daphnet_action_family_ceiling import (
    restricted_exact_budget_oracle,
    validate_action_family_config,
)
from autorole.train.daphnet_temporal_allocation import ACTION_COSTS


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/daphnet_action_family_opportunity.yaml"
RUNNER = ROOT / "scripts/data/run_daphnet_action_family_ceiling.py"


def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_config_freezes_responsibility_primary_and_illegal_boundary() -> None:
    config = validate_action_family_config(_config())
    assert config["action_families"]["single_site_only"] == [1, 2, 4]
    assert config["gate"]["primary_family"] == "single_site_only"
    assert config["scientific_boundary"]["current_labels_and_counterfactual_losses_used"]
    assert not config["scientific_boundary"]["admission_eligible"]


@pytest.mark.parametrize(
    "section,field,value,match",
    [
        ("data", "opened_subjects", [1], "roster"),
        ("data", "block_epochs", 2, "timing"),
        ("action_families", "single_site_only", [1, 2], "families"),
        ("gate", "primary_family", "full_subset", "gate"),
    ],
)
def test_config_rejects_post_design_mutation(section, field, value, match) -> None:
    config = deepcopy(_config())
    config[section][field] = value
    with pytest.raises(ValueError, match=match):
        validate_action_family_config(config)


def test_single_site_oracle_chooses_only_cost_one_and_exact_work() -> None:
    losses = np.full((5, 8), 100.0)
    losses[:, 1] = [1, 4, 1, 4, 1]
    losses[:, 2] = [4, 1, 4, 1, 4]
    losses[:, 4] = 3
    actions = restricted_exact_budget_oracle(
        losses, np.ones(5, dtype=np.int16), (1, 2, 4))
    np.testing.assert_array_equal(actions, np.asarray([1, 2, 1, 2, 1]))
    assert int(np.sum(ACTION_COSTS[actions])) == 5


def test_exact_budget_is_enforced_independently_per_segment() -> None:
    losses = np.zeros((5, 8), dtype=np.float64)
    losses[:, 0] = -10
    with pytest.raises(ValueError, match="cannot satisfy"):
        restricted_exact_budget_oracle(
            losses, np.asarray([1, 1, 2, 2, 2]), (0,))
    actions = restricted_exact_budget_oracle(
        losses, np.asarray([1, 1, 2, 2, 2]), (0, 2, 7))
    for segment, count in ((1, 2), (2, 3)):
        local = np.flatnonzero(np.asarray([1, 1, 2, 2, 2]) == segment)
        assert int(np.sum(ACTION_COSTS[actions[local]])) == count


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
    assert payload["current_labels_used"] and not payload["admission_eligible"]
    assert payload["exact_per_segment_high_rate_work"]
    assert payload["reserved_subjects_opened"] == []
    after = output.read_bytes() if output.exists() else None
    assert before == after
