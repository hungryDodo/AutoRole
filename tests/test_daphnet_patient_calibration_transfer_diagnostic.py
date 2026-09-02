from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.train.daphnet_patient_calibration_transfer_diagnostic import (
    average_tie_ranks,
    spearman_average_ties,
    validate_transfer_diagnostic_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/daphnet_patient_calibration_transfer_diagnostic.yaml"
RUNNER = ROOT / "scripts/data/run_daphnet_patient_calibration_transfer_diagnostic.py"


def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_config_freezes_existing_recipe_family_and_diagnostic_only_boundary() -> None:
    config = validate_transfer_diagnostic_config(_config())
    assert config["frozen_adapter"]["candidate_count"] == 32
    assert config["diagnostic"]["no_new_recipe_model_action_or_data"]
    assert config["scientific_boundary"][
        "evaluation_labels_and_counterfactual_losses_used_by_diagnostic"]
    assert not config["scientific_boundary"]["admission_eligible"]
    for field in ("config", "result"):
        path = ROOT / config["frozen_adapter"][f"{field}_path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == config[
            "frozen_adapter"][f"{field}_sha256"]


@pytest.mark.parametrize(
    "section,field,value,match",
    [
        ("data", "evaluation_subjects", [1], "evaluation roster"),
        ("data", "block_epochs", 2, "timing"),
        ("frozen_adapter", "candidate_count", 31, "frozen adapter"),
        ("diagnostic", "illegal_global_recipe_oracle", False, "diagnostic"),
        ("decision", "minimum_subjectwise_family_wins", 3, "decision"),
    ],
)
def test_config_rejects_post_design_mutation(section, field, value, match) -> None:
    config = deepcopy(_config())
    config[section][field] = value
    with pytest.raises(ValueError, match=match):
        validate_transfer_diagnostic_config(config)


def test_average_tie_ranks_are_one_based_and_stable() -> None:
    np.testing.assert_allclose(
        average_tie_ranks(np.asarray([1.0, 1.0, 3.0, 2.0])),
        [1.5, 1.5, 4.0, 3.0],
    )
    with pytest.raises(ValueError, match="rank values"):
        average_tie_ranks(np.asarray([1.0, np.nan]))


def test_spearman_distinguishes_transfer_reversal_and_constant_family() -> None:
    values = np.asarray([1.0, 2.0, 3.0, 4.0])
    assert spearman_average_ties(values, values) == pytest.approx(1.0)
    assert spearman_average_ties(values, values[::-1]) == pytest.approx(-1.0)
    assert spearman_average_ties(np.ones(4), values) == 0.0
    with pytest.raises(ValueError, match="misaligned"):
        spearman_average_ties(values, values[:2])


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
    assert payload["candidate_recipes"] == 32
    assert not payload["new_learner_or_action"]
    assert payload["reserved_subjects_opened"] == []
    after = output.read_bytes() if output.exists() else None
    assert before == after
