from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from autorole.data.p1r_flocklab_two_stage_probe import (
    _extra_allocation,
    _posterior,
    load_two_stage_probe_config,
    probe_recipes,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/flocklab_two_stage_current_probe.yaml"
RUNNER = ROOT / "scripts/data/run_p1r_flocklab_two_stage_probe.py"


def test_two_stage_config_freezes_small_causal_family_and_month_cut(tmp_path: Path) -> None:
    config = load_two_stage_probe_config(CONFIG)
    assert config.prior_months == (("2019-07", 223), ("2019-10", 130))
    assert config.selection_month == ("2019-11", 108)
    assert config.validation_month == ("2019-12", 100)
    assert config.stage_one_counts == (2, 3)
    assert config.prior_weights == (0.0, 2.0)
    assert len(probe_recipes(config)) == 24
    assert (config.total_probes, config.task_packets_per_source) == (32, 99)

    changed = tmp_path / "changed.yaml"
    changed.write_text(
        CONFIG.read_text(encoding="utf-8").replace(
            "stage_two_sees_only_stage_one_paid_outcomes: true",
            "stage_two_sees_only_stage_one_paid_outcomes: false",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="information boundary"):
        load_two_stage_probe_config(changed)


def test_two_stage_posterior_and_integer_focus_allocation_are_exact() -> None:
    mean, variance = _posterior(1, 2, held=0.9, prior_weight=0.0)
    assert mean == 0.5
    assert variance == pytest.approx(0.0625)
    scores = np.asarray([0.1, 0.9, 0.4, 0.8])
    allocation = _extra_allocation(scores, focus_width=2, remaining=7)
    assert allocation.tolist() == [0, 4, 0, 3]
    assert int(allocation.sum()) == 7


def test_two_stage_runner_dry_run_is_write_free() -> None:
    config = load_two_stage_probe_config(CONFIG)
    output = ROOT / config.output_json
    before = output.read_bytes() if output.exists() else None
    environment = dict(os.environ)
    environment.update({
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    })
    completed = subprocess.run(
        [str(ROOT / ".venv/bin/python"), str(RUNNER), "--config", str(CONFIG), "--dry-run"],
        cwd=ROOT,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(completed.stdout) == {
        "diagnostic_validation_month": "2019-12",
        "fixed_total_link_transmissions": 3264,
        "fresh_data": False,
        "hardware": False,
        "learner": False,
        "probe_packets_per_test": 32,
        "ready": True,
        "recipe_candidates": 24,
        "selection_month": "2019-11",
        "task_id": "flocklab_two_stage_current_probe_consumed_v1",
        "writes_output": False,
    }
    assert (output.read_bytes() if output.exists() else None) == before


def test_two_stage_handwritten_files_stay_below_review_limit() -> None:
    for path in (
        ROOT / "src/autorole/data/p1r_flocklab_two_stage_probe.py",
        RUNNER,
        Path(__file__),
    ):
        assert len(path.read_text(encoding="utf-8").splitlines()) < 600
