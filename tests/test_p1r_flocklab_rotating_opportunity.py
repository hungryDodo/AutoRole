from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import pytest

from autorole.data.p1r_flocklab_rotating_opportunity import (
    complementary_partitions,
    load_rotating_opportunity_config,
    rotation_variants,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/flocklab_rotating_measurement_opportunity.yaml"
RUNNER = ROOT / "scripts/data/run_p1r_flocklab_rotating_opportunity.py"


def test_rotating_opportunity_config_freezes_boundary_and_bounded_family(tmp_path: Path) -> None:
    config = load_rotating_opportunity_config(CONFIG)
    assert config.fit_months == (("2019-07", 223), ("2019-10", 130))
    assert config.selection_month == ("2019-11", 108)
    assert config.validation_month == ("2019-12", 100)
    assert config.ranks == (3, 6)
    assert config.prior_strengths == (0.1, 1.0, 10.0)
    assert len(rotation_variants(config)) == 7
    assert (config.probes_per_test, config.task_packets_per_source) == (32, 99)

    changed = tmp_path / "changed.yaml"
    changed.write_text(
        CONFIG.read_text(encoding="utf-8").replace(
            "candidate_uses_only_current_paid_subset_and_prior_candidate_state: true",
            "candidate_uses_only_current_paid_subset_and_prior_candidate_state: false",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="information boundary"):
        load_rotating_opportunity_config(changed)


def test_complementary_partition_roster_is_complete_and_nonduplicated() -> None:
    rows = complementary_partitions()
    assert len(rows) == 126
    assert len(set(rows)) == 126
    for row in rows:
        other = tuple(index for index in range(10) if index not in row)
        assert len(row) == len(other) == 5
        assert set(row).isdisjoint(other)
        assert row < other


def test_rotating_opportunity_runner_dry_run_is_write_free() -> None:
    config = load_rotating_opportunity_config(CONFIG)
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
    row = json.loads(completed.stdout)
    assert row == {
        "diagnostic_validation_month": "2019-12",
        "fixed_total_link_transmissions": 3264,
        "fresh_data": False,
        "hardware": False,
        "learner": False,
        "probe_packets_per_test": 32,
        "ready": True,
        "schedule_estimator_candidates": 1764,
        "selection_month": "2019-11",
        "task_id": "flocklab_rotating_measurement_opportunity_audit_v1",
        "writes_output": False,
    }
    assert (output.read_bytes() if output.exists() else None) == before


def test_rotating_opportunity_handwritten_files_stay_below_review_limit() -> None:
    for path in (
        ROOT / "src/autorole/data/p1r_flocklab_rotating_opportunity.py",
        RUNNER,
        Path(__file__),
    ):
        assert len(path.read_text(encoding="utf-8").splitlines()) < 600
