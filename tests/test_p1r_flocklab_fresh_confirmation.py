from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from autorole.data.flocklab_fresh_source import load_fresh_flocklab_config
from autorole.data.flocklab_sky_trace import FlockLabSkyTrace
from autorole.data.p1r_flocklab_fresh_confirmation import (
    run_fresh_flocklab_confirmation,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/flocklab_kl_ucb_plus_december_confirmation.yaml"
SCRIPT = ROOT / "scripts/data/run_p1r_flocklab_fresh_confirmation.py"
NODE_IDS = (1, 2, 3, 4, 6, 8, 10, 11, 13, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 28, 32, 33)


def _trace(steps: int, month: str, *, dynamic: bool = False) -> FlockLabSkyTrace:
    count = len(NODE_IDS)
    prr = np.full((steps, count, count), 0.15, dtype=np.float64)
    prr[:, np.arange(count), np.arange(count)] = 1.0
    prr[:, 1:, 0] = 0.2
    prr[:, 1, 0] = 0.9
    prr[:, 2:, 1] = 0.9
    if dynamic:
        prr[steps // 2 :, 1, 0] = 0.3
        prr[steps // 2 :, 2, 0] = 0.9
        for source in range(3, count):
            prr[steps // 2 :, source, 2] = 0.9
    timestamps = tuple(
        datetime(2019, int(month[-2:]), 1, tzinfo=timezone.utc)
        + timedelta(hours=2 * index)
        for index in range(steps)
    )
    return FlockLabSkyTrace(
        timestamps=timestamps,
        test_ids=tuple(range(steps)),
        node_ids=NODE_IDS,
        prr=prr,
        audit={"synthetic_fixture": True, "month": month},
    )


def test_confirmation_has_full_fresh_denominator_and_whole_arm_work() -> None:
    result = run_fresh_flocklab_confirmation(
        _trace(223, "2019-07"),
        _trace(100, "2019-12", dynamic=True),
        load_fresh_flocklab_config(CONFIG),
    )
    assert result["confirmation_evidence"] is True
    assert result["fresh_month"] == "2019-12"
    assert len(result["per_test"]["test_ids"]) == 100
    assert len(result["per_test"]["candidate_losses"]) == 100
    assert len(result["case_rows"]) == 6
    assert sum(row["tests"] for row in result["case_rows"]) == 100
    work = list(result["modeled_work_by_arm"].values())
    assert len(work) == 6 and all(row == work[0] for row in work)
    assert result["privileged"]["admission_eligible"] is False


def test_confirmation_reports_standard_kl_without_using_hidden_information() -> None:
    result = run_fresh_flocklab_confirmation(
        _trace(223, "2019-07"),
        _trace(100, "2019-12", dynamic=True),
        load_fresh_flocklab_config(CONFIG),
    )
    metrics = result["gate"]["metrics"]
    assert np.isfinite(metrics["standard_kl_ucb_loss"])
    assert np.isfinite(metrics["improvement_over_standard_kl_ucb"])
    boundary = result["information_boundary"]
    assert boundary["current_unselected_values_used"] is False
    assert boundary["future_values_used"] is False
    assert boundary["december_fit_or_tune"] is False
    assert boundary["later_months_opened"] is False


def test_fresh_confirmation_dry_run_does_not_open_data_or_write(tmp_path: Path) -> None:
    output = tmp_path / "must-not-exist.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--dry-run",
            "--data-root",
            str(tmp_path / "absent-data"),
            "--output-json",
            str(output),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["ready"] is True
    assert payload["fresh_month"] == "2019-12"
    assert payload["retained_tests"] == 100
    assert payload["confirmation_evidence"] is True
    assert payload["writes_output"] is False
    assert not output.exists()
