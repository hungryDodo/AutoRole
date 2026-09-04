from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.data.room_climate_delta_frontier import (
    RATES,
    SCHEDULES,
    _casewise_family_oracle,
    _frontier,
    _gate,
    load_delta_frontier_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/room_climate_delta_frontier_audit.yaml"
RUNNER = ROOT / "scripts/data/run_room_climate_delta_frontier_audit.py"


def _score(ap: float, reports: int, *, brier: float = 0.1, accuracy: float = 0.8) -> dict:
    rows = [
        {
            "case_id": f"A_{index:02d}",
            "average_precision": ap + offset,
            "reports_full_trace": reports + index,
        }
        for index, offset in ((1, -0.01), (2, 0.01))
    ]
    return {
        "measurement_macro_average_precision": ap,
        "macro_brier": brier,
        "macro_balanced_accuracy": accuracy,
        "eligible_rows": 100,
        "full_trace_work": {
            "source_sensor_reads": 120,
            "reports": reports,
            "payload_bytes": reports,
            "reporter_switches": 4,
        },
        "per_measurement": rows,
    }


def test_config_freezes_parallel_delta_frontier_and_held_boundary(tmp_path: Path) -> None:
    config = load_delta_frontier_config(CONFIG)
    assert tuple(config["matrix"]["rates"]) == RATES
    assert tuple(config["matrix"]["schedules"]) == SCHEDULES
    assert config["matrix"]["expected_arms"] == 9
    assert config["task"]["stable_trailing_window_seconds"] == 180
    assert config["source"]["held_location_C_opened"] is False
    changed = tmp_path / "changed.yaml"
    changed.write_text(
        CONFIG.read_text(encoding="utf-8").replace(
            "project_material_relative_ap_gain: 0.15",
            "project_material_relative_ap_gain: 0.10",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="decision changed"):
        load_delta_frontier_config(changed)


def test_gate_requires_quality_calibration_and_actual_work() -> None:
    config = load_delta_frontier_config(CONFIG)
    reference = _score(0.80, 100, brier=0.20, accuracy=0.70)
    candidate = _score(0.85, 90, brier=0.18, accuracy=0.72)
    passing = _gate(candidate, reference, config, seed=7)
    assert passing["passes"]
    more_work = _score(0.85, 101, brier=0.18, accuracy=0.72)
    failed = _gate(more_work, reference, config, seed=7)
    assert not failed["passes"]
    assert failed["checks"]["reports_nonincrease"] is False


def test_casewise_oracle_is_budgeted_and_explicitly_nonselectable() -> None:
    candidate = _score(0.75, 10)
    cheap = _score(0.80, 8)
    expensive = _score(0.99, 20)
    result = _casewise_family_oracle(
        candidate,
        {
            "candidate": {"validation": candidate},
            "cheap": {"validation": cheap},
            "expensive": {"validation": expensive},
        },
        "validation",
        cheap,
    )
    assert result["privileged"] is True
    assert result["selectable"] is False
    assert result["distillation_target"] is False
    assert result["selection_counts"] == {"cheap": 2}
    assert all(
        row["reports"] <= row["candidate_report_budget"]
        for row in result["per_measurement"]
    )


def test_frontier_marks_only_cross_split_AP_report_dominance() -> None:
    rows = {
        "dominator": {
            "validation": _score(0.9, 8),
            "development_transfer": _score(0.85, 9),
        },
        "dominated": {
            "validation": _score(0.8, 10),
            "development_transfer": _score(0.8, 10),
        },
        "tradeoff": {
            "validation": _score(0.95, 20),
            "development_transfer": _score(0.7, 20),
        },
    }
    result = {row["arm"]: row for row in _frontier(rows)}
    assert result["dominated"]["dominated_by"] == ["dominator"]
    assert result["dominated"]["on_AB_AP_report_frontier"] is False
    assert result["dominator"]["on_AB_AP_report_frontier"] is True
    assert result["tradeoff"]["on_AB_AP_report_frontier"] is True


def test_runner_dry_run_is_nonwriting_and_bounded() -> None:
    completed = subprocess.run(
        [sys.executable, str(RUNNER)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(completed.stdout) == {
        "arms": 9,
        "decoder_fits": 9,
        "hardware": False,
        "held_location_C_opened": False,
        "ready": True,
        "scientific_run": False,
        "window_seconds": 180,
        "writes_output": False,
    }


def test_handwritten_files_remain_below_review_limit() -> None:
    for path in (
        CONFIG,
        ROOT / "src/autorole/data/room_climate_delta_frontier.py",
        RUNNER,
        Path(__file__),
    ):
        assert len(path.read_text(encoding="utf-8").splitlines()) < 600
