from __future__ import annotations

import json
import importlib.util
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.battledim_reporting_opportunity import (
    LEGAL_CONTROLS,
    causal_seasonal_innovations,
    evaluate_reporting_gate,
    fit_report_threshold,
    load_reporting_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/battledim_reporting_opportunity_pilot.yaml"


def test_config_freezes_development_split_and_strong_controls() -> None:
    config = load_reporting_config(CONFIG)

    assert config["split"] == {
        "unit": "leak_identity_sorted_by_ten_percent_onset_before_windows",
        "fit_events": 8,
        "validation_events": 6,
        "evaluation_2019_opened": False,
    }
    assert tuple(config["controls"][:3]) == LEGAL_CONTROLS


def test_causal_innovations_are_prefix_invariant_to_future_poison() -> None:
    values = np.arange(120, dtype=np.float64).reshape(40, 3)
    poisoned = values.copy()
    poisoned[30:] = -1e6

    first = causal_seasonal_innovations(
        values, season_steps=5, fit_stop=20, alpha=0.1, minimum_scale=0.01
    )
    second = causal_seasonal_innovations(
        poisoned, season_steps=5, fit_stop=20, alpha=0.1, minimum_scale=0.01
    )

    assert np.array_equal(first[:30], second[:30])


def test_fit_threshold_targets_mean_reports_without_validation_values() -> None:
    scores = np.tile(np.arange(10, dtype=np.float64), (20, 1))
    threshold = fit_report_threshold(scores, start=0, stop=10, target_reports=3)

    assert threshold == 7.0
    assert np.mean(np.sum(scores[:10] >= threshold, axis=1)) == 3.0


def _arm(losses: list[int], *, delay: float = 2.0, failures: int = 0) -> dict[str, object]:
    return {
        "localization_hops": losses,
        "mean_localization_hops": float(np.mean(losses)),
        "mean_censored_detection_delay_steps": delay,
        "detection_failures": failures,
    }


def test_gate_rejects_apparent_mean_gain_with_bursty_reporting() -> None:
    candidate = _arm([5, 5, 5, 5, 5, 5], delay=1.0)
    controls = {name: _arm([8, 8, 8, 8, 8, 8]) for name in LEGAL_CONTROLS}
    placebo_candidate = _arm([10, 10, 10, 10, 10, 10])
    placebo_controls = {name: _arm([8, 8, 8, 8, 8, 8]) for name in LEGAL_CONTROLS}
    config = load_reporting_config(CONFIG)

    result = evaluate_reporting_gate(
        candidate=candidate,
        controls=controls,
        placebo_candidate=placebo_candidate,
        placebo_controls=placebo_controls,
        reporting={
            "target_reports_per_step": 4.0,
            "mean_reports_per_step": 4.0,
            "p95_reports_per_step": 29.0,
            "maximum_reports_per_step": 33.0,
        },
        gate=config["gate"],
    )

    assert result["candidate_gain"] == pytest.approx(0.375)
    assert result["checks"]["localization_gain"]
    assert not result["checks"]["p95_reports"]
    assert not result["checks"]["peak_reports"]
    assert result["decision"] == "REJECT_LOCAL_INNOVATION_DIAGNOSE_COMMON_MODE"


def test_cli_dry_run_does_not_open_source_or_write_output() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/data/run_battledim_reporting_opportunity.py", "--dry-run"],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    payload = json.loads(result.stdout)

    assert payload["ready"] is True
    assert payload["evaluation_2019_opened"] is False
    assert payload["writes_output"] is False
    assert payload["training"] is False
    assert payload["hardware"] is False


def test_runner_accepts_repository_relative_script_argv(monkeypatch: pytest.MonkeyPatch) -> None:
    path = ROOT / "scripts/data/run_battledim_reporting_opportunity.py"
    spec = importlib.util.spec_from_file_location("battledim_reporting_runner", path)
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    monkeypatch.setattr(
        runner.sys,
        "argv",
        ["scripts/data/run_battledim_reporting_opportunity.py", "--dry-run"],
    )
    assert runner._command_argv() == [
        "scripts/data/run_battledim_reporting_opportunity.py",
        "--dry-run",
    ]
