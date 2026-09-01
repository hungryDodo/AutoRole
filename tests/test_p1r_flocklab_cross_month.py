from __future__ import annotations

from datetime import datetime, timedelta, timezone
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.data.flocklab_sky_trace import FlockLabSkyTrace
from autorole.data.p1r_flocklab_cross_month import (
    CrossMonthConfig,
    fit_frozen_recipe,
    load_cross_month_config,
    roll_local_feedback,
    run_cross_month_evaluation,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/flocklab_cross_month.yaml"
NOVEMBER_CONFIG = ROOT / "configs/tasks/flocklab_november_confirmation.yaml"
SCRIPT = ROOT / "scripts/data/run_p1r_flocklab_cross_month.py"


def _trace(steps: int, *, phase: float = 0.0) -> FlockLabSkyTrace:
    nodes = tuple(range(1, 7))
    prr = np.full((steps, 6, 6), 0.2, dtype=np.float64)
    for time in range(steps):
        for source in range(6):
            prr[time, source, source] = 1.0
            for relay in range(6):
                if relay != source:
                    prr[time, source, relay] = 0.72 + 0.16 * (
                        0.5 + 0.5 * np.sin(phase + 0.23 * time + source + relay)
                    )
        # Preserve low direct links into node zero so fit selects it as sink.
        for source in range(1, 6):
            prr[time, source, 0] = 0.2
        prr[time, 1, 0] = 0.9
        for source in range(2, 6):
            prr[time, source, 1] = 0.9
    timestamps = tuple(
        datetime(2019, 1, 1, tzinfo=timezone.utc) + timedelta(hours=2 * step)
        for step in range(steps)
    )
    return FlockLabSkyTrace(
        timestamps=timestamps,
        test_ids=tuple(range(steps)),
        node_ids=nodes,
        prr=prr,
        audit={"synthetic_fixture": True},
    )


def test_config_freezes_indexed_july_recipe_and_october_boundary() -> None:
    config = load_cross_month_config(CONFIG)
    assert (config.candidate_pool_size, config.ema_alpha, config.stale_bonus) == (3, 0.25, 0.05)
    assert (config.fit_tests, config.tune_tests, config.development_tests) == (74, 74, 75)
    assert config.min_reference_improvement == 0.15


def test_config_rejects_outcome_driven_recipe_mutation(tmp_path: Path) -> None:
    document = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    document["recipe"]["ema_alpha"] = 0.5
    path = tmp_path / "mutated.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    with pytest.raises(ValueError, match="indexed July recipe"):
        load_cross_month_config(path)


def test_november_config_freezes_dependence_aware_fresh_gate() -> None:
    config = load_cross_month_config(NOVEMBER_CONFIG)
    assert (config.evaluation_month, config.evaluation_tests) == ("2019-11", 108)
    assert config.enforce_snapshot_win_gate is False
    assert (config.candidate_pool_size, config.ema_alpha, config.stale_bonus) == (3, 0.25, 0.05)


def test_feedback_action_is_fixed_before_current_outcome() -> None:
    config = CrossMonthConfig()
    sources, sink = (0,), 4
    pools = {0: (1, 2, 3)}
    initial = {0: (0.8, 0.7, 0.6)}
    left = np.full((1, 5, 5), 0.1)
    right = np.full((1, 5, 5), 0.9)
    left[:, np.arange(5), np.arange(5)] = 1.0
    right[:, np.arange(5), np.arange(5)] = 1.0
    got_left = roll_local_feedback(left, sources, sink, pools, initial, config)
    got_right = roll_local_feedback(right, sources, sink, pools, initial, config)
    assert got_left.relays == got_right.relays == ((1,),)
    assert got_left.losses != got_right.losses


def test_synthetic_cross_month_result_has_full_denominator_and_sealed_diagnostics() -> None:
    config = CrossMonthConfig()
    july = _trace(223)
    october = _trace(130, phase=0.7)
    recipe, development = fit_frozen_recipe(july, config)
    assert recipe.sources and development["source_count"] == len(recipe.sources)
    result = run_cross_month_evaluation(july, october, config)
    assert len(result.per_test_rows) == 130
    assert len(result.case_rows) == 6
    assert sum(int(row["tests"]) for row in result.case_rows) == 130
    assert result.audit["evaluation_month_fit_or_tune"] is False
    assert result.audit["current_unselected_values_used_by_candidate"] is False
    assert result.evaluation["privileged_current_full_matrix"]["admission_eligible"] is False
    assert result.evaluation["privileged_previous_full_matrix"]["modeled_work"] is None
    matched = [
        result.evaluation[name]["modeled_work"]
        for name in ("static", "round_robin", "local_feedback", "feedback_identity_shuffle")
    ]
    assert all(row == matched[0] for row in matched)


def test_dry_run_does_not_open_sources_or_write_output(tmp_path: Path) -> None:
    destination = tmp_path / "must_not_exist"
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--dry-run", "--output-dir", str(destination)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["ready"] and payload["evaluation_month"] == "2019-10"
    assert payload["evaluation_month_fit_or_tune"] is False
    assert payload["writes_output"] is False and not destination.exists()


def test_november_snapshot_wins_are_descriptive_not_a_gate() -> None:
    config = replace(
        CrossMonthConfig(),
        evaluation_month="2019-11",
        evaluation_tests=108,
        min_test_win_fraction=1.0,
        enforce_snapshot_win_gate=False,
    )
    result = run_cross_month_evaluation(_trace(223), _trace(108, phase=1.1), config)
    assert result.gate["thresholds"]["snapshot_win_gate_enforced"] is False
    assert result.gate["checks"]["test_wins"] is True
    assert result.gate["metrics"]["test_wins"] < 108


def test_actual_runner_refuses_dirty_tree_before_source_access(monkeypatch, tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("flocklab_runner", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "LAUNCH_STATE", ("head", (" M user_work",)))
    monkeypatch.setattr(
        module,
        "load_flocklab_sky_trace",
        lambda *args, **kwargs: pytest.fail("dirty runner opened a source"),
    )
    with pytest.raises(RuntimeError, match="clean launch tree"):
        module.run(tmp_path, tmp_path / "out")
