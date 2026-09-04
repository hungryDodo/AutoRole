from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.data.intel_event_frontier import (
    _evaluate_cell,
    load_intel_event_frontier_config,
)
from autorole.data.intel_event_mechanisms import (
    ALL_ARMS,
    fit_change_threshold,
    fit_trigger_calibration,
    run_arm,
)
from autorole.data.intel_event_model import (
    fit_intel_event_model,
    greedy_covariance_nodes,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/intel_wall_clock_event_frontier.yaml"


def _series(steps: int = 700, nodes: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20260904)
    latent = np.zeros(steps)
    for step in range(1, steps):
        latent[step] = 0.94 * latent[step - 1] + rng.normal(0, 0.28)
    loading = np.linspace(0.75, 1.25, nodes)
    values = 22.0 + latent[:, None] * loading + rng.normal(0, 0.08, (steps, nodes))
    observed = rng.random((steps, nodes)) > 0.025
    side = int(np.ceil(np.sqrt(nodes)))
    coords = np.asarray([(node % side, node // side) for node in range(nodes)], dtype=float)
    return values, observed, coords


def _fitted():
    values, observed, coords = _series()
    model = fit_intel_event_model(
        values, observed, range(0, 250), transform="identity"
    )
    normalized = model.normalize(values, observed)
    calibration = fit_trigger_calibration(
        normalized, observed, range(250, 450), model
    )
    static = greedy_covariance_nodes(
        model.initial_covariance, model.measurement_variance, range(20), 4
    )
    change = fit_change_threshold(
        normalized, observed, range(0, 250), quantile=0.90
    )
    return values, observed, coords, model, calibration, static, change


def test_config_locks_parallel_channel_time_and_mechanism_matrix() -> None:
    config = load_intel_event_frontier_config(CONFIG)
    assert config["task"]["bin_minutes"] == [1, 5, 15]
    assert list(config["task"]["channels"]) == ["temperature", "humidity", "light"]
    assert len(ALL_ARMS) == config["matrix"]["expected_arms_per_cell"] == 15
    assert config["limits"]["no_fresh_claim"] is True


@pytest.mark.parametrize(
    "section,key",
    [("task", "bin_minutes"), ("matrix", "budget_count"), ("decision", "minimum_relative_full_field_gain")],
)
def test_config_rejects_decision_boundary_mutation(
    tmp_path: Path, section: str, key: str,
) -> None:
    value = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    current = value[section][key]
    value[section][key] = current[:-1] if isinstance(current, list) else current + 1
    path = tmp_path / "mutated.yaml"
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError):
        load_intel_event_frontier_config(path)


def test_model_and_trigger_are_fit_prefix_only_and_shared() -> None:
    values, observed, _ = _series()
    changed = values.copy()
    changed[450:] = 1.0e6
    left = fit_intel_event_model(values, observed, range(250), transform="identity")
    right = fit_intel_event_model(changed, observed, range(250), transform="identity")
    assert left.alpha == right.alpha
    assert left.bias == right.bias
    np.testing.assert_array_equal(left.process_covariance, right.process_covariance)
    normalized = left.normalize(values, observed)
    calibration = fit_trigger_calibration(normalized, observed, range(250, 450), left)
    for target, achieved in calibration.achieved_rates.items():
        assert achieved == pytest.approx(target, abs=0.005)


def test_same_event_actions_isolate_silence_and_spatial_mixing() -> None:
    values, observed, coords, model, calibration, static, change = _fitted()
    common = dict(
        raw_values=values,
        observed=observed,
        coords=coords,
        indices=range(450, 700),
        model=model,
        calibration=calibration,
        static_nodes=static,
        budget_count=4,
        change_threshold=change,
        block_steps=30,
        frame_overhead_bytes=9,
    )
    rows = {
        arm: run_arm(arm=arm, **common)
        for arm in (
            "event_r16_silence",
            "event_r16_received",
            "event_r16_silence_diagonal",
            "event_r16_received_diagonal",
        )
    }
    assert len({row["action_sha256"] for row in rows.values()}) == 1
    assert len({row["steady_reports"] for row in rows.values()}) == 1
    assert len({row["denominators"]["full"] for row in rows.values()}) == 1
    assert all(row["reported_mse"] > 0 for row in rows.values())


def test_last_target_changes_error_but_cannot_backfill_action() -> None:
    values, observed, coords, model, calibration, static, change = _fitted()
    kwargs = dict(
        observed=observed,
        coords=coords,
        indices=range(450, 700),
        model=model,
        calibration=calibration,
        static_nodes=static,
        arm="event_r16_received",
        budget_count=4,
        change_threshold=change,
        block_steps=30,
        frame_overhead_bytes=9,
    )
    original = run_arm(raw_values=values, **kwargs)
    changed = values.copy()
    changed[699] += 5.0
    changed_result = run_arm(raw_values=changed, **kwargs)
    assert original["action_sha256"] == changed_result["action_sha256"]
    assert original["full_mse"] != changed_result["full_mse"]


def test_one_synthetic_cell_runs_all_fifteen_arms_with_full_denominator() -> None:
    config = load_intel_event_frontier_config(CONFIG)
    start = np.datetime64("2004-02-28T01:00:00")
    stop = np.datetime64("2004-03-15T16:00:00")
    timestamps = np.arange(start, stop, np.timedelta64(15, "m")).astype("datetime64[ns]")
    values, observed, coords = _series(len(timestamps))
    cell = _evaluate_cell(
        values, observed, timestamps, coords, "temperature", 15, config
    )
    assert len(cell["audit_arms"]) == 15
    assert cell["comparison"]["candidate"] in {
        "event_r10_silence", "event_r10_received",
        "event_r16_silence", "event_r16_received",
        "event_r20_silence", "event_r20_received",
    }
    assert cell["checks"]["same_denominator"] is True
    assert cell["checks"]["same_action_diagonal_control"] is True


def test_runner_dry_run_never_writes_or_executes_science() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/data/run_intel_wall_clock_event_frontier.py"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert '"matrix_rows": 135' in result.stdout
    assert '"scientific_run": false' in result.stdout
    assert '"writes_output": false' in result.stdout
