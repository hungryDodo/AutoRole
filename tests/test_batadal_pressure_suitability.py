from __future__ import annotations

from pathlib import Path
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from autorole.data.batadal import BatadalAttackInterval
from autorole.data.batadal_pressure_suitability import (
    LEGAL_K4_CONTROLS,
    detection_metrics,
    evaluate_suitability_gate,
    exact_graph_kcenter_subset,
    exact_per_attack_k4_oracle,
    fit_hourly_robust_detector,
    hourly_local_scores,
    load_batadal_pressure_config,
    persisted_alarm_trace,
    round_robin_mask,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/batadal_pressure_suitability_v1.yaml"


def test_config_freezes_truth_fit_budget_oracle_and_claim_boundaries() -> None:
    config = load_batadal_pressure_config(CONFIG)

    assert config["source"]["attack_schedule_sha256"] == (
        "18d21b6404e0384a8e7cb32389282e92c5cf67d9d7509491332a7dc3c4b7e1f3"
    )
    assert not config["split"]["sealed_test_opened"]
    assert config["reporting"]["reports_per_hour_k4"] == 4
    assert config["oracle"]["subsets"] == 495
    assert config["gate"]["oracle_minimum_episode_wins_vs_each_comparator"] == 5
    assert config["gate"]["require_gap_over_hindsight_best_global_fixed"]
    assert all(config["boundaries"].values())


def test_hourly_robust_detector_is_local_and_fit_bound() -> None:
    timestamps = np.arange(
        np.datetime64("2020-01-01T00:00:00", "s"),
        np.datetime64("2020-01-03T00:00:00", "s"),
        np.timedelta64(1, "h"),
    )
    hours = np.arange(48) % 24
    days = np.arange(48) // 24
    pressure = np.stack((hours + days, 2 * hours + 2 * days), axis=1).astype(float)

    centers, scales = fit_hourly_robust_detector(pressure, timestamps)
    scores = hourly_local_scores(pressure, timestamps, centers, scales)

    assert centers[5].tolist() == pytest.approx([5.5, 11.0])
    assert np.all(scales > 0.0)
    assert scores[5, 0] == scores[29, 0]
    changed = pressure.copy()
    changed[:, 1] += 1000.0
    changed_scores = hourly_local_scores(changed, timestamps, centers, scales)
    assert np.array_equal(scores[:, 0], changed_scores[:, 0])
    assert np.all(changed_scores[:, 1] > scores[:, 1])


def test_persistence_and_refractory_have_causal_fixed_timing() -> None:
    statistic = np.asarray([0, 2, 2, 2, 0, 2, 2, 2, 2], dtype=float)

    active, emitted = persisted_alarm_trace(
        statistic, 1.0, persistence=2, refractory=3
    )

    assert active.tolist() == [False, False, True, True, False, False, True, True, True]
    assert np.flatnonzero(emitted).tolist() == [2, 6]


def _seven_intervals() -> tuple[BatadalAttackInterval, ...]:
    result = []
    for index in range(7):
        start = 1 + 3 * index
        result.append(
            BatadalAttackInterval(
                attack_id=f"a{index + 1}",
                start_time=np.datetime64("2020-01-01", "s") + np.timedelta64(start, "h"),
                end_time_inclusive=np.datetime64("2020-01-01", "s")
                + np.timedelta64(start + 1, "h"),
                start_step=start,
                end_step_exclusive=start + 2,
            )
        )
    return tuple(result)


def test_official_metrics_keep_pointwise_and_emitted_event_semantics_separate() -> None:
    intervals = _seven_intervals()
    truth = np.zeros(23, dtype=bool)
    active = np.zeros(23, dtype=bool)
    emitted = np.zeros(23, dtype=bool)
    for event in intervals:
        truth[event.start_step : event.end_step_exclusive] = True
        active[event.start_step] = True
        emitted[event.start_step] = True

    metrics = detection_metrics(active, emitted, truth, intervals)

    assert metrics["operational_episode_recall"] == 1.0
    assert metrics["operational_censored_delay_hours"] == [0] * 7
    assert metrics["classification_S_TTD"] == 1.0
    assert metrics["operational_S_TTD"] == 1.0
    assert metrics["S_CM"] == pytest.approx(0.75)
    assert metrics["F1"] == pytest.approx(2.0 / 3.0)
    assert metrics["emitted_false_alarms"] == 0


def test_pre_attack_emissions_can_suppress_episode_detection_despite_active_state() -> None:
    intervals = _seven_intervals()
    truth = np.zeros(23, dtype=bool)
    active = np.zeros(23, dtype=bool)
    emitted = np.zeros(23, dtype=bool)
    for event in intervals:
        truth[event.start_step : event.end_step_exclusive] = True
        active[event.start_step : event.end_step_exclusive] = True
        emitted[event.start_step - 1] = True

    metrics = detection_metrics(active, emitted, truth, intervals)

    assert metrics["confusion"]["TP"] == 14
    assert metrics["classification_censored_delay_hours"] == [0] * 7
    assert metrics["operational_episode_recall"] == 0.0
    assert metrics["operational_censored_delay_hours"] == [2] * 7
    assert metrics["emitted_false_alarms"] == 7


def test_kcenter_and_round_robin_are_deterministic_and_outcome_free() -> None:
    distances = np.asarray(
        [
            [0, 1, 2, 3, 4],
            [1, 0, 1, 2, 3],
            [2, 1, 0, 1, 2],
            [4, 3, 2, 1, 0],
        ]
    )

    assert exact_graph_kcenter_subset(distances, 2) == (1, 3)
    mask = round_robin_mask(9, 12, 4)
    assert np.array_equal(mask[:3], mask[3:6])
    assert np.array_equal(np.sum(mask, axis=1), np.full(9, 4))
    assert np.array_equal(np.sum(mask[:3], axis=0), np.ones(12))


def _arm(delays: list[int], false_rate: float = 0.0) -> dict[str, object]:
    return {
        "metrics": {
            "operational_episode_hits": [value < 20 for value in delays],
            "operational_censored_delay_hours": delays,
            "emitted_false_alarms_per_1000_nonattack_hours": false_rate,
        }
    }


def test_gate_requires_task_signal_and_oracle_gap_over_each_legal_control() -> None:
    config = load_batadal_pressure_config(CONFIG)
    controls = {name: _arm([10] * 7) for name in LEGAL_K4_CONTROLS}
    oracle = {
        "operational_censored_delay_hours": [5] * 7,
        "detection_failures": 0,
        "reports_per_hour": 4,
        "best_global_fixed": {
            "operational_censored_delay_hours": [8] * 7,
            "operational_episode_hits": [True] * 7,
        },
    }

    passed = evaluate_suitability_gate(
        _arm([1] * 7), controls, oracle, config["gate"]
    )
    failed_task = evaluate_suitability_gate(
        _arm([1, 1, 1, 1, 1, 1, 20], false_rate=11.0),
        controls,
        oracle,
        config["gate"],
    )

    assert passed["decision"] == "ADVANCE_OBSERVATION_CONDITIONED_K4_REPORTER_PILOT"
    assert passed["k4_action_space_opportunity_gate"]
    assert failed_task["decision"] == "REJECT_FROZEN_SEASONAL_DETECTOR_RULE"


def test_gate_rejects_when_one_global_fixed_subset_matches_per_attack_oracle() -> None:
    config = load_batadal_pressure_config(CONFIG)
    controls = {name: _arm([10] * 7) for name in LEGAL_K4_CONTROLS}
    oracle = {
        "operational_censored_delay_hours": [5] * 7,
        "detection_failures": 0,
        "reports_per_hour": 4,
        "best_global_fixed": {
            "operational_censored_delay_hours": [5] * 7,
            "operational_episode_hits": [True] * 7,
        },
    }

    result = evaluate_suitability_gate(
        _arm([1] * 7), controls, oracle, config["gate"]
    )

    assert result["decision"] == "REJECT_EPISODE_LEVEL_FIXED_K4_IDENTITY_OPPORTUNITY"
    static = result["oracle_vs_comparators"][
        "hindsight_best_global_fixed_k4_diagnostic"
    ]
    assert static["oracle_episode_wins"] == 0
    assert not static["oracle_relative_delay_pass"]


def test_exact_oracle_enumerates_all_subsets_and_exposes_static_saturation() -> None:
    config = load_batadal_pressure_config(CONFIG)
    rng = np.random.default_rng(3)
    calibration = np.abs(rng.normal(size=(300, 12)))
    development = np.zeros((220, 12), dtype=float)
    intervals = []
    truth = np.zeros(220, dtype=bool)
    for index in range(7):
        start = 5 + 30 * index
        development[start : start + 2, 0] = 100.0
        truth[start : start + 2] = True
        intervals.append(
            BatadalAttackInterval(
                f"a{index + 1}",
                np.datetime64("2020-01-01", "s") + np.timedelta64(start, "h"),
                np.datetime64("2020-01-01", "s")
                + np.timedelta64(start + 1, "h"),
                start,
                start + 2,
            )
        )
    data = SimpleNamespace(
        attack_intervals=tuple(intervals), official_attack_mask=truth
    )

    oracle = exact_per_attack_k4_oracle(calibration, development, data, config)

    assert oracle["subsets_evaluated"] == 495
    assert oracle["best_global_fixed"]["subset"] == [0, 1, 2, 3]
    assert {tuple(row["subset"]) for row in oracle["selected_per_attack"]} == {
        (0, 1, 2, 3)
    }
    assert oracle["operational_censored_delay_hours"] == [1] * 7
    json.dumps(oracle, allow_nan=False)


def test_config_rejects_development_tuning_mutation(tmp_path: Path) -> None:
    mutated = CONFIG.read_text(encoding="utf-8").replace(
        "calibration_quantile: 0.99", "calibration_quantile: 0.95"
    )
    path = tmp_path / "mutated.yaml"
    path.write_text(mutated, encoding="utf-8")

    with pytest.raises(ValueError, match="alarm rule changed"):
        load_batadal_pressure_config(path)


def test_runner_dry_run_opens_no_source_or_sealed_test() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/data/run_batadal_pressure_suitability.py"],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    payload = json.loads(result.stdout)

    assert payload["ready"] is True
    assert payload["opens_source"] is False
    assert payload["opens_sealed_test"] is False
    assert payload["writes_output"] is False
    assert payload["oracle_subsets"] == 495
