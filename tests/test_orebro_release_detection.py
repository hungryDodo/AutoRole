from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from autorole.data.orebro_release_detection import _arm, evaluate_cases, fit_zero_false_threshold
from autorole.data.orebro_release_detection_config import (
    load_orebro_release_detection_config,
    load_orebro_release_detection_config_text,
)
from autorole.data.orebro_release_detection_models import (
    DetectorSpec,
    StandardizedFeatureTrace,
    causal_detector_scores,
    detector_roster,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/orebro_release_detection_root_cause.yaml"
RUNNER = ROOT / "scripts/data/run_orebro_release_detection_root_cause.py"


def _trace(values: np.ndarray) -> StandardizedFeatureTrace:
    values = np.asarray(values, dtype=np.float64)
    values.setflags(write=False)
    zeros = np.zeros(values.shape[1], dtype=np.float64)
    ones = np.ones(values.shape[1], dtype=np.float64)
    zeros.setflags(write=False)
    ones.setflags(write=False)
    return StandardizedFeatureTrace(1, values, zeros, ones, "a" * 64)


@pytest.mark.parametrize(
    ("detector", "parameter"),
    [
        ("ewma_level", 0.5),
        ("one_sided_cusum", 0.5),
        ("online_gaussian_glr", 4.0),
        ("causal_exponential_trend", 0.5),
        ("bernoulli_posterior_kl", 0.9),
    ],
)
def test_parallel_detectors_are_causal_and_future_poison_safe(
    detector: str, parameter: float
) -> None:
    config = load_orebro_release_detection_config(CONFIG)
    values = np.zeros((60, 27))
    values[20:30, 3] = 4.0
    baseline = causal_detector_scores(
        _trace(values),
        DetectorSpec("population_variance", 0.0, detector, parameter),
        config,
        monitoring_start_block=10,
    )
    poisoned = values.copy()
    poisoned[31:] = 1e9
    changed = causal_detector_scores(
        _trace(poisoned),
        DetectorSpec("population_variance", 0.0, detector, parameter),
        config,
        monitoring_start_block=10,
    )
    assert np.array_equal(baseline[:21], changed[:21])
    assert np.all(baseline >= 0.0)


def test_roster_and_config_are_exact() -> None:
    config = load_orebro_release_detection_config(CONFIG)
    roster = detector_roster(config)
    assert len(roster) == 54
    assert len({item.identity for item in roster}) == 54
    bad = CONFIG.read_text(encoding="utf-8").replace(
        "expected_parallel_spec_count: 54", "expected_parallel_spec_count: 53"
    )
    with pytest.raises(ValueError, match="detector semantics"):
        load_orebro_release_detection_config_text(bad)


def _case(experiment: int, start: int, values: list[list[float]]) -> dict[str, object]:
    scores = np.zeros((60 - start, 27), dtype=np.float64)
    scores[: len(values), : len(values[0])] = np.asarray(values)
    scores.setflags(write=False)
    return {
        "experiment_id": experiment,
        "monitoring_start_block": start,
        "scores": scores,
        "feature_trace_sha256": f"{experiment:064x}",
    }


def test_threshold_uses_only_pre_release_and_all_outcomes_remain_in_denominator() -> None:
    config = load_orebro_release_detection_config(CONFIG)
    fit = _case(1, 18, [[1.0], [2.0], [99.0]])
    threshold = fit_zero_false_threshold(
        [fit], config, mode="all_node_local_first_crossing_alarm"
    )
    assert threshold == np.nextafter(2.0, np.inf)
    detected = evaluate_cases(
        [fit], config, mode="all_node_local_first_crossing_alarm", threshold=threshold
    )[0]
    assert detected["false_alarm"] is False
    assert detected["miss"] is False
    assert detected["detection_delay_s"] == 30.0
    assert detected["attempted_reports"] == 1
    false = evaluate_cases(
        [fit], config, mode="all_node_local_first_crossing_alarm", threshold=1.5
    )[0]
    assert false["false_alarm"] is True
    assert false["decision_loss_s"] == 1230.0
    missed = evaluate_cases(
        [fit], config, mode="no_alarm", threshold=float("inf")
    )[0]
    assert missed["miss"] is True
    assert missed["decision_loss_s"] == 1230.0


def test_reporting_modes_count_duplicate_and_periodic_work() -> None:
    config = load_orebro_release_detection_config(CONFIG)
    row = _case(
        5,
        18,
        [
            [0.0] * 10,
            [0.0] * 10,
            [0.0] * 8 + [3.0, 4.0],
        ],
    )
    candidate = evaluate_cases(
        [row], config, mode="all_node_local_first_crossing_alarm", threshold=2.0
    )[0]
    assert candidate["attempted_reports"] == 2
    periodic = evaluate_cases(
        [row], config, mode="deterministic_round_robin_k_current_score", threshold=2.0
    )[0]
    assert periodic["attempted_reports"] == 12


def test_no_alarm_threshold_is_not_retained_as_nonfinite() -> None:
    config = load_orebro_release_detection_config(CONFIG)
    row = _case(5, 18, [[0.0], [0.0], [0.0]])
    result = evaluate_cases([row], config, mode="no_alarm", threshold=float("inf"))
    assert result[0]["miss"] is True
    assert np.isfinite(result[0]["decision_loss_s"])
    assert _arm("no_alarm", [row], config, float("inf"))["threshold"] is None


def test_runner_default_is_nonwriting(monkeypatch, capsys) -> None:
    spec = importlib.util.spec_from_file_location("orebro_release_runner", RUNNER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        module,
        "load_inputs",
        lambda *_args, **_kwargs: (load_orebro_release_detection_config(CONFIG), []),
    )
    assert module.main([]) == 0
    stdout = capsys.readouterr().out
    assert '"parallel_detector_specs": 54' in stdout
    assert '"scientific_run": false' in stdout
    assert '"writes_output": false' in stdout
