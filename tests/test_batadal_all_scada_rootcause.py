from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.batadal import BatadalAttackInterval
from autorole.data.batadal_all_scada_config import load, load_text
from autorole.data.batadal_all_scada_rootcause import (
    _score_cell,
    causal_ridge_predictive_scores,
    causal_status_scores,
    fit_causal_ridge_predictive,
    fit_seasonal_marginal,
    gate_pattern_attribution,
    seasonal_marginal_scores,
    score_causal_status,
    strict_persisted_alarm_trace,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/batadal_all_scada_modality_capacity_rootcause_v1.yaml"


@pytest.mark.parametrize("value,expected", [
    ({1: (None, True, 1, 1.5, "é")}, {"1": [None, True, 1, 1.5, "é"]}),
    ({1: "first", "1": "last"}, {"1": "last"}),
    (({"nested": (2,)},), [{"nested": [2]}]),
    (Path("source/input"), "source/input"),
    (np.int64(3), "3"),
])
def test_shared_config_canonicalization_preserves_legacy_values(value, expected) -> None:
    from autorole.utils.config import canonical_config_value

    assert canonical_config_value(value) == expected


@pytest.mark.parametrize("actual,expected,equal", [
    ({"a": [1, True], "b": None}, {"b": None, "a": [1, True]}, True),
    ({True: 2}, {1: 2}, True),  # Legacy dict-key equality, not key-type coercion.
    (True, 1, False),
    (1, 1.0, False),
    ([1, 2], [2, 1], False),
    ([1], (1,), False),
    ({"a": [True]}, {"a": [1]}, False),
    ({"a": 1}, {"a": 1, "b": 2}, False),
    (float("nan"), float("nan"), False),
])
def test_shared_config_comparison_preserves_strict_value_types(actual, expected, equal) -> None:
    from autorole.utils.config import exact_config_equal

    assert exact_config_equal(actual, expected) is equal


def _hours(length: int) -> np.ndarray:
    return np.datetime64("2020-01-01T00:00:00", "h") + np.arange(length)


def test_config_rejects_exact_frozen_mutations() -> None:
    text = CONFIG.read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="config changed"):
        load_text(text.replace("refractory_hours: 24", "refractory_hours: 23"))
    with pytest.raises(ValueError, match="config changed"):
        load_text(text.replace("maximum_memory_gib: 1.0", "maximum_memory_gib: 1.1"))


def test_d0_scores_categorical_status_and_empty_pressure_status() -> None:
    timestamps = _hours(48)
    continuous = np.column_stack((np.arange(48, dtype=float), np.zeros(48)))
    status = np.zeros((48, 1), dtype=np.int8)
    model = fit_seasonal_marginal(continuous, status, timestamps, slice(24, 48))
    d0_continuous, d0_status = seasonal_marginal_scores(
        continuous, status, timestamps, model
    )

    assert d0_continuous.shape == continuous.shape
    np.testing.assert_allclose(d0_status, -np.log(2.0 / 3.0))
    changed = status.copy()
    changed[-1, 0] = 1
    _, changed_score = seasonal_marginal_scores(
        continuous, changed, timestamps, model
    )
    assert changed_score[-1, 0] == pytest.approx(-np.log(1.0 / 3.0))

    no_status = np.empty((48, 0), dtype=np.int8)
    pressure_model = fit_seasonal_marginal(
        continuous[:, :1], no_status, timestamps, slice(24, 48)
    )
    _, pressure_status_score = seasonal_marginal_scores(
        continuous[:, :1], no_status, timestamps, pressure_model
    )
    assert pressure_model["status_counts"].shape == (24, 0, 2)
    assert pressure_status_score.shape == (48, 0)


def test_d1_scores_are_causal_and_record_zero_standard_deviations() -> None:
    timestamps = _hours(96)
    continuous = np.column_stack(
        (np.sin(np.arange(96, dtype=float) / 5.0), np.cos(np.arange(96) / 7.0))
    )
    no_status = np.empty((96, 0), dtype=np.int8)
    model = fit_causal_ridge_predictive(
        continuous, no_status, timestamps, slice(24, 80)
    )
    baseline = causal_ridge_predictive_scores(
        continuous, no_status, timestamps, model
    )
    future_changed = continuous.copy()
    future_changed[81:] += 1000.0
    changed = causal_ridge_predictive_scores(
        future_changed, no_status, timestamps, model
    )
    np.testing.assert_allclose(changed[:81], baseline[:81])

    constant = np.zeros((96, 1), dtype=float)
    zero_model = fit_causal_ridge_predictive(
        constant, no_status, timestamps, slice(24, 80)
    )
    assert np.all(zero_model["target_std_zero_replaced"])
    assert np.all(zero_model["predictor_std_zero_replaced"])
    np.testing.assert_allclose(
        causal_ridge_predictive_scores(constant, no_status, timestamps, zero_model),
        0.0,
    )


def test_d1_status_conditioning_is_finite_and_penalizes_an_unseen_state() -> None:
    timestamps = _hours(72)
    status = np.zeros((72, 2), dtype=np.int8)
    counts = causal_status_scores(status, timestamps, slice(24, 72))
    baseline = score_causal_status(status, timestamps, counts)
    changed = status.copy()
    changed[-1, 0] = 1
    changed_score = score_causal_status(changed, timestamps, counts)

    assert counts.shape == (24, 2, 2, 2)
    assert baseline.shape == status.shape
    assert np.all(np.isfinite(baseline))
    assert changed_score[-1, 0] > baseline[-1, 0]


def _seven_intervals() -> tuple[BatadalAttackInterval, ...]:
    base = np.datetime64("2020-01-01T00:00:00", "h")
    return tuple(
        BatadalAttackInterval(
            attack_id=f"a{index}",
            start_time=base + np.timedelta64(index + 100, "h"),
            end_time_inclusive=base + np.timedelta64(index + 100, "h"),
            start_step=index + 100,
            end_step_exclusive=index + 101,
        )
        for index in range(7)
    )


def test_cell_uses_mean_negative_natural_log_tail_aggregation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import autorole.data.batadal_all_scada_rootcause as rootcause

    config = load(CONFIG)
    normal_continuous = np.zeros((8761, 2), dtype=float)
    development_continuous = np.zeros((4177, 2), dtype=float)
    empty_normal_status = np.empty((8761, 0), dtype=np.int8)
    empty_development_status = np.empty((4177, 0), dtype=np.int8)
    groups = {"pressures": ["p1", "p2"]}
    monkeypatch.setattr(
        rootcause,
        "_select_modality",
        lambda *_args: (
            normal_continuous,
            empty_normal_status,
            development_continuous,
            empty_development_status,
            groups,
        ),
    )
    monkeypatch.setattr(
        rootcause,
        "fit_seasonal_marginal",
        lambda *_args: {
            "medians": np.zeros((24, 2), dtype=float),
            "status_counts": np.empty((24, 0, 2), dtype=np.int64),
        },
    )
    monkeypatch.setattr(
        rootcause,
        "seasonal_marginal_scores",
        lambda continuous, status, *_args: (continuous, status.astype(float)),
    )

    calibration_p = np.asarray((np.exp(-1.0), np.exp(-3.0)))
    development_p = np.asarray((np.exp(-2.0), np.exp(-4.0)))
    monkeypatch.setattr(
        rootcause,
        "add_one_upper_tail_pvalues",
        lambda _reference, values: np.tile(
            calibration_p if len(values) == 877 else development_p,
            (len(values), 1),
        ),
    )
    truth = np.zeros(4177, dtype=bool)
    for event in _seven_intervals():
        truth[event.start_step] = True
    data = SimpleNamespace(
        normal=SimpleNamespace(timestamps=_hours(8761)),
        development_timestamps=_hours(4177),
        official_attack_mask=truth,
        attack_intervals=_seven_intervals(),
    )

    cell = _score_cell(data, config, "pressure", "seasonal")

    assert cell["threshold"] == pytest.approx(2.0)
    assert cell["audit"]["statistic"][:24] == [0.0] * 24
    assert cell["audit"]["statistic"][24] == pytest.approx(3.0)


def test_alarm_rule_uses_strict_exceedance_and_strictly_more_than_24_refractory() -> None:
    statistic = np.ones(28, dtype=float)
    statistic[1:] = 1.1
    exceeded, active, emitted = strict_persisted_alarm_trace(statistic, 1.0)

    assert exceeded[0] is np.False_ or not exceeded[0]
    assert not active[1]
    assert active[2]
    assert np.flatnonzero(emitted).tolist() == [2, 27]


def _cell(*, hits: int, rate: float) -> dict[str, object]:
    return {
        "metrics": {
            "operational_episode_hits": [True] * hits + [False] * (7 - hits),
            "operational_censored_delay_hours": [1] * 7,
        },
        "evaluable_metrics": {
            "emitted_false_alarms_per_1000_evaluable_safe_hours": rate
        },
    }


def test_gate_accepts_seasonal_all_scada_signal_and_reports_evaluable_rate() -> None:
    config = load(CONFIG)
    cells = {
        "pressure_seasonal": _cell(hits=6, rate=0.0),
        "all_scada_seasonal": _cell(hits=7, rate=10.0),
        "pressure_predictive": _cell(hits=6, rate=0.0),
        "all_scada_predictive": _cell(hits=6, rate=0.0),
    }

    gate = gate_pattern_attribution(cells, config, durations=[1] * 7)

    assert gate["cell_task_pass"] == {
        "pressure_seasonal": False,
        "all_scada_seasonal": True,
        "pressure_predictive": False,
        "all_scada_predictive": False,
    }
    assert gate["seasonal_all_scada_vs_pressure"] is True
    assert gate["decision"] == "ADVANCE_ALL_SCADA_SEASONAL_SIGNAL"
    assert (
        cells["all_scada_seasonal"]["evaluable_metrics"]
        ["emitted_false_alarms_per_1000_evaluable_safe_hours"]
        == 10.0
    )


def test_runner_dry_run_opens_no_source_parent_or_sealed_test() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/data/run_batadal_all_scada_modality_capacity_rootcause.py"],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    payload = json.loads(result.stdout)

    assert payload["ready"] is True
    assert payload["opens_source"] is False
    assert payload["opens_parent_result"] is False
    assert payload["opens_sealed_test"] is False
    assert payload["writes_output"] is False
    assert payload["cells"] == [
        "pressure_seasonal",
        "all_scada_seasonal",
        "pressure_predictive",
        "all_scada_predictive",
    ]


def _load_runner_module():
    path = ROOT / "scripts/data/run_batadal_all_scada_modality_capacity_rootcause.py"
    spec = importlib.util.spec_from_file_location("batadal_all_scada_runner_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("state", "message"),
    [
        (("head", (" M tracked.py",), ()), "requires no tracked changes"),
        (("head", (), ("scratch/unknown.txt",)), "unsafe untracked paths"),
    ],
)
def test_actual_runner_rejects_dirty_state_before_opening_parent_or_source(
    monkeypatch: pytest.MonkeyPatch,
    state: tuple[str, tuple[str, ...], tuple[str, ...]],
    message: str,
) -> None:
    runner = _load_runner_module()
    monkeypatch.setattr(runner, "_repository_state", lambda: state)
    monkeypatch.setattr(
        runner,
        "_bound_file",
        lambda *_args, **_kwargs: pytest.fail("dirty run opened a parent file"),
    )

    with pytest.raises(RuntimeError, match=message):
        runner.main(["--actual"])


def test_runner_rejects_noncanonical_config_before_opening_sources(tmp_path: Path) -> None:
    runner = _load_runner_module()
    foreign = tmp_path / "lookalike.yaml"
    foreign.write_text(CONFIG.read_text(encoding="utf-8"), encoding="utf-8")

    with pytest.raises(ValueError, match="canonical config"):
        runner.main(["--config", str(foreign)])


def test_exclusive_output_never_overwrites_existing_file(tmp_path: Path) -> None:
    runner = _load_runner_module()
    output = tmp_path / "result.json"
    output.write_text("human work\n", encoding="utf-8")

    with pytest.raises(FileExistsError):
        runner._exclusive_json(output, {"replacement": True})

    assert output.read_text(encoding="utf-8") == "human work\n"
