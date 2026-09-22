from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
from autorole.data.epa_aqs_pm25_event_profile import LabelData
from autorole.data.epa_aqs_pm25_tplus2_predictive_utility_metrics import (
    candidate_gate,
    metric_row,
    paired_month,
)
from autorole.data.epa_aqs_pm25_tplus2_predictive_utility_model import (
    _fit_ridge,
    _predict,
    features,
    fit_plan,
    mechanism_check,
    replay,
)


def _fixture(hours: int = 8760, nodes: int = 5):
    stamps = tuple(
        datetime(2023, 1, 1, 6, tzinfo=timezone.utc) + timedelta(hours=i)
        for i in range(hours)
    )
    values = np.zeros((hours, nodes), dtype=float)
    observed = np.ones((hours, nodes), dtype=bool)
    qualifiers = np.zeros((hours, nodes), dtype="U1")
    coordinates = np.arange(nodes * 2, dtype=float).reshape(nodes, 2)
    severity = np.zeros((hours, nodes), dtype=float)
    for hour in range(24, hours - 2, 37):
        state = (hour // 37) % 2
        severity[hour, state] = 2.0
        severity[hour + 2, 2 + state] = 2.5
    valid = np.ones((hours, nodes), dtype=bool)
    field_valid = np.ones(hours, dtype=bool)
    event = np.zeros(hours, dtype=bool)
    event[24::37] = True
    extent = np.full(hours, 2, dtype=np.int64)
    for value in (values, observed, qualifiers, coordinates, severity, valid,
                  field_valid, event, extent):
        value.setflags(write=False)
    trace = EPAAQSFieldTrace(
        "chicago", 2023, stamps, tuple(str(i) for i in range(nodes)),
        coordinates, values, observed, qualifiers, {"held_values_opened": False},
    )
    return trace, LabelData(severity, valid, field_valid, event, extent)


def _months(label: LabelData) -> tuple[str, ...]:
    return tuple("2023-%02d" % ((i // 730) + 1) for i in range(len(label.field_valid)))


def test_ridge_closed_form_zero_scale_nonfinite_and_lower_alpha_tie():
    from autorole.data.epa_aqs_pm25_tplus2_predictive_utility_model import _fit_ridge

    x = np.column_stack((np.ones(4), np.array([0., 1., 2., 3.])))
    y = np.column_stack((np.array([1., 2., 3., 4.]), np.array([4., 3., 2., 1.])))
    model = _fit_ridge(x, y, 1.0)
    z = (x[:, 1:] - x[:, 1:].mean(0)) / x[:, 1:].std(0)
    expected = np.linalg.solve(z.T @ z + np.eye(1), z.T @ (y - y.mean(0)))
    np.testing.assert_allclose(model["weights"], expected)
    constant = _fit_ridge(np.column_stack((np.ones(4), np.ones(4))), y, 1.0)
    assert constant["scale"].tolist() == [1.0]
    with pytest.raises(ValueError):
        _fit_ridge(x, y, 0.0)
    poisoned = x.copy(); poisoned[0, 1] = np.nan
    with pytest.raises(ValueError):
        _fit_ridge(poisoned, y, 1.0)
    with pytest.raises(ValueError):
        _predict({"mean": np.array([0.]), "scale": np.array([1.]),
                  "weights": np.array([[np.nan], [np.nan]]),
                  "intercept": np.zeros(2)}, x[:1])


def test_fit_uses_jan_aug_t_plus_2_rows_then_refits_all_fit_rows(monkeypatch):
    trace, label = _fixture()
    import autorole.data.epa_aqs_pm25_tplus2_predictive_utility_model as model
    calls = []
    original = model._fit_ridge

    def capture(x, y, alpha):
        calls.append(len(x))
        return original(x, y, alpha)

    monkeypatch.setattr(model, "_fit_ridge", capture)
    fit_plan(trace, label, (0, 1), -6)
    assert calls
    assert min(calls) < max(calls)
    assert max(calls) == 8758
    # The January-August split must exclude rows whose t+2 target is September.
    assert min(calls) < 8760 - 4 * 730


def test_phase_leases_are_two_hours_and_future_values_cannot_change_prefix():
    trace, label = _fixture()
    plan = fit_plan(trace, label, (0, 1), -6)
    zero = replay(trace, label, plan, "sentinel_history_pair_utility_ridge", -6, 0)
    one = replay(trace, label, plan, "sentinel_history_pair_utility_ridge", -6, 1)
    assert zero["work"]["attempted_senses"] == one["work"]["attempted_senses"] == 35040
    assert zero["pairs"][1] == zero["pairs"][2]
    assert one["pairs"][2] == one["pairs"][3]
    changed = label.severity.copy(); changed[500, 0] += 10000; changed.setflags(write=False)
    altered = LabelData(changed, label.node_valid, label.field_valid, label.field_event, label.extent)
    repeat = replay(trace, altered, plan, "sentinel_history_pair_utility_ridge", -6, 0)
    assert repeat["pairs"][:500] == zero["pairs"][:500]


def test_mechanism_accepts_a_legal_lag2_delayed_action_change():
    trace, label = _fixture()
    plan = fit_plan(trace, label, (0, 1), -6)
    pair_model = plan["models"]["pair"]
    weights = np.zeros_like(pair_model["weights"])
    # Features exclude the intercept in ridge weights.  Lag 2 starts after the
    # lag-0 and lag-1 score/valid blocks: sentinel-0 score is weight row 8.
    weights[8, 1] = 1.0
    plan["models"]["pair"] = {
        "mean": np.zeros_like(pair_model["mean"]),
        "scale": np.ones_like(pair_model["scale"]),
        "weights": weights,
        "intercept": np.zeros_like(pair_model["intercept"]),
    }
    check = mechanism_check(
        trace, label, plan, "sentinel_history_pair_utility_ridge", -6, 0
    )
    intervention = check["sentinel_history_intervention"]
    assert check["pass"] is True
    assert intervention["decision_hour"] == 0
    assert intervention["first_action_changing_decision_hour"] == 2
    assert min(intervention["action_difference_hours"]) == 3


def test_static_and_state_choices_are_fit_only_and_ties_are_lexicographic():
    trace, label = _fixture()
    plan = fit_plan(trace, label, (0, 1), -6)
    pairs = tuple(plan["pairs"])
    assert tuple(plan["static_pair"]) in pairs
    assert set(plan["state_pairs"]) == {0, 1}
    assert all(tuple(pair) in pairs for pair in plan["state_pairs"].values())
    # Equal current sentinel values must resolve to sentinel 0's table.
    values = label.severity.copy(); values[:, 0] = values[:, 1]; values.setflags(write=False)
    tied = LabelData(values, label.node_valid, label.field_valid, label.field_event, label.extent)
    replayed = replay(trace, tied, plan, "fit_sentinel_state_pair_table", -6, 0)
    assert replayed["pairs"][1] == tuple(plan["state_pairs"][0])


def test_episode_detection_has_no_pre_onset_credit_and_reports_all_horizons():
    _, label = _fixture()
    event = np.zeros_like(label.field_event); event[10:13] = True; event.setflags(write=False)
    changed = LabelData(label.severity, label.node_valid, label.field_valid, event, label.extent)
    score = np.zeros(len(event)); score[9] = 3.; score[10] = 2.; score[12] = 2.
    episodes = metric_row(changed, score, {}, (0, 2, 3, 6))["episodes"]
    assert episodes["first_detection_delays_hours"] == [0]
    assert episodes["coverage_at_hours"]["0"] == 1
    score[10] = 0
    score[12] = 0
    episodes = metric_row(changed, score, {}, (0, 2, 3, 6))["episodes"]
    assert episodes["detected_ever"] == 0


def test_bootstrap_is_phase_scoped_shared_months_and_fail_closed():
    _, label = _fixture()
    months = _months(label)
    score = np.zeros(len(months)); score[24::37] = 2.
    left = {"policy": "candidate", "months": months, "score": score}
    right = {"policy": "control", "months": months, "score": np.zeros(len(months))}
    first = paired_month("field", 0, left, right, label, 7, 100, 2)
    second = paired_month("field", 0, left, right, label, 7, 100, 2)
    other_phase = paired_month("field", 1, left, right, label, 7, 100, 2)
    assert first == second and first["seed"] != other_phase["seed"]
    assert first["paired_month_keys"] == sorted(first["paired_month_keys"])
    bad = dict(left, score=np.full(len(months), np.nan))
    with pytest.raises(ValueError):
        paired_month("field", 0, bad, right, label, 7, 10, 2)


def _gate_fixture():
    fields, controls = ("f",), ("control",)
    rows = {}; comparisons = {}; mechanisms = {}
    for phase in (0, 1):
        rows["f", phase, "candidate"] = {
            "onset": {"average_precision": .9, "false_alarm_rate": 0.},
            "event_state": {"false_alarm_rate": 0.},
            "episodes": {"coverage_at_hours": {h: 2 for h in ("0", "2", "3", "6")}},
            "work": {"attempted_senses": 35040},
        }
        rows["f", phase, "control"] = deepcopy(rows["f", phase, "candidate"])
        rows["f", phase, "control"]["onset"]["average_precision"] = .4
        rows["f", phase, "tplus2_future_utility_pair_reference"] = deepcopy(rows["f", phase, "candidate"])
        rows["f", phase, "tplus2_future_utility_pair_reference"]["onset"]["average_precision"] = 1.
        comparisons["f", phase, "control"] = {"paired_month_mean_ap_difference_bootstrap_95": [.1, .2]}
        mechanisms["f", phase, "candidate"] = {"pass": True}
    return fields, controls, rows, comparisons, mechanisms


@pytest.mark.parametrize("mutation,needle", [
    (lambda r, c, m: r["f", 0, "candidate"]["onset"].update(average_precision=.4), "onset_AP"),
    (lambda r, c, m: r["f", 0, "tplus2_future_utility_pair_reference"]["onset"].update(average_precision=.4), "future_reference_gap"),
    (lambda r, c, m: r["f", 0, "candidate"]["onset"].update(false_alarm_rate=.1), "onset_false_alarm"),
    (lambda r, c, m: r["f", 0, "candidate"]["work"].update(attempted_senses=1), "budget"),
    (lambda r, c, m: m["f", 0, "candidate"].update({"pass": False}), "mechanism"),
])
def test_candidate_gate_reports_independent_negative_cases(mutation, needle):
    fields, controls, rows, comparisons, mechanisms = _gate_fixture()
    mutation(rows, comparisons, mechanisms)
    result = candidate_gate("candidate", fields, rows, comparisons, mechanisms, controls)
    assert not result["pass"] and any(needle in failure for failure in result["failures"])


@pytest.mark.parametrize("hour", ["0", "2", "3", "6"])
def test_candidate_gate_rejects_each_coverage_horizon(hour):
    fields, controls, rows, comparisons, mechanisms = _gate_fixture()
    rows["f", 0, "control"]["episodes"]["coverage_at_hours"][hour] = 3
    result = candidate_gate("candidate", fields, rows, comparisons, mechanisms, controls)
    assert not result["pass"] and any(f"coverage_{hour}" in x for x in result["failures"])
