from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

import autorole.data.epa_aqs_pm25_continuous_control as control
from autorole.data.epa_aqs_pm25_action_value import InsufficientChronologicalSupport
from autorole.data.epa_aqs_pm25_partial_history import _schedule_window
from autorole.data.epa_aqs_pm25_prequential import mix_replay, replay_pair
from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel


def _model():
    return GaussianWindowModel(np.array([12., 13., 14.]),
                               np.array([[4., .4, .3], [.4, 3., .2], [.3, .2, 5.]]), .5)


def _trace(length=180, *, start_hour=0):
    values = 14. + 4 * np.sin(np.arange(length)[:, None] / 11. + np.arange(3))
    values[::13, 0] = np.nan
    start = datetime(2022, 1, 1, tzinfo=timezone.utc)
    return SimpleNamespace(values=values, observed=np.isfinite(values),
        timestamps_gmt=tuple(start + timedelta(hours=start_hour + i) for i in range(length)),
        node_ids=("a", "b", "c"))


def test_static_endpoint_and_continuous_periodic_parity_with_missing():
    trace, model = _trace(80), _model()
    run = control.continuous_replay(trace.values, model, budget=1, full_weight=.4,
                                    policy="fit_static", static_nodes=(0,))
    models, alpha = control._models(model, .4)
    for hour in (24, 47, 79):
        view = _schedule_window(trace.values, hour, budget=1, static_nodes=(0,))
        np.testing.assert_allclose(run.means[hour], control._mean(view, models, alpha), rtol=0, atol=1e-12)
    assert run.total_attempts == 80 and run.total_successes < 80
    periodic = control.continuous_replay(trace.values, model, budget=1, full_weight=.4,
                                         policy="public_periodic")
    old = mix_replay(replay_pair(trace.values, model, budget=1), .4)
    np.testing.assert_array_equal(periodic.attempted, old.attempted)
    np.testing.assert_allclose(periodic.means, old.means, atol=1e-9, rtol=0)
    np.testing.assert_allclose(periodic.field_scores, old.field_scores, atol=1e-9, rtol=0)


@pytest.mark.parametrize("policy", control.POLICIES)
def test_unselected_current_values_never_influence_future(policy):
    trace, model = _trace(65), _model()
    kwargs = dict(budget=1, full_weight=.4, policy=policy,
                  static_nodes=(0,) if policy == "fit_static" else None)
    original = control.continuous_replay(trace.values, model, **kwargs)
    poisoned = trace.values.copy()
    poisoned[~original.attempted] = 10000.
    replay = control.continuous_replay(poisoned, model, **kwargs)
    np.testing.assert_array_equal(replay.attempted, original.attempted)
    np.testing.assert_array_equal(replay.field_scores, original.field_scores)


def test_selection_requires_support_and_ranks_split_calibrated_validation(monkeypatch):
    fit, calibration = _trace(150), _trace(150, start_hour=150)
    with pytest.raises(InsufficientChronologicalSupport):
        control.select_static(fit, calibration, _model(), budget=1, full_weight=.5, count=120)
    grid = np.arange(24, 144)
    event = np.zeros(120, dtype=bool)
    event[:2] = True
    support = {"positive": 2, "negative": 118}
    monkeypatch.setattr(control, "_grid_truth", lambda *_: (grid, event, np.ones(120, dtype=bool), support))
    def scores(raw, grid, models, alpha, subset):
        score = np.arange(len(grid), dtype=float)
        score[:2] = 200. - subset[0]
        return score
    monkeypatch.setattr(control, "_endpoint_scores", scores)
    result = control.select_static(fit, calibration, _model(), budget=1, full_weight=.5, count=120)
    assert [row["subset"] for row in result["candidates"]] == [[0], [1], [2]]
    assert result["selected_subset"] == [0]
    assert all(len(row["fit_scores"]) == len(row["validation_scores"]) == 120
               for row in result["candidates"])
    assert result["candidates"][0]["fit_threshold"] > 117.


def test_real_selection_all_subsets_and_train_thresholds():
    import copy
    def source(start_hour):
        trace = _trace(200, start_hour=start_hour)
        values = np.full((200, 3), 5.)
        values[70:86, :] = 30.
        values[::31, 0] = np.nan
        trace.values = values
        trace.observed = np.isfinite(values)
        return trace
    fit, validation, model = source(0), source(200), _model()
    result = control.select_static(fit, validation, model, budget=1, full_weight=.5, count=160)
    assert [r["subset"] for r in result["candidates"]] == [[0], [1], [2]]
    assert result["fit_support"]["positive"] >= 2 and result["fit_support"]["negative"] >= 100
    assert result["node_ids"] == ["a", "b", "c"]
    for row in result["candidates"]:
        for trace, name in ((fit, "fit"), (validation, "validation")):
            replay = control.continuous_replay(trace.values, model, budget=1, full_weight=.5,
                policy="fit_static", static_nodes=tuple(row["subset"]))
            grid = result[name + "_grid"]
            np.testing.assert_allclose(row[name + "_scores"], replay.field_scores[grid], atol=1e-12, rtol=0)
            event = np.asarray(result[name + "_event"])
            valid = np.asarray(result[name + "_valid"])
            alarm = np.asarray(row[name + "_scores"]) >= row[name + "_threshold"]
            assert row[name + "_fn"] == int(np.sum(valid & event & ~alarm))
            assert row[name + "_fp"] == int(np.sum(valid & ~event & alarm))
        threshold = control.fit_alarm_threshold(np.asarray(row["fit_scores"]),
            np.asarray(result["fit_event"]), np.asarray(result["fit_valid"]), score_kind="ranking")
        assert row["fit_threshold"] == threshold
        threshold = control.fit_alarm_threshold(np.asarray(row["validation_scores"]),
            np.asarray(result["validation_event"]), np.asarray(result["validation_valid"]), score_kind="ranking")
        assert row["validation_threshold"] == threshold
    best = min(result["candidates"], key=lambda row: (row["validation_fn"], row["validation_fp"],
               row["fit_fn"], row["fit_fp"], row["subset"]))
    assert result["selected_subset"] == best["subset"]
    ties = control.preprobe_tied_subsets(result)
    assert ties[0] == result["selected_subset"]
    reordered = copy.deepcopy(result)
    reordered["candidates"].reverse()
    assert control.preprobe_tied_subsets(reordered) == ties
    missing = copy.deepcopy(result)
    missing["candidates"].pop()
    with pytest.raises(ValueError, match="canonical"):
        control.preprobe_tied_subsets(missing)
    tampered = copy.deepcopy(result)
    tampered["candidates"][0]["validation_fp"] += 1
    with pytest.raises(ValueError, match="rank counts"):
        control.preprobe_tied_subsets(tampered)
    tampered = copy.deepcopy(result)
    tampered["candidates"][0]["fit_scores"][0] = float("nan")
    with pytest.raises(ValueError, match="scores"):
        control.preprobe_tied_subsets(tampered)


def test_split_and_selection_identity_validation():
    model = _model()
    left, right = _trace(150), _trace(150, start_hour=150)
    reordered = SimpleNamespace(**vars(right))
    reordered.node_ids = ("b", "a", "c")
    with pytest.raises(ValueError, match="identity"):
        control.select_static(left, reordered, model, budget=1, full_weight=.5, count=120)
    with pytest.raises(ValueError, match="chronology"):
        control.select_static(left, _trace(150), model, budget=1, full_weight=.5, count=120)
    broken = SimpleNamespace(**vars(right))
    broken.observed = ~right.observed
    with pytest.raises(ValueError, match="availability"):
        control.select_static(left, broken, model, budget=1, full_weight=.5, count=120)
    with pytest.raises(ValueError, match="selection node identity"):
        control.evaluate_continuous(left, right, model, budget=1, full_weight=.5,
                                    selection={"selected_subset": [0], "node_ids": ["b", "a", "c"]})
    with pytest.raises(ValueError, match="mixture weight"):
        control.continuous_replay(left.values, model, budget=1, full_weight=True, policy="public_periodic")


def test_static_only_matches_full_evaluator_and_charges_missing():
    def source(start_hour):
        trace = _trace(200, start_hour=start_hour)
        values = np.full((200, 3), 5.)
        values[70:86, :] = 30.
        values[::31, 0] = np.nan
        trace.values, trace.observed = values, np.isfinite(values)
        return trace
    calibration, probe, model = source(0), source(200), _model()
    selection = {"selected_subset": [0], "node_ids": ["a", "b", "c"]}
    full = control.evaluate_continuous(calibration, probe, model, budget=1,
                                       full_weight=.5, selection=selection)
    static = control.evaluate_static(calibration, probe, model, budget=1, full_weight=.5, subset=(0,))
    assert static["subset"] == [0]
    for phase in ("calibration", "probe"):
        assert static[phase] == full[phase]["fit_static"]
        assert static[phase]["attempts"] == 200 and static[phase]["successes"] < 200
        assert static[phase]["invalid"] >= 24
    altered = source(200)
    altered.values[:, 1:] = 500.
    changed = control.evaluate_static(calibration, altered, model, budget=1, full_weight=.5, subset=(0,))
    assert changed["probe"]["scores"] == static["probe"]["scores"]
    assert changed["calibration"] == static["calibration"]


def test_static_only_rejects_insufficient_calibration_support():
    calibration, probe = _trace(150), _trace(150, start_hour=150)
    calibration.values[:] = 0.
    calibration.observed[:] = True
    with pytest.raises(InsufficientChronologicalSupport):
        control.evaluate_static(calibration, probe, _model(), budget=1, full_weight=.5, subset=(0,))


def test_episode_censor_denominator_is_alarm_independent(monkeypatch):
    trace = _trace(50)
    valid = np.ones(50, dtype=bool)
    event = np.zeros(50, dtype=bool)
    event[46:] = True
    truth = SimpleNamespace(field_event=event, field_valid=valid,
        node_valid=np.ones((50, 3), dtype=bool), severity=np.ones((50, 3)))
    means = np.zeros((50, 3))
    attempted = np.zeros((50, 3), dtype=bool)
    attempted[:, 0] = True
    run = control._point_run(attempted, np.where(attempted, 1., np.nan), means)
    a = control._row(trace, truth, valid, event, run, -1., timedelta(0))
    b = control._row(trace, truth, valid, event, run, 1., timedelta(0))
    assert a["evaluable_onsets"] == b["evaluable_onsets"] == 0
    assert a["censored_short_early_hits"] == 1 and b["censored_short_early_hits"] == 0


def test_probe_does_not_choose_threshold(monkeypatch):
    cal, probe = _trace(150), _trace(150, start_hour=150)
    valid = np.ones(150, dtype=bool)
    valid[:24] = False
    event = np.zeros(150, dtype=bool)
    event[40:45] = True
    truth = SimpleNamespace(field_event=event, field_valid=valid,
        node_valid=np.ones((150, 3), dtype=bool), severity=np.ones((150, 3)))
    monkeypatch.setattr(control, "_truth", lambda _: (truth, valid, event))
    attempted = np.zeros((150, 3), dtype=bool)
    attempted[:, 0] = True
    def fake_run(raw, *args, **kwargs):
        means = np.full((150, 3), 3. if raw is cal.values else 999.)
        return control._point_run(attempted, np.where(attempted, 1., np.nan), means)
    monkeypatch.setattr(control, "continuous_replay", fake_run)
    result = control.evaluate_continuous(cal, probe, _model(), budget=1, full_weight=.5,
                                         selection={"selected_subset": [0], "node_ids": ["a", "b", "c"]})
    for policy in control.POLICIES:
        assert result["probe"][policy]["threshold"] == result["calibration"][policy]["threshold"]
        assert result["probe"][policy]["threshold"] < 999.
    assert result["probe"]["fit_static"]["invalid"] == 24


@pytest.mark.parametrize("duration,expected", [(6, 0), (7, 1)])
def test_right_censored_six_versus_seven_hour_common_denominator(duration, expected):
    trace = _trace(50)
    valid = np.ones(50, dtype=bool)
    event = np.zeros(50, dtype=bool)
    event[50 - duration:] = True
    truth = SimpleNamespace(field_event=event, field_valid=valid,
        node_valid=np.ones((50, 3), dtype=bool), severity=np.ones((50, 3)))
    attempted = np.zeros((50, 3), dtype=bool)
    attempted[:, 0] = True
    run = control._point_run(attempted, np.where(attempted, 1., np.nan), np.zeros((50, 3)))
    for threshold in (-1., 1.):
        row = control._row(trace, truth, valid, event, run, threshold, timedelta(0))
        assert row["evaluable_onsets"] == expected


@pytest.mark.parametrize("case,expected", [
    ("different_winners", "NO_DYNAMIC_GAIN"),
    ("lost_detection", "NO_DYNAMIC_GAIN"),
    ("same_winner", "DYNAMIC_BEATS_BOTH"),
    ("insufficient", "INCONCLUSIVE_INSUFFICIENT_EVALUABLE_ONSETS"),
])
def test_evaluation_requires_same_candidate_and_preserved_detection(monkeypatch, case, expected):
    cal, probe = _trace(150), _trace(150, start_hour=150)
    valid = np.ones(150, dtype=bool)
    valid[:24] = False
    event = np.zeros(150, dtype=bool)
    event[40:45] = True
    truth = SimpleNamespace(field_event=event, field_valid=valid)
    monkeypatch.setattr(control, "_truth", lambda _: (truth, valid, event))
    def replay(raw, model, *, budget, full_weight, policy, static_nodes=None):
        return SimpleNamespace(field_scores=np.zeros(150), policy=policy)
    monkeypatch.setattr(control, "continuous_replay", replay)
    monkeypatch.setattr(control, "_paired_ci", lambda *args, **kwargs: {"status": "fixture"})
    counts = {
        "public_periodic": (1, 4), "fit_static": (3, 2),
        "variance": (1, 3), "threshold_brier": (2, 2),
    }
    if case in ("lost_detection", "same_winner", "insufficient"):
        counts["variance"] = (1, 1)
    def row(trace, truth, valid, event, run, threshold, offset):
        fn, fp = counts[run.policy]
        onsets = 1 if case == "insufficient" else 2
        detected = 1 if case == "lost_detection" and run.policy == "variance" else onsets
        return {"fn": fn, "fp": fp, "evaluable_onsets": onsets,
                "evaluable_detected_within6h": detected, "threshold": threshold}
    monkeypatch.setattr(control, "_row", row)
    result = control.evaluate_continuous(cal, probe, _model(), budget=1, full_weight=.5,
                                         selection={"selected_subset": [0], "node_ids": ["a", "b", "c"]})
    assert result["decision"] == expected
