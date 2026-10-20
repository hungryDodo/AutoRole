import json
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

import autorole.data.epa_aqs_pm25_action_value as action_value
from autorole.data.epa_aqs_pm25_action_value import (
    InsufficientChronologicalSupport, _counts, chronological_blocks, decision_grid,
    fit_chronological_control, paid_features,
    propose_actions, rollout_branch, sample_action_values,
)
from autorole.data.epa_aqs_pm25_paid_history import PaidView, _readonly
from autorole.data.epa_aqs_pm25_partial_history import _schedule_window
from autorole.data.epa_aqs_pm25_prequential import mix_replay, replay_pair
from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel


def _model(nodes=3, rho=.4):
    covariance = np.eye(nodes) * 4
    covariance += .5 * (np.ones((nodes, nodes)) - np.eye(nodes))
    return GaussianWindowModel(np.arange(nodes, dtype=float) + 10., covariance, rho, 24)


def _view(nodes=3, *, last=23):
    hours = np.arange(last - 23, last + 1)
    values = np.full((24, nodes), np.nan)
    attempted = np.zeros((24, nodes), dtype=bool)
    values[-2, 0] = 12.
    attempted[-2, 0] = True
    return PaidView(_readonly(hours), _readonly(values), _readonly(attempted), 1, 1)


@dataclass(frozen=True)
class _Trace:
    timestamps_gmt: tuple[datetime, ...]
    values: np.ndarray
    observed: np.ndarray
    qualifiers: np.ndarray

    @property
    def node_ids(self):
        return tuple(f"synthetic-{index}" for index in range(self.values.shape[1]))


def _trace(hours=800):
    start = datetime(2021, 1, 1, tzinfo=timezone.utc)
    values = np.arange(hours * 3., dtype=float).reshape(hours, 3)
    return _Trace(tuple(start + timedelta(hours=index) for index in range(hours)),
                  _readonly(values), _readonly(np.ones_like(values, dtype=bool)),
                  _readonly(np.full(values.shape, "", dtype="<U1")))


def test_decision_grid_is_bounded_floorlinspace_and_distinct():
    grid = decision_grid(1200)
    assert grid[0] == 24 and grid[-1] == 1176
    assert len(grid) == len(set(grid)) == 48
    assert np.all(np.diff(grid) >= 24)
    assert np.array_equal(decision_grid(108, count=3), [24, 54, 84])
    with pytest.raises(ValueError):
        decision_grid(100)
    with pytest.raises(ValueError):
        decision_grid(100, count=True)


def test_features_and_proposals_are_paid_only_and_predecision():
    view = _view()
    features = paid_features(view)
    assert features["decision_hour"] == 24
    assert features["nodes"][0] == {
        "paid_count": 1, "last_success_age": 2, "last_value": 12.,
        "paid_mean": 12., "has_value": True,
    }
    assert features["nodes"][1]["last_success_age"] == 25
    first = propose_actions(_model(), view, budget=1)
    changed = PaidView(view.hours, _readonly(view.values), _readonly(view.attempted),
                       view.total_attempts, view.total_successes)
    second = propose_actions(_model(), changed, budget=1)
    # An independently copied legal paid view has exactly the same action.
    assert first == second
    assert first["public_periodic"] == (0,)
    assert tuple(first) == ("public_periodic", "variance", "threshold_brier")


def test_branch_charges_failed_attempts_and_first_action_expires_at_25th_step():
    model, view = _model(), _view()
    raw = np.full((25, 3), np.nan)
    raw[0, 2] = 100.
    run = rollout_branch(raw, model, view, selected=(2,), budget=1, full_weight=.5)
    assert run["attempted"].sum() == 25
    assert run["acquired"][0, 2] == 100.
    assert run["final_view"].total_attempts == view.total_attempts + 25
    assert run["final_view"].total_successes == view.total_successes + 1
    # The first action is no longer conditioned on by the decision at step 24.
    with_first = run["means"][24]
    raw[0, 2] = np.nan
    without_first = rollout_branch(raw, model, view, selected=(2,), budget=1, full_weight=.5)["means"][24]
    np.testing.assert_allclose(with_first, without_first)


def test_periodic_baseline_matches_production_pair_and_mixture_exactly():
    raw = np.sin(np.arange(360., dtype=float).reshape(120, 3) / 7.) * 12 - 3
    raw[4, 1] = raw[51, 0] = raw[65, 2] = np.nan
    model, t, alpha = _model(rho=.7), 48, .37
    view = _schedule_window(raw, t - 1, budget=1, stride=1)
    action = propose_actions(model, view, budget=1)["public_periodic"]
    actual = rollout_branch(raw[t:t + 24], model, view, selected=action, budget=1,
                            full_weight=alpha)
    expected = mix_replay(replay_pair(raw, model, budget=1), alpha)
    np.testing.assert_allclose(actual["means"], expected.means[t:t + 24], rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual["scores"], expected.field_scores[t:t + 24], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(actual["attempted"], expected.attempted[t:t + 24])
    np.testing.assert_equal(actual["acquired"], expected.acquired[t:t + 24])


def test_canonical_duplicate_actions_have_identical_branch_and_future_schedule():
    model, view = _model(), _view(last=24)
    proposals = propose_actions(model, view, budget=2)
    # The public wrap order is preserved when another policy chooses that set.
    assert proposals["public_periodic"] == (2, 0)
    raw = np.arange(75., dtype=float).reshape(25, 3)
    first = rollout_branch(raw[:24], model, view, selected=(0, 2), budget=2, full_weight=.5)
    second = rollout_branch(raw[:24], model, view, selected=(2, 0), budget=2, full_weight=.5)
    np.testing.assert_array_equal(first["means"], second["means"])
    np.testing.assert_array_equal(first["attempted"], second["attempted"])
    assert first["attempted"].sum() == second["attempted"].sum() == 48


def test_hidden_current_future_values_cannot_change_proposals_or_paid_features():
    model, view = _model(), _view()
    original = (propose_actions(model, view, budget=1), paid_features(view))
    # These actor-facing functions accept no raw tape or evaluator labels.
    assert (propose_actions(model, view, budget=1), paid_features(view)) == original


@pytest.mark.parametrize("hold_hours", [1, 24])
def test_sampling_entry_keeps_current_future_values_and_availability_out_of_proposals(monkeypatch, hold_hours):
    raw = np.arange(288., dtype=float).reshape(96, 3) / 10
    hidden = raw.copy()
    hidden[24:] = -1000.
    hidden[24:, 1:] = np.nan
    monkeypatch.setattr(action_value, "rolling_truth", lambda trace: SimpleNamespace(
        field_event=np.zeros(96, dtype=bool), field_valid=np.ones(96, dtype=bool)))
    def sample(values):
        return sample_action_values(SimpleNamespace(values=values), _model(), budget=1,
                                    full_weight=.5, threshold=12., count=1, hold_hours=hold_hours)
    original, poisoned = sample(raw), sample(hidden)
    assert original["decision_hours"] == poisoned["decision_hours"] == [24]
    assert original["actions"] == poisoned["actions"]
    assert original["features"] == poisoned["features"]
    assert original["arms"]["public_periodic"]["scores"] != poisoned["arms"]["public_periodic"]["scores"]


@pytest.mark.parametrize("hold_hours", [1, 24])
def test_current_selected_measurement_affects_steps_0_to_23_but_not_24(hold_hours):
    model, view = _model(rho=.9), _view()
    raw = np.full((25, 3), np.nan)
    raw[0, 0] = 20.
    changed = raw.copy()
    changed[0, 0] = 120.
    left = rollout_branch(raw, model, view, selected=(0,), budget=1, full_weight=1., hold_hours=hold_hours)
    right = rollout_branch(changed, model, view, selected=(0,), budget=1, full_weight=1., hold_hours=hold_hours)
    assert left["scores"][0] != right["scores"][0]
    assert left["scores"][23] != right["scores"][23]
    assert left["scores"][24] == right["scores"][24]


def test_counts_exclude_invalid_truth_and_keep_signed_fn_fp_arithmetic():
    event = np.array([True, True, False, False])
    valid = np.array([True, False, True, False])
    alarm = np.array([False, True, True, True])
    assert _counts(event, valid, alarm) == (1, 1, 1, 1)


def test_paid_features_rejects_hidden_unpaid_values_and_bad_paid_view_shapes():
    view = _view()
    bad_values = view.values.copy()
    bad_values[0, 1] = 4.
    bad = PaidView(view.hours, _readonly(bad_values), view.attempted, 1, 1)
    with pytest.raises(ValueError):
        paid_features(bad)
    bad_hours = PaidView(_readonly(np.arange(24) * 2), view.values, view.attempted, 1, 1)
    with pytest.raises(ValueError):
        paid_features(bad_hours)


def test_branch_validates_inputs_and_keeps_source_and_view_unchanged():
    model, view = _model(), _view()
    raw = np.arange(72., dtype=float).reshape(24, 3)
    source, old_values = raw.copy(), view.values.copy()
    rollout_branch(raw, model, view, selected=(0,), budget=1, full_weight=1.)
    np.testing.assert_array_equal(raw, source)
    np.testing.assert_equal(view.values, old_values)
    for bad in (np.ones((24, 2)), np.full((24, 3), np.inf)):
        with pytest.raises(ValueError):
            rollout_branch(bad, model, view, selected=(0,), budget=1, full_weight=1.)
    for bad in (-.1, 1.1, np.nan):
        with pytest.raises(ValueError):
            rollout_branch(raw, model, view, selected=(0,), budget=1, full_weight=bad)
    with pytest.raises(ValueError):
        rollout_branch(raw, model, view, selected=(0, 0), budget=2, full_weight=.5)
    with pytest.raises(ValueError):
        rollout_branch(raw.astype(complex), model, view, selected=(0,), budget=1, full_weight=.5)
    with pytest.raises(ValueError):
        rollout_branch(raw, model, view, selected=(0,), budget=True, full_weight=.5)


def test_sample_keeps_three_arms_and_counts_pareto_per_decision(monkeypatch):
    raw = np.arange(288., dtype=float).reshape(96, 3) / 10
    raw[24:48] = np.nan
    event = np.zeros(96, dtype=bool)
    valid = np.ones(96, dtype=bool)
    event[[25, 73]] = True
    monkeypatch.setattr(action_value, "rolling_truth",
                        lambda trace: SimpleNamespace(field_event=event, field_valid=valid))
    result = sample_action_values(SimpleNamespace(values=raw), _model(), budget=1,
                                  full_weight=.5, threshold=12., count=2)
    assert result["decision_hours"] == [24, 72]
    assert len(result["features"]) == len(result["actions"]) == 2
    assert set(result["arms"]) == {"public_periodic", "variance", "threshold_brier"}
    for row in result["arms"].values():
        assert row["future_attempt_counts"] == [24, 24]
        assert row["summary"]["pareto_wins"] == sum(row["pareto_win"])
        assert len(row["delta_fn"]) == len(row["delta_fp"]) == 2
        assert row["success_counts"][0] == 0
        acquired, attempted = np.asarray(row["acquired"][0], dtype=object), np.asarray(row["attempted"][0])
        assert acquired[attempted].tolist().count(None) == int(attempted.sum())
        assert acquired[~attempted].tolist().count(None) == int((~attempted).sum())
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_d1_explicit_hold_is_identical_and_d24_holds_only_frozen_actions(monkeypatch):
    raw = np.arange(288., dtype=float).reshape(96, 3) / 10
    event = np.zeros(96, dtype=bool)
    valid = np.ones(96, dtype=bool)
    monkeypatch.setattr(action_value, "rolling_truth",
                        lambda trace: SimpleNamespace(field_event=event, field_valid=valid))
    trace = SimpleNamespace(values=raw)
    d1 = sample_action_values(trace, _model(), budget=1, full_weight=.5, threshold=12., count=2)
    assert d1 == sample_action_values(trace, _model(), budget=1, full_weight=.5, threshold=12.,
                                      count=2, hold_hours=1)
    dwell = sample_action_values(trace, _model(), budget=1, full_weight=.5, threshold=12.,
                                 count=2, hold_hours=24)
    assert set(dwell["arms"]) == {"public_periodic", "variance", "threshold_brier",
                                  "compiled_periodic_hold"}
    assert dwell["hold_hours"] == 24
    for cut, actions in enumerate(dwell["actions"]):
        assert actions["compiled_periodic_hold"] == actions["public_periodic"]
        for name in ("variance", "threshold_brier", "compiled_periodic_hold"):
            attempted = np.asarray(dwell["arms"][name]["attempted"][cut])
            assert np.array_equal(attempted, np.repeat(attempted[:1], 24, axis=0))
            assert int(attempted.sum()) == 24
        public = np.asarray(dwell["arms"]["public_periodic"]["attempted"][cut])
        assert not np.array_equal(public, np.repeat(public[:1], 24, axis=0))
        assert dwell["valid"][cut] == valid[dwell["decision_hours"][cut]:dwell["decision_hours"][cut] + 24].tolist()
        assert dwell["event"][cut] == event[dwell["decision_hours"][cut]:dwell["decision_hours"][cut] + 24].tolist()
    for row in dwell["arms"].values():
        assert len(row["delta_fn_vs_compiled"]) == len(row["delta_fp_vs_compiled"]) == 2
        assert len(row["pareto_win_vs_compiled"]) == len(row["pareto_win_both_controls"]) == 2
        assert row["summary"]["pareto_wins_both_controls"] == sum(row["pareto_win_both_controls"])


@pytest.mark.parametrize("hold_hours", [0, 25, True, 1.5])
def test_dwell_hold_hours_are_bounded_in_core(hold_hours):
    with pytest.raises(ValueError):
        rollout_branch(np.ones((24, 3)), _model(), _view(), selected=(0,), budget=1,
                       full_weight=.5, hold_hours=hold_hours)
    with pytest.raises(ValueError):
        sample_action_values(SimpleNamespace(values=np.ones((96, 3))), _model(), budget=1,
                             full_weight=.5, threshold=1., count=1, hold_hours=hold_hours)


def test_dwell_reward_requires_strict_pareto_against_both_controls(monkeypatch):
    raw = np.ones((96, 3))
    monkeypatch.setattr(action_value, "rolling_truth", lambda trace: SimpleNamespace(
        field_event=np.zeros(96, dtype=bool), field_valid=np.ones(96, dtype=bool)))
    monkeypatch.setattr(action_value, "propose_actions", lambda *_args, **_kwargs: {
        "public_periodic": (0,), "variance": (1,), "threshold_brier": (2,)})
    compiled_score, dynamic_score = [0.], [0.]
    def branch(future, model, view, *, selected, budget, full_weight, hold_hours):
        score = 1. if hold_hours == 1 else (compiled_score[0] if selected == (0,) else dynamic_score[0])
        attempted = np.zeros((24, 3), dtype=bool)
        attempted[:, selected[0]] = True
        return {"scores": np.full(24, score), "means": np.zeros((24, 3)),
                "attempted": attempted, "acquired": np.where(attempted, 1., np.nan)}
    monkeypatch.setattr(action_value, "rollout_branch", branch)
    def sampled(compiled, dynamic):
        compiled_score[0], dynamic_score[0] = compiled, dynamic
        return sample_action_values(SimpleNamespace(values=raw), _model(), budget=1,
                                    full_weight=.5, threshold=0., count=1, hold_hours=24)
    absorbed = sampled(-1., -1.)
    assert absorbed["arms"]["variance"]["pareto_win"] == [True]
    assert absorbed["arms"]["variance"]["pareto_win_vs_compiled"] == [False]
    assert absorbed["arms"]["variance"]["pareto_win_both_controls"] == [False]
    strict = sampled(1., -1.)
    assert strict["arms"]["variance"]["pareto_win_both_controls"] == [True]
    assert strict["arms"]["variance"]["summary"]["pareto_wins_both_controls"] == 1


def test_exact_dwell_ceiling_prunes_zero_control_and_enumerates_all_subsets(monkeypatch):
    raw = np.ones((96, 3))
    raw[72:96, 1] = np.nan
    trace = SimpleNamespace(values=raw)
    monkeypatch.setattr(action_value, "rolling_truth", lambda _: SimpleNamespace(
        field_event=np.zeros(96, dtype=bool), field_valid=np.ones(96, dtype=bool)))
    monkeypatch.setattr(action_value, "propose_actions", lambda *_args, **_kwargs: {
        "public_periodic": (0,), "variance": (1,), "threshold_brier": (2,)})
    def branch(future, model, view, *, selected, budget, full_weight, hold_hours):
        t = int(view.hours[-1]) + 1
        attempted = np.zeros((24, 3), dtype=bool)
        for step in range(24):
            node = selected[0] if step < hold_hours else (t + step) % 3
            attempted[step, node] = True
        acquired = np.where(attempted, future, np.nan)
        # First cut has a zero-error public control; at the second, nodes 1/2 beat both controls.
        score = -1. if t == 24 and hold_hours == 1 else (1. if selected == (0,) else -1.)
        return {"scores": np.full(24, score), "means": np.zeros((24, 3)),
                "attempted": attempted, "acquired": acquired}
    monkeypatch.setattr(action_value, "rollout_branch", branch)
    reference = sample_action_values(trace, _model(), budget=1, full_weight=.5, threshold=0.,
                                     count=2, hold_hours=24)
    reference["reference_parameters"] = {"model": action_value._json_model(_model()),
                                         "full_weight": .5, "threshold": 0.}
    result = action_value.exact_dwell_ceiling(trace, _model(), budget=1, full_weight=.5,
                                              threshold=0., count=2, reference=reference)
    first, second = result["windows"]
    assert first["status"] == "pruned" and first["zero_error_controls"] == ["public_periodic"]
    assert "subsets" not in first and "fn" not in first
    assert second["status"] == "enumerated" and second["expected_subsets"] == 3
    assert [row["subset"] for row in second["subsets"]] == [[0], [1], [2]]
    assert [(row["fn"], row["fp"], row["win_both_controls"]) for row in second["subsets"]] == [
        (0, 24, False), (0, 0, True), (0, 0, True)]
    assert second["subsets"][1]["attempts"] == 24 and second["subsets"][1]["successes"] == 0
    assert result["unique_improving_windows"] == result["enumerated_windows"] == result["pruned_windows"] == 1
    assert result["hindsight_oracle_only"] and not result["training_target"]
    assert not result["full_fixed_subset_frontier"] and not result["causal_policy_or_validation"]
    assert len(second["best_frontier"]) == 2
    import copy
    for mutate in (lambda ref: ref["event"][0].__setitem__(0, True),
                   lambda ref: ref["arms"]["public_periodic"]["scores"][0].__setitem__(0, 99.),
                   lambda ref: ref["arms"]["variance"]["attempted"][1][0].__setitem__(1, False)):
        corrupt = copy.deepcopy(reference)
        mutate(corrupt)
        with pytest.raises(ValueError, match="reference"):
            action_value.exact_dwell_ceiling(trace, _model(), budget=1, full_weight=.5,
                                             threshold=0., count=2, reference=corrupt)
    with pytest.raises(ValueError, match="source-free"):
        action_value.exact_dwell_ceiling(trace, _model(), budget=1, full_weight=.5,
                                         threshold=0., count=2, reference=reference, force_enumeration=True)


def test_exact_ceiling_requires_same_subset_to_beat_each_control(monkeypatch):
    raw = np.ones((96, 3))
    trace = SimpleNamespace(values=raw)
    events = np.zeros(96, dtype=bool)
    events[24:36] = True
    monkeypatch.setattr(action_value, "rolling_truth", lambda _: SimpleNamespace(
        field_event=events, field_valid=np.ones(96, dtype=bool)))
    monkeypatch.setattr(action_value, "propose_actions", lambda *_args, **_kwargs: {
        "public_periodic": (0,), "variance": (1,), "threshold_brier": (2,)})
    def branch(future, model, view, *, selected, budget, full_weight, hold_hours):
        fn, fp = ((4, 4) if hold_hours == 1 else
                  {(0,): (2, 6), (1,): (3, 3), (2,): (2, 5)}[selected])
        alarm = np.zeros(24, dtype=bool)
        alarm[fn:12] = True
        alarm[12:12 + fp] = True
        attempted = np.zeros((24, 3), dtype=bool)
        attempted[:, selected[0]] = True
        return {"scores": np.where(alarm, 1., -1.), "means": np.zeros((24, 3)),
                "attempted": attempted, "acquired": np.where(attempted, future, np.nan)}
    monkeypatch.setattr(action_value, "rollout_branch", branch)
    reference = sample_action_values(trace, _model(), budget=1, full_weight=.5, threshold=0.,
                                     count=1, hold_hours=24)
    reference["reference_parameters"] = {"model": action_value._json_model(_model()),
                                         "full_weight": .5, "threshold": 0.}
    result = action_value.exact_dwell_ceiling(trace, _model(), budget=1, full_weight=.5,
                                              threshold=0., count=1, reference=reference)
    rows = result["windows"][0]["subsets"]
    assert rows[1]["win_vs_public"] and not rows[1]["win_vs_compiled"]
    assert rows[2]["win_vs_compiled"] and not rows[2]["win_vs_public"]
    assert result["unique_improving_windows"] == 0


def test_exact_ceiling_parameter_binding_and_real_four_window_enumeration():
    from autorole.data.epa_aqs_pm25_partial_history import rolling_truth

    source = _trace(120)
    hours = np.arange(120, dtype=float)
    values = 15. + 3. * np.sin(hours[:, None] / 9. + np.arange(3))
    values[::7, 0] = np.nan
    values[::11, 1] = np.nan
    trace = SimpleNamespace(timestamps_gmt=source.timestamps_gmt, values=values,
        observed=np.isfinite(values), qualifiers=np.full(values.shape, "", dtype="<U1"),
        node_ids=source.node_ids, audit={"source_free": True})
    model = _model()
    reference = sample_action_values(trace, model, budget=1, full_weight=.5, threshold=15.,
                                     count=4, hold_hours=24)
    reference["reference_parameters"] = {"model": action_value._json_model(model),
                                         "full_weight": .5, "threshold": 15.}
    kwargs = dict(budget=1, full_weight=.5, threshold=15., reference=reference, count=4)
    forced = action_value.exact_dwell_ceiling(trace, model, force_enumeration=True, **kwargs)
    ordinary = action_value.exact_dwell_ceiling(trace, model, **kwargs)
    assert forced["enumerated_windows"] == 4 and forced["subsets_per_enumerated_window"] == 3
    assert forced["unique_improving_windows"] == ordinary["unique_improving_windows"]
    truth = rolling_truth(trace)
    for window in forced["windows"]:
        t = window["decision_hour"]
        view = _schedule_window(values, t - 1, budget=1, stride=1)
        assert [row["subset"] for row in window["subsets"]] == [[0], [1], [2]]
        for row in window["subsets"]:
            branch = rollout_branch(values[t:t + 24], model, view, selected=tuple(row["subset"]),
                                    budget=1, full_weight=.5, hold_hours=24)
            fn, fp, _, _ = _counts(truth.field_event[t:t + 24], truth.field_valid[t:t + 24],
                                    np.asarray(branch["scores"]) >= 15.)
            assert (row["fn"], row["fp"]) == (fn, fp)
            assert row["attempts"] == 24
            assert row["successes"] == int(np.isfinite(branch["acquired"]).sum())
    assert any(row["successes"] < row["attempts"] for window in forced["windows"]
               for row in window["subsets"])

    # The tiny threshold change leaves every sampled arm alarm unchanged.
    shifted = np.nextafter(15., np.inf)
    assert all(np.array_equal(np.asarray(arm["scores"]) >= 15.,
                              np.asarray(arm["scores"]) >= shifted)
               for arm in reference["arms"].values())
    covariance = model.spatial_covariance.copy()
    covariance[0, 0] += .01
    for changed_model, alpha, threshold in (
        (model, .5, shifted), (model, .51, 15.),
        (replace(model, spatial_covariance=covariance), .5, 15.),
        (replace(model, rho=.41), .5, 15.),
        (replace(model, nugget_fraction=2e-6), .5, 15.),
    ):
        with pytest.raises(ValueError, match="parameter binding"):
            action_value.exact_dwell_ceiling(trace, changed_model, budget=1, full_weight=alpha,
                threshold=threshold, reference=reference, count=4)
    del reference["reference_parameters"]
    with pytest.raises(ValueError, match="parameter binding"):
        action_value.exact_dwell_ceiling(trace, model, **kwargs)


def test_fixed_control_probe_real_cached_subset_parity_and_corruption():
    import copy
    from autorole.data.epa_aqs_pm25_partial_history import rolling_truth

    source = _trace(120)
    values = np.full((120, 3), 10.)
    values[:48, 0] = 100.
    values[48:96] = 25.
    values[::7, 0] = np.nan
    trace = SimpleNamespace(timestamps_gmt=source.timestamps_gmt, values=values,
        observed=np.isfinite(values), qualifiers=np.full(values.shape, "", dtype="<U1"),
        node_ids=source.node_ids, audit={"source_free": True})
    model = GaussianWindowModel(np.full(3, 14.), 32 * (.8 * np.ones((3, 3)) + .2 * np.eye(3)), .4)
    reference = sample_action_values(trace, model, budget=1, full_weight=.5, threshold=-100.,
                                     count=4, hold_hours=24)
    positive = np.asarray(reference["event"]) & np.asarray(reference["valid"])
    threshold = float(np.asarray(reference["arms"]["public_periodic"]["scores"])[positive].min())
    reference = sample_action_values(trace, model, budget=1, full_weight=.5, threshold=threshold,
                                     count=4, hold_hours=24)
    reference["reference_parameters"] = {"model": action_value._json_model(model),
                                         "full_weight": .5, "threshold": threshold}
    kwargs = dict(budget=1, full_weight=.5, threshold=threshold, reference=reference, count=4)
    ceiling = action_value.exact_dwell_ceiling(trace, model, **kwargs)
    assert ceiling["pruned_windows"] >= 1
    result = action_value.exact_fixed_control_probe(trace, model, ceiling=ceiling, **kwargs)
    assert result["candidate_count"] == 2  # Real, not mocked, additional survivor rollouts.
    truth = rolling_truth(trace)
    for record in result["subsets"]:
        expected = []
        for t in reference["decision_hours"]:
            view = _schedule_window(values, t - 1, budget=1, stride=1)
            branch = rollout_branch(values[t:t + 24], model, view, selected=tuple(record["subset"]),
                                    budget=1, full_weight=.5, hold_hours=24)
            fn, fp, _, _ = _counts(truth.field_event[t:t + 24], truth.field_valid[t:t + 24],
                                    np.asarray(branch["scores"]) >= threshold)
            expected.append((fn, fp))
        if record["status"] == "complete":
            assert (record["fn"], record["fp"]) == tuple(map(sum, zip(*expected)))
            assert all(row["attempts"] == 24 for row in record["windows"])
        else:
            assert (sum(fn for fn, _ in expected) > 0 or
                    sum(fp for _, fp in expected) >= result["controls"]["public_periodic"]["fp"])
    broken = copy.deepcopy(ceiling)
    enumerated = next(w for w in broken["windows"] if w["status"] == "enumerated")
    enumerated["subsets"][0]["subset"] = [2]
    with pytest.raises(ValueError, match="canonical"):
        action_value.exact_fixed_control_probe(trace, model, ceiling=broken, **kwargs)
    broken = copy.deepcopy(ceiling)
    enumerated = next(w for w in broken["windows"] if w["status"] == "enumerated")
    enumerated["subsets"][0]["attempts"] = 23
    with pytest.raises(ValueError, match="counts"):
        action_value.exact_fixed_control_probe(trace, model, ceiling=broken, **kwargs)


def test_fixed_control_probe_candidate_cap_before_extra_rollouts(monkeypatch):
    raw = np.ones((120, 3))
    raw[48:72, 1] = np.nan
    trace = SimpleNamespace(values=raw)
    monkeypatch.setattr(action_value, "rolling_truth", lambda _: SimpleNamespace(
        field_event=np.zeros(120, dtype=bool), field_valid=np.ones(120, dtype=bool)))
    monkeypatch.setattr(action_value, "propose_actions", lambda *_args, **_kwargs: {
        "public_periodic": (0,), "variance": (1,), "threshold_brier": (2,)})
    def branch(future, model, view, *, selected, budget, full_weight, hold_hours):
        t = int(view.hours[-1]) + 1
        attempted = np.zeros((24, 3), dtype=bool)
        attempted[:, selected[0]] = True
        scores = np.full(24, 1. if t == 24 and (hold_hours == 1 or selected == (0,)) else -1.)
        return {"scores": scores, "means": np.zeros((24, 3)), "attempted": attempted,
                "acquired": np.where(attempted, future, np.nan)}
    monkeypatch.setattr(action_value, "rollout_branch", branch)
    reference = sample_action_values(trace, _model(), budget=1, full_weight=.5, threshold=0.,
                                     count=4, hold_hours=24)
    reference["reference_parameters"] = {"model": action_value._json_model(_model()),
                                         "full_weight": .5, "threshold": 0.}
    kwargs = dict(budget=1, full_weight=.5, threshold=0., reference=reference, count=4)
    ceiling = action_value.exact_dwell_ceiling(trace, _model(), **kwargs)
    with pytest.raises(ValueError, match="candidate cap"):
        action_value.exact_fixed_control_probe(trace, _model(), ceiling=ceiling, max_candidates=1, **kwargs)
    result = action_value.exact_fixed_control_probe(trace, _model(), ceiling=ceiling, **kwargs)
    assert result["candidate_count"] == 2 and result["any_constant_subset_dominates_public"]
    assert any(row["successes"] < row["attempts"] for subset in result["subsets"]
               if subset["status"] == "complete" for row in subset["windows"])


def test_chronological_blocks_use_fixed_floor_cuts_and_reject_timestamp_gaps():
    fit, calibration, probe, cuts = chronological_blocks(_trace(101))
    assert cuts == (0, 50, 75, 101)
    assert [len(part.timestamps_gmt) for part in (fit, calibration, probe)] == [50, 25, 26]
    assert not fit.values.flags.writeable and fit.timestamps_gmt[0] < calibration.timestamps_gmt[0]
    broken = _trace(100)
    stamps = list(broken.timestamps_gmt)
    stamps[51] += timedelta(hours=1)
    with pytest.raises(ValueError):
        chronological_blocks(replace(broken, timestamps_gmt=tuple(stamps)))


def test_chronological_control_never_learns_from_probe_and_only_calibration_moves_threshold(monkeypatch):
    def labels(trace):
        length, nodes = trace.values.shape
        event = np.zeros(length, dtype=bool)
        event[30:32] = True
        return SimpleNamespace(severity=np.ones((length, nodes)), node_valid=np.ones((length, nodes), dtype=bool),
                               field_event=event, field_valid=np.ones(length, dtype=bool))
    fits, replays = [], []
    def fitted(values):
        fits.append(values.copy())
        np.testing.assert_array_equal(values, _trace().values[:400])
        return _model()
    def replayed(values, model, budget):
        replays.append(values.copy())
        return values
    monkeypatch.setattr(action_value, "fit_window_model", fitted)
    monkeypatch.setattr(action_value, "replay_pair", replayed)
    monkeypatch.setattr(action_value, "fit_static_weight", lambda pair, target, valid: .25)
    monkeypatch.setattr(action_value, "mix_replay", lambda pair, alpha: SimpleNamespace(field_scores=pair[:, 0]))
    monkeypatch.setattr(action_value, "rolling_truth", labels)
    plan, _ = fit_chronological_control(_trace(), budget=1)
    poisoned_probe = _trace()
    values = poisoned_probe.values.copy()
    values[600:] = np.nan
    same, _ = fit_chronological_control(replace(poisoned_probe, values=_readonly(values)), budget=1)
    assert same == plan and plan["raw_cut_indices"] == [0, 400, 600, 800]
    changed_calibration = _trace()
    values = changed_calibration.values.copy()
    values[400:600] += 1000
    changed, _ = fit_chronological_control(replace(changed_calibration, values=_readonly(values)), budget=1)
    assert changed["model"] == plan["model"] and changed["full_weight"] == plan["full_weight"]
    assert changed["threshold"] != plan["threshold"]
    assert len(fits) == 3 and [len(values) for values in replays] == [400, 200] * 3
    assert all(np.isfinite(values).all() for values in replays)


@pytest.mark.parametrize("budget", [2, 4])
def test_real_chronological_composition_and_poisoned_probe_match_independent_pipeline(budget):
    from autorole.data.epa_aqs_pm25_partial_history import fit_alarm_threshold, rolling_truth
    from autorole.data.epa_aqs_pm25_prequential import fit_static_weight
    from autorole.data.epa_aqs_pm25_window_gaussian import fit_window_model
    trace = _trace(1200)
    time = np.arange(1200)[:, None]
    values = 14. + 8. * np.sin((time - np.arange(5)) * 2. * np.pi / 72.)
    values[::59, 2] = np.nan
    trace = replace(trace, values=_readonly(values), observed=_readonly(np.isfinite(values)),
                    qualifiers=_readonly(np.full(values.shape, "", dtype="<U1")))
    plan, probe = fit_chronological_control(trace, budget=budget)
    fit, calibration, expected_probe, cuts = chronological_blocks(trace)
    model = fit_window_model(fit.values)
    truth = rolling_truth(fit)
    valid = truth.node_valid.copy()
    valid[:24] = False
    alpha = fit_static_weight(replay_pair(fit.values, model, budget=budget), truth.severity * 15., valid)
    truth = rolling_truth(calibration)
    valid = truth.field_valid.copy()
    valid[:24] = False
    run = mix_replay(replay_pair(calibration.values, model, budget=budget), alpha)
    threshold = fit_alarm_threshold(run.field_scores, truth.field_event, valid, score_kind="ranking")
    np.testing.assert_array_equal(plan["model"]["mean"], model.mean)
    np.testing.assert_array_equal(plan["model"]["spatial_covariance"], model.spatial_covariance)
    assert plan["model"]["rho"] == model.rho
    assert plan["full_weight"] == alpha and plan["threshold"] == threshold
    assert plan["raw_cut_indices"] == list(cuts) == [0, 600, 900, 1200]
    assert plan["valid_class_support"]["calibration_positive_hours"] == int(np.sum(valid & truth.field_event))
    assert plan["valid_class_support"]["calibration_negative_hours"] == int(np.sum(valid & ~truth.field_event))
    assert plan["valid_class_support"]["calibration_false_alarm_hours"] == int(np.sum(
        valid & ~truth.field_event & (run.field_scores >= threshold)))
    assert plan["valid_class_support"]["calibration_false_alarm_hours"] <= int(np.sum(valid & ~truth.field_event)) // 100
    np.testing.assert_equal(probe.values, expected_probe.values)
    poisoned = values.copy()
    poisoned[900:] = np.nan
    same, _ = fit_chronological_control(replace(trace, values=_readonly(poisoned),
                                      observed=_readonly(np.isfinite(poisoned))), budget=budget)
    assert same == plan
    # Differential replay at the very first fully paid cold-probe decision.
    view = _schedule_window(probe.values, 23, budget=budget, stride=budget)
    action = propose_actions(model, view, budget=budget)["public_periodic"]
    branch = rollout_branch(probe.values[24:48], model, view, selected=action,
                            budget=budget, full_weight=alpha)
    expected = mix_replay(replay_pair(probe.values[:48], model, budget=budget), alpha)
    np.testing.assert_allclose(branch["means"], expected.means[24:48], rtol=0, atol=1e-12)
    np.testing.assert_allclose(branch["scores"], expected.field_scores[24:48], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(branch["attempted"], expected.attempted[24:48])
    np.testing.assert_equal(branch["acquired"], expected.acquired[24:48])


def test_chronological_insufficient_fit_is_typed_but_malformed_values_are_not(monkeypatch):
    trace = _trace()
    values = trace.values.copy()
    values[:400, 0] = np.nan
    with pytest.raises(InsufficientChronologicalSupport) as failure:
        fit_chronological_control(replace(trace, values=_readonly(values)), budget=2)
    assert failure.value.support["fit_observations_per_node"][0] == 0
    values[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite-or-NaN") as failure:
        fit_chronological_control(replace(trace, values=_readonly(values)), budget=2)
    assert not isinstance(failure.value, InsufficientChronologicalSupport)
    monkeypatch.setattr(action_value, "fit_window_model", lambda *_: (_ for _ in ()).throw(ValueError("coding defect")))
    with pytest.raises(ValueError, match="coding defect") as failure:
        fit_chronological_control(trace, budget=2)
    assert not isinstance(failure.value, InsufficientChronologicalSupport)


@pytest.mark.parametrize("failure_kind", ["pair_overlap", "consecutive_pairs"])
def test_chronological_model_support_checks_pair_overlap_and_consecutive_hours(failure_kind):
    trace = _trace()
    values = trace.values.copy()
    if failure_kind == "pair_overlap":
        values[:400, :2] = np.nan
        values[:100, 0] = 10.
        values[200:300, 1] = 11.
    else:
        values[:400:2] = np.nan
    with pytest.raises(InsufficientChronologicalSupport) as failure:
        fit_chronological_control(replace(trace, values=_readonly(values)), budget=2)
    support = failure.value.support
    assert min(support["fit_observations_per_node"]) >= 48
    if failure_kind == "pair_overlap":
        assert support["fit_min_pair_common_hours"] == 0
    else:
        assert min(support["fit_consecutive_pairs_per_node"]) == 0


@pytest.mark.parametrize("positives, negatives", [(1, 175), (77, 99)])
def test_chronological_calibration_class_support_is_not_silently_retuned(monkeypatch, positives, negatives):
    def labels(trace):
        length, nodes = trace.values.shape
        event = np.zeros(length, dtype=bool)
        event[24:24 + positives] = True
        valid = np.zeros(length, dtype=bool)
        valid[24:24 + positives + negatives] = True
        return SimpleNamespace(severity=np.ones((length, nodes)), node_valid=np.ones((length, nodes), dtype=bool),
                               field_event=event, field_valid=valid)
    monkeypatch.setattr(action_value, "fit_window_model", lambda *_: _model())
    monkeypatch.setattr(action_value, "replay_pair", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(action_value, "fit_static_weight", lambda *_: .5)
    monkeypatch.setattr(action_value, "mix_replay", lambda *_: SimpleNamespace(field_scores=np.ones(200)))
    monkeypatch.setattr(action_value, "rolling_truth", labels)
    with pytest.raises(InsufficientChronologicalSupport) as failure:
        fit_chronological_control(_trace(), budget=2)
    assert failure.value.support["calibration_positive_hours"] == positives
    assert failure.value.support["calibration_negative_hours"] == negatives
