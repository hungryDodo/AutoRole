"""Exercise the production replay paths with small in-memory fields."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
import yaml

from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
from autorole.data.epa_aqs_pm25_event_profile import LabelData
from autorole.data import epa_aqs_pm25_tplus2_task_loss_factorial_model as model
from autorole.data.epa_aqs_pm25_tplus2_task_loss_factorial_checks import selector_mechanism_check


def fixture():
    count, nodes = 96, 5
    rng = np.random.default_rng(922)
    values = rng.uniform(0, 1.5, (count, nodes))
    valid = np.ones_like(values, dtype=bool)
    event = (values >= 1).sum(axis=1) >= 2
    arrays = (values, valid, np.ones(count, bool), event, (values >= 1).sum(axis=1))
    for array in arrays:
        array.setflags(write=False)
    label = LabelData(*arrays)
    trace_arrays = (np.column_stack((np.arange(nodes), np.arange(nodes) / 10)),
                    values.copy(), valid.copy(), np.full(values.shape, "", dtype="<U1"))
    for array in trace_arrays:
        array.setflags(write=False)
    start = datetime(2023, 1, 1, tzinfo=timezone.utc)
    trace = EPAAQSFieldTrace("chicago", 2023,
        tuple(start + timedelta(hours=h) for h in range(count)),
        tuple(f"node-{n}" for n in range(nodes)), *trace_arrays, {"held_values_opened": False})
    _, months, weekdays, hours = model.local_clock(trace, 0)
    pairs = model.pairs_for(nodes, (0, 1))
    selectors = {}
    for family, targets in (("sentinel", ("pair_utility", "task_loss")),
                            ("calendar", ("pair_utility", "task_loss")),
                            ("all_node", ("task_loss",))):
        width = model.selector_matrix(label, (0, 1), family, months, weekdays, hours).shape[1] - 1
        coefficients = np.zeros((width, len(pairs)))
        # Designed linear fitted plans test execution separately from fitting.
        if family != "calendar":
            coefficients[2 if family == "all_node" else 0, 0] = 1
        for target in targets:
            selectors[f"{family}__{target}"] = {
                "model": {"mean": np.zeros(width), "scale": np.ones(width),
                          "weights": coefficients.copy(), "intercept": np.array([0., 1., -1.])},
                "input": family, "target": target, "alpha": 1.,
            }
    width = 3 * nodes + 43
    decoder = {"model": {"mean": np.zeros(width), "scale": np.ones(width),
                         "weights": np.r_[np.full(nodes, 0.1), np.zeros(width - nodes)],
                         "intercept": np.asarray(0.)},
               "threshold": 0.5, "fingerprint": "test-decoder"}
    plan = {"sentinels": (0, 1), "pairs": pairs, "static_pair": pairs[0],
            "state_pairs": {0: pairs[0], 1: pairs[1]}, "offset": 0,
            "selector_models": selectors, "decoder_final": decoder, "decoder_train": decoder}
    return trace, label, plan


def test_frozen_matrix_counts_and_boundary():
    path = Path(__file__).resolve().parents[1] / "configs/tasks/epa_aqs_pm25_tplus2_task_loss_factorial.yaml"
    config = yaml.safe_load(path.read_text())
    f = config["factorial"]
    assert (f["expected_rows"], f["expected_total_comparisons"], f["expected_selector_mechanism_checks"]) == (160, 256, 24)
    assert (f["expected_candidate_control_comparisons"], f["expected_diagnostic_comparisons"],
            f["expected_decoder_only_comparisons"]) == (192, 56, 8)
    assert tuple(f["selectors"]) == model.SELECTORS
    assert tuple(f["control_schedules"]) == model.CONTROLS
    assert config["source"]["held_values_opened"] is False
    assert config["boundaries"]["no_2024_or_Detroit_access"] is True
    assert config["task"]["attempted_senses_per_budgeted_arm"] == 35040


@pytest.mark.parametrize("phase", (0, 1))
@pytest.mark.parametrize("schedule", model.SELECTORS + model.CONTROLS + (model.DIAGNOSTIC, model.FUTURE_UTILITY, model.FUTURE_LOSS))
def test_exact_budget_lease_and_decoder_invariance(phase, schedule):
    trace, label, plan = fixture()
    fitted_before = model.fingerprint(plan)
    replay = model.replay_schedule(trace, label, plan, schedule, phase)
    assert np.all(replay["attempted"].sum(axis=1) == 4)
    assert replay["work"]["attempted_senses"] == 4 * 96
    assert replay["work"]["successful_current_samples"] == 4 * 96
    assert np.all(replay["pairs"][:phase + 1] == plan["static_pair"])
    for decision in replay["decision_hours"]:
        np.testing.assert_array_equal(replay["pairs"][decision + 1], replay["pairs"][decision + 2])
    if phase == 0:
        np.testing.assert_array_equal(replay["pairs"][-1], plan["static_pair"])
    left = model.decode_schedule(trace, label, plan, replay, model.DECODERS[0], 0)
    right = model.decode_schedule(trace, label, plan, replay, model.DECODERS[1], 0)
    assert left["action_fingerprint"] == right["action_fingerprint"] == replay["action_fingerprint"]
    assert right["decoder_fingerprint"] == plan["decoder_final"]["fingerprint"]
    assert model.fingerprint(plan) == fitted_before
    assert replay["admission_eligible"] == (schedule not in (model.DIAGNOSTIC, model.FUTURE_UTILITY, model.FUTURE_LOSS))


@pytest.mark.parametrize("phase", (0, 1))
@pytest.mark.parametrize("selector", model.SELECTORS + (model.DIAGNOSTIC,))
def test_production_causal_interventions(phase, selector):
    trace, label, plan = fixture()
    result = selector_mechanism_check(trace, label, plan, selector, phase, 0)
    assert result["pass"]
    assert result["fit_parameters_unchanged"]
    assert result["decoder_mask_invariance"]
    assert result["future_intervention"]["actions_through_decision_unchanged"]
    if selector == model.DIAGNOSTIC:
        assert result["privileged_information_intervention"]["diagnostic_non_sentinel_action_change"]


def test_constant_action_mechanism_fails_without_repeated_annual_replays():
    trace, label, plan = fixture()
    for item in plan["selector_models"].values():
        item["model"]["weights"][:] = 0
    result = selector_mechanism_check(trace, label, plan, model.SELECTORS[0], 0, 0)
    assert not result["pass"]
    assert not result["action_changing_intervention"]


def test_evaluation_history_reencoded_and_no_future_feature_access():
    trace, label, plan = fixture()
    _, m, d, h = model.local_clock(trace, 0)
    base = model.selector_features(label, (0, 1), m, d, h)
    values = label.severity.copy()
    values[40, 0] = 10
    values.setflags(write=False)
    altered = replace(label, severity=values)
    matrix = model.selector_features(altered, (0, 1), m, d, h)
    np.testing.assert_array_equal(matrix[:40], base[:40])
    for index, lag in enumerate(model.LAGS):
        assert matrix[40 + lag, 1 + 4 * index] == 10
    a = model.replay_schedule(trace, label, plan, model.SELECTORS[0], 0)
    b = model.replay_schedule(trace, altered, plan, model.SELECTORS[0], 0)
    np.testing.assert_array_equal(a["pairs"][:41], b["pairs"][:41])
    assert not np.array_equal(a["pairs"], b["pairs"])


def test_pair_utility_clips_before_tie_break_but_loss_does_not():
    fitted = {"mean": np.zeros(1), "scale": np.ones(1),
              "weights": np.zeros((1, 3)), "intercept": np.array([-2., -1., -3.])}
    x = np.array([[1., 0.]])
    assert np.argmax(model.selector_predict({"model": fitted, "target": "pair_utility"}, x)) == 0
    assert np.argmax(model.selector_predict({"model": fitted, "target": "task_loss"}, x)) == 1


def test_selector_alpha_uses_both_full_replay_phases_and_validation_AP(monkeypatch):
    trace, label, plan = fixture()
    months = np.repeat(np.arange(1, 13), 8)
    weekdays, hours = np.arange(96) % 7, np.arange(96) % 24
    matrix = model.selector_features(label, (0, 1), months, weekdays, hours)
    train = np.arange(62)
    target = np.column_stack([model.utility(label.severity[train + 2, :][:, (0, 1) + pair])
                              for pair in plan["pairs"]])
    calls = []
    original = model._schedule
    def record(*args, **kwargs):
        calls.append((len(args[0].field_event), args[3]))
        return original(*args, **kwargs)
    monkeypatch.setattr(model, "_schedule", record)
    result = model._selector_alpha(trace, label, plan, matrix, target, train,
                                   "sentinel", "pair_utility", months, weekdays, hours)
    scores = result["validation_onset_AP"]
    assert len(set(scores.values())) > 1
    assert result["alpha"] == min(model.ALPHAS, key=lambda a: (-scores[str(a)], a))
    assert calls == [(96, phase) for _ in model.ALPHAS for phase in (0, 1)]


def test_missing_or_changed_reuse_identity_rejected():
    original = {"plan_fingerprint": "a", "decoder_fingerprint": "b", "control_fingerprint": "c"}
    assert model.assert_philadelphia_reuse(original, dict(original))
    for key in original:
        for value in (None, "", "different"):
            broken = dict(original, **{key: value})
            with pytest.raises(ValueError):
                model.assert_philadelphia_reuse(broken, broken if value is None else original)
    with pytest.raises(ValueError):
        model.assert_philadelphia_reuse({}, {})


def test_modified_actions_and_invalid_phase_fail_closed():
    trace, label, plan = fixture()
    with pytest.raises(ValueError, match="phase"):
        model.replay_schedule(trace, label, plan, model.CONTROLS[0], 2)
    replay = model.replay_schedule(trace, label, plan, model.CONTROLS[0], 0)
    replay["attempted"][0, 0] = False
    with pytest.raises(ValueError, match="actions"):
        model.decode_schedule(trace, label, plan, replay, model.DECODERS[1], 0)


def test_shared_full_fit_pipeline_short_calendar_and_fit_plan_reuse():
    trace, label, _ = fixture()
    stamps = tuple(datetime(2023, month, 1, hour, tzinfo=timezone.utc)
                   for month in range(1, 13) for hour in range(8))
    trace = replace(trace, timestamps_gmt=stamps)
    # Exact same fitter as the annual entry; only the source-free calendar is short.
    plan = model._fit_plan_core(trace, label, (0, 1), 0)
    assert len(plan["selector_models"]) == 5
    assert len(plan["decoder_train"]["outer_models"]) == 4
    assert len(plan["decoder_final"]["outer_models"]) == 6
    assert plan["decoder_train"]["scored_hours"] == 62
    assert plan["decoder_final"]["scored_hours"] == 94
    for item in plan["selector_models"].values():
        scores = item["validation_onset_AP"]
        assert item["alpha"] == min(model.ALPHAS, key=lambda a: (-scores[str(a)], a))
        assert np.isfinite(item["model"]["weights"]).all()
    assert model.assert_philadelphia_reuse(plan, plan)
    before = model.fingerprint(plan)
    for phase in (0, 1):
        for name in (*model.SELECTORS, *model.CONTROLS, model.DIAGNOSTIC):
            schedule = model.replay_schedule(trace, label, plan, name, phase)
            result = model.decode_schedule(trace, label, plan, schedule, model.DECODERS[1], 0)
            assert np.isfinite(result["score"]).all()
    assert model.fingerprint(plan) == before
    with pytest.raises(ValueError, match="8760"):
        model.fit_factorial_plan(trace, label, (0, 1), 0)
