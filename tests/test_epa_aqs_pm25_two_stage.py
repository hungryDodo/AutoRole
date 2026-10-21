from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
from autorole.data.epa_aqs_pm25_opportunity import FIELD_IDS, load_opportunity_config
from autorole.data.epa_aqs_pm25_opportunity_model import (
    build_action_trace,
    fit_forecast_model,
    fit_static_subsets,
    replay_action_trace,
)
from autorole.data.epa_aqs_pm25_two_stage import (
    PARENT_SELECTORS,
    evaluate_two_stage,
    load_two_stage_config,
)
from autorole.data.epa_aqs_pm25_two_stage_model import (
    SELECTORS,
    build_two_stage_action,
    replay_two_stage_action,
)


def test_shared_opportunity_model_adapter(monkeypatch):
    from autorole.data import (
        epa_aqs_pm25_opportunity as original,
        epa_aqs_pm25_qualifier_sensitivity as qualifier,
        epa_aqs_pm25_two_stage as two,
    )

    assert two._fit_model is qualifier._fit_model is original._model
    seen = []

    def capture(trace, **kwargs):
        seen.append((trace, kwargs))
        return 'model'

    monkeypatch.setattr(original, 'fit_forecast_model', capture)
    cfg = {'model': {
        'ridge': '1.25',
        'measurement_variance_fraction_of_process_diagonal': '0.5',
        'minimum_variance': '0.01',
        'maximum_spectral_radius': '0.9',
    }}
    assert two._fit_model('trace', cfg) == 'model'
    assert seen == [('trace', {
        'ridge': 1.25,
        'measurement_fraction': 0.5,
        'minimum_variance': 0.01,
        'maximum_spectral_radius': 0.9,
    })]
    with pytest.raises(ValueError, match='model must be a mapping'):
        qualifier._fit_model('trace', {'model': []})


def _trace(deployment: str, year: int, *, phase: float = 0.0) -> EPAAQSFieldTrace:
    nodes, hours = 4, 8760
    time = np.arange(hours, dtype=np.float64)
    latent = np.zeros(hours)
    for index in range(1, hours):
        latent[index] = 0.78 * latent[index - 1] + np.sin(index / 7 + phase)
    values = np.column_stack([
        9 + latent + 0.3 * node + (0.25 + 0.05 * node) * np.sin(time / (3 + node))
        for node in range(nodes)
    ])
    observed = np.zeros((hours, nodes), dtype=np.bool_)
    observed[:240] = True
    values[~observed] = np.nan
    qualifiers = np.full((hours, nodes), "", dtype="<U8")
    for index in range(1, 240):
        qualifiers[index, index % nodes] = "IT"
        qualifiers[index, (index + 1) % nodes] = "2"
    coordinates = np.column_stack((
        np.linspace(39.0, 39.3, nodes), np.linspace(-75.3, -75.0, nodes)
    ))
    for array in (values, observed, qualifiers, coordinates):
        array.setflags(write=False)
    timestamps = tuple(
        datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(hours=index)
        for index in range(hours)
    )
    return EPAAQSFieldTrace(
        deployment, year, timestamps,
        tuple(f"{deployment}-{node}" for node in range(nodes)), coordinates,
        values, observed, qualifiers, {"held_values_opened": False},
    )


def _traces():
    return {
        ("philadelphia", 2021): _trace("philadelphia", 2021),
        ("philadelphia", 2022): _trace("philadelphia", 2022, phase=0.2),
        ("philadelphia", 2023): _trace("philadelphia", 2023, phase=0.4),
        ("chicago", 2022): _trace("chicago", 2022, phase=0.1),
        ("chicago", 2023): _trace("chicago", 2023, phase=0.3),
        ("minneapolis", 2022): _trace("minneapolis", 2022, phase=0.15),
        ("minneapolis", 2023): _trace("minneapolis", 2023, phase=0.35),
    }


def _fit(trace: EPAAQSFieldTrace):
    return fit_forecast_model(
        trace, ridge=0.01, measurement_fraction=0.05,
        minimum_variance=1e-6, maximum_spectral_radius=0.995,
    )


def _parents(traces):
    opportunity = load_opportunity_config()
    models, rows = {}, []
    for raw in opportunity["source"]["fields"]:
        fit_key = raw["fit_deployment"], raw["fit_year"]
        evaluation_key = raw["evaluation_deployment"], raw["evaluation_year"]
        model = _fit(traces[fit_key])
        static = fit_static_subsets(traces[fit_key], model)
        models[f"{fit_key[0]}_{fit_key[1]}"] = {
            "sha256": model.sha256,
            "fit_static_full_k2": list(static["full"]),
            "fit_static_diagonal_k2": list(static["diagonal"]),
        }
        for selector in PARENT_SELECTORS:
            action = build_action_trace(traces[evaluation_key], model, selector, static)
            replay = replay_action_trace(traces[evaluation_key], model, action, "full")
            rows.append({
                "field": f"{evaluation_key[0]}_{evaluation_key[1]}",
                "selector": selector, "decoder": "full",
                "action_sha256": action.action_sha256,
                "full_mse": float(replay.squared_error.mean()),
            })
    opportunity_parent = {
        "models": models, "rows": rows,
        "checks": {"held_2024_values_opened": False},
    }
    qualifier_parent = {
        "checks": {
            "held_2024_values_opened": False,
            "parent_actions_models_and_all_valid_mse_reproduced": True,
        }
    }
    return opportunity_parent, qualifier_parent


def test_config_freezes_one_parallel_active4_factorial(tmp_path: Path) -> None:
    config = load_two_stage_config()
    assert tuple(config["matrix"]["selectors"]) == SELECTORS
    assert config["task"]["active_nodes_per_decision"] == 4
    assert config["task"]["reports_per_decision"] == 2
    assert config["boundaries"]["no_active_cadence_hysteresis_or_role_necessity_claim"] is True
    assert config["boundaries"]["no_2024_outcome_access"] is True

    source = Path("configs/tasks/epa_aqs_pm25_two_stage_active_sensing.yaml").read_text()
    poison = tmp_path / "poison.yaml"
    poison.write_text(source.replace("active_nodes_per_decision: 4", "active_nodes_per_decision: 5"))
    with pytest.raises(ValueError, match="differs from canonical"):
        load_two_stage_config(poison)


@pytest.mark.parametrize("selector", SELECTORS)
def test_every_action_has_exact_active_and_report_budget(selector: str) -> None:
    trace = _trace("philadelphia", 2021)
    action = build_two_stage_action(trace, _fit(trace), selector)
    assert all(len(active) == 4 for active in action.active)
    assert all(len(selected) == 2 and set(selected) <= set(active)
               for active, selected in zip(action.active, action.selected))
    assert action.sensing_ops == 4 * len(action.decision_indices)
    assert action.reports == 2 * len(action.decision_indices)
    assert action.privileged is True
    assert action.admission_eligible is False


@pytest.mark.parametrize("active_policy", ("periodic", "oldest", "covariance"))
@pytest.mark.parametrize("fast_policy,parent_selector", (
    ("local", "local_innovation_topk_k2"),
    ("receiver_conditional", "receiver_conditional_greedy_k2"),
))
def test_four_node_field_matches_full_sensing_parent(
    active_policy: str, fast_policy: str, parent_selector: str,
) -> None:
    trace, model = _trace("philadelphia", 2021), None
    model = _fit(trace)
    two = build_two_stage_action(trace, model, f"{active_policy}_active4_{fast_policy}_k2")
    parent = build_action_trace(
        trace, model, parent_selector, {"full": (0, 1), "diagonal": (0, 1)}
    )
    assert two.selected == parent.selected
    candidate = replay_two_stage_action(trace, model, two)
    reference = replay_action_trace(trace, model, parent, "full")
    np.testing.assert_array_equal(candidate.target_indices, reference.target_indices)
    np.testing.assert_allclose(candidate.predictions, reference.predictions, rtol=0, atol=0)


def test_active_roster_is_precurrent_and_inactive_current_is_never_read() -> None:
    trace = _trace("philadelphia", 2021)
    model = _fit(trace)
    selector = "oldest_active4_receiver_conditional_k2"
    # Use a five-node trace so one current value is genuinely unsensed.
    values = np.column_stack((trace.values, trace.values[:, 0] + 0.7)).copy()
    observed = np.column_stack((trace.observed, trace.observed[:, 0])).copy()
    qualifiers = np.column_stack((trace.qualifiers, trace.qualifiers[:, 0])).copy()
    coordinates = np.vstack((trace.coordinates_lat_lon, [39.4, -74.9]))
    for array in (values, observed, qualifiers, coordinates):
        array.setflags(write=False)
    wider = replace(
        trace, node_ids=(*trace.node_ids, "philadelphia-4"), values=values,
        observed=observed, qualifiers=qualifiers, coordinates_lat_lon=coordinates,
    )
    wider_model = _fit(wider)
    action = build_two_stage_action(wider, wider_model, selector)
    position = 20
    current = action.decision_indices[position]
    inactive = next(node for node in range(5) if node not in action.active[position])
    changed_values = wider.values.copy()
    changed_values[current, inactive] += 1000
    changed_values.setflags(write=False)
    changed = replace(wider, values=changed_values)
    replayed = build_two_stage_action(changed, wider_model, selector)
    assert replayed.active[:position + 1] == action.active[:position + 1]
    assert replayed.selected[:position + 1] == action.selected[:position + 1]


def test_evaluator_reproduces_parents_and_reports_factorial() -> None:
    traces = _traces()
    parent, qualifier = _parents(traces)
    result = evaluate_two_stage(
        traces, load_two_stage_config(), parent, qualifier
    )
    json.dumps(result, allow_nan=False)
    assert result["checks"]["parent_actions_and_full_mse_reproduced"] is True
    assert result["checks"]["all_candidates_exactly_four_sensing_and_two_reports"] is True
    assert result["checks"]["held_2024_values_opened"] is False
    assert set(result["comparisons_to_oldest_full"]) == set(FIELD_IDS)
    for field in FIELD_IDS:
        assert set(result["action_summaries"][field]) == set(SELECTORS)
        for selector in SELECTORS:
            summary = result["action_summaries"][field][selector]
            assert summary["sensing_ops"] == 2 * summary["reports"]
            assert summary["privileged"] is True
            assert set(result["comparisons_to_oldest_full"][field][selector]) == {
                "all_valid", "routine_valid"
            }


def test_runner_dry_run_is_source_parent_and_write_free(tmp_path: Path) -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_epa_aqs_pm25_two_stage.py",
         "--data-root", str(tmp_path / "absent")],
        check=True, capture_output=True, text=True,
    )
    assert json.loads(completed.stdout) == {
        "active_nodes": 4, "actual": False, "candidates": 6,
        "opens_held_2024": False, "opens_parent_results": False,
        "opens_source": False, "ready": True, "reports": 2,
        "writes_output": False,
    }
    assert not (tmp_path / "absent").exists()
