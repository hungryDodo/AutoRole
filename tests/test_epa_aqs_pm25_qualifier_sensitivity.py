from __future__ import annotations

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
from autorole.data.epa_aqs_pm25_qualifier_sensitivity import (
    EVENT_CODES,
    QA_CODES,
    SELECTORS,
    STRATA,
    evaluate_qualifier_sensitivity,
    load_qualifier_sensitivity_config,
    qualifier_masks,
)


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
    stamps = tuple(
        datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(hours=index)
        for index in range(hours)
    )
    return EPAAQSFieldTrace(
        deployment, year, stamps,
        tuple(f"{deployment}-{node}" for node in range(nodes)),
        coordinates, values, observed, qualifiers, {"held_values_opened": False},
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


def _parent(traces) -> dict[str, object]:
    opportunity = load_opportunity_config()
    models, rows = {}, []
    for raw in opportunity["source"]["fields"]:
        fit_key = (raw["fit_deployment"], raw["fit_year"])
        evaluation_key = (raw["evaluation_deployment"], raw["evaluation_year"])
        model = _fit(traces[fit_key])
        static = fit_static_subsets(traces[fit_key], model)
        models[f"{fit_key[0]}_{fit_key[1]}"] = {
            "sha256": model.sha256,
            "fit_static_full_k2": list(static["full"]),
            "fit_static_diagonal_k2": list(static["diagonal"]),
        }
        for selector in SELECTORS:
            action = build_action_trace(traces[evaluation_key], model, selector, static)
            replay = replay_action_trace(traces[evaluation_key], model, action, "full")
            rows.append({
                "field": f"{evaluation_key[0]}_{evaluation_key[1]}",
                "selector": selector, "decoder": "full",
                "action_sha256": action.action_sha256,
                "model_sha256": model.sha256,
                "decision_steps": len(action.decision_indices),
                "full_mse": float(replay.squared_error.mean()),
            })
    return {
        "schema": "autorole.epa_aqs_pm25_task_opportunity_result",
        "schema_version": 1, "models": models, "rows": rows,
        "checks": {"rows": 88, "expected_rows": 88, "held_2024_values_opened": False},
    }


def test_config_freezes_official_semantics_and_target_only_scoring(tmp_path: Path) -> None:
    config = load_qualifier_sensitivity_config()
    assert tuple(config["qualifiers"]["qa"]) == QA_CODES
    assert tuple(config["matrix"]["selectors"]) == SELECTORS
    assert tuple(config["matrix"]["strata"]) == STRATA
    assert config["boundaries"]["no_qualifier_available_to_selector_or_decoder"] is True
    assert config["boundaries"]["no_2024_outcome_access"] is True

    source = Path("configs/tasks/epa_aqs_pm25_qualifier_sensitivity.yaml").read_text()
    poison = tmp_path / "poison.yaml"
    poison.write_text(source.replace("no_2024_outcome_access: true", "no_2024_outcome_access: false"))
    with pytest.raises(ValueError, match="differs from canonical"):
        load_qualifier_sensitivity_config(poison)


def test_qualifier_masks_are_exact_disjoint_and_fail_on_unknown() -> None:
    values = np.asarray([["", "2", "IT", "RT", "SX"]])
    masks = qualifier_masks(values)
    assert masks["all_valid"].tolist() == [[True] * 5]
    assert masks["routine_valid"].tolist() == [[True, True, False, False, True]]
    assert masks["unqualified"].tolist() == [[True, False, False, False, False]]
    assert masks["qa_qualified"].tolist() == [[False, True, False, False, True]]
    assert masks["event_qualified"].tolist() == [[False, False, True, True, False]]
    assert not np.any(masks["qa_qualified"] & masks["event_qualified"])
    with pytest.raises(ValueError, match="UNKNOWN"):
        qualifier_masks(np.asarray([["UNKNOWN"]]))


def test_evaluator_reproduces_parent_and_stratifies_without_action_changes() -> None:
    traces = _traces()
    result = evaluate_qualifier_sensitivity(
        traces, load_qualifier_sensitivity_config(), _parent(traces)
    )
    json.dumps(result, allow_nan=False)
    assert result["checks"]["parent_actions_models_and_all_valid_mse_reproduced"] is True
    assert result["checks"]["held_2024_values_opened"] is False
    assert set(result["comparisons"]) == set(FIELD_IDS)
    for field in FIELD_IDS:
        profile = result["field_profiles"][field]
        assert profile["counts"]["all_valid"] == (
            profile["counts"]["unqualified"]
            + profile["counts"]["qa_qualified"]
            + profile["counts"]["event_qualified"]
        )
        for selector in SELECTORS:
            rows = result["comparisons"][field][selector]
            assert set(rows) == set(STRATA)
            assert rows["all_valid"]["target_cells"] == profile["target_cells"]


def test_qualifier_values_cannot_change_model_or_action() -> None:
    original = _trace("philadelphia", 2021)
    poisoned = original.qualifiers.copy()
    poisoned[original.observed] = "IF"
    poisoned.setflags(write=False)
    changed = EPAAQSFieldTrace(
        original.deployment, original.year, original.timestamps_gmt, original.node_ids,
        original.coordinates_lat_lon, original.values, original.observed, poisoned,
        original.audit,
    )
    left, right = _fit(original), _fit(changed)
    static = {"full": (0, 1), "diagonal": (0, 1)}
    left_action = build_action_trace(original, left, "receiver_conditional_greedy_k2", static)
    right_action = build_action_trace(changed, right, "receiver_conditional_greedy_k2", static)
    assert left.sha256 == right.sha256
    assert left_action.action_sha256 == right_action.action_sha256
    assert left_action.selected == right_action.selected


def test_runner_dry_run_is_source_parent_and_write_free(tmp_path: Path) -> None:
    script = Path("scripts/data/run_epa_aqs_pm25_qualifier_sensitivity.py")
    completed = subprocess.run(
        [sys.executable, str(script), "--data-root", str(tmp_path / "absent")],
        check=True, capture_output=True, text=True,
    )
    assert json.loads(completed.stdout) == {
        "actual": False, "opens_held_2024": False, "opens_parent_result": False,
        "opens_source": False, "ready": True, "selectors": 5, "strata": 5,
        "writes_output": False,
    }
    assert not (tmp_path / "absent").exists()
