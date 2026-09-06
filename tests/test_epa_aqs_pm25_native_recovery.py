from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
from autorole.data.epa_aqs_pm25_native_recovery import (
    evaluate_native_recovery,
    load_native_recovery_config,
)
from autorole.data.epa_aqs_pm25_native_recovery_model import (
    CURRENT_GLOBAL_CEILING,
    FUTURE_CEILING,
    CAUSAL_CURRENT_CANDIDATES,
    RECEIVER_STATE_CANDIDATE,
    SELECTORS,
    UNDERFILL_CONTROLS,
    VALUE_BLIND_FALLBACKS,
    build_recovery_action,
    fit_recovery_calibration,
    native_recovery_event_indices,
    replay_recovery_action,
)
from autorole.data.epa_aqs_pm25_opportunity import FIELD_IDS, load_opportunity_config
from autorole.data.epa_aqs_pm25_opportunity_model import fit_forecast_model


def _trace(
    deployment: str, year: int, *, phase: float = 0.0, fit: bool = False,
) -> EPAAQSFieldTrace:
    nodes, hours = 4, 8760
    rng = np.random.default_rng(year * 100 + int(phase * 100))
    latent = np.zeros(hours)
    local = np.zeros((hours, nodes))
    for index in range(1, hours):
        latent[index] = 0.65 * latent[index - 1] + rng.normal(scale=0.7)
        local[index] = 0.35 * local[index - 1] + rng.normal(scale=0.25, size=nodes)
    values = np.column_stack([
        8 + (1 + 0.08 * node) * latent + 0.4 * node + local[:, node]
        for node in range(nodes)
    ])
    observed = np.ones((hours, nodes), dtype=np.bool_)
    if fit:
        observed[1500:] = False
    else:
        for ordinal, index in enumerate(range(48, hours - 1, 120)):
            observed[index, ordinal % nodes] = False
            if ordinal % 17 == 0:
                observed[index, (ordinal + 1) % nodes] = False
    values[~observed] = np.nan
    qualifiers = np.full((hours, nodes), "", dtype="<U8")
    if not fit:
        for index in native_recovery_event_indices(_unsafe_trace(
            deployment, year, values, observed, qualifiers
        )):
            qualifiers[index + 1, index % nodes] = "IT"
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


def _unsafe_trace(
    deployment: str, year: int, values: np.ndarray, observed: np.ndarray,
    qualifiers: np.ndarray,
) -> EPAAQSFieldTrace:
    nodes, hours = observed.shape[1], observed.shape[0]
    coordinates = np.column_stack((
        np.linspace(39.0, 39.3, nodes), np.linspace(-75.3, -75.0, nodes)
    ))
    timestamps = tuple(
        datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(hours=index)
        for index in range(hours)
    )
    arrays = [values.copy(), observed.copy(), qualifiers.copy(), coordinates]
    for array in arrays:
        array.setflags(write=False)
    return EPAAQSFieldTrace(
        deployment, year, timestamps,
        tuple(f"{deployment}-{node}" for node in range(nodes)), arrays[3],
        arrays[0], arrays[1], arrays[2], {"held_values_opened": False},
    )


def _traces() -> dict[tuple[str, int], EPAAQSFieldTrace]:
    return {
        ("philadelphia", 2021): _trace("philadelphia", 2021, fit=True),
        ("philadelphia", 2022): _trace("philadelphia", 2022, phase=0.2),
        ("philadelphia", 2023): _trace("philadelphia", 2023, phase=0.4),
        ("chicago", 2022): _trace("chicago", 2022, phase=0.1, fit=True),
        ("chicago", 2023): _trace("chicago", 2023, phase=0.3),
        ("minneapolis", 2022): _trace("minneapolis", 2022, phase=0.15, fit=True),
        ("minneapolis", 2023): _trace("minneapolis", 2023, phase=0.35),
    }


def _fit(trace: EPAAQSFieldTrace):
    return fit_forecast_model(
        trace, ridge=0.01, measurement_fraction=0.05,
        minimum_variance=1e-6, maximum_spectral_radius=0.995,
    )


def _fixture():
    fit = _trace("chicago", 2022, fit=True)
    evaluation = _trace("chicago", 2023, phase=0.3)
    model = _fit(fit)
    calibration = fit_recovery_calibration(fit, model)
    return fit, evaluation, model, calibration


def test_config_freezes_one_native_recovery_matrix(tmp_path: Path) -> None:
    config = load_native_recovery_config()
    assert tuple(config["matrix"]["selectors"]) == SELECTORS
    assert tuple(config["matrix"]["exact_report_value_blind_fallbacks"]) == VALUE_BLIND_FALLBACKS
    assert config["boundaries"]["native_missingness_only_no_injected_faults"] is True
    assert config["boundaries"]["no_2024_outcome_access"] is True
    source = Path(
        "configs/tasks/epa_aqs_pm25_native_availability_recovery.yaml"
    ).read_text()
    poison = tmp_path / "poison.yaml"
    poison.write_text(source.replace("maximum_reports_per_event: 2", "maximum_reports_per_event: 3"))
    with pytest.raises(ValueError, match="differs from canonical"):
        load_native_recovery_config(poison)


@pytest.mark.parametrize("selector", SELECTORS)
def test_every_selector_obeys_native_availability_and_report_budget(selector: str) -> None:
    _, trace, model, calibration = _fixture()
    action = build_recovery_action(trace, model, calibration, selector, (0, 1))
    assert action.event_indices == native_recovery_event_indices(trace)
    assert all(trace.observed[index - 1].all() and trace.observed[index + 1].all()
               for index in action.event_indices)
    assert all(not trace.observed[index].all() for index in action.event_indices)
    assert all(all(trace.observed[index, node] for node in selected)
               for index, selected in zip(action.event_indices, action.selected))
    if selector in UNDERFILL_CONTROLS:
        assert action.realized_reports <= action.requested_reports
    else:
        assert action.realized_reports == action.requested_reports
    assert action.admission_eligible is False
    assert action.noncausal == (selector == FUTURE_CEILING)
    assert action.requires_receiver_state == (selector == RECEIVER_STATE_CANDIDATE)
    assert action.privileged == (
        selector in (RECEIVER_STATE_CANDIDATE, CURRENT_GLOBAL_CEILING, FUTURE_CEILING)
    )
    replay = replay_recovery_action(trace, model, action)
    assert replay.squared_error.shape == (len(action.event_indices), 4)
    assert np.array_equal(replay.current_missing_mask,
                          ~trace.observed[list(action.event_indices)])


def test_target_changes_do_not_change_any_causal_action() -> None:
    _, trace, model, calibration = _fixture()
    baseline = {
        selector: build_recovery_action(trace, model, calibration, selector, (0, 1))
        for selector in SELECTORS if selector != FUTURE_CEILING
    }
    values = trace.values.copy()
    for index in native_recovery_event_indices(trace):
        values[index + 1] += np.asarray([100.0, -50.0, 25.0, -75.0])
    values.setflags(write=False)
    changed = replace(trace, values=values)
    for selector, action in baseline.items():
        replayed = build_recovery_action(changed, model, calibration, selector, (0, 1))
        assert replayed.selected == action.selected
        assert replayed.action_sha256 == action.action_sha256


def test_current_value_changes_cannot_move_value_blind_fallbacks() -> None:
    _, trace, model, calibration = _fixture()
    baseline = {
        selector: build_recovery_action(trace, model, calibration, selector, (0, 1))
        for selector in (*UNDERFILL_CONTROLS, *VALUE_BLIND_FALLBACKS)
    }
    values = trace.values.copy()
    for index in native_recovery_event_indices(trace):
        available = np.flatnonzero(trace.observed[index])
        values[index, available[0]] += 500
    values.setflags(write=False)
    changed = replace(trace, values=values)
    for selector, action in baseline.items():
        replayed = build_recovery_action(changed, model, calibration, selector, (0, 1))
        assert replayed.selected == action.selected


def test_evaluator_runs_all_fields_with_exact_environment_pairing() -> None:
    traces = _traces()
    opportunity = load_opportunity_config()
    models = {}
    for raw in opportunity["source"]["fields"]:
        key = raw["fit_deployment"], raw["fit_year"]
        if f"{key[0]}_{key[1]}" in models:
            continue
        model = _fit(traces[key])
        models[f"{key[0]}_{key[1]}"] = {
            "sha256": model.sha256, "fit_static_full_k2": [0, 1],
            "fit_static_diagonal_k2": [0, 1],
        }
    parents = {
        "opportunity": {"models": models, "checks": {"held_2024_values_opened": False}},
        "qualifier_sensitivity": {"checks": {
            "held_2024_values_opened": False,
            "parent_actions_models_and_all_valid_mse_reproduced": True,
        }},
        "active_four": {
            "decision": "EPA_AQS_ACTIVE4_FRONTIER_REJECTED__TEST_NATIVE_OUTAGE_RECOVERY",
            "checks": {"held_2024_values_opened": False},
        },
    }
    config = deepcopy(load_native_recovery_config())
    counts = {
        field: len(native_recovery_event_indices(traces[(
            raw["evaluation_deployment"], raw["evaluation_year"]
        )]))
        for raw in opportunity["source"]["fields"]
        for field in (raw["id"],)
    }
    config["task"]["expected_event_counts"] = counts
    result = evaluate_native_recovery(traces, config, parents)
    json.dumps(result, allow_nan=False)
    assert result["checks"]["rows"] == len(FIELD_IDS) * len(SELECTORS)
    assert result["checks"]["same_events_missing_masks_and_native_sensing_across_arms"] is True
    assert result["checks"]["held_2024_values_opened"] is False
    assert set(result["strongest_value_blind_reference_by_field"]) == set(FIELD_IDS)
    for field in FIELD_IDS:
        assert set(result["action_summaries"][field]) == set(SELECTORS)
        assert result["strongest_value_blind_reference_by_field"][field] in VALUE_BLIND_FALLBACKS


def test_runner_dry_run_is_source_parent_and_write_free(tmp_path: Path) -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_epa_aqs_pm25_native_recovery.py",
         "--data-root", str(tmp_path / "absent")],
        check=True, capture_output=True, text=True,
    )
    assert json.loads(completed.stdout) == {
        "actual": False, "expected_rows": 36, "opens_held_2024": False,
        "opens_parent_results": False, "opens_source": False, "ready": True,
        "selectors": 9, "writes_output": False,
    }
    assert not (tmp_path / "absent").exists()
