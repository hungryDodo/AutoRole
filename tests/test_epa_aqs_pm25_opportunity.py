from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
from autorole.data.epa_aqs_pm25_opportunity import (
    FIELD_IDS,
    evaluate_opportunity,
    load_opportunity_config,
)
from autorole.data.epa_aqs_pm25_opportunity_model import (
    DECODERS,
    PRECURRENT_SELECTORS,
    SELECTORS,
    build_action_trace,
    fit_forecast_model,
    fit_static_subsets,
    replay_action_trace,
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
    observed[:192] = True
    values[~observed] = np.nan
    qualifiers = np.full((hours, nodes), "", dtype="<U8")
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
        coordinates, values, observed, qualifiers,
        {"held_values_opened": False},
    )


def _model(trace: EPAAQSFieldTrace):
    return fit_forecast_model(
        trace, ridge=0.01, measurement_fraction=0.05,
        minimum_variance=1e-6, maximum_spectral_radius=0.995,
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


def test_config_freezes_parallel_matrix_and_keeps_held_closed(tmp_path: Path) -> None:
    config = load_opportunity_config()
    assert tuple(config["matrix"]["selectors"]) == SELECTORS
    assert tuple(config["matrix"]["decoders"]) == DECODERS
    assert config["matrix"]["expected_rows"] == 88
    assert config["source"]["held_values_opened"] is False
    assert config["boundaries"]["no_2024_outcome_access"] is True

    source = Path("configs/tasks/epa_aqs_pm25_task_opportunity.yaml").read_text()
    poison = tmp_path / "poison.yaml"
    poison.write_text(source.replace("held_values_opened: false", "held_values_opened: true", 1))
    with pytest.raises(ValueError, match="differs from canonical"):
        load_opportunity_config(poison)


def test_model_fit_and_static_selection_are_bound_to_fit_field() -> None:
    fit = _trace("philadelphia", 2021)
    model = _model(fit)
    static = fit_static_subsets(fit, model)
    assert model.fit_pairs == 191
    assert model.spectral_radius < 0.995
    assert set(static) == set(DECODERS)
    assert all(len(nodes) == 2 for nodes in static.values())
    with pytest.raises(ValueError, match="bound to its model"):
        fit_static_subsets(_trace("philadelphia", 2022), model)


def test_all_selectors_share_exact_budget_and_decoder_action_trace() -> None:
    fit = _trace("philadelphia", 2021)
    evaluation = _trace("philadelphia", 2022, phase=0.2)
    model = _model(fit)
    static = fit_static_subsets(fit, model)
    for selector in SELECTORS:
        action = build_action_trace(evaluation, model, selector, static)
        assert action.reports == 2 * len(action.decision_indices)
        assert all(len(nodes) == 2 for nodes in action.selected)
        assert action.admission_eligible == (selector in PRECURRENT_SELECTORS)
        assert action.minimum_sensing_ops == (
            action.reports if selector in PRECURRENT_SELECTORS
            else action.padded_all_sensing_ops
        )
        full = replay_action_trace(evaluation, model, action, "full")
        diagonal = replay_action_trace(evaluation, model, action, "diagonal")
        assert full.action.action_sha256 == diagonal.action.action_sha256
        assert np.array_equal(full.target_indices, diagonal.target_indices)
        assert full.squared_error.shape == (190, 4)


def test_causal_first_action_ignores_future_target_but_oracle_can_use_it() -> None:
    fit = _trace("philadelphia", 2021)
    evaluation = _trace("philadelphia", 2022, phase=0.2)
    model = _model(fit)
    static = fit_static_subsets(fit, model)
    first = build_action_trace(evaluation, model, "local_innovation_topk_k2", static)

    values = evaluation.values.copy()
    values[2, 3] += 1000
    values.setflags(write=False)
    poisoned = EPAAQSFieldTrace(
        evaluation.deployment, evaluation.year, evaluation.timestamps_gmt,
        evaluation.node_ids, evaluation.coordinates_lat_lon, values,
        evaluation.observed, evaluation.qualifiers, evaluation.audit,
    )
    repeated = build_action_trace(poisoned, model, "local_innovation_topk_k2", static)
    assert first.decision_indices[0] == 1
    assert first.selected[0] == repeated.selected[0]

    oracle = build_action_trace(evaluation, model, "noncausal_future_oracle_k2", static)
    poisoned_oracle = build_action_trace(poisoned, model, "noncausal_future_oracle_k2", static)
    assert oracle.noncausal is True
    assert oracle.action_sha256 != poisoned_oracle.action_sha256


def test_full_matrix_is_paired_and_has_no_held_claim() -> None:
    result = evaluate_opportunity(_traces(), load_opportunity_config())
    assert result["checks"]["rows"] == 88
    assert result["checks"]["expected_rows"] == 88
    assert result["checks"]["all_decoder_pairs_share_actions"] is True
    assert result["checks"]["held_2024_values_opened"] is False
    assert set(result["comparisons_to_frozen_control"]) == set(FIELD_IDS)
    assert len(result["rows"]) == len(FIELD_IDS) * len(SELECTORS) * len(DECODERS)
    for field in result["decoder_effects"].values():
        assert all(row["same_action_sha256"] for row in field.values())
    for comparisons in result["comparisons_to_frozen_control"].values():
        assert all(row["same_reports"] for row in comparisons.values())


def test_runner_default_is_offline_nonwriting() -> None:
    process = subprocess.run(
        [sys.executable, "scripts/data/run_epa_aqs_pm25_opportunity.py"],
        check=True, capture_output=True, text=True,
    )
    result = json.loads(process.stdout)
    assert result == {
        "actual": False,
        "decoders": 2,
        "expected_rows": 88,
        "fields": 4,
        "opens_held_2024": False,
        "opens_source": False,
        "ready": True,
        "selectors": 11,
        "writes_output": False,
    }
