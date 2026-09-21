from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
from autorole.data.epa_aqs_pm25_event_profile import (
    LabelData, change_label, fit_change_calibration, load_event_profile_config,
)
from autorole.data.epa_aqs_pm25_task_conflict_slots_experiment import fit_assignments as fit_greedy
from autorole.data.epa_aqs_pm25_task_conflict_slots_metrics import replay_row
from autorole.data.epa_aqs_pm25_exact_conflict_slots_experiment import (
    MECHANISMS, evaluate_exact_conflict_slots, fit_assignments,
    load_exact_conflict_slots_config,
)


def _trace(deployment: str, year: int, seed: int) -> EPAAQSFieldTrace:
    hours, nodes = 8760, 4
    rng, hour = np.random.default_rng(seed), np.arange(hours)
    baseline = np.sin(2 * np.pi * hour / 24)
    values = np.column_stack([10 + baseline + rng.normal(0, .2, hours) for _ in range(nodes)])
    for ordinal, start in enumerate(range(48, hours - 2, 89)):
        values[start, [(ordinal + offset) % nodes for offset in range(3)]] += (4, 6, 8)
    observed = np.ones((hours, nodes), dtype=np.bool_)
    qualifiers = np.full((hours, nodes), "", dtype="<U1")
    coordinates = np.column_stack((np.arange(nodes, dtype=float), np.arange(nodes, dtype=float) / 3))
    for value in (values, observed, qualifiers, coordinates):
        value.setflags(write=False)
    return EPAAQSFieldTrace(
        deployment, year,
        tuple(datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(hours=index) for index in range(hours)),
        tuple(f"{deployment}-{index}" for index in range(nodes)), coordinates,
        values, observed, qualifiers, {"held_values_opened": False},
    )


def _traces() -> dict[tuple[str, int], EPAAQSFieldTrace]:
    return {
        ("philadelphia", 2021): _trace("philadelphia", 2021, 1),
        ("philadelphia", 2022): _trace("philadelphia", 2022, 2),
        ("philadelphia", 2023): _trace("philadelphia", 2023, 3),
        ("chicago", 2022): _trace("chicago", 2022, 4),
        ("chicago", 2023): _trace("chicago", 2023, 5),
        ("minneapolis", 2022): _trace("minneapolis", 2022, 6),
        ("minneapolis", 2023): _trace("minneapolis", 2023, 7),
    }


def _label(trace: EPAAQSFieldTrace):
    recipe = load_event_profile_config()["labels"]["fit_ar95_spatial_change"]
    calibration = fit_change_calibration(trace, ridge=recipe["ridge"], quantile=recipe["absolute_residual_fit_quantile"])
    return calibration, change_label(trace, calibration, minimum_nodes=recipe["minimum_changing_nodes"])


def _json_assignment(value: dict[str, object]) -> dict[str, object]:
    result = dict(value)
    result["pair_conflict_weights"] = value["pair_conflict_weights"].tolist()
    result["mechanisms"] = {
        name: {key: item.tolist() if isinstance(item, np.ndarray) else list(item) if isinstance(item, tuple) else item
               for key, item in details.items()}
        for name, details in value["mechanisms"].items()
    }
    return result


def _synthetic_parent(traces: dict[tuple[str, int], EPAAQSFieldTrace], config: dict[str, object]) -> dict[str, object]:
    base = __import__("autorole.data.epa_aqs_pm25_task_conflict_slots_experiment", fromlist=["load_task_conflict_slots_config"]).load_task_conflict_slots_config()
    assignments, rows, comparisons, cache = {}, [], {}, {}
    for spec in base["source"]["fields"]:
        fit_key = spec["fit_deployment"], spec["fit_year"]
        if fit_key not in cache:
            fit = traces[fit_key]
            calibration, label = _label(fit)
            fitted = fit_greedy(fit, label, base)
            cache[fit_key] = calibration, fitted
            assignments[f"{fit_key[0]}_{fit_key[1]}"] = _json_assignment(fitted)
        calibration, fitted = cache[fit_key]
        evaluation = traces[spec["evaluation_deployment"], spec["evaluation_year"]]
        label = change_label(evaluation, calibration, minimum_nodes=2)
        for mechanism, details in fitted["mechanisms"].items():
            row, _ = replay_row(spec["id"], spec["role"], mechanism, evaluation, label,
                                details["assignment"], details["assignment_sha256"], base)
            row["fit_within_slot_conflict_weight"] = details["fit_within_slot_conflict_weight"]
            rows.append(row)
        comparisons[spec["id"]] = {"reference_onset_average_precision": 0.0}
    return {
        "schema": "autorole.epa_aqs_pm25_task_conflict_slots_result", "schema_version": 1,
        "id": "epa_aqs_pm25_task_conflict_slots_v1",
        "decision": "EPA_AQS_TASK_CONFLICT_SLOTS_REJECT__REASSESS_DISTINCT_ROUTE",
        "config_sha256": "25fdfa6e665c50e384c3d1e547cf4c54944acde915e880f9268f6b77922411a1",
        "assignments": assignments, "rows": rows, "comparisons": comparisons,
        "checks": {"rows": 16, "expected_rows": 16, "unique_ceiling_exact": True,
                   "matched_slot_counts_and_loads": True, "all_role_switch_counts_zero": True,
                   "held_2024_values_opened": False},
    }


def test_canonical_config_rejects_poison(tmp_path: Path) -> None:
    source = Path("configs/tasks/epa_aqs_pm25_exact_conflict_slots.yaml").read_text()
    poison = tmp_path / "poison.yaml"
    poison.write_text(source.replace("minimum_fields_beating_both_controls: 3", "minimum_fields_beating_both_controls: 2"))
    with pytest.raises(ValueError, match="differs from canonical"):
        load_exact_conflict_slots_config(poison)


def test_exact_fit_assignment_and_cost_ignore_evaluation_mutation() -> None:
    config = load_exact_conflict_slots_config()
    base = __import__("autorole.data.epa_aqs_pm25_task_conflict_slots_experiment", fromlist=["load_task_conflict_slots_config"]).load_task_conflict_slots_config()
    fit, evaluation = _trace("chicago", 2022, 31), _trace("chicago", 2023, 32)
    _, label = _label(fit)
    before = fit_assignments(fit, label, base)
    values = evaluation.values.copy(); values[100:] += 1000; values.setflags(write=False)
    _ = evaluation.__class__(evaluation.deployment, evaluation.year, evaluation.timestamps_gmt, evaluation.node_ids,
                             evaluation.coordinates_lat_lon, values, evaluation.observed, evaluation.qualifiers, evaluation.audit)
    after = fit_assignments(fit, label, base)
    assert np.array_equal(before["mechanisms"]["fit_exact_conflict"]["assignment"], after["mechanisms"]["fit_exact_conflict"]["assignment"])
    assert before["mechanisms"]["fit_exact_conflict"]["fit_within_slot_conflict_weight"] <= before["mechanisms"]["fit_task_conflict"]["fit_within_slot_conflict_weight"]
    assert config["source"]["held_values_opened"] is False


def test_configured_exact_node_cap_is_enforced() -> None:
    base = __import__("autorole.data.epa_aqs_pm25_task_conflict_slots_experiment", fromlist=["load_task_conflict_slots_config"]).load_task_conflict_slots_config()
    fit = _trace("chicago", 2022, 37)
    _, label = _label(fit)
    with pytest.raises(ValueError, match="configured exact-node cap"):
        fit_assignments(fit, label, base, maximum_exact_nodes=3)


def test_independent_certificate_rejects_a_suboptimal_solver(monkeypatch) -> None:
    import autorole.data.epa_aqs_pm25_exact_conflict_slots_experiment as experiment

    base = __import__(
        "autorole.data.epa_aqs_pm25_task_conflict_slots_experiment",
        fromlist=["load_task_conflict_slots_config"],
    ).load_task_conflict_slots_config()
    fit = _trace("chicago", 2022, 41)
    severity = np.zeros_like(fit.values)
    weights = np.asarray(
        ((0, 8, 11, 8), (8, 0, 9, 11), (11, 9, 0, 3), (8, 11, 3, 0)),
        dtype=np.int64,
    )
    cursor = 0
    for left in range(4):
        for right in range(left + 1, 4):
            stop = cursor + int(weights[left, right])
            severity[cursor:stop, (left, right)] = 2.0
            cursor = stop
    node_valid = np.ones_like(severity, dtype=np.bool_)
    field_valid = np.ones(len(severity), dtype=np.bool_)
    field_event = np.sum(severity >= 1.0, axis=1) >= 2
    extent = np.sum(severity >= 1.0, axis=1)
    for value in (severity, node_valid, field_valid, field_event, extent):
        value.setflags(write=False)
    label = LabelData(severity, node_valid, field_valid, field_event, extent)
    suboptimal = np.asarray((1, 0, 0, 1), dtype=np.int64)
    suboptimal.setflags(write=False)
    baseline = fit_greedy(fit, label, base)["mechanisms"]
    suboptimal_cost = int(weights[0, 3] + weights[1, 2])
    assert suboptimal_cost <= min(
        int(baseline[name]["fit_within_slot_conflict_weight"])
        for name in ("fit_task_conflict", "geometry_far", "public_hash")
    )
    monkeypatch.setattr(
        experiment, "exact_conflict_slots", lambda *args, **kwargs: suboptimal
    )

    with pytest.raises(RuntimeError, match="independent certificate"):
        fit_assignments(fit, label, base)


def test_gate_rejects_suboptimal_candidate_that_dominates_all_baselines() -> None:
    import autorole.data.epa_aqs_pm25_exact_conflict_slots_experiment as experiment

    rows = {}
    for field in experiment.FIELD_IDS:
        rows[field, "fit_exact_conflict"] = {
            "fit_within_slot_conflict_weight": 5,
            "certified_minimum_fit_conflict_weight": 4,
            "fit_objective_optimality_gap": 1,
        }
        for name in ("fit_task_conflict",) + experiment.CONTROLS:
            rows[field, name] = {"fit_within_slot_conflict_weight": 10}

    assert experiment._exact_objective_certified(rows) is False


def test_sourcefree_four_field_result_reproduces_budget_and_is_json_finite() -> None:
    config, traces = load_exact_conflict_slots_config(), _traces()
    parent = _synthetic_parent(traces, config)
    result = evaluate_exact_conflict_slots(traces, config, parent)
    json.dumps(result, allow_nan=False)
    assert result["checks"]["rows"] == result["checks"]["expected_rows"] == 20
    assert result["checks"]["all_predecessor_rows_and_fits_reproduced"] is True
    assert result["checks"]["exact_fit_objective_all_fields"] is True
    assert result["checks"]["matched_candidate_control_slot_counts_and_loads"] is True
    assert result["checks"]["same_sensing_compute_valid_hours_payload_and_close_rule"] is True
    assert result["checks"]["all_role_switch_counts_zero"] is True
    assert result["checks"]["held_2024_values_opened"] is False
    assert len(result["comparisons"]) == 4
    assert all(set(row["monthly_onset_average_precision"]) == set(MECHANISMS) for row in result["comparisons"].values())


def test_parent_poison_is_rejected_before_comparison() -> None:
    config, traces = load_exact_conflict_slots_config(), _traces()
    parent = _synthetic_parent(traces, config)
    parent = deepcopy(parent)
    parent["assignments"]["philadelphia_2021"]["mechanisms"]["fit_task_conflict"]["assignment_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="predecessor assignment"):
        evaluate_exact_conflict_slots(traces, config, parent)
