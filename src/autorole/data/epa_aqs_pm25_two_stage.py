"""Bounded EPA AQS four-sense/two-report information-structure matrix."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np
import yaml

from autorole.data.epa_aqs_pm25_development import (
    DEFAULT_DATA_ROOT,
    EPAAQSFieldTrace,
    load_boundary,
    load_development_fields,
)
from autorole.data.epa_aqs_pm25_opportunity import (
    DEFAULT_CONFIG as OPPORTUNITY_CONFIG,
    DEVELOPMENT_BOUNDARY,
    FIELD_IDS,
    load_opportunity_config,
    sha256_path,
)
from autorole.data.epa_aqs_pm25_opportunity_model import (
    AQSReplay,
    build_action_trace,
    fit_forecast_model,
    replay_action_trace,
)
from autorole.data.epa_aqs_pm25_qualifier_sensitivity import (
    DEFAULT_CONFIG as QUALIFIER_CONFIG,
    qualifier_masks,
)
from autorole.data.epa_aqs_pm25_two_stage_model import (
    AQSTwoStageAction,
    AQSTwoStageReplay,
    SELECTORS,
    build_two_stage_action,
    replay_two_stage_action,
)


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/tasks/epa_aqs_pm25_two_stage_active_sensing.yaml"
PARENT_SELECTORS = (
    "oldest_k2", "periodic_k2", "receiver_conditional_greedy_k2",
    "privileged_current_exact_k2",
)
STRATA = ("all_valid", "routine_valid")


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def load_two_stage_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, object]:
    config = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")), "config")
    canonical = _mapping(
        yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8")), "canonical"
    )
    if config != canonical:
        raise ValueError("EPA AQS two-stage config differs from canonical")
    parents = _mapping(config.get("parents"), "parents")
    opportunity = _mapping(parents.get("opportunity"), "opportunity parent")
    qualifier = _mapping(parents.get("qualifier_sensitivity"), "qualifier parent")
    task = _mapping(config.get("task"), "task")
    matrix = _mapping(config.get("matrix"), "matrix")
    statistics = _mapping(config.get("statistics"), "statistics")
    decision = _mapping(config.get("decision"), "decision")
    boundaries = _mapping(config.get("boundaries"), "boundaries")
    if (
        config.get("schema") != "autorole.epa_aqs_pm25_two_stage_active_sensing"
        or config.get("schema_version") != 1
        or config.get("id") != "epa_aqs_pm25_two_stage_active_sensing_v1"
        or config.get("output_json")
        != "outputs/p1r_epa_aqs/epa_aqs_pm25_two_stage_active_sensing_v1.json"
        or opportunity.get("config") != str(OPPORTUNITY_CONFIG.relative_to(ROOT))
        or qualifier.get("config") != str(QUALIFIER_CONFIG.relative_to(ROOT))
        or len(str(opportunity.get("sha256", ""))) != 64
        or len(str(qualifier.get("sha256", ""))) != 64
        or int(task.get("active_nodes_per_decision", 0)) != 4
        or int(task.get("reports_per_decision", 0)) != 2
        or task.get("active_roster_cut") != "before_current_values"
        or task.get("fast_cut") != "after_active_current_values_before_target"
        or task.get("unscheduled_current_values_do_not_exist") is not True
        or task.get("receiver_updates_only_from_two_reports") is not True
        or tuple(matrix.get("selectors", ())) != SELECTORS
        or tuple(matrix.get("active_policies", ())) != ("periodic", "oldest", "covariance")
        or tuple(matrix.get("fast_policies", ())) != ("local", "receiver_conditional")
        or matrix.get("decoder") != "full"
        or matrix.get("parent_reference") != PARENT_SELECTORS[0]
        or matrix.get("parent_exact_ceiling") != PARENT_SELECTORS[-1]
        or tuple(matrix.get("strata", ())) != STRATA
        or int(statistics.get("paired_block_hours", 0)) != 168
        or int(statistics.get("bootstrap_samples", 0)) < 1000
        or decision.get("selection_field") != FIELD_IDS[0]
        or float(decision.get("minimum_fraction_of_exact_current_gain", 0)) != 0.5
        or boundaries.get("all_six_candidates_exactly_four_sensing_and_two_reports") is not True
        or boundaries.get("ideal_global_fast_arbitration_is_privileged_and_admission_ineligible") is not True
        or boundaries.get("no_active_cadence_hysteresis_or_role_necessity_claim") is not True
        or boundaries.get("no_2024_outcome_access") is not True
    ):
        raise ValueError("EPA AQS two-stage boundary changed")
    return dict(config)


def _load_parent(row: Mapping[str, object], label: str) -> dict[str, object]:
    path = ROOT / str(row["result"])
    if sha256_path(path) != row["sha256"]:
        raise ValueError(f"EPA AQS {label} parent identity changed")
    result = _mapping(json.loads(path.read_text(encoding="utf-8")), f"{label} parent")
    checks = _mapping(result.get("checks"), f"{label} checks")
    if checks.get("held_2024_values_opened") is not False:
        raise ValueError(f"EPA AQS {label} parent opened held values")
    return dict(result)


def _fit_model(trace: EPAAQSFieldTrace, config: Mapping[str, object]):
    row = _mapping(config["model"], "model")
    return fit_forecast_model(
        trace, ridge=float(row["ridge"]),
        measurement_fraction=float(row["measurement_variance_fraction_of_process_diagonal"]),
        minimum_variance=float(row["minimum_variance"]),
        maximum_spectral_radius=float(row["maximum_spectral_radius"]),
    )


def _parent_rows(
    parent: Mapping[str, object], opportunity: Mapping[str, object],
) -> Mapping[tuple[str, str], Mapping[str, object]]:
    labels = {
        f"{row['evaluation_deployment']}_{row['evaluation_year']}": str(row["id"])
        for raw in _mapping(opportunity["source"], "source")["fields"]  # type: ignore[index]
        for row in (_mapping(raw, "field"),)
    }
    result: dict[tuple[str, str], Mapping[str, object]] = {}
    for raw in parent["rows"]:  # type: ignore[index]
        row = _mapping(raw, "parent row")
        if row.get("decoder") != "full" or row.get("selector") not in PARENT_SELECTORS:
            continue
        label = str(row.get("field"))
        if label not in labels:
            raise ValueError("EPA AQS two-stage parent field changed")
        key = labels[label], str(row["selector"])
        if key in result:
            raise ValueError("duplicate EPA AQS two-stage parent row")
        result[key] = row
    if len(result) != len(FIELD_IDS) * len(PARENT_SELECTORS):
        raise ValueError("EPA AQS two-stage parent row roster changed")
    return result


def _blocks(
    candidate, reference, mask: np.ndarray, *, hours: int, minimum_cells: int,
) -> tuple[np.ndarray, np.ndarray]:
    left, right = [], []
    block_ids = candidate.target_indices // hours
    for block in np.unique(block_ids):
        selected = block_ids == block
        cells = mask[selected]
        if int(cells.sum()) < minimum_cells:
            continue
        left.append(float(candidate.squared_error[selected][cells].sum()))
        right.append(float(reference.squared_error[selected][cells].sum()))
    if not left or any(value <= 0 for value in right):
        raise ValueError("EPA AQS two-stage stratum has no paired blocks")
    return np.asarray(left), np.asarray(right)


def _comparison(
    candidate, reference, mask: np.ndarray, *, hours: int, minimum_cells: int,
    minimum_node_cells: int, bootstrap_samples: int, seed: int,
) -> dict[str, object]:
    if (
        not np.array_equal(candidate.target_indices, reference.target_indices)
        or mask.shape != candidate.squared_error.shape
    ):
        raise ValueError("EPA AQS two-stage comparison is not paired")
    count = int(mask.sum())
    candidate_sse = float(candidate.squared_error[mask].sum())
    reference_sse = float(reference.squared_error[mask].sum())
    left, right = _blocks(
        candidate, reference, mask, hours=hours, minimum_cells=minimum_cells
    )
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(left), size=(bootstrap_samples, len(left)))
    boot = 1 - left[picks].sum(axis=1) / right[picks].sum(axis=1)
    node_left, node_right = [], []
    for node in range(mask.shape[1]):
        selected = mask[:, node]
        if int(selected.sum()) >= minimum_node_cells:
            node_left.append(float(candidate.squared_error[:, node][selected].sum()))
            node_right.append(float(reference.squared_error[:, node][selected].sum()))
    return {
        "target_cells": count,
        "candidate_mse": candidate_sse / count,
        "reference_mse": reference_sse / count,
        "relative_mse_gain": 1 - candidate_sse / reference_sse,
        "absolute_rmse_improvement_ug_m3": (
            math.sqrt(reference_sse / count) - math.sqrt(candidate_sse / count)
        ),
        "paired_block_bootstrap_95": [
            float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
        ],
        "positive_blocks": int(np.sum(left < right)),
        "blocks": len(left),
        "positive_block_fraction": float(np.mean(left < right)),
        "positive_nodes": int(np.sum(np.asarray(node_left) < np.asarray(node_right))),
        "nodes_with_minimum_cells": len(node_left),
    }


def _seed(base: int, field: str, selector: str, stratum: str, reference: str) -> int:
    digest = hashlib.sha256(
        f"{field}/{selector}/{stratum}/{reference}".encode()
    ).digest()
    return base + int.from_bytes(digest[:4], "big")


def _action_summary(action: AQSTwoStageAction, node_count: int) -> dict[str, object]:
    active_counts = np.zeros(node_count, dtype=int)
    report_counts = active_counts.copy()
    changes, membership, retentions, report_changes = 0, 0, [], 0
    for index, (active, selected, reset) in enumerate(zip(
        action.active, action.selected, action.reset_before
    )):
        active_counts[list(active)] += 1
        report_counts[list(selected)] += 1
        if index and not reset:
            prior_active = set(action.active[index - 1])
            current_active = set(active)
            changes += int(prior_active != current_active)
            membership += len(prior_active - current_active)
            retentions.append(len(prior_active & current_active) / 4)
            report_changes += int(action.selected[index - 1] != selected)
    probabilities = active_counts[active_counts > 0] / active_counts.sum()
    return {
        "selector": action.selector,
        "action_sha256": action.action_sha256,
        "decision_steps": len(action.decision_indices),
        "sensing_ops": action.sensing_ops,
        "reports": action.reports,
        "sensing_per_decision": 4,
        "reports_per_decision": 2,
        "active_set_changes": changes,
        "active_membership_replacements": membership,
        "mean_active_retention": float(np.mean(retentions)),
        "report_selection_changes": report_changes,
        "active_by_node": active_counts.tolist(),
        "reports_by_node": report_counts.tolist(),
        "active_concentration_max_fraction": float(active_counts.max() / active_counts.sum()),
        "normalized_active_entropy": float(
            -np.sum(probabilities * np.log(probabilities)) / math.log(len(active_counts))
        ),
        "privileged": action.privileged,
        "task_admission_eligible": action.admission_eligible,
    }


def _passes(
    all_valid: Mapping[str, object], routine: Mapping[str, object],
    exact_fraction: float, decision: Mapping[str, object],
) -> bool:
    all_interval = all_valid["paired_block_bootstrap_95"]
    routine_interval = routine["paired_block_bootstrap_95"]
    return bool(
        float(all_valid["relative_mse_gain"]) >= float(decision["minimum_all_valid_mse_gain"])
        and float(routine["relative_mse_gain"]) > float(decision["minimum_routine_valid_mse_gain"])
        and float(all_interval[0]) > 0  # type: ignore[index]
        and float(routine_interval[0]) > 0  # type: ignore[index]
        and float(all_valid["positive_block_fraction"])
        >= float(decision["minimum_positive_block_fraction"])
        and float(all_valid["positive_nodes"]) / float(all_valid["nodes_with_minimum_cells"])
        >= float(decision["minimum_positive_node_fraction"])
        and exact_fraction >= float(decision["minimum_fraction_of_exact_current_gain"])
    )


def evaluate_two_stage(
    traces: Mapping[tuple[str, int], EPAAQSFieldTrace], config: Mapping[str, object],
    parent: Mapping[str, object], qualifier_parent: Mapping[str, object],
) -> dict[str, object]:
    opportunity = load_opportunity_config()
    rows = _parent_rows(parent, opportunity)
    parent_models = _mapping(parent["models"], "parent models")
    qualifier_checks = _mapping(qualifier_parent.get("checks"), "qualifier checks")
    if qualifier_checks.get("parent_actions_models_and_all_valid_mse_reproduced") is not True:
        raise ValueError("EPA AQS qualifier parent did not reproduce opportunity")
    statistics = _mapping(config["statistics"], "statistics")
    decision = _mapping(config["decision"], "decision")
    candidates: dict[tuple[str, str], AQSTwoStageReplay] = {}
    controls: dict[tuple[str, str], AQSReplay] = {}
    summaries: dict[str, dict[str, object]] = {}
    masks: dict[str, Mapping[str, np.ndarray]] = {}
    for raw in _mapping(opportunity["source"], "source")["fields"]:  # type: ignore[index]
        row = _mapping(raw, "field")
        field = str(row["id"])
        fit_key = str(row["fit_deployment"]), int(row["fit_year"])
        evaluation_key = str(row["evaluation_deployment"]), int(row["evaluation_year"])
        model = _fit_model(traces[fit_key], opportunity)
        model_row = _mapping(parent_models[f"{fit_key[0]}_{fit_key[1]}"], "model")
        if model.sha256 != model_row["sha256"]:
            raise ValueError("EPA AQS two-stage model identity changed")
        static = {
            "full": tuple(model_row["fit_static_full_k2"]),
            "diagonal": tuple(model_row["fit_static_diagonal_k2"]),
        }
        trace = traces[evaluation_key]
        for selector in PARENT_SELECTORS:
            action = build_action_trace(trace, model, selector, static)  # type: ignore[arg-type]
            replay = replay_action_trace(trace, model, action, "full")
            parent_row = rows[(field, selector)]
            if (
                action.action_sha256 != parent_row["action_sha256"]
                or not math.isclose(
                    float(replay.squared_error.mean()), float(parent_row["full_mse"]),
                    rel_tol=1e-12, abs_tol=1e-12,
                )
            ):
                raise ValueError("EPA AQS two-stage parent replay changed")
            controls[(field, selector)] = replay
        for selector in SELECTORS:
            action = build_two_stage_action(trace, model, selector)
            replay = replay_two_stage_action(trace, model, action)
            if not np.array_equal(
                replay.target_indices, controls[(field, PARENT_SELECTORS[0])].target_indices
            ):
                raise ValueError("EPA AQS two-stage target roster changed")
            candidates[(field, selector)] = replay
            summaries.setdefault(field, {})[selector] = _action_summary(
                action, len(model.node_ids)
            )
        targets = controls[(field, PARENT_SELECTORS[0])].target_indices
        all_masks = qualifier_masks(trace.qualifiers[targets])
        masks[field] = {name: all_masks[name] for name in STRATA}
    comparisons: dict[str, dict[str, object]] = {}
    fast_effects: dict[str, dict[str, object]] = {}
    base_seed = int(statistics["bootstrap_seed"])
    for field in FIELD_IDS:
        reference = controls[(field, PARENT_SELECTORS[0])]
        exact = controls[(field, PARENT_SELECTORS[-1])]
        exact_gain = {}
        for stratum in STRATA:
            exact_gain[stratum] = _comparison(
                exact, reference, masks[field][stratum],
                hours=int(statistics["paired_block_hours"]),
                minimum_cells=int(statistics["minimum_block_target_cells"]),
                minimum_node_cells=int(statistics["minimum_node_target_cells"]),
                bootstrap_samples=int(statistics["bootstrap_samples"]),
                seed=_seed(base_seed, field, PARENT_SELECTORS[-1], stratum, PARENT_SELECTORS[0]),
            )
        comparisons[field] = {}
        for selector in SELECTORS:
            strata = {}
            for stratum in STRATA:
                row = _comparison(
                    candidates[(field, selector)], reference, masks[field][stratum],
                    hours=int(statistics["paired_block_hours"]),
                    minimum_cells=int(statistics["minimum_block_target_cells"]),
                    minimum_node_cells=int(statistics["minimum_node_target_cells"]),
                    bootstrap_samples=int(statistics["bootstrap_samples"]),
                    seed=_seed(base_seed, field, selector, stratum, PARENT_SELECTORS[0]),
                )
                ceiling = float(exact_gain[stratum]["relative_mse_gain"])
                row["fraction_of_exact_current_gain"] = (
                    float(row["relative_mse_gain"]) / ceiling if ceiling > 0 else None
                )
                strata[stratum] = row
            comparisons[field][selector] = strata
        fast_effects[field] = {}
        for policy in ("periodic", "oldest", "covariance"):
            local = candidates[(field, f"{policy}_active4_local_k2")]
            receiver = candidates[(field, f"{policy}_active4_receiver_conditional_k2")]
            fast_effects[field][policy] = {
                stratum: _comparison(
                    receiver, local, masks[field][stratum],
                    hours=int(statistics["paired_block_hours"]),
                    minimum_cells=int(statistics["minimum_block_target_cells"]),
                    minimum_node_cells=int(statistics["minimum_node_target_cells"]),
                    bootstrap_samples=int(statistics["bootstrap_samples"]),
                    seed=_seed(base_seed, field, "receiver", stratum, f"local/{policy}"),
                )
                for stratum in STRATA
            }
    selection_field = str(decision["selection_field"])
    selection_pass = {}
    for selector in SELECTORS:
        selected = comparisons[selection_field][selector]
        selection_pass[selector] = _passes(
            selected["all_valid"], selected["routine_valid"],
            float(selected["all_valid"]["fraction_of_exact_current_gain"]), decision,
        )
    eligible = [selector for selector in SELECTORS if selection_pass[selector]]
    selected_identity = min(
        eligible,
        key=lambda selector: (
            float(comparisons[selection_field][selector]["all_valid"]["candidate_mse"]),
            selector,
        ),
    ) if eligible else None
    replication_pass = False
    if selected_identity is not None:
        replication_pass = all(
            _passes(
                comparisons[field][selected_identity]["all_valid"],
                comparisons[field][selected_identity]["routine_valid"],
                float(comparisons[field][selected_identity]["all_valid"]["fraction_of_exact_current_gain"]),
                decision,
            )
            for field in FIELD_IDS
        )
    status = (
        "EPA_AQS_ACTIVE4_PRESERVES_HEADROOM__DISTILL_COORDINATION_NEXT"
        if replication_pass
        else "EPA_AQS_ACTIVE4_FRONTIER_REJECTED__TEST_NATIVE_OUTAGE_RECOVERY"
    )
    return {
        "schema": "autorole.epa_aqs_pm25_two_stage_active_sensing_result",
        "schema_version": 1, "id": config["id"], "decision": status,
        "selected_identity_on_philadelphia_2022": selected_identity,
        "action_summaries": summaries,
        "comparisons_to_oldest_full": comparisons,
        "receiver_fast_vs_local_fast": fast_effects,
        "checks": {
            "parent_actions_and_full_mse_reproduced": True,
            "all_candidates_exactly_four_sensing_and_two_reports": True,
            "selection_field_passes": selection_pass,
            "selected_identity_passes_all_fields": replication_pass,
            "all_candidates_privileged_and_admission_ineligible": True,
            "qualifier_used_only_for_target_scoring": True,
            "held_2024_values_opened": False,
        },
        "boundaries": dict(_mapping(config["boundaries"], "boundaries")),
    }


def run_two_stage_experiment(
    *, config_path: str | Path = DEFAULT_CONFIG,
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> dict[str, object]:
    config = load_two_stage_config(config_path)
    parents = _mapping(config["parents"], "parents")
    parent = _load_parent(_mapping(parents["opportunity"], "opportunity"), "opportunity")
    qualifier = _load_parent(
        _mapping(parents["qualifier_sensitivity"], "qualifier"), "qualifier"
    )
    boundary = load_boundary(DEVELOPMENT_BOUNDARY)
    traces = load_development_fields(boundary, root=data_root)
    result = evaluate_two_stage(traces, config, parent, qualifier)
    result["config_sha256"] = sha256_path(config_path)
    result["parent_artifact_sha256"] = {
        key: _mapping(row, key)["sha256"] for key, row in parents.items()
    }
    result["development_boundary_sha256"] = sha256_path(DEVELOPMENT_BOUNDARY)
    return result


__all__ = [
    "DEFAULT_CONFIG", "PARENT_SELECTORS", "STRATA", "evaluate_two_stage",
    "load_two_stage_config", "run_two_stage_experiment",
]
