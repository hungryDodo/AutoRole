"""EPA AQS target-qualifier sensitivity for the retained opportunity matrix."""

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
    AQSForecastModel,
    AQSReplay,
    build_action_trace,
    fit_forecast_model,
    replay_action_trace,
)


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/tasks/epa_aqs_pm25_qualifier_sensitivity.yaml"
SELECTORS = (
    "oldest_k2",
    "local_innovation_topk_k2",
    "receiver_singleton_topk_k2",
    "receiver_conditional_greedy_k2",
    "privileged_current_exact_k2",
)
STRATA = (
    "all_valid", "routine_valid", "unqualified", "qa_qualified", "event_qualified",
)
QA_CODES = ("1", "1V", "2", "3", "5", "6", "NS", "SX", "V")
INFORMATIONAL_CODES = ("IF", "IG", "IH", "IJ", "IL", "IM", "IT", "J")
REQUEST_EXCLUSION_CODES = ("RF", "RH", "RT")
EVENT_CODES = INFORMATIONAL_CODES + REQUEST_EXCLUSION_CODES


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def load_qualifier_sensitivity_config(
    path: str | Path = DEFAULT_CONFIG,
) -> dict[str, object]:
    config = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")), "config")
    canonical = _mapping(
        yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8")), "canonical"
    )
    if config != canonical:
        raise ValueError("EPA AQS qualifier sensitivity config differs from canonical")
    parent = _mapping(config.get("parent"), "parent")
    qualifiers = _mapping(config.get("qualifiers"), "qualifiers")
    semantics = _mapping(qualifiers.get("semantics"), "qualifier semantics")
    matrix = _mapping(config.get("matrix"), "matrix")
    statistics = _mapping(config.get("statistics"), "statistics")
    decision = _mapping(config.get("decision"), "decision")
    boundaries = _mapping(config.get("boundaries"), "boundaries")
    if (
        config.get("schema") != "autorole.epa_aqs_pm25_qualifier_sensitivity"
        or config.get("schema_version") != 1
        or config.get("id") != "epa_aqs_pm25_qualifier_sensitivity_v1"
        or config.get("output_json")
        != "outputs/p1r_epa_aqs/epa_aqs_pm25_qualifier_sensitivity_v1.json"
        or parent.get("config") != str(OPPORTUNITY_CONFIG.relative_to(ROOT))
        or parent.get("result")
        != "outputs/p1r_epa_aqs/epa_aqs_pm25_task_opportunity_v1.json"
        or len(str(parent.get("result_sha256", ""))) != 64
        or parent.get("reuse_models_actions_targets_and_full_decoder") is not True
        or tuple(qualifiers.get("qa", ())) != QA_CODES
        or tuple(qualifiers.get("informational", ())) != INFORMATIONAL_CODES
        or tuple(qualifiers.get("request_exclusion", ())) != REQUEST_EXCLUSION_CODES
        or not all(value is True for value in semantics.values())
        or tuple(matrix.get("selectors", ())) != SELECTORS
        or matrix.get("decoder") != "full"
        or matrix.get("reference") != SELECTORS[0]
        or matrix.get("exact_ceiling") != SELECTORS[-1]
        or matrix.get("local_bridge") != SELECTORS[1]
        or tuple(matrix.get("receiver_bridges", ())) != SELECTORS[2:4]
        or tuple(matrix.get("strata", ())) != STRATA
        or int(statistics.get("paired_block_hours", 0)) != 168
        or int(statistics.get("bootstrap_samples", 0)) < 1000
        or decision.get("primary_robustness_stratum") != "routine_valid"
        or boundaries.get("no_refit_reselection_or_action_change") is not True
        or boundaries.get("score_target_cells_only") is not True
        or boundaries.get("no_qualifier_available_to_selector_or_decoder") is not True
        or boundaries.get("no_2024_outcome_access") is not True
    ):
        raise ValueError("EPA AQS qualifier sensitivity boundary changed")
    return dict(config)


def _parent_result(config: Mapping[str, object]) -> dict[str, object]:
    parent = _mapping(config["parent"], "parent")
    path = ROOT / str(parent["result"])
    if sha256_path(path) != parent["result_sha256"]:
        raise ValueError("EPA AQS opportunity parent result identity changed")
    result = _mapping(json.loads(path.read_text(encoding="utf-8")), "parent result")
    checks = _mapping(result.get("checks"), "parent checks")
    if (
        result.get("schema") != "autorole.epa_aqs_pm25_task_opportunity_result"
        or result.get("schema_version") != 1
        or checks.get("held_2024_values_opened") is not False
        or checks.get("rows") != checks.get("expected_rows")
    ):
        raise ValueError("EPA AQS opportunity parent result is invalid")
    return dict(result)


def qualifier_masks(qualifiers: np.ndarray) -> Mapping[str, np.ndarray]:
    values = np.asarray(qualifiers)
    known = set(QA_CODES + EVENT_CODES + ("",))
    encountered = set(str(value) for value in np.unique(values))
    unknown = encountered - known
    if values.ndim != 2 or unknown:
        raise ValueError(f"unknown EPA AQS qualifier code(s): {sorted(unknown)}")
    event = np.isin(values, EVENT_CODES)
    masks = {
        "all_valid": np.ones(values.shape, dtype=np.bool_),
        "routine_valid": ~event,
        "unqualified": values == "",
        "qa_qualified": np.isin(values, QA_CODES),
        "event_qualified": event,
    }
    for mask in masks.values():
        mask.setflags(write=False)
    return masks


def _fit_model(trace: EPAAQSFieldTrace, config: Mapping[str, object]) -> AQSForecastModel:
    row = _mapping(config["model"], "model")
    return fit_forecast_model(
        trace,
        ridge=float(row["ridge"]),
        measurement_fraction=float(row["measurement_variance_fraction_of_process_diagonal"]),
        minimum_variance=float(row["minimum_variance"]),
        maximum_spectral_radius=float(row["maximum_spectral_radius"]),
    )


def _parent_rows(
    parent: Mapping[str, object], opportunity: Mapping[str, object],
) -> Mapping[tuple[str, str], Mapping[str, object]]:
    rows = parent.get("rows")
    if not isinstance(rows, list):
        raise ValueError("EPA AQS parent rows are missing")
    labels = {
        f"{row['evaluation_deployment']}_{row['evaluation_year']}": str(row["id"])
        for raw in _mapping(opportunity["source"], "source")["fields"]  # type: ignore[index]
        for row in (_mapping(raw, "field"),)
    }
    indexed: dict[tuple[str, str], Mapping[str, object]] = {}
    for raw in rows:
        row = _mapping(raw, "parent row")
        if row.get("decoder") != "full" or row.get("selector") not in SELECTORS:
            continue
        label = str(row.get("field"))
        if label not in labels:
            raise ValueError("EPA AQS parent field roster changed")
        key = (labels[label], str(row.get("selector")))
        if key in indexed:
            raise ValueError("duplicate EPA AQS parent row")
        indexed[key] = row
    if len(indexed) != len(FIELD_IDS) * len(SELECTORS):
        raise ValueError("EPA AQS parent row roster changed")
    return indexed


def _blocks(
    candidate: AQSReplay, reference: AQSReplay, mask: np.ndarray,
    *, hours: int, minimum_cells: int,
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    left, right, roster = [], [], []
    block_ids = candidate.target_indices // hours
    for block in np.unique(block_ids):
        selected = block_ids == block
        cells = mask[selected]
        if int(cells.sum()) < minimum_cells:
            continue
        left.append(float(candidate.squared_error[selected][cells].sum()))
        right.append(float(reference.squared_error[selected][cells].sum()))
        roster.append(int(block))
    if not left or any(value <= 0 for value in right):
        raise ValueError("EPA AQS qualifier stratum has no valid paired blocks")
    return np.asarray(left), np.asarray(right), tuple(roster)


def _comparison(
    candidate: AQSReplay, reference: AQSReplay, mask: np.ndarray,
    *, hours: int, minimum_cells: int, minimum_node_cells: int,
    bootstrap_samples: int, seed: int,
) -> dict[str, object]:
    if (
        candidate.action.action_sha256 == ""
        or candidate.target_indices.shape != reference.target_indices.shape
        or not np.array_equal(candidate.target_indices, reference.target_indices)
        or mask.shape != candidate.squared_error.shape
    ):
        raise ValueError("EPA AQS qualifier comparison is not paired")
    target_cells = int(mask.sum())
    if target_cells <= 0:
        raise ValueError("EPA AQS qualifier stratum is empty")
    candidate_sse = float(candidate.squared_error[mask].sum())
    reference_sse = float(reference.squared_error[mask].sum())
    left, right, roster = _blocks(
        candidate, reference, mask, hours=hours, minimum_cells=minimum_cells
    )
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(left), size=(bootstrap_samples, len(left)))
    gains = 1 - left[picks].sum(axis=1) / right[picks].sum(axis=1)
    node_left, node_right = [], []
    for node in range(mask.shape[1]):
        selected = mask[:, node]
        if int(selected.sum()) >= minimum_node_cells:
            node_left.append(float(candidate.squared_error[:, node][selected].sum()))
            node_right.append(float(reference.squared_error[:, node][selected].sum()))
    return {
        "target_cells": target_cells,
        "candidate_mse": candidate_sse / target_cells,
        "reference_mse": reference_sse / target_cells,
        "relative_mse_gain": 1 - candidate_sse / reference_sse,
        "absolute_rmse_improvement_ug_m3": (
            math.sqrt(reference_sse / target_cells)
            - math.sqrt(candidate_sse / target_cells)
        ),
        "paired_block_bootstrap_95": [
            float(np.quantile(gains, 0.025)), float(np.quantile(gains, 0.975))
        ],
        "positive_blocks": int(np.sum(left < right)),
        "blocks": len(left),
        "positive_block_fraction": float(np.mean(left < right)),
        "block_roster": list(roster),
        "positive_nodes": int(np.sum(np.asarray(node_left) < np.asarray(node_right))),
        "nodes_with_minimum_cells": len(node_left),
    }


def _seed(base: int, field: str, selector: str, stratum: str) -> int:
    digest = hashlib.sha256(f"{field}/{selector}/{stratum}".encode()).digest()
    return base + int.from_bytes(digest[:4], "big")


def _passes(row: Mapping[str, object], decision: Mapping[str, object]) -> bool:
    interval = row["paired_block_bootstrap_95"]
    return bool(
        float(row["relative_mse_gain"])
        >= float(decision["minimum_receiver_relative_mse_gain"])
        and float(interval[0]) > 0  # type: ignore[index]
        and float(row["positive_block_fraction"])
        >= float(decision["minimum_positive_block_fraction"])
    )


def evaluate_qualifier_sensitivity(
    traces: Mapping[tuple[str, int], EPAAQSFieldTrace],
    config: Mapping[str, object], parent: Mapping[str, object],
) -> dict[str, object]:
    opportunity = load_opportunity_config()
    parent_rows = _parent_rows(parent, opportunity)
    parent_models = _mapping(parent.get("models"), "parent models")
    matrix = _mapping(config["matrix"], "matrix")
    statistics = _mapping(config["statistics"], "statistics")
    decision = _mapping(config["decision"], "decision")
    replays: dict[tuple[str, str], AQSReplay] = {}
    field_masks: dict[str, Mapping[str, np.ndarray]] = {}
    field_profiles: dict[str, object] = {}
    for raw in _mapping(opportunity["source"], "source")["fields"]:  # type: ignore[index]
        row = _mapping(raw, "field")
        field = str(row["id"])
        fit_key = (str(row["fit_deployment"]), int(row["fit_year"]))
        evaluation_key = (
            str(row["evaluation_deployment"]), int(row["evaluation_year"])
        )
        model = _fit_model(traces[fit_key], opportunity)
        model_row = _mapping(parent_models.get(f"{fit_key[0]}_{fit_key[1]}"), "model")
        if model.sha256 != model_row.get("sha256"):
            raise ValueError("EPA AQS parent model identity changed")
        static = {
            "full": tuple(model_row["fit_static_full_k2"]),
            "diagonal": tuple(model_row["fit_static_diagonal_k2"]),
        }
        trace = traces[evaluation_key]
        for selector in SELECTORS:
            action = build_action_trace(trace, model, selector, static)  # type: ignore[arg-type]
            replay = replay_action_trace(trace, model, action, "full")
            parent_row = parent_rows[(field, selector)]
            if (
                action.action_sha256 != parent_row.get("action_sha256")
                or model.sha256 != parent_row.get("model_sha256")
                or len(action.decision_indices) != parent_row.get("decision_steps")
                or not math.isclose(
                    float(replay.squared_error.mean()), float(parent_row["full_mse"]),
                    rel_tol=1e-12, abs_tol=1e-12,
                )
            ):
                raise ValueError("EPA AQS parent action or replay identity changed")
            replays[(field, selector)] = replay
        targets = replays[(field, SELECTORS[0])].target_indices
        target_qualifiers = trace.qualifiers[targets]
        field_masks[field] = qualifier_masks(target_qualifiers)
        field_profiles[field] = {
            "target_cells": int(target_qualifiers.size),
            "counts": {
                name: int(mask.sum()) for name, mask in field_masks[field].items()
            },
            "qualifier_counts": {
                str(code): int(np.sum(target_qualifiers == code))
                for code in np.unique(target_qualifiers)
            },
            "per_node_marked_fraction": [
                float(np.mean(target_qualifiers[:, node] != ""))
                for node in range(target_qualifiers.shape[1])
            ],
        }
    comparisons: dict[str, dict[str, dict[str, object]]] = {}
    base_seed = int(statistics["bootstrap_seed"])
    for field in FIELD_IDS:
        reference = replays[(field, str(matrix["reference"]))]
        comparisons[field] = {}
        for selector in SELECTORS:
            comparisons[field][selector] = {}
            for stratum in STRATA:
                comparisons[field][selector][stratum] = _comparison(
                    replays[(field, selector)], reference, field_masks[field][stratum],
                    hours=int(statistics["paired_block_hours"]),
                    minimum_cells=int(statistics["minimum_block_target_cells"]),
                    minimum_node_cells=int(statistics["minimum_node_target_cells"]),
                    bootstrap_samples=int(statistics["bootstrap_samples"]),
                    seed=_seed(base_seed, field, selector, stratum),
                )
    primary = str(decision["primary_robustness_stratum"])
    exact = str(matrix["exact_ceiling"])
    exact_pass = all(_passes(comparisons[field][exact][primary], decision) for field in FIELD_IDS)
    bridges = (str(matrix["local_bridge"]), *tuple(matrix["receiver_bridges"]))
    fractions: dict[str, dict[str, dict[str, float | None]]] = {}
    for bridge in bridges:
        fractions[bridge] = {}
        for field in FIELD_IDS:
            fractions[bridge][field] = {}
            for stratum in STRATA:
                ceiling_gain = float(comparisons[field][exact][stratum]["relative_mse_gain"])
                bridge_gain = float(comparisons[field][bridge][stratum]["relative_mse_gain"])
                fractions[bridge][field][stratum] = (
                    bridge_gain / ceiling_gain if ceiling_gain > 0 else None
                )
    receiver_pass = {
        bridge: all(
            _passes(comparisons[field][bridge][primary], decision) for field in FIELD_IDS
        )
        for bridge in tuple(matrix["receiver_bridges"])
    }
    full_bridge = {
        bridge: receiver_pass[bridge] and all(
            fractions[bridge][field][primary] is not None
            and float(fractions[bridge][field][primary])
            >= float(decision["minimum_bridge_fraction_of_exact_gain"])
            for field in FIELD_IDS
        )
        for bridge in tuple(matrix["receiver_bridges"])
    }
    if not exact_pass:
        status = "EPA_AQS_ROUTINE_CURRENT_HEADROOM_NOT_ROBUST"
    elif not any(receiver_pass.values()):
        status = "EPA_AQS_RECEIVER_STATE_SIGNAL_DOES_NOT_SURVIVE_QUALIFIER_STRATIFICATION"
    elif any(full_bridge.values()):
        status = "EPA_AQS_RECEIVER_STATE_SIGNAL_SURVIVES_QUALIFIERS__FULL_BRIDGE"
    else:
        status = "EPA_AQS_RECEIVER_STATE_SIGNAL_SURVIVES_QUALIFIERS__EVENTS_AMPLIFY_BRIDGE"
    qualifier_config = _mapping(config["qualifiers"], "qualifiers")
    return {
        "schema": "autorole.epa_aqs_pm25_qualifier_sensitivity_result",
        "schema_version": 1,
        "id": config["id"],
        "decision": status,
        "official_semantics": {
            "official_table": str(qualifier_config["official_table"]),
            "official_guidance": str(qualifier_config["official_guidance"]),
            "accessed": str(qualifier_config["accessed"]),
            "qa": list(qualifier_config["qa"]),
            "informational": list(qualifier_config["informational"]),
            "request_exclusion": list(qualifier_config["request_exclusion"]),
            "semantics": dict(_mapping(qualifier_config["semantics"], "semantics")),
        },
        "field_profiles": field_profiles,
        "comparisons": comparisons,
        "bridge_fraction_of_exact_gain": fractions,
        "checks": {
            "parent_actions_models_and_all_valid_mse_reproduced": True,
            "routine_exact_headroom_passes_all_fields": exact_pass,
            "routine_receiver_signal_passes": receiver_pass,
            "routine_receiver_full_bridge_passes": full_bridge,
            "qualifier_used_only_for_target_scoring": True,
            "held_2024_values_opened": False,
        },
        "boundaries": dict(_mapping(config["boundaries"], "boundaries")),
    }


def run_qualifier_sensitivity(
    *, config_path: str | Path = DEFAULT_CONFIG,
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> dict[str, object]:
    config = load_qualifier_sensitivity_config(config_path)
    parent = _parent_result(config)
    boundary = load_boundary(DEVELOPMENT_BOUNDARY)
    traces = load_development_fields(boundary, root=data_root)
    result = evaluate_qualifier_sensitivity(traces, config, parent)
    result["config_sha256"] = sha256_path(config_path)
    result["parent_result_sha256"] = _mapping(config["parent"], "parent")["result_sha256"]
    result["development_boundary_sha256"] = sha256_path(DEVELOPMENT_BOUNDARY)
    return result


__all__ = [
    "DEFAULT_CONFIG", "EVENT_CODES", "INFORMATIONAL_CODES", "QA_CODES",
    "REQUEST_EXCLUSION_CODES", "SELECTORS", "STRATA", "evaluate_qualifier_sensitivity",
    "load_qualifier_sensitivity_config", "qualifier_masks", "run_qualifier_sensitivity",
]
