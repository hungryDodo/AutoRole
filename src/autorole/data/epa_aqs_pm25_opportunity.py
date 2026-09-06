"""Development-only EPA AQS task-opportunity and root-cause matrix."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml

from autorole.data.epa_aqs_pm25_development import (
    DEFAULT_DATA_ROOT,
    EPAAQSFieldTrace,
    load_boundary,
    load_development_fields,
)
from autorole.data.epa_aqs_pm25_opportunity_model import (
    AQSForecastModel,
    AQSReplay,
    DECODERS,
    SELECTORS,
    build_action_trace,
    fit_forecast_model,
    fit_static_subsets,
    replay_action_trace,
)


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/tasks/epa_aqs_pm25_task_opportunity.yaml"
DEVELOPMENT_BOUNDARY = ROOT / "configs/tasks/epa_aqs_pm25_development_boundary.yaml"
FIELD_IDS = (
    "philadelphia_selection_2022",
    "philadelphia_temporal_replication_2023",
    "chicago_cross_geometry_replication_2023",
    "minneapolis_cross_geometry_replication_2023",
)
CONTROLS = SELECTORS[:6]
BRIDGES = SELECTORS[6:9]


def sha256_path(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def load_opportunity_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, object]:
    config = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")), "config")
    canonical = _mapping(yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8")), "canonical")
    if config != canonical:
        raise ValueError("EPA AQS opportunity config differs from canonical")
    source = _mapping(config.get("source"), "source")
    task = _mapping(config.get("task"), "task")
    model = _mapping(config.get("model"), "model")
    matrix = _mapping(config.get("matrix"), "matrix")
    statistics = _mapping(config.get("statistics"), "statistics")
    decision = _mapping(config.get("decision"), "decision")
    boundaries = _mapping(config.get("boundaries"), "boundaries")
    fields = source.get("fields")
    if not isinstance(fields, list):
        raise ValueError("EPA AQS opportunity fields are missing")
    if (
        config.get("schema") != "autorole.epa_aqs_pm25_task_opportunity"
        or config.get("schema_version") != 1
        or config.get("id") != "epa_aqs_pm25_task_opportunity_v1"
        or config.get("output_json")
        != "outputs/p1r_epa_aqs/epa_aqs_pm25_task_opportunity_v1.json"
        or source.get("development_boundary") != str(DEVELOPMENT_BOUNDARY.relative_to(ROOT))
        or source.get("development_boundary_sha256") != sha256_path(DEVELOPMENT_BOUNDARY)
        or source.get("held_year") != 2024
        or source.get("held_values_opened") is not False
        or tuple(_mapping(row, "field").get("id") for row in fields) != FIELD_IDS
        or task.get("target") != "one_hour_ahead_full_field_PM2_5"
        or task.get("action") != "exactly_two_current_reporters"
        or task.get("complete_three_hour_sequences_only") is not True
        or task.get("fixed_full_target_denominator_per_decision") is not True
        or task.get("reporter_current_cell_is_not_the_target") is not True
        or task.get("standard_values_include_frozen_qualifiers_and_negative_samples") is not True
        or model.get("deployment_specific_fit_only") is not True
        or model.get("no_evaluation_refit") is not True
        or tuple(matrix.get("selectors", ())) != SELECTORS
        or tuple(matrix.get("decoders", ())) != DECODERS
        or int(matrix.get("expected_rows", 0)) != len(FIELD_IDS) * len(SELECTORS) * len(DECODERS)
        or tuple(matrix.get("controls", ())) != CONTROLS
        or tuple(matrix.get("receiver_state_bridges", ())) != SELECTORS[7:9]
        or matrix.get("local_bridge") != SELECTORS[6]
        or matrix.get("current_action_space_ceiling") != SELECTORS[9]
        or matrix.get("future_oracle") != SELECTORS[10]
        or int(statistics.get("paired_block_hours", 0)) != 168
        or int(statistics.get("minimum_paired_block_decision_steps", 0)) != 24
        or int(statistics.get("bootstrap_samples", 0)) < 1000
        or decision.get("selection_field") != FIELD_IDS[0]
        or boundaries.get("no_2024_outcome_access") is not True
        or boundaries.get("ideal_global_topk_or_exact_selection_is_not_deployable") is not True
    ):
        raise ValueError("EPA AQS opportunity boundary changed")
    return dict(config)


def _field_rows(config: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    rows = _mapping(config["source"], "source")["fields"]
    return tuple(_mapping(row, "field") for row in rows)  # type: ignore[arg-type]


def _model(
    trace: EPAAQSFieldTrace, config: Mapping[str, object]
) -> AQSForecastModel:
    row = _mapping(config["model"], "model")
    return fit_forecast_model(
        trace,
        ridge=float(row["ridge"]),
        measurement_fraction=float(row["measurement_variance_fraction_of_process_diagonal"]),
        minimum_variance=float(row["minimum_variance"]),
        maximum_spectral_radius=float(row["maximum_spectral_radius"]),
    )


def _profile(trace: EPAAQSFieldTrace) -> dict[str, object]:
    values, observed = trace.values, trace.observed
    complete = observed.all(axis=1)
    pairwise, differences = [], []
    for left in range(values.shape[1]):
        for right in range(left + 1, values.shape[1]):
            common = observed[:, left] & observed[:, right]
            if int(common.sum()) >= 48:
                correlation = float(np.corrcoef(
                    values[common, left], values[common, right]
                )[0, 1])
                if math.isfinite(correlation):
                    pairwise.append(correlation)
            paired = (
                observed[:-1, left] & observed[1:, left]
                & observed[:-1, right] & observed[1:, right]
            )
            if int(paired.sum()) >= 48:
                delta_left = values[1:, left][paired] - values[:-1, left][paired]
                delta_right = values[1:, right][paired] - values[:-1, right][paired]
                correlation = float(np.corrcoef(delta_left, delta_right)[0, 1])
                if math.isfinite(correlation):
                    differences.append(correlation)
    runs = []
    for node in range(values.shape[1]):
        length = 0
        for available in observed[:, node]:
            if available:
                if length:
                    runs.append(length)
                    length = 0
            else:
                length += 1
        if length:
            runs.append(length)
    standardized_pca = None
    if int(complete.sum()) >= 48:
        matrix = values[complete] - values[complete].mean(axis=0)
        matrix /= np.maximum(matrix.std(axis=0), 1e-12)
        singular = np.linalg.svd(matrix, compute_uv=False)
        standardized_pca = float(singular[0] ** 2 / np.sum(singular**2))
    return {
        "deployment": trace.deployment,
        "year": trace.year,
        "nodes": values.shape[1],
        "observed_cells": int(observed.sum()),
        "observed_fraction": float(observed.mean()),
        "complete_hours": int(complete.sum()),
        "complete_three_hour_decisions": int(
            np.sum(complete[:-2] & complete[1:-1] & complete[2:])
        ),
        "per_node_observed_fraction_min_max": [
            float(observed.mean(axis=0).min()), float(observed.mean(axis=0).max())
        ],
        "raw_pair_correlation_median": (
            None if not pairwise else float(np.median(pairwise))
        ),
        "difference_pair_correlation_median": (
            None if not differences else float(np.median(differences))
        ),
        "standardized_complete_field_pca1_fraction": standardized_pca,
        "missing_run_hours_p50_p95_max": [
            float(np.quantile(runs, 0.5)), float(np.quantile(runs, 0.95)), int(max(runs))
        ],
        "method_counts": trace.audit.get("method_counts"),
        "qualifier_counts": trace.audit.get("qualifier_counts"),
        "negative_values": trace.audit.get("negative_values"),
        "held_values_opened": False,
    }


def _fit_change_threshold(trace: EPAAQSFieldTrace, quantile: float) -> float:
    paired = trace.observed[:-1].all(axis=1) & trace.observed[1:].all(axis=1)
    changes = np.mean(np.abs(trace.values[1:][paired] - trace.values[:-1][paired]), axis=1)
    if len(changes) < 48 or not 0 < quantile < 1:
        raise ValueError("EPA AQS change threshold fit is invalid")
    return float(np.quantile(changes, quantile))


def _blocks(
    replay: AQSReplay, hours: int, minimum_steps: int
) -> list[dict[str, object]]:
    result = []
    for block in np.unique(replay.target_indices // hours):
        selected = replay.target_indices // hours == block
        if int(selected.sum()) < minimum_steps:
            continue
        squared = replay.squared_error[selected]
        absolute = replay.absolute_error[selected]
        result.append({
            "block": int(block), "steps": int(selected.sum()), "n": int(squared.size),
            "sse": float(squared.sum()), "sae": float(absolute.sum()),
        })
    return result


def _summary(
    replay: AQSReplay, trace: EPAAQSFieldTrace,
    change_threshold: float, block_hours: int, minimum_block_steps: int,
) -> dict[str, object]:
    action = replay.action
    targets = replay.target_indices
    changes = np.mean(
        np.abs(trace.values[targets] - trace.values[targets - 1]), axis=1
    ) >= change_threshold
    counts = np.zeros(trace.values.shape[1], dtype=np.int64)
    for selected in action.selected:
        counts[list(selected)] += 1
    switches = sum(left != right for left, right in zip(action.selected, action.selected[1:]))
    probabilities = counts[counts > 0] / counts.sum()
    entropy = float(-np.sum(probabilities * np.log(probabilities)) / math.log(len(counts)))
    squared, absolute = replay.squared_error, replay.absolute_error
    return {
        "field": f"{trace.deployment}_{trace.year}",
        "selector": action.selector,
        "decoder": replay.decoder,
        "action_sha256": action.action_sha256,
        "model_sha256": action.model_sha256,
        "decision_steps": len(targets),
        "target_cells": int(squared.size),
        "full_mse": float(squared.mean()),
        "full_rmse": float(np.sqrt(squared.mean())),
        "full_mae": float(absolute.mean()),
        "high_change_threshold_ug_m3": change_threshold,
        "high_change_steps": int(changes.sum()),
        "high_change_mse": float(squared[changes].mean()),
        "per_node_mse": [float(row) for row in squared.mean(axis=0)],
        "per_node_mae": [float(row) for row in absolute.mean(axis=0)],
        "reports": action.reports,
        "minimum_sensing_ops": action.minimum_sensing_ops,
        "padded_all_sensing_ops": action.padded_all_sensing_ops,
        "uses_all_current_values": action.uses_all_current_values,
        "privileged": action.privileged,
        "noncausal": action.noncausal,
        "task_admission_eligible": action.admission_eligible,
        "selection_changes": switches,
        "selection_change_rate": switches / max(len(action.selected) - 1, 1),
        "reports_by_node": counts.tolist(),
        "report_concentration_max_fraction": float(counts.max() / counts.sum()),
        "normalized_report_entropy": entropy,
        "paired_blocks": _blocks(replay, block_hours, minimum_block_steps),
    }


def _comparison(
    candidate: AQSReplay, reference: AQSReplay,
    candidate_summary: Mapping[str, object], reference_summary: Mapping[str, object],
    *, block_hours: int, minimum_block_steps: int,
    bootstrap_samples: int, seed: int,
) -> dict[str, object]:
    if (
        candidate.decoder != "full" or reference.decoder != "full"
        or not np.array_equal(candidate.target_indices, reference.target_indices)
        or candidate.squared_error.shape != reference.squared_error.shape
    ):
        raise ValueError("EPA AQS comparison is not paired")
    left_blocks = _blocks(candidate, block_hours, minimum_block_steps)
    right_blocks = _blocks(reference, block_hours, minimum_block_steps)
    if [row["block"] for row in left_blocks] != [row["block"] for row in right_blocks]:
        raise ValueError("EPA AQS comparison block roster changed")
    left_sse = np.asarray([row["sse"] for row in left_blocks])
    right_sse = np.asarray([row["sse"] for row in right_blocks])
    if np.any(right_sse <= 0):
        raise ValueError("EPA AQS reference block loss is invalid")
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(left_sse), size=(bootstrap_samples, len(left_sse)))
    boot = 1 - left_sse[picks].sum(axis=1) / right_sse[picks].sum(axis=1)
    candidate_mse = float(candidate_summary["full_mse"])
    reference_mse = float(reference_summary["full_mse"])
    node_left = candidate.squared_error.sum(axis=0)
    node_right = reference.squared_error.sum(axis=0)
    return {
        "candidate": candidate.action.selector,
        "reference": reference.action.selector,
        "relative_mse_gain": 1 - candidate_mse / reference_mse,
        "absolute_rmse_improvement_ug_m3": (
            float(reference_summary["full_rmse"]) - float(candidate_summary["full_rmse"])
        ),
        "relative_mae_gain": (
            1 - float(candidate_summary["full_mae"]) / float(reference_summary["full_mae"])
        ),
        "relative_high_change_mse_gain": (
            1 - float(candidate_summary["high_change_mse"])
            / float(reference_summary["high_change_mse"])
        ),
        "paired_block_bootstrap_95": [
            float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
        ],
        "positive_blocks": int(np.sum(left_sse < right_sse)),
        "blocks": len(left_sse),
        "positive_block_fraction": float(np.mean(left_sse < right_sse)),
        "positive_nodes": int(np.sum(node_left < node_right)),
        "nodes": len(node_left),
        "minimum_sensing_ratio": (
            int(candidate_summary["minimum_sensing_ops"])
            / int(reference_summary["minimum_sensing_ops"])
        ),
        "same_reports": candidate_summary["reports"] == reference_summary["reports"],
    }


def _comparison_seed(base: int, field: str, selector: str) -> int:
    suffix = hashlib.sha256(f"{field}/{selector}".encode()).digest()
    return base + int.from_bytes(suffix[:4], "big")


def _passes(
    comparison: Mapping[str, object], decision: Mapping[str, object]
) -> bool:
    return bool(
        float(comparison["relative_mse_gain"])
        >= float(decision["minimum_ceiling_relative_mse_gain"])
        and float(comparison["paired_block_bootstrap_95"][0]) > 0  # type: ignore[index]
        and float(comparison["positive_block_fraction"])
        >= float(decision["minimum_positive_block_fraction"])
    )


def evaluate_opportunity(
    traces: Mapping[tuple[str, int], EPAAQSFieldTrace],
    config: Mapping[str, object],
) -> dict[str, object]:
    statistics = _mapping(config["statistics"], "statistics")
    matrix = _mapping(config["matrix"], "matrix")
    decision = _mapping(config["decision"], "decision")
    models: dict[tuple[str, int], AQSForecastModel] = {}
    static: dict[tuple[str, int], Mapping[str, tuple[int, int]]] = {}
    replays: dict[tuple[str, str, str], AQSReplay] = {}
    summaries: dict[tuple[str, str, str], dict[str, object]] = {}
    thresholds: dict[tuple[str, int], float] = {}
    for row in _field_rows(config):
        field_id = str(row["id"])
        fit_key = (str(row["fit_deployment"]), int(row["fit_year"]))
        evaluation_key = (
            str(row["evaluation_deployment"]), int(row["evaluation_year"])
        )
        if fit_key not in traces or evaluation_key not in traces:
            raise ValueError(f"EPA AQS opportunity field is missing: {field_id}")
        fit_trace, evaluation = traces[fit_key], traces[evaluation_key]
        if fit_key not in models:
            models[fit_key] = _model(fit_trace, config)
        model = models[fit_key]
        if fit_key not in static:
            static[fit_key] = fit_static_subsets(fit_trace, model)
        thresholds.setdefault(
            fit_key,
            _fit_change_threshold(
                fit_trace, float(statistics["change_threshold_fit_quantile"])
            ),
        )
        actions = {
            selector: build_action_trace(evaluation, model, selector, static[fit_key])
            for selector in SELECTORS
        }
        for selector, action in actions.items():
            for decoder in DECODERS:
                replay = replay_action_trace(evaluation, model, action, decoder)
                key = (field_id, selector, decoder)
                replays[key] = replay
                summaries[key] = _summary(
                    replay, evaluation, thresholds[fit_key],
                    int(statistics["paired_block_hours"]),
                    int(statistics["minimum_paired_block_decision_steps"]),
                )
            if summaries[(field_id, selector, "full")]["action_sha256"] != summaries[
                (field_id, selector, "diagonal")
            ]["action_sha256"]:
                raise RuntimeError("EPA AQS decoders did not replay one action trace")
    selection = str(decision["selection_field"])
    reference = min(
        CONTROLS,
        key=lambda selector: (
            float(summaries[(selection, selector, "full")]["full_mse"]), selector
        ),
    )
    comparisons: dict[str, dict[str, object]] = {}
    base_seed = int(statistics["bootstrap_seed"])
    for field_id in FIELD_IDS:
        comparisons[field_id] = {}
        for selector in SELECTORS:
            key = (field_id, selector, "full")
            reference_key = (field_id, reference, "full")
            comparisons[field_id][selector] = _comparison(
                replays[key], replays[reference_key], summaries[key], summaries[reference_key],
                block_hours=int(statistics["paired_block_hours"]),
                minimum_block_steps=int(statistics["minimum_paired_block_decision_steps"]),
                bootstrap_samples=int(statistics["bootstrap_samples"]),
                seed=_comparison_seed(base_seed, field_id, selector),
            )
    ceiling = str(matrix["current_action_space_ceiling"])
    exact_pass = all(_passes(comparisons[field][ceiling], decision) for field in FIELD_IDS)
    exact_gains = {
        field: float(comparisons[field][ceiling]["relative_mse_gain"])
        for field in FIELD_IDS
    }
    bridge_fraction = {}
    for selector in BRIDGES:
        bridge_fraction[selector] = {
            field: (
                float(comparisons[field][selector]["relative_mse_gain"]) / exact_gains[field]
                if exact_gains[field] > 0 else None
            )
            for field in FIELD_IDS
        }
    threshold = float(decision["minimum_bridge_fraction_of_exact_gain"])
    bridge_pass = {
        selector: all(
            bridge_fraction[selector][field] is not None
            and float(bridge_fraction[selector][field]) >= threshold
            and float(comparisons[field][selector]["paired_block_bootstrap_95"][0]) > 0  # type: ignore[index]
            for field in FIELD_IDS
        )
        for selector in BRIDGES
    }
    if not exact_pass:
        status = "EPA_AQS_NO_ROBUST_CURRENT_ACTION_SPACE_HEADROOM__AUDIT_NATIVE_OUTAGES"
    elif bridge_pass[SELECTORS[6]]:
        status = "EPA_AQS_LOCAL_INNOVATION_BRIDGES_CURRENT_HEADROOM"
    elif any(bridge_pass[row] for row in SELECTORS[7:9]):
        status = "EPA_AQS_RECEIVER_STATE_BRIDGES_CURRENT_HEADROOM__DISTILL_NEXT"
    else:
        status = "EPA_AQS_GLOBAL_CURRENT_HEADROOM__LOCAL_AND_RECEIVER_BRIDGES_INCOMPLETE"
    decoder_effects = {
        field: {
            selector: {
                "full_vs_diagonal_mse_gain": (
                    1 - float(summaries[(field, selector, "full")]["full_mse"])
                    / float(summaries[(field, selector, "diagonal")]["full_mse"])
                ),
                "same_action_sha256": summaries[(field, selector, "full")]["action_sha256"]
                == summaries[(field, selector, "diagonal")]["action_sha256"],
            }
            for selector in SELECTORS
        }
        for field in FIELD_IDS
    }
    return {
        "schema": "autorole.epa_aqs_pm25_task_opportunity_result",
        "schema_version": 1,
        "id": config["id"],
        "decision": status,
        "strongest_control_selected_on_philadelphia_2022": reference,
        "models": {
            f"{key[0]}_{key[1]}": {
                "sha256": model.sha256, "fit_pairs": model.fit_pairs,
                "spectral_radius": model.spectral_radius,
                "fit_static_full_k2": list(static[key]["full"]),
                "fit_static_diagonal_k2": list(static[key]["diagonal"]),
                "change_threshold_ug_m3": thresholds[key],
            }
            for key, model in sorted(models.items())
        },
        "source_profiles": {
            f"{key[0]}_{key[1]}": _profile(trace) for key, trace in sorted(traces.items())
        },
        "rows": [summaries[key] for key in sorted(summaries)],
        "comparisons_to_frozen_control": comparisons,
        "decoder_effects": decoder_effects,
        "bridge_fraction_of_exact_gain": bridge_fraction,
        "checks": {
            "current_exact_passes_all_fields": exact_pass,
            "bridge_passes": bridge_pass,
            "rows": len(summaries),
            "expected_rows": int(matrix["expected_rows"]),
            "all_decoder_pairs_share_actions": all(
                row["same_action_sha256"]
                for field in decoder_effects.values() for row in field.values()
            ),
            "held_2024_values_opened": False,
        },
        "boundaries": dict(_mapping(config["boundaries"], "boundaries")),
    }


def run_opportunity_experiment(
    *, config_path: str | Path = DEFAULT_CONFIG,
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> dict[str, object]:
    config = load_opportunity_config(config_path)
    boundary = load_boundary(DEVELOPMENT_BOUNDARY)
    traces = load_development_fields(boundary, root=data_root)
    result = evaluate_opportunity(traces, config)
    if result["checks"]["rows"] != result["checks"]["expected_rows"]:  # type: ignore[index]
        raise RuntimeError("EPA AQS opportunity row count changed")
    result["config_sha256"] = sha256_path(config_path)
    result["development_boundary_sha256"] = sha256_path(DEVELOPMENT_BOUNDARY)
    result["development_archive_sha256"] = [
        row["sha256"] for row in _mapping(boundary["source"], "source")["archives"]  # type: ignore[index]
    ]
    return result


__all__ = [
    "DEFAULT_CONFIG", "FIELD_IDS", "evaluate_opportunity", "load_opportunity_config",
    "run_opportunity_experiment", "sha256_path",
]
