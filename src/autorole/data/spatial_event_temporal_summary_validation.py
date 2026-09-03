"""No-refit consumed-validation replay for temporal spatial summaries."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from autorole.data.spatial_event_finite_hop import _attach_protocol, _evaluate, _zero_work
from autorole.data.spatial_event_protocols import one_byte_scores, run_protocol
from autorole.data.spatial_event_reporter_lease import _cell_assets, _validate_source
from autorole.data.spatial_event_task import PreparedSpatialSource, generate_event_plan
from autorole.data.spatial_event_temporal_evidence import (
    TemporalEvidenceModel,
    fit_temporal_evidence_models,
    temporal_evidence_codes,
)
from autorole.data.spatial_event_temporal_summary_validation_config import (
    ARMS,
    CELLS,
    PHASES,
    PROFILES,
    VALIDATION_SEEDS,
    validate_temporal_summary_validation_config,
)
from autorole.data.spatial_event_temporal_summary_validation_gate import (
    evaluate_temporal_summary_validation,
)


def causal_node_lag_codes(codes: np.ndarray, lags: tuple[int, ...]) -> np.ndarray:
    """Delay each node's evidence without wraparound or access to future rows."""

    values = np.asarray(codes)
    if (
        values.dtype != np.uint8 or values.ndim != 2 or len(values) < 2
        or len(lags) == 0 or any(type(value) is not int or value < 1 for value in lags)
    ):
        raise ValueError("causal node-lag control requires uint8 time/node codes and positive lags")
    output = np.full_like(values, np.uint8(255))
    for node in range(values.shape[1]):
        lag = lags[node % len(lags)]
        if lag < len(values):
            output[lag:, node] = values[:-lag, node]
    return output


def _frame_bytes(row: Mapping[str, Any]) -> int:
    return int(row["work"]["tx_frame_bytes"]) + int(row["work"]["rx_frame_bytes"])


def _add_static_row(
    rows: list[dict[str, Any]], *, arm: str, actions: tuple[tuple[int, ...], ...],
    identity: Mapping[str, Any], plan: object, source: PreparedSpatialSource,
    roster: np.ndarray, k: int, realized_low_rate: int,
) -> None:
    row = _evaluate(arm, actions, actions, plan, source, roster, k)
    steps = len(actions)
    row.update({
        **identity,
        "admission_eligible": True,
        "privileged": False,
        "work": {
            "low_rate_sensing_attempts": steps * len(roster),
            **_zero_work(len(roster))["totals"],
        },
        "low_rate_sensing_realized": realized_low_rate,
        "temporal_filter_operation_proxy": 0,
        "potential_scheduled_receive_window_us": 0,
        "rich_sensing_requests": steps * k,
        "rich_sensing_realized": steps * k,
        "assignment_failures": 0,
        "integer_adds": 0,
        "integer_multiplies": 0,
        "integer_compares": 0,
        "p95_uplink_latency_us": 0.0,
        "p95_assignment_latency_us": 0.0,
        "model_sha256": None,
    })
    rows.append(row)


def _add_protocol_row(
    rows: list[dict[str, Any]], *, arm: str, protocol: str, codes: np.ndarray,
    identity: Mapping[str, Any], plan: object, source: PreparedSpatialSource,
    roster: np.ndarray, coords: np.ndarray, tree: object, k: int,
    static: tuple[int, ...], sentinels: tuple[int, ...], base: Mapping[str, Any],
    profile: str, seed: int, model: TemporalEvidenceModel | None,
    wrong_coordinate_permutation: np.ndarray | None = None,
) -> None:
    cadence = 8
    result = run_protocol(
        protocol, codes, tree, coords, k=k, static=static, sentinels=sentinels,
        trigger_code=int(base["score_codec"]["trigger_code"]),
        transport_config=base["transport"],
        loss_config=base["transport"]["profiles"][profile], seed=seed,
        wrong_coordinate_permutation=wrong_coordinate_permutation, cadence=cadence,
    )
    row = _evaluate(
        arm, result.requested_actions, result.realized_actions, plan, source, roster, k
    )
    _attach_protocol(row, result, len(roster))
    realized = int(np.count_nonzero(codes[:-1] != 255))
    factor = 0 if model is None else {
        "fir_mean": 3, "ewma": 4, "two_sided_cusum": 6,
    }[model.kind]
    row.update({
        **identity,
        "low_rate_sensing_realized": realized,
        "temporal_filter_operation_proxy": realized * factor,
        "potential_scheduled_receive_window_us": (
            len(range(0, len(result.requested_actions), cadence))
            * sum(tree.depth) * int(base["transport"]["scheduled_receive_window_us"])
        ),
        "model_sha256": None if model is None else model.model_sha256,
        "total_tx_plus_rx_frame_bytes": _frame_bytes(row),
    })
    rows.append(row)


def _validate_parents(
    config: Mapping[str, Any], summary_parent: Mapping[str, Any],
    temporal_parent: Mapping[str, Any],
) -> Mapping[str, Any]:
    expected = config["parents"]["summary_result"]
    if (
        summary_parent.get("schema")
        != "autorole.spatial-event-temporal-summary-fit-result.v1"
        or summary_parent.get("decision")
        != "OPEN_CONSUMED_VALIDATION_TEMPORAL_SUMMARY_WITHOUT_REFIT"
        or summary_parent.get("selected_system_candidate")
        != expected["selected_system_candidate"]
        or summary_parent.get("config_file_sha256")
        != config["parents"]["summary_config"]["sha256"]
        or summary_parent.get("native_validation_values_used") is not False
        or summary_parent.get("validation_event_seeds_used") is not False
        or summary_parent.get("test_partition_used") is not False
    ):
        raise ValueError("temporal-summary fit parent boundary changed")
    if (
        temporal_parent.get("schema")
        != "autorole.spatial-event-temporal-evidence-fit-result.v1"
        or temporal_parent.get("config_file_sha256")
        != "79beee4e14eb984d684b1bd5a3415a6e964a2f79827b4d731c9437d42533db7a"
        or temporal_parent.get("native_validation_values_used") is not False
        or temporal_parent.get("validation_event_seeds_used") is not False
        or temporal_parent.get("test_partition_used") is not False
        or not isinstance(temporal_parent.get("model_rows"), Mapping)
    ):
        raise ValueError("temporal model parent boundary changed")
    return temporal_parent["model_rows"]


def _models_for_cell(
    source: PreparedSpatialSource, roster: np.ndarray, expected_models: Mapping[str, Any],
    cell_id: str,
) -> dict[str, TemporalEvidenceModel]:
    models = fit_temporal_evidence_models(
        source.resampled_background[:, roster], source.availability[:, roster]
    )
    summaries = [model.summary() for model in models]
    if summaries != expected_models.get(cell_id):
        raise ValueError("train-refitted temporal model differs from its parent identity")
    mapped = {model.name: model for model in models}
    if not {"ewma_a3_4", "fir_mean_w4"}.issubset(mapped):
        raise ValueError("validation temporal model roster is incomplete")
    return mapped


def run_temporal_summary_validation(
    source: PreparedSpatialSource, config: Mapping[str, Any], base: Mapping[str, Any],
    task: Mapping[str, Any], summary_parent: Mapping[str, Any],
    temporal_parent: Mapping[str, Any],
) -> dict[str, Any]:
    config = validate_temporal_summary_validation_config(config)
    _validate_source(source)
    expected_models = _validate_parents(config, summary_parent, temporal_parent)
    event = task["event_process"]
    if (
        tuple(int(value) for value in event["validation_seeds"]) != VALIDATION_SEEDS
        or task.get("split", {}).get("test_partition_used") is not False
    ):
        raise ValueError("validation seeds or test boundary changed")
    fit_plans = tuple(
        generate_event_plan(
            source.coords_xy, len(source.native_background), source.sigma_m,
            float(base["pilot_matrix"]["amplitude_sigma"]), event, seed=int(seed),
        )
        for seed in event["fit_seeds"]
    )
    rows: list[dict[str, Any]] = []
    graph_rows, model_rows = [], {}
    for density, budget_id, expected_k in CELLS:
        cell = {"density": density, "budget_id": budget_id, "expected_k": expected_k}
        roster, coords, k, tree, static, sentinels = _cell_assets(
            source, base, task, cell, fit_plans
        )
        cell_id = f"{density}:{budget_id}"
        models = _models_for_cell(source, roster, expected_models, cell_id)
        model_rows[cell_id] = {
            name: models[name].summary() for name in ("ewma_a3_4", "fir_mean_w4")
        }
        graph_rows.append({
            "density": density, "budget_id": budget_id, "nodes": len(roster),
            "budget_k": k, "maximum_tree_hops": tree.maximum_depth,
            "coordinate_sha256": tree.coordinate_sha256,
            "radio_graph_sha256": tree.radio_graph_sha256,
            "data_tree_sha256": tree.data_tree_sha256,
        })
        wrong = np.random.default_rng(
            int(event["wrong_coordinate_seed"]) + len(roster)
        ).permutation(len(roster))
        steps = len(source.native_background) - 1
        static_actions = tuple(static for _ in range(steps))
        round_actions = tuple(
            tuple((step * k + offset) % len(roster) for offset in range(k))
            for step in range(steps)
        )
        availability = source.availability[:, roster]
        realized_low_rate = int(np.count_nonzero(availability[:-1]))
        for phase in PHASES:
            shifted = {
                **event,
                "first_start_step": int(event["first_start_step"]) + phase,
            }
            for event_seed in VALIDATION_SEEDS:
                plan = generate_event_plan(
                    source.coords_xy, len(source.native_background), source.sigma_m,
                    float(base["pilot_matrix"]["amplitude_sigma"]), shifted,
                    seed=event_seed,
                )
                observations = source.native_background[:, roster] + plan.signal[:, roster]
                raw_codes = one_byte_scores(observations, availability)
                ewma_codes = temporal_evidence_codes(
                    observations, availability, models["ewma_a3_4"]
                )
                fir_codes = temporal_evidence_codes(
                    observations, availability, models["fir_mean_w4"]
                )
                lagged_codes = causal_node_lag_codes(
                    ewma_codes, tuple(config["parallel_arms"]["causal_node_lag_steps"])
                )
                for profile in PROFILES:
                    identity = {
                        "source_id": "freiburg_weather",
                        "density": density,
                        "budget_id": budget_id,
                        "budget_k": k,
                        "roster_nodes": len(roster),
                        "phase_offset": phase,
                        "first_start_step": shifted["first_start_step"],
                        "event_seed": event_seed,
                        "transport_profile": profile,
                        "cadence_steps": 8,
                        "background": "native_validation",
                    }
                    for arm, actions in (
                        ("static_fit", static_actions), ("round_robin", round_actions)
                    ):
                        _add_static_row(
                            rows, arm=arm, actions=actions, identity=identity, plan=plan,
                            source=source, roster=roster, k=k,
                            realized_low_rate=realized_low_rate,
                        )
                    seed = event_seed + int(base["transport"]["transport_seed_offset"])
                    protocol_rows = (
                        ("raw_spatial_moment_cadence8", "spatial_moment_tree", raw_codes, None, None),
                        ("raw_exact_topk_cadence8", "exact_tree_topk", raw_codes, None, None),
                        (
                            "primary_ewma_a3_4_spatial_moment_cadence8",
                            "spatial_moment_tree", ewma_codes, models["ewma_a3_4"], None,
                        ),
                        (
                            "diagnostic_ewma_a3_4_exact_topk_cadence8",
                            "exact_tree_topk", ewma_codes, models["ewma_a3_4"], None,
                        ),
                        (
                            "diagnostic_fir_mean_w4_spatial_moment_cadence8",
                            "spatial_moment_tree", fir_codes, models["fir_mean_w4"], None,
                        ),
                        (
                            "control_wrong_coordinate_ewma_a3_4_moment_cadence8",
                            "wrong_coordinate_moment_tree", ewma_codes,
                            models["ewma_a3_4"], wrong,
                        ),
                        (
                            "control_causal_node_lag_ewma_a3_4_moment_cadence8",
                            "spatial_moment_tree", lagged_codes, models["ewma_a3_4"], None,
                        ),
                    )
                    for arm, protocol, codes, model, permutation in protocol_rows:
                        _add_protocol_row(
                            rows, arm=arm, protocol=protocol, codes=codes,
                            identity=identity, plan=plan, source=source, roster=roster,
                            coords=coords, tree=tree, k=k, static=static,
                            sentinels=sentinels, base=base, profile=profile, seed=seed,
                            model=model, wrong_coordinate_permutation=permutation,
                        )
    if len(rows) != config["validation_matrix"]["expected_arm_rows"]:
        raise ValueError("temporal-summary validation arm denominator changed")
    gate = evaluate_temporal_summary_validation(rows, config)
    return {
        "schema": "autorole.spatial-event-temporal-summary-validation-result.v1",
        "task_id": config["task_id"],
        "arm_rows": rows,
        "arm_row_count": len(rows),
        "case_group_count": config["validation_matrix"]["expected_case_groups"],
        "parallel_arm_count": len(ARMS),
        "graph_layers": graph_rows,
        "model_rows": model_rows,
        "gate": gate,
        "decision": gate["decision"],
        "refit_or_reselection_used": False,
        "native_validation_values_used": True,
        "validation_event_seeds_used": True,
        "test_partition_used": False,
        "boundaries": dict(config["boundaries"]),
    }


__all__ = ["causal_node_lag_codes", "run_temporal_summary_validation"]
