"""Paired train-only matrix for temporal data-semantics root-cause localization."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping

import numpy as np

from autorole.data.spatial_event_finite_hop import _attach_protocol, _evaluate, _zero_work
from autorole.data.spatial_event_protocols import one_byte_scores, run_protocol
from autorole.data.spatial_event_reporter_lease import _cell_assets, _validate_source
from autorole.data.spatial_event_task import PreparedSpatialSource, generate_event_plan
from autorole.data.spatial_event_temporal_root_cause_config import (
    ARMS,
    CELLS,
    DECODERS,
    PHASES,
    TUNE_SEEDS,
    validate_temporal_root_cause_config,
)
from autorole.data.spatial_event_temporal_root_cause_models import (
    MODEL_NAMES,
    fit_temporal_root_cause_models,
    materialize_contiguous_temporal_blocks,
    temporal_root_cause_codes,
)


def _gain(reference: float, candidate: float) -> float:
    return (reference - candidate) / max(reference, 1.0e-12)


def _frame_bytes(row: Mapping[str, Any]) -> int:
    work = row["work"]
    return int(work["tx_frame_bytes"]) + int(work["rx_frame_bytes"])


def _listen_us(row: Mapping[str, Any]) -> int:
    return int(row["work"]["scheduled_receive_window_us"])


def _static_row(
    arm: str, actions: tuple[tuple[int, ...], ...], identity: Mapping[str, Any],
    plan: object, source: PreparedSpatialSource, roster: np.ndarray, k: int,
) -> dict[str, Any]:
    row = _evaluate(arm, actions, actions, plan, source, roster, k)
    row.update({
        **identity, "mechanism": arm, "decoder": None,
        "admission_eligible": False, "diagnostic_role": "static_context_only",
        "work": {"low_rate_sensing_attempts": len(actions) * len(roster),
                 **_zero_work(len(roster))["totals"]},
        "rich_sensing_requests": len(actions) * k,
        "rich_sensing_realized": len(actions) * k,
        "assignment_failures": 0,
        "integer_adds": 0, "integer_multiplies": 0, "integer_compares": 0,
        "p95_uplink_latency_us": 0.0, "p95_assignment_latency_us": 0.0,
        "model_sha256": None, "background_false_activation_rate": None,
    })
    return row


def _protocol_row(
    *, mechanism: str, decoder: str, codes: np.ndarray, identity: Mapping[str, Any],
    plan: object, source: PreparedSpatialSource, roster: np.ndarray, coords: np.ndarray,
    tree: object, k: int, static: tuple[int, ...], sentinels: tuple[int, ...],
    base: Mapping[str, Any], seed: int, model_sha256: str | None,
    background_false_activation_rate: float,
) -> dict[str, Any]:
    result = run_protocol(
        decoder, codes, tree, coords, k=k, static=static, sentinels=sentinels,
        trigger_code=int(base["score_codec"]["trigger_code"]),
        transport_config=base["transport"],
        loss_config=base["transport"]["profiles"]["no_loss"],
        seed=seed, cadence=8,
    )
    arm = f"{mechanism}:{decoder}"
    row = _evaluate(
        arm, result.requested_actions, result.realized_actions, plan, source, roster, k,
    )
    _attach_protocol(row, result, len(roster))
    row.update({
        **identity, "mechanism": mechanism, "decoder": decoder,
        "admission_eligible": mechanism in MODEL_NAMES[1:] and decoder == "spatial_moment_tree",
        "diagnostic_role": (
            "candidate" if mechanism in MODEL_NAMES[1:] and decoder == "spatial_moment_tree"
            else "iid_data_semantics_control" if mechanism == MODEL_NAMES[0]
            else "raw_reference" if mechanism == "raw_current"
            else "decoder_diagnostic"
        ),
        "model_sha256": model_sha256,
        "background_false_activation_rate": background_false_activation_rate,
        "total_tx_plus_rx_frame_bytes": _frame_bytes(row),
        "actual_scheduled_receive_window_us": _listen_us(row),
    })
    return row


def _paired_comparisons(
    rows: list[dict[str, Any]], gate: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    keys = ("density", "budget_id", "phase_offset", "event_seed")
    groups: dict[tuple[object, ...], dict[str, dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row[name] for name in keys)
        if row["arm"] in groups.setdefault(key, {}):
            raise ValueError("temporal root-cause case contains a duplicate arm")
        groups[key][row["arm"]] = row
    if len(groups) != 120 or any(set(arms) != set(ARMS) for arms in groups.values()):
        raise ValueError("temporal root-cause matrix is incomplete")
    comparisons = []
    for key, arms in sorted(groups.items()):
        raw_names = ("raw_current:spatial_moment_tree", "raw_current:exact_tree_topk")
        reference_name = min(raw_names, key=lambda name: (arms[name]["mean_loss"], name))
        reference = arms[reference_name]
        context_name = min(
            ("static_fit", "round_robin"),
            key=lambda name: (arms[name]["mean_loss"], name),
        )
        context = arms[context_name]
        raw_moment = arms["raw_current:spatial_moment_tree"]
        denominators = {int(row["active_target_steps"]) for row in arms.values()}
        if len(denominators) != 1:
            raise ValueError("paired temporal arms do not share the active denominator")
        for mechanism in MODEL_NAMES:
            candidate = arms[f"{mechanism}:spatial_moment_tree"]
            exact = arms[f"{mechanism}:exact_tree_topk"]
            comparisons.append({
                **dict(zip(keys, key, strict=True)), "mechanism": mechanism,
                "reference_arm": reference_name, "reference_loss": reference["mean_loss"],
                "candidate_loss": candidate["mean_loss"],
                "task_gain": _gain(reference["mean_loss"], candidate["mean_loss"]),
                "strongest_static_or_round_arm": context_name,
                "strongest_static_or_round_loss": context["mean_loss"],
                "raw_moment_vs_static_or_round_gain": _gain(
                    context["mean_loss"], raw_moment["mean_loss"],
                ),
                "candidate_vs_static_or_round_gain": _gain(
                    context["mean_loss"], candidate["mean_loss"],
                ),
                "phase_zero": key[2] == 0,
                "candidate_frame_bytes": _frame_bytes(candidate),
                "reference_frame_bytes": _frame_bytes(reference),
                "candidate_listen_us": _listen_us(candidate),
                "reference_listen_us": _listen_us(reference),
                "case_frame_nonincrease": _frame_bytes(candidate) <= _frame_bytes(reference),
                "case_listen_nonincrease": _listen_us(candidate) <= _listen_us(reference),
                "exact_decoder_loss": exact["mean_loss"],
                "moment_minus_exact_gain": _gain(candidate["mean_loss"], exact["mean_loss"]),
                "background_false_activation_rate": candidate[
                    "background_false_activation_rate"
                ],
                "active_target_steps": candidate["active_target_steps"],
            })
    summaries = []
    for mechanism in MODEL_NAMES:
        local = [row for row in comparisons if row["mechanism"] == mechanism]
        phase_rows = [{
            "phase_offset": phase,
            "mean_task_gain": float(np.mean([
                row["task_gain"] for row in local if row["phase_offset"] == phase
            ])),
        } for phase in PHASES]
        seed_rows = [{
            "event_seed": seed,
            "mean_task_gain": float(np.mean([
                row["task_gain"] for row in local if row["event_seed"] == seed
            ])),
        } for seed in TUNE_SEEDS]
        cell_rows = []
        for density, budget, _ in CELLS:
            subset = [
                row for row in local
                if row["density"] == density and row["budget_id"] == budget
            ]
            cell_rows.append({
                "density": density, "budget_id": budget,
                "mean_task_gain": float(np.mean([row["task_gain"] for row in subset])),
            })
        total_candidate_frames = sum(row["candidate_frame_bytes"] for row in local)
        total_reference_frames = sum(row["reference_frame_bytes"] for row in local)
        total_candidate_listen = sum(row["candidate_listen_us"] for row in local)
        total_reference_listen = sum(row["reference_listen_us"] for row in local)
        mean_gain = float(np.mean([row["task_gain"] for row in local]))
        positive_phases = sum(row["mean_task_gain"] > 0.0 for row in phase_rows)
        positive_seeds = sum(row["mean_task_gain"] > 0.0 for row in seed_rows)
        positive_cells = sum(row["mean_task_gain"] > 0.0 for row in cell_rows)
        phase_zero_gain = phase_rows[0]["mean_task_gain"]
        frame_nonincrease = total_candidate_frames <= total_reference_frames
        listen_nonincrease = total_candidate_listen <= total_reference_listen
        passed = bool(
            mechanism in MODEL_NAMES[1:]
            and mean_gain >= float(gate["minimum_mean_task_gain"])
            and (phase_zero_gain >= 0.0 if gate["require_nonnegative_phase_zero_gain"] else True)
            and positive_phases >= int(gate["minimum_positive_phase_count"])
            and positive_seeds >= int(gate["minimum_positive_seed_count"])
            and positive_cells >= int(gate["minimum_positive_cell_count"])
            and frame_nonincrease and listen_nonincrease
        )
        summaries.append({
            "mechanism": mechanism, "mean_task_gain": mean_gain,
            "worst_phase_gain": min(row["mean_task_gain"] for row in phase_rows),
            "phase_zero_gain": phase_zero_gain, "positive_phase_count": positive_phases,
            "positive_seed_count": positive_seeds, "positive_cell_count": positive_cells,
            "phase_rows": phase_rows, "seed_rows": seed_rows, "cell_rows": cell_rows,
            "pooled_frame_byte_reduction": 1.0 - total_candidate_frames / max(total_reference_frames, 1),
            "pooled_listen_reduction": 1.0 - total_candidate_listen / max(total_reference_listen, 1),
            "frame_nonincrease_case_count": sum(row["case_frame_nonincrease"] for row in local),
            "listen_nonincrease_case_count": sum(row["case_listen_nonincrease"] for row in local),
            "mean_moment_minus_exact_gain": float(np.mean([
                row["moment_minus_exact_gain"] for row in local
            ])),
            "mean_task_gain_vs_static_or_round": float(np.mean([
                row["candidate_vs_static_or_round_gain"] for row in local
            ])),
            "mean_background_false_activation_rate": float(np.mean([
                row["background_false_activation_rate"] for row in local
            ])),
            "passed": passed,
        })
    return comparisons, summaries


def _root_cause(
    comparisons: list[dict[str, Any]], summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    by_name = {row["mechanism"]: row for row in summaries}
    iid = by_name["iid_resampled_ewma_a3_4"]
    contiguous = by_name["contiguous_ewma_a3_4"]
    combined = by_name["contiguous_shewhart_ewma_a3_4"]
    contiguous_candidates = [by_name[name] for name in MODEL_NAMES[1:]]
    best_context_candidate = max(
        contiguous_candidates,
        key=lambda row: (row["mean_task_gain_vs_static_or_round"], row["mechanism"]),
    )
    one_per_case = [
        row for row in comparisons if row["mechanism"] == MODEL_NAMES[0]
    ]
    return {
        "contiguous_minus_iid_ewma_mean_gain_points": (
            contiguous["mean_task_gain"] - iid["mean_task_gain"]
        ),
        "contiguous_minus_iid_false_activation_rate": (
            contiguous["mean_background_false_activation_rate"]
            - iid["mean_background_false_activation_rate"]
        ),
        "combined_minus_ewma_mean_gain_points": (
            combined["mean_task_gain"] - contiguous["mean_task_gain"]
        ),
        "combined_minus_ewma_phase_zero_gain_points": (
            combined["phase_zero_gain"] - contiguous["phase_zero_gain"]
        ),
        "fir_minus_ewma_mean_gain_points": (
            by_name["contiguous_fir_mean_w4"]["mean_task_gain"]
            - contiguous["mean_task_gain"]
        ),
        "ar1_cusum_minus_ewma_mean_gain_points": (
            by_name["contiguous_ar1_residual_cusum_d0_5"]["mean_task_gain"]
            - contiguous["mean_task_gain"]
        ),
        "raw_moment_minus_best_static_round_mean_gain": float(np.mean([
            row["raw_moment_vs_static_or_round_gain"] for row in one_per_case
        ])),
        "best_contiguous_minus_best_static_round": {
            "mechanism": best_context_candidate["mechanism"],
            "mean_task_gain": best_context_candidate["mean_task_gain_vs_static_or_round"],
        },
    }


def run_temporal_root_cause_train(
    source: PreparedSpatialSource, config: Mapping[str, Any],
    base: Mapping[str, Any], task: Mapping[str, Any],
) -> dict[str, Any]:
    config = validate_temporal_root_cause_config(config)
    _validate_source(source)
    fraction = config["data_semantics"]["calibration_fraction"]
    blocks = materialize_contiguous_temporal_blocks(
        source, calibration_numerator=int(fraction["numerator"]),
        calibration_denominator=int(fraction["denominator"]),
        clip_abs=float(config["data_semantics"]["clip_abs_innovation_sigma"]),
        minimum_observed_per_node=int(
            config["data_semantics"][
                "minimum_observed_innovations_per_node_per_inner_block"
            ]
        ),
    )
    tune_source = replace(
        source, native_background=blocks.tune_background,
        availability=blocks.tune_availability, validation_steps=blocks.tune_steps,
    )
    event = task["event_process"]
    static_plans = tuple(generate_event_plan(
        source.coords_xy, len(blocks.tune_background), source.sigma_m,
        float(base["pilot_matrix"]["amplitude_sigma"]), event, seed=int(seed),
    ) for seed in config["paired_matrix"]["static_fit_event_seeds"])
    rows, model_rows = [], {}
    for density, budget_id, expected_k in CELLS:
        cell = {"density": density, "budget_id": budget_id, "expected_k": expected_k}
        roster, coords, k, tree, static, sentinels = _cell_assets(
            tune_source, base, task, cell, static_plans,
        )
        calibration = blocks.calibration_background[:, roster]
        calibration_mask = blocks.calibration_availability[:, roster]
        tune_background = blocks.tune_background[:, roster]
        tune_mask = blocks.tune_availability[:, roster]
        models = fit_temporal_root_cause_models(
            calibration, calibration_mask,
            iid_seed=int(config["mechanisms"]["iid_resample_seed"]),
            node_keys=tuple(
                int(source.source_node_indices[int(node)]) for node in roster
            ),
        )
        model_rows[f"{density}:{budget_id}"] = [model.summary() for model in models]
        background_codes = {
            "raw_current": one_byte_scores(tune_background, tune_mask),
            **{
                model.name: temporal_root_cause_codes(tune_background, tune_mask, model)
                for model in models
            },
        }
        for phase in PHASES:
            shifted = {**event, "first_start_step": int(event["first_start_step"]) + phase}
            for event_seed in TUNE_SEEDS:
                plan = generate_event_plan(
                    source.coords_xy, len(blocks.tune_background), source.sigma_m,
                    float(base["pilot_matrix"]["amplitude_sigma"]), shifted,
                    seed=event_seed,
                )
                identity = {
                    "source_id": source.source_id, "density": density,
                    "budget_id": budget_id, "budget_k": k, "roster_nodes": len(roster),
                    "phase_offset": phase, "event_seed": event_seed,
                    "transport_profile": "no_loss", "cadence_steps": 8,
                    "background": "outer_train_contiguous_tune_block",
                }
                steps = len(tune_background) - 1
                static_actions = tuple(static for _ in range(steps))
                round_actions = tuple(
                    tuple((step * k + offset) % len(roster) for offset in range(k))
                    for step in range(steps)
                )
                rows.append(_static_row(
                    "static_fit", static_actions, identity, plan, tune_source, roster, k,
                ))
                rows.append(_static_row(
                    "round_robin", round_actions, identity, plan, tune_source, roster, k,
                ))
                observations = tune_background + plan.signal[:, roster]
                model_lookup = {model.name: model for model in models}
                codes = {
                    "raw_current": one_byte_scores(observations, tune_mask),
                    **{
                        name: temporal_root_cause_codes(observations, tune_mask, model)
                        for name, model in model_lookup.items()
                    },
                }
                transport_seed = event_seed + int(base["transport"]["transport_seed_offset"])
                for mechanism in ("raw_current",) + MODEL_NAMES:
                    false_rate = float(np.mean(
                        background_codes[mechanism][tune_mask]
                        > int(base["score_codec"]["trigger_code"])
                    ))
                    for decoder in DECODERS:
                        rows.append(_protocol_row(
                            mechanism=mechanism, decoder=decoder, codes=codes[mechanism],
                            identity=identity, plan=plan, source=tune_source, roster=roster,
                            coords=coords, tree=tree, k=k, static=static, sentinels=sentinels,
                            base=base, seed=transport_seed,
                            model_sha256=(
                                None if mechanism == "raw_current"
                                else model_lookup[mechanism].model_sha256
                            ),
                            background_false_activation_rate=false_rate,
                        ))
    if len(rows) != int(config["paired_matrix"]["expected_arm_rows"]):
        raise ValueError("temporal root-cause output row count changed")
    comparisons, summaries = _paired_comparisons(rows, config["gate"])
    candidates = [row for row in summaries if row["passed"]]
    selected = min(candidates, key=lambda row: (
        -row["worst_phase_gain"], -row["mean_task_gain"],
        -row["pooled_frame_byte_reduction"], row["mechanism"],
    ), default=None)
    if selected is not None:
        decision = "SELECT_CONTIGUOUS_MECHANISM_FOR_CONSUMED_VALIDATION_REPLAY"
    elif max(row["mean_task_gain"] for row in summaries[1:]) > summaries[0]["mean_task_gain"]:
        decision = "CONTIGUOUS_SEMANTICS_IMPROVED_MECHANISM_BUT_GATE_FAILED"
    else:
        decision = "TEMPORAL_MECHANISMS_FAIL_PIVOT_NATIVE_OREBRO_EVENT_TASK"
    return {
        "schema": "autorole.spatial-event-temporal-root-cause-train-result.v1",
        "task_id": config["task_id"], "decision": decision,
        "selected_mechanism": None if selected is None else selected["mechanism"],
        "case_group_count": 120, "arm_row_count": len(rows),
        "data_diagnostics": blocks.diagnostics, "model_rows": model_rows,
        "arm_rows": rows, "paired_comparisons": comparisons,
        "mechanism_summaries": summaries,
        "root_cause": _root_cause(comparisons, summaries),
        "native_train_values_used": True, "native_validation_values_used": False,
        "test_partition_used": False, "boundaries": dict(config["boundaries"]),
    }


__all__ = ["run_temporal_root_cause_train"]
