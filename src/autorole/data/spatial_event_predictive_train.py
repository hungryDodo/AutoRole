"""Paired train-only predictive-belief and opportunity matrix."""

from __future__ import annotations

from dataclasses import replace
from itertools import product
from typing import Any, Mapping

import numpy as np

from autorole.data.spatial_event_finite_hop import _attach_protocol, _evaluate, _zero_work
from autorole.data.spatial_event_predictive_config import (
    CANDIDATE_ARMS,
    CELLS,
    FIT_SEEDS,
    PHASES,
    TUNE_SEEDS,
    validate_predictive_belief_config,
)
from autorole.data.spatial_event_predictive_evaluation import evaluate_predictive_matrix
from autorole.data.spatial_event_predictive_models import (
    PredictiveBeliefSpec,
    simulate_predictive_actions,
)
from autorole.data.spatial_event_predictive_protocol import (
    run_predictive_moment_protocol,
    run_predictive_topk_protocol,
)
from autorole.data.spatial_event_protocols import one_byte_scores, run_protocol
from autorole.data.spatial_event_reporter_lease import _cell_assets, _validate_source
from autorole.data.spatial_event_task import (
    PreparedSpatialSource,
    SpatialEventPlan,
    generate_event_plan,
)
from autorole.data.spatial_event_temporal_root_cause_models import (
    materialize_contiguous_temporal_blocks,
)


def _static_row(
    arm: str,
    actions: tuple[tuple[int, ...], ...],
    identity: Mapping[str, Any],
    plan: SpatialEventPlan,
    source: PreparedSpatialSource,
    roster: np.ndarray,
    k: int,
) -> dict[str, Any]:
    row = _evaluate(arm, actions, actions, plan, source, roster, k)
    row.update({
        **identity,
        "admission_eligible": False,
        "diagnostic_role": "static_or_periodic_context",
        "privileged": False,
        "model": None,
        "model_sha256": None,
        "mean_prediction_error_over_sigma": None,
        "belief_update_count": 0,
        "work": {
            "low_rate_sensing_attempts": len(actions) * len(roster),
            **_zero_work(len(roster))["totals"],
        },
        "rich_sensing_requests": len(actions) * k,
        "rich_sensing_realized": len(actions) * k,
        "assignment_failures": 0,
        "integer_adds": 0,
        "integer_multiplies": 0,
        "integer_compares": 0,
        "p95_uplink_latency_us": 0.0,
        "p95_assignment_latency_us": 0.0,
    })
    return row


def _trace_error(
    trace: tuple[dict[str, Any], ...], plan: SpatialEventPlan, *, cadence: int,
) -> float | None:
    errors = []
    for index, item in enumerate(trace):
        prediction = item["prediction_xy"]
        if prediction is None:
            continue
        start = index * cadence + 1
        stop = min(start + cadence, len(plan.signal))
        for target in range(start, stop):
            if plan.active[target]:
                errors.append(float(np.linalg.norm(
                    np.asarray(prediction) - plan.centers_xy[target]
                ) / plan.sigma_m))
    return float(np.mean(errors)) if errors else None


def _paid_row(
    *,
    arm: str,
    codes: np.ndarray,
    identity: Mapping[str, Any],
    plan: SpatialEventPlan,
    source: PreparedSpatialSource,
    roster: np.ndarray,
    coords: np.ndarray,
    tree: object,
    k: int,
    static: tuple[int, ...],
    sentinels: tuple[int, ...],
    base: Mapping[str, Any],
    seed: int,
    cadence: int,
    spec: PredictiveBeliefSpec | None,
) -> dict[str, Any]:
    trigger = int(base["score_codec"]["trigger_code"])
    profile = base["transport"]["profiles"]["no_loss"]
    if arm == "raw_current_spatial_moment":
        protocol = run_protocol(
            "spatial_moment_tree", codes, tree, coords,
            k=k, static=static, sentinels=sentinels, trigger_code=trigger,
            transport_config=base["transport"], loss_config=profile,
            seed=seed, cadence=cadence,
        )
        trace: tuple[dict[str, Any], ...] = ()
    elif arm == "raw_current_exact_topk":
        protocol = run_protocol(
            "exact_tree_topk", codes, tree, coords,
            k=k, static=static, sentinels=sentinels, trigger_code=trigger,
            transport_config=base["transport"], loss_config=profile,
            seed=seed, cadence=cadence,
        )
        trace = ()
    else:
        if spec is None:
            raise ValueError("predictive paid arm lacks its fitted belief")
        execute = (
            run_predictive_topk_protocol if arm.endswith("exact_topk")
            else run_predictive_moment_protocol
        )
        executed = execute(
            arm, codes, tree, coords,
            k=k, static=static, trigger_code=trigger,
            transport_config=base["transport"], loss_config=profile,
            seed=seed, cadence=cadence, sigma_m=plan.sigma_m, spec=spec,
        )
        protocol, trace = executed.protocol, executed.belief_trace
    row = _evaluate(
        arm, protocol.requested_actions, protocol.realized_actions,
        plan, source, roster, k,
    )
    _attach_protocol(row, protocol, len(roster))
    row.update({
        **identity,
        "admission_eligible": arm in CANDIDATE_ARMS,
        "diagnostic_role": (
            "candidate" if arm in CANDIDATE_ARMS
            else "paid_mechanism_or_codec_diagnostic" if arm.startswith((
                "position_only", "kalman_expected_capture",
            ))
            else "strong_raw_reference"
        ),
        "model": None if spec is None else spec.as_dict(),
        "model_sha256": None if spec is None else spec.model_sha256,
        "mean_prediction_error_over_sigma": _trace_error(trace, plan, cadence=cadence),
        "belief_update_count": len(trace),
    })
    return row


def _cadence_oracle_actions(
    plan: SpatialEventPlan,
    roster: np.ndarray,
    *,
    k: int,
    static: tuple[int, ...],
    cadence: int,
) -> tuple[tuple[int, ...], ...]:
    rows = []
    held = static
    for step in range(len(plan.signal) - 1):
        if step % cadence == 0:
            stop = min(step + cadence + 1, len(plan.signal))
            mass = np.abs(plan.signal[step + 1 : stop, roster]).sum(axis=0)
            held = (
                tuple(int(node) for node in np.argsort(-mass, kind="stable")[:k])
                if float(np.max(mass)) > 0.0 else static
            )
        rows.append(held)
    return tuple(rows)


def _privileged_current_center_actions(
    plan: SpatialEventPlan,
    coords: np.ndarray,
    *,
    k: int,
    static: tuple[int, ...],
    cadence: int,
) -> tuple[tuple[int, ...], ...]:
    rows = []
    held = static
    prior_center: np.ndarray | None = None
    prior_step: int | None = None
    prior_event: int | None = None
    velocity = np.zeros(2, dtype=np.float64)
    for step in range(len(plan.signal) - 1):
        if step % cadence == 0:
            if plan.active[step]:
                center = plan.centers_xy[step]
                event_id = int(plan.event_ids[step])
                if prior_center is not None and prior_event == event_id and prior_step is not None:
                    velocity = (center - prior_center) / (step - prior_step)
                else:
                    velocity = np.zeros(2, dtype=np.float64)
                prediction = center + velocity * (cadence + 1.0) / 2.0
                held = tuple(int(node) for node in np.argsort(
                    np.linalg.norm(coords - prediction, axis=1), kind="stable"
                )[:k])
                prior_center, prior_step, prior_event = center.copy(), step, event_id
            else:
                held = static
                prior_center, prior_step, prior_event = None, None, None
                velocity = np.zeros(2, dtype=np.float64)
        rows.append(held)
    return tuple(rows)


def _diagnostic_row(
    arm: str,
    actions: tuple[tuple[int, ...], ...],
    identity: Mapping[str, Any],
    plan: SpatialEventPlan,
    source: PreparedSpatialSource,
    roster: np.ndarray,
    k: int,
) -> dict[str, Any]:
    row = _evaluate(arm, actions, actions, plan, source, roster, k)
    row.update({
        **identity,
        "admission_eligible": False,
        "diagnostic_role": "privileged_current" if arm.startswith("privileged") else "future_oracle",
        "privileged": True,
        "model": None,
        "model_sha256": None,
        "mean_prediction_error_over_sigma": None,
        "belief_update_count": 0,
        "work": _zero_work(len(roster))["totals"],
        "rich_sensing_requests": len(actions) * k,
        "rich_sensing_realized": len(actions) * k,
        "assignment_failures": 0,
        "integer_adds": 0,
        "integer_multiplies": 0,
        "integer_compares": 0,
        "p95_uplink_latency_us": 0.0,
        "p95_assignment_latency_us": 0.0,
    })
    return row


def _spec_grid(config: Mapping[str, Any]) -> dict[str, tuple[PredictiveBeliefSpec, ...]]:
    mechanisms = config["mechanisms"]
    alpha = mechanisms["alpha_beta_grid"]["alpha"]
    beta = mechanisms["alpha_beta_grid"]["beta"]
    processes = mechanisms["kalman_grid"]["process_variance_over_sigma2"]
    observations = mechanisms["kalman_grid"]["observation_variance_over_sigma2"]
    weights = mechanisms["information_gain_weights"]
    return {
        "alpha_beta_exact_topk": tuple(
            PredictiveBeliefSpec(kind="alpha_beta", alpha=float(a), beta=float(b))
            for a, b in product(alpha, beta)
        ),
        "kalman_nearest_exact_topk": tuple(
            PredictiveBeliefSpec(
                kind="kalman_nearest",
                process_variance_over_sigma2=float(q),
                observation_variance_over_sigma2=float(r),
            ) for q, r in product(processes, observations)
        ),
        "kalman_expected_capture_exact_topk": tuple(
            PredictiveBeliefSpec(
                kind="kalman_expected_capture",
                process_variance_over_sigma2=float(q),
                observation_variance_over_sigma2=float(r),
            ) for q, r in product(processes, observations)
        ),
        "kalman_information_gain_exact_topk": tuple(
            PredictiveBeliefSpec(
                kind="kalman_information_gain",
                process_variance_over_sigma2=float(q),
                observation_variance_over_sigma2=float(r),
                information_gain_weight=float(weight),
            ) for q, r, weight in product(processes, observations, weights)
        ),
        "kalman_expected_capture_spatial_moment": tuple(
            PredictiveBeliefSpec(
                kind="kalman_expected_capture",
                process_variance_over_sigma2=float(q),
                observation_variance_over_sigma2=float(r),
            ) for q, r in product(processes, observations)
        ),
    }


def _fit_specs(
    calibration_source: PreparedSpatialSource,
    config: Mapping[str, Any],
    task: Mapping[str, Any],
    base: Mapping[str, Any],
    roster: np.ndarray,
    coords: np.ndarray,
    *,
    k: int,
    static: tuple[int, ...],
) -> tuple[dict[str, PredictiveBeliefSpec], list[dict[str, Any]]]:
    cadence = int(config["paired_matrix"]["cadence_steps"])
    trigger = int(base["score_codec"]["trigger_code"])
    event = task["event_process"]
    validity = config["mechanisms"]["belief_validity"]
    cases = []
    for phase in PHASES:
        shifted = {**event, "first_start_step": int(event["first_start_step"]) + phase}
        for seed in FIT_SEEDS:
            plan = generate_event_plan(
                calibration_source.coords_xy,
                len(calibration_source.native_background),
                calibration_source.sigma_m,
                float(base["pilot_matrix"]["amplitude_sigma"]),
                shifted,
                seed=seed,
            )
            observations = (
                calibration_source.native_background[:, roster] + plan.signal[:, roster]
            )
            codes = one_byte_scores(observations, calibration_source.availability[:, roster])
            cases.append((phase, seed, plan, codes))
    selected: dict[str, PredictiveBeliefSpec] = {}
    rows: list[dict[str, Any]] = []
    for arm, grid in _spec_grid(config).items():
        codec = "exact_topk" if arm.endswith("exact_topk") else "moment"
        candidates = []
        for base_spec in grid:
            spec = replace(
                base_spec,
                minimum_summary_weight=int(validity["minimum_summary_weight"]),
                minimum_contributors=int(validity["minimum_contributors"]),
                reset_after_rejected_cuts=int(validity["reset_after_rejected_cuts"]),
            )
            losses = []
            for _, _, plan, codes in cases:
                actions, _ = simulate_predictive_actions(
                    codes,
                    coords,
                    k=k,
                    fallback=static,
                    cadence=cadence,
                    sigma_m=plan.sigma_m,
                    trigger_code=trigger,
                    spec=spec,
                    codec=codec,
                )
                losses.append(_evaluate(
                    arm, actions, actions, plan, calibration_source, roster, k
                )["mean_loss"])
            row = {
                "mechanism": arm,
                "model": spec.as_dict(),
                "model_sha256": spec.model_sha256,
                "fit_case_count": len(cases),
                "mean_fit_loss": float(np.mean(losses)),
            }
            rows.append(row)
            candidates.append((row["mean_fit_loss"], spec.model_sha256, spec))
        selected[arm] = min(candidates, key=lambda item: (item[0], item[1]))[2]
    return selected, rows


def run_predictive_belief_train(
    source: PreparedSpatialSource,
    config: Mapping[str, Any],
    base: Mapping[str, Any],
    task: Mapping[str, Any],
    temporal_config: Mapping[str, Any],
) -> dict[str, Any]:
    config = validate_predictive_belief_config(config)
    _validate_source(source)
    fraction = config["data_semantics"]["contiguous_calibration_fraction"]
    blocks = materialize_contiguous_temporal_blocks(
        source,
        calibration_numerator=int(fraction["numerator"]),
        calibration_denominator=int(fraction["denominator"]),
        clip_abs=float(temporal_config["data_semantics"]["clip_abs_innovation_sigma"]),
        minimum_observed_per_node=int(
            temporal_config["data_semantics"][
                "minimum_observed_innovations_per_node_per_inner_block"
            ]
        ),
    )
    fit_rows = int(config["data_semantics"]["predictor_fit_rows"])
    if fit_rows > len(blocks.calibration_background):
        raise ValueError("predictive fit rows exceed the contiguous calibration prefix")
    calibration_source = replace(
        source,
        native_background=blocks.calibration_background[:fit_rows].copy(),
        availability=blocks.calibration_availability[:fit_rows].copy(),
        validation_steps=blocks.calibration_steps[:fit_rows].copy(),
    )
    tune_source = replace(
        source,
        native_background=blocks.tune_background,
        availability=blocks.tune_availability,
        validation_steps=blocks.tune_steps,
    )
    event = task["event_process"]
    static_plans = tuple(generate_event_plan(
        source.coords_xy,
        len(blocks.tune_background),
        source.sigma_m,
        float(base["pilot_matrix"]["amplitude_sigma"]),
        event,
        seed=int(seed),
    ) for seed in temporal_config["paired_matrix"]["static_fit_event_seeds"])
    cadence = int(config["paired_matrix"]["cadence_steps"])
    rows: list[dict[str, Any]] = []
    model_rows: dict[str, Any] = {}
    for density, budget_id, expected_k in CELLS:
        cell = {"density": density, "budget_id": budget_id, "expected_k": expected_k}
        roster, coords, k, tree, static, sentinels = _cell_assets(
            tune_source, base, task, cell, static_plans,
        )
        selected_specs, fit_grid = _fit_specs(
            calibration_source,
            config,
            task,
            base,
            roster,
            coords,
            k=k,
            static=static,
        )
        validity = config["mechanisms"]["belief_validity"]
        for arm in ("position_only_spatial_moment", "position_only_exact_topk"):
            selected_specs[arm] = PredictiveBeliefSpec(
                kind="position_only",
                minimum_summary_weight=int(validity["minimum_summary_weight"]),
                minimum_contributors=int(validity["minimum_contributors"]),
                reset_after_rejected_cuts=int(validity["reset_after_rejected_cuts"]),
            )
        cell_key = f"{density}:{budget_id}"
        model_rows[cell_key] = {
            "selected": {
                arm: {**spec.as_dict(), "model_sha256": spec.model_sha256}
                for arm, spec in sorted(selected_specs.items())
            },
            "fit_grid": fit_grid,
        }
        for phase in PHASES:
            shifted = {**event, "first_start_step": int(event["first_start_step"]) + phase}
            for event_seed in TUNE_SEEDS:
                plan = generate_event_plan(
                    source.coords_xy,
                    len(blocks.tune_background),
                    source.sigma_m,
                    float(base["pilot_matrix"]["amplitude_sigma"]),
                    shifted,
                    seed=event_seed,
                )
                observations = tune_source.native_background[:, roster] + plan.signal[:, roster]
                codes = one_byte_scores(observations, tune_source.availability[:, roster])
                identity = {
                    "source_id": source.source_id,
                    "density": density,
                    "budget_id": budget_id,
                    "budget_k": k,
                    "roster_nodes": len(roster),
                    "phase_offset": phase,
                    "event_seed": event_seed,
                    "transport_profile": "no_loss",
                    "cadence_steps": cadence,
                    "background": "outer_train_contiguous_tune_block",
                }
                steps = len(codes) - 1
                static_actions = tuple(static for _ in range(steps))
                round_actions = tuple(tuple(
                    (step * k + offset) % len(roster) for offset in range(k)
                ) for step in range(steps))
                rows.append(_static_row(
                    "static_fit", static_actions, identity, plan, tune_source, roster, k
                ))
                rows.append(_static_row(
                    "round_robin", round_actions, identity, plan, tune_source, roster, k
                ))
                transport_seed = event_seed + int(base["transport"]["transport_seed_offset"])
                for arm in (
                    "raw_current_spatial_moment",
                    "raw_current_exact_topk",
                    "position_only_spatial_moment",
                    "position_only_exact_topk",
                    "kalman_expected_capture_spatial_moment",
                    *CANDIDATE_ARMS,
                ):
                    rows.append(_paid_row(
                        arm=arm,
                        codes=codes,
                        identity=identity,
                        plan=plan,
                        source=tune_source,
                        roster=roster,
                        coords=coords,
                        tree=tree,
                        k=k,
                        static=static,
                        sentinels=sentinels,
                        base=base,
                        seed=transport_seed,
                        cadence=cadence,
                        spec=selected_specs.get(arm),
                    ))
                rows.append(_diagnostic_row(
                    "privileged_current_truth_center",
                    _privileged_current_center_actions(
                        plan, coords, k=k, static=static, cadence=cadence
                    ),
                    identity, plan, tune_source, roster, k,
                ))
                rows.append(_diagnostic_row(
                    "illegal_cadence_action_oracle",
                    _cadence_oracle_actions(
                        plan, roster, k=k, static=static, cadence=cadence
                    ),
                    identity, plan, tune_source, roster, k,
                ))
    if len(rows) != int(config["paired_matrix"]["expected_arm_rows"]):
        raise ValueError("predictive-belief output row count changed")
    evaluation = evaluate_predictive_matrix(rows, config["gate"])
    return {
        "schema": "autorole.spatial-event-predictive-belief-train-result.v1",
        "task_id": config["task_id"],
        "decision": evaluation["decision"],
        "selected_mechanism": evaluation["selected_mechanism"],
        "case_group_count": 120,
        "arm_row_count": len(rows),
        "fit_model_rows": model_rows,
        "data_diagnostics": {
            **blocks.diagnostics,
            "predictor_fit_rows": fit_rows,
            "predictor_fit_case_count_per_cell": len(FIT_SEEDS) * len(PHASES),
        },
        "arm_rows": rows,
        **evaluation,
        "native_train_values_used": True,
        "native_validation_values_used": False,
        "test_partition_used": False,
        "boundaries": dict(config["boundaries"]),
    }


__all__ = ["run_predictive_belief_train"]
