"""Train-only Freiburg current-score spatial-likelihood root-cause matrix."""

from __future__ import annotations

from dataclasses import replace
import hashlib
from typing import Any, Mapping

import numpy as np

from autorole.data.spatial_event_finite_hop import _evaluate
from autorole.data.spatial_event_predictive_train import _privileged_current_center_actions
from autorole.data.spatial_event_protocols import one_byte_scores
from autorole.data.spatial_event_reporter_lease import _cell_assets, _validate_source
from autorole.data.spatial_event_spatial_likelihood_config import (
    ARMS,
    CELLS,
    FIT_SEEDS,
    PHASES,
    TUNE_SEEDS,
    validate_spatial_likelihood_config,
)
from autorole.data.spatial_event_spatial_likelihood_evaluation import (
    evaluate_spatial_likelihood_matrix,
)
from autorole.data.spatial_event_task import (
    PreparedSpatialSource,
    SpatialEventPlan,
    generate_event_plan,
)
from autorole.data.spatial_event_temporal_root_cause_models import (
    materialize_contiguous_temporal_blocks,
)
from autorole.data.spatial_rank_likelihood import (
    FittedRankLikelihood,
    RankLikelihoodSpec,
    fit_rank_likelihood,
    rank_likelihood_costs,
)


def _array_bytes(values: np.ndarray, dtype: str) -> bytes:
    return np.ascontiguousarray(values, dtype=dtype).tobytes()


def _environment_sha(
    plan: SpatialEventPlan,
    background: np.ndarray,
    availability: np.ndarray,
    roster: np.ndarray,
) -> str:
    digest = hashlib.sha256()
    digest.update(_array_bytes(plan.signal, "<f8"))
    digest.update(_array_bytes(plan.active, "|b1"))
    digest.update(_array_bytes(plan.centers_xy, "<f8"))
    digest.update(_array_bytes(background, "<f8"))
    digest.update(_array_bytes(availability, "|b1"))
    digest.update(_array_bytes(roster, "<i8"))
    return digest.hexdigest()


def _top_entries(row: np.ndarray, *, k: int, trigger: int) -> np.ndarray:
    valid = np.flatnonzero((row != 255) & (row > trigger))
    return np.asarray(
        sorted(valid.tolist(), key=lambda node: (-int(row[node]), int(node)))[:k],
        dtype=np.int64,
    )


def _fill_budget(nodes: np.ndarray, fallback: tuple[int, ...], k: int) -> tuple[int, ...]:
    selected: list[int] = []
    for node in (*nodes.tolist(), *fallback):
        if int(node) not in selected:
            selected.append(int(node))
        if len(selected) == k:
            break
    if len(selected) != k:
        raise RuntimeError("spatial-likelihood action could not fill its fixed budget")
    return tuple(selected)


def _nearest(center: np.ndarray, coords: np.ndarray, k: int) -> tuple[int, ...]:
    return tuple(int(node) for node in np.argsort(
        np.linalg.norm(coords - center, axis=1), kind="stable"
    )[:k])


def _template_center(
    row: np.ndarray, nodes: np.ndarray, coords: np.ndarray, sigma_m: float,
) -> np.ndarray:
    distance = np.linalg.norm(
        coords[:, None, :] - coords[nodes][None, :, :], axis=2
    )
    expected = np.exp(-0.5 * np.square(distance / sigma_m))
    observed = row[nodes].astype(np.float64)
    costs = np.empty(len(coords), dtype=np.float64)
    for candidate, profile in enumerate(expected):
        design = np.column_stack((np.ones(len(profile)), profile))
        coefficients = np.linalg.lstsq(design, observed, rcond=None)[0]
        coefficients[1] = max(float(coefficients[1]), 0.0)
        costs[candidate] = float(np.mean(np.square(observed - design @ coefficients)))
    return coords[int(np.argmin(costs))]


def estimate_topk_center(
    arm: str,
    row: np.ndarray,
    nodes: np.ndarray,
    coords: np.ndarray,
    *,
    trigger: int,
    sigma_m: float,
    model: FittedRankLikelihood | None,
) -> np.ndarray | None:
    if len(nodes) < 2:
        return None
    weights = row[nodes].astype(np.float64) - trigger
    if arm == "topk_weighted_centroid":
        return np.average(coords[nodes], axis=0, weights=weights)
    if arm == "topk_weighted_medoid":
        distance = np.linalg.norm(
            coords[:, None, :] - coords[nodes][None, :, :], axis=2
        )
        return coords[int(np.argmin(distance @ weights))]
    if arm == "topk_gaussian_template":
        return _template_center(row, nodes, coords, sigma_m)
    if arm.startswith("topk_rank_"):
        if model is None:
            raise ValueError("rank spatial-likelihood arm lacks its fitted model")
        costs = rank_likelihood_costs(
            model, row[nodes].astype(np.float64), observed_nodes=nodes
        )
        return coords[int(np.argmin(costs))]
    raise ValueError(f"unsupported spatial-likelihood estimator: {arm}")


def simulate_spatial_likelihood_actions(
    arm: str,
    codes: np.ndarray,
    coords: np.ndarray,
    *,
    k: int,
    fallback: tuple[int, ...],
    cadence: int,
    trigger: int,
    sigma_m: float,
    model: FittedRankLikelihood | None = None,
) -> tuple[tuple[tuple[int, ...], ...], tuple[dict[str, Any], ...]]:
    matrix = np.asarray(codes)
    points = np.asarray(coords, dtype=np.float64)
    if (
        arm not in ARMS[:-1]
        or matrix.ndim != 2
        or matrix.dtype != np.uint8
        or matrix.shape[1] != len(points)
        or len(matrix) < 2
        or not 1 <= k < len(points)
        or len(fallback) != k
        or cadence < 1
    ):
        raise ValueError("spatial-likelihood simulation inputs changed")
    held = tuple(fallback)
    actions: list[tuple[int, ...]] = []
    trace: list[dict[str, Any]] = []
    for step, row in enumerate(matrix[:-1]):
        if step % cadence == 0:
            nodes = _top_entries(row, k=k, trigger=trigger)
            if arm == "direct_current_exact_topk":
                center = None
                held = _fill_budget(nodes, fallback, k)
            else:
                center = estimate_topk_center(
                    arm, row, nodes, points, trigger=trigger, sigma_m=sigma_m, model=model
                )
                held = tuple(fallback) if center is None else _nearest(center, points, k)
            trace.append({
                "step": step,
                "summary_entries": nodes.tolist(),
                "estimated_center_xy": None if center is None else center.tolist(),
                "selected": list(held),
            })
        actions.append(held)
    return tuple(actions), tuple(trace)


def _fit_models(
    source: PreparedSpatialSource,
    roster: np.ndarray,
    coords: np.ndarray,
    config: Mapping[str, Any],
    base: Mapping[str, Any],
    task: Mapping[str, Any],
) -> dict[str, FittedRankLikelihood]:
    cadence = int(config["paired_matrix"]["cadence_steps"])
    event = task["event_process"]
    pure_rows: list[np.ndarray] = []
    native_rows: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    targets: list[int] = []
    for phase in PHASES:
        shifted = {**event, "first_start_step": int(event["first_start_step"]) + phase}
        for seed in FIT_SEEDS:
            plan = generate_event_plan(
                source.coords_xy,
                len(source.native_background),
                source.sigma_m,
                float(base["pilot_matrix"]["amplitude_sigma"]),
                shifted,
                seed=seed,
            )
            mask = source.availability[:, roster]
            pure = one_byte_scores(plan.signal[:, roster], mask)
            native = one_byte_scores(
                source.native_background[:, roster] + plan.signal[:, roster], mask
            )
            for step in range(0, len(pure) - 1, cadence):
                if plan.active[step] and int(np.sum(mask[step])) >= 2:
                    pure_rows.append(pure[step].astype(np.float64))
                    native_rows.append(native[step].astype(np.float64))
                    masks.append(mask[step].copy())
                    targets.append(int(np.argmin(np.linalg.norm(
                        coords - plan.centers_xy[step], axis=1
                    ))))
    common = {
        "target_nodes": np.asarray(targets, dtype=np.int64),
        "coordinates": coords,
        "observation_mask": np.asarray(masks, dtype=bool),
    }
    return {
        "topk_rank_pure_d2": fit_rank_likelihood(
            np.asarray(pure_rows), spec=RankLikelihoodSpec(2), **common
        ),
        "topk_rank_native_d2": fit_rank_likelihood(
            np.asarray(native_rows), spec=RankLikelihoodSpec(2), **common
        ),
        "topk_rank_native_node_bias_d2": fit_rank_likelihood(
            np.asarray(native_rows), spec=RankLikelihoodSpec(2, node_bias=True), **common
        ),
    }


def _center_error(
    trace: tuple[dict[str, Any], ...], plan: SpatialEventPlan,
) -> float | None:
    errors = [
        float(np.linalg.norm(np.asarray(row["estimated_center_xy"]) - plan.centers_xy[row["step"]])
              / plan.sigma_m)
        for row in trace
        if row["estimated_center_xy"] is not None and plan.active[row["step"]]
    ]
    return float(np.mean(errors)) if errors else None


def _compute_proxy(arm: str, cuts: int, nodes: int, k: int) -> int:
    if arm == "direct_current_exact_topk":
        return cuts * max(k - 1, 0)
    if arm == "topk_weighted_centroid":
        return cuts * (6 * k + nodes)
    if arm == "topk_weighted_medoid":
        return cuts * (nodes * k * 5 + nodes)
    if arm == "topk_gaussian_template":
        return cuts * (nodes * k * 12 + nodes)
    if arm.startswith("topk_rank_"):
        return cuts * (nodes * k * 8 + nodes)
    return 0


def run_spatial_likelihood_train(
    source: PreparedSpatialSource,
    config: Mapping[str, Any],
    base: Mapping[str, Any],
    task: Mapping[str, Any],
    temporal_config: Mapping[str, Any],
) -> dict[str, Any]:
    config = validate_spatial_likelihood_config(config)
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
    fit_rows = int(config["data_semantics"]["likelihood_fit_rows"])
    calibration = replace(
        source,
        native_background=blocks.calibration_background[:fit_rows].copy(),
        availability=blocks.calibration_availability[:fit_rows].copy(),
        validation_steps=blocks.calibration_steps[:fit_rows].copy(),
    )
    tune = replace(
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
    trigger = int(base["score_codec"]["trigger_code"])
    rows: list[dict[str, Any]] = []
    model_rows: dict[str, Any] = {}
    for density, budget_id, expected_k in CELLS:
        cell = {"density": density, "budget_id": budget_id, "expected_k": expected_k}
        roster, coords, k, _, static, _ = _cell_assets(
            tune, base, task, cell, static_plans
        )
        models = _fit_models(calibration, roster, coords, config, base, task)
        model_rows[f"{density}:{budget_id}"] = {
            name: {
                "model_sha256": model.model_sha256,
                "fit_row_count": model.fit_row_count,
                "fit_observation_count": model.fit_observation_count,
                "fit_residual_mse": model.fit_residual_mse,
                "spec": model.spec.__dict__,
            }
            for name, model in models.items()
        }
        for phase in PHASES:
            shifted = {**event, "first_start_step": int(event["first_start_step"]) + phase}
            for event_seed in TUNE_SEEDS:
                plan = generate_event_plan(
                    source.coords_xy,
                    len(tune.native_background),
                    source.sigma_m,
                    float(base["pilot_matrix"]["amplitude_sigma"]),
                    shifted,
                    seed=event_seed,
                )
                local_background = tune.native_background[:, roster]
                local_availability = tune.availability[:, roster]
                codes = one_byte_scores(
                    local_background + plan.signal[:, roster], local_availability
                )
                environment = _environment_sha(
                    plan, local_background, local_availability, roster
                )
                for arm in ARMS[:-1]:
                    actions, trace = simulate_spatial_likelihood_actions(
                        arm,
                        codes,
                        coords,
                        k=k,
                        fallback=static,
                        cadence=cadence,
                        trigger=trigger,
                        sigma_m=plan.sigma_m,
                        model=models.get(arm),
                    )
                    row = _evaluate(arm, actions, actions, plan, tune, roster, k)
                    row.update({
                        "density": density,
                        "budget_id": budget_id,
                        "budget_k": k,
                        "phase_offset": phase,
                        "event_seed": event_seed,
                        "environment_sha256": environment,
                        "summary_codec": "analytic_current_exact_topk",
                        "model_sha256": None if arm not in models else models[arm].model_sha256,
                        "mean_current_center_error_over_sigma": _center_error(trace, plan),
                        "compute_proxy_ops": _compute_proxy(arm, len(trace), len(coords), k),
                        "admission_eligible": False,
                        "diagnostic_only": True,
                    })
                    rows.append(row)
                privileged = _privileged_current_center_actions(
                    plan, coords, k=k, static=static, cadence=cadence
                )
                row = _evaluate(
                    "privileged_current_center", privileged, privileged, plan, tune, roster, k
                )
                row.update({
                    "density": density,
                    "budget_id": budget_id,
                    "budget_k": k,
                    "phase_offset": phase,
                    "event_seed": event_seed,
                    "environment_sha256": environment,
                    "summary_codec": None,
                    "model_sha256": None,
                    "mean_current_center_error_over_sigma": 0.0,
                    "compute_proxy_ops": 0,
                    "admission_eligible": False,
                    "diagnostic_only": True,
                    "privileged": True,
                })
                rows.append(row)
    if len(rows) != int(config["paired_matrix"]["expected_arm_rows"]):
        raise ValueError("spatial-likelihood output row count changed")
    evaluation = evaluate_spatial_likelihood_matrix(rows, config["gate"])
    return {
        "schema": "autorole.spatial-event-spatial-likelihood-train-result.v1",
        "task_id": config["task_id"],
        "case_group_count": 120,
        "arm_row_count": len(rows),
        "fit_models": model_rows,
        "data_diagnostics": {
            **blocks.diagnostics,
            "likelihood_fit_rows": fit_rows,
        },
        "arm_rows": rows,
        **evaluation,
        "native_train_values_used": True,
        "native_validation_values_used": False,
        "test_partition_used": False,
        "boundaries": dict(config["boundaries"]),
    }


__all__ = [
    "estimate_topk_center", "run_spatial_likelihood_train",
    "simulate_spatial_likelihood_actions",
]
