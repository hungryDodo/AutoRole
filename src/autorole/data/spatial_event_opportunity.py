"""Bounded opportunity screen for next-step rich sensing of moving spatial events."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping

import numpy as np

from autorole.data.spatial_event_task import (
    PreparedSpatialSource,
    SpatialEventPlan,
    density_rosters,
    generate_event_plan,
)


LEGAL_ARMS = (
    "train_mass_static",
    "round_robin",
    "local_direct",
    "spatial_tracker",
    "wrong_coordinate_tracker",
)
DIAGNOSTIC_ARMS = ("privileged_current_signal", "illegal_target_oracle")
ALL_ARMS = LEGAL_ARMS + DIAGNOSTIC_ARMS
MAXIMUM_BID_SCORE = 10.0


def _budget_k(budget: Mapping[str, Any], nodes: int) -> int:
    kind = str(budget["kind"])
    value = float(budget["value"])
    if kind == "fixed_k":
        count = int(value)
    elif kind == "fixed_fraction":
        count = int(round(value * nodes))
    else:
        raise ValueError(f"unsupported spatial event budget: {kind}")
    if not 1 <= count < nodes:
        raise ValueError("spatial event budget must select a strict node subset")
    return count


def _top_k(scores: np.ndarray, k: int, fallback: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or len(scores) < k or len(fallback) != k:
        raise ValueError("invalid spatial event ranking")
    finite = np.flatnonzero(np.isfinite(scores))
    ranked = finite[np.argsort(-scores[finite], kind="stable")]
    chosen = list(int(node) for node in ranked[:k])
    for node in np.asarray(fallback, dtype=np.int64):
        if len(chosen) == k:
            break
        if int(node) not in chosen:
            chosen.append(int(node))
    if len(chosen) != k:
        raise RuntimeError("spatial event ranking could not fill its budget")
    return np.asarray(chosen, dtype=np.int64)


def _one_byte_bid_scores(observations: np.ndarray, availability: np.ndarray) -> np.ndarray:
    if observations.shape != availability.shape or not np.all(np.isfinite(observations)):
        raise ValueError("one-byte bid inputs are inconsistent")
    codes = np.rint(
        np.clip(np.abs(observations), 0.0, MAXIMUM_BID_SCORE)
        * (254.0 / MAXIMUM_BID_SCORE)
    ).astype(np.uint8)
    codes = np.where(availability, codes, np.uint8(255))
    return np.where(
        codes == 255, np.nan, codes.astype(np.float64) * (MAXIMUM_BID_SCORE / 254.0)
    )


def _static_subset(
    plans: tuple[SpatialEventPlan, ...],
    roster: np.ndarray,
    k: int,
    train_availability: np.ndarray,
) -> np.ndarray:
    if not plans:
        raise ValueError("spatial event static fit requires at least one trajectory")
    target = sum(
        np.abs(plan.signal[plan.active][:, roster]).sum(axis=0) for plan in plans
    )
    target *= train_availability[roster]
    return roster[np.argsort(-target, kind="stable")[:k]]


def _tracker_actions(
    observations: np.ndarray,
    availability: np.ndarray,
    ranking_coords: np.ndarray,
    roster: np.ndarray,
    k: int,
    fallback: np.ndarray,
) -> np.ndarray:
    if (
        observations.shape != availability.shape
        or ranking_coords.shape != (observations.shape[1], 2)
        or len(np.unique(roster)) != len(roster)
    ):
        raise ValueError("spatial tracker inputs are inconsistent")
    actions = np.empty((len(observations) - 1, k), dtype=np.int64)
    prior_center: np.ndarray | None = None
    prior_velocity = np.zeros(2, dtype=np.float64)
    for step in range(len(actions)):
        local_scores = np.maximum(np.abs(observations[step, roster]) - 2.0, 0.0)
        local_scores = np.where(availability[step, roster], local_scores, 0.0)
        if float(local_scores.sum()) > 0.0:
            center = np.average(ranking_coords[roster], axis=0, weights=local_scores)
            if prior_center is not None:
                prior_velocity = center - prior_center
            prediction = center + prior_velocity
            prior_center = center
            score = -np.linalg.norm(ranking_coords[roster] - prediction, axis=1)
            actions[step] = roster[np.argsort(-score, kind="stable")[:k]]
        else:
            actions[step] = fallback
    return actions


def _arm_actions(
    arm: str,
    background: np.ndarray,
    availability: np.ndarray,
    plan: SpatialEventPlan,
    roster: np.ndarray,
    coords: np.ndarray,
    wrong_coords: np.ndarray,
    k: int,
    static: np.ndarray,
) -> np.ndarray:
    steps = len(plan.signal) - 1
    if arm == "train_mass_static":
        return np.repeat(static[None, :], steps, axis=0)
    if arm == "round_robin":
        return np.asarray(
            [[roster[(step * k + offset) % len(roster)] for offset in range(k)] for step in range(steps)],
            dtype=np.int64,
        )
    observations = background + plan.signal
    delivered_scores = _one_byte_bid_scores(observations, availability)
    if arm == "local_direct":
        rows = []
        for step in range(steps):
            score = np.where(
                availability[step, roster], delivered_scores[step, roster], -np.inf
            )
            local = _top_k(score, k, np.searchsorted(roster, static))
            rows.append(roster[local])
        return np.asarray(rows, dtype=np.int64)
    if arm == "spatial_tracker":
        return _tracker_actions(delivered_scores, availability, coords, roster, k, static)
    if arm == "wrong_coordinate_tracker":
        return _tracker_actions(delivered_scores, availability, wrong_coords, roster, k, static)
    if arm == "privileged_current_signal":
        rows = []
        for step in range(steps):
            score = np.where(availability[step, roster], np.abs(plan.signal[step, roster]), -np.inf)
            rows.append(roster[_top_k(score, k, np.searchsorted(roster, static))])
        return np.asarray(rows, dtype=np.int64)
    if arm == "illegal_target_oracle":
        rows = []
        for step in range(steps):
            score = np.where(
                availability[step + 1, roster], np.abs(plan.signal[step + 1, roster]), -np.inf
            )
            rows.append(roster[_top_k(score, k, np.searchsorted(roster, static))])
        return np.asarray(rows, dtype=np.int64)
    raise ValueError(f"unknown spatial event arm: {arm}")


def _selection_sha(actions: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(actions, dtype="<i8").tobytes()).hexdigest()


def _evaluate_arm(
    arm: str,
    actions: np.ndarray,
    plan: SpatialEventPlan,
    availability: np.ndarray,
    coords: np.ndarray,
    roster: np.ndarray,
    k: int,
) -> dict[str, Any]:
    target_steps = np.arange(1, len(plan.signal), dtype=np.int64)
    active = plan.active[target_steps]
    roster_set = set(int(node) for node in roster)
    if (
        actions.shape != (len(target_steps), k)
        or not np.any(active)
        or any(
            len(set(int(node) for node in row)) != k
            or any(int(node) not in roster_set for node in row)
            for row in actions
        )
    ):
        raise ValueError("spatial event action/target roster changed")
    losses: list[float] = []
    hits: list[float] = []
    fractions: list[float] = []
    distances: list[float] = []
    quadrants: dict[str, list[float]] = {}
    for row, target in enumerate(target_steps):
        if not active[row]:
            continue
        available_nodes = roster[availability[target, roster]]
        truth = np.abs(plan.signal[target])
        oracle_mass = float(np.sort(truth[available_nodes])[-min(k, len(available_nodes)) :].sum())
        selected = actions[row]
        realized = selected[availability[target, selected]]
        captured = float(truth[realized].sum())
        loss = float(np.clip(1.0 - captured / max(oracle_mass, 1e-12), 0.0, 1.0))
        region = roster[
            np.linalg.norm(coords[roster] - plan.centers_xy[target], axis=1) <= plan.sigma_m
        ]
        realized_region = np.intersect1d(realized, region, assume_unique=False)
        nearest = (
            float(np.min(np.linalg.norm(coords[realized] - plan.centers_xy[target], axis=1)))
            if len(realized) else float(np.linalg.norm(np.ptp(coords, axis=0)))
        )
        losses.append(loss)
        hits.append(float(len(realized_region) > 0))
        fractions.append(float(len(realized_region) / max(len(region), 1)))
        distances.append(nearest / plan.sigma_m)
        quadrants.setdefault(plan.quadrants[target], []).append(loss)
    replaced_fraction = np.asarray([
        1.0 - len(set(previous) & set(current)) / k
        for previous, current in zip(actions[:-1], actions[1:], strict=True)
    ])
    entries = k + sum(
        len(set(current) - set(previous))
        for previous, current in zip(actions[:-1], actions[1:], strict=True)
    )
    eligible = arm in LEGAL_ARMS
    attempts = int((len(plan.signal) - 1) * len(roster))
    return {
        "arm": arm,
        "admission_eligible": eligible,
        "privileged": arm in DIAGNOSTIC_ARMS,
        "mean_loss": float(np.mean(losses)),
        "active_target_steps": int(len(losses)),
        "region_hit_rate": float(np.mean(hits)),
        "selected_region_fraction": float(np.mean(fractions)),
        "nearest_reporter_distance_over_sigma": float(np.mean(distances)),
        "per_quadrant_loss": {name: float(np.mean(values)) for name, values in sorted(quadrants.items())},
        "action_change_rate": float(np.mean(replaced_fraction)) if len(replaced_fraction) else 0.0,
        "mean_reporter_dwell_steps": float(len(actions) * k / entries),
        "selection_sha256": _selection_sha(actions),
        "work": None if not eligible else {
            "low_rate_sensing_attempts": attempts,
            "bid_payload_bytes": attempts,
            "rich_sensing_actions": int((len(plan.signal) - 1) * k),
            "dummy_bid_padding_for_static_or_periodic": arm in {"train_mass_static", "round_robin"},
        },
    }


def _relative_gain(reference: float, candidate: float) -> float:
    if not np.isfinite((reference, candidate)).all() or reference < 0.0 or candidate < 0.0:
        raise ValueError("spatial event losses must be finite and non-negative")
    if reference <= 1e-12:
        return 0.0 if candidate <= 1e-12 else -1.0
    return (reference - candidate) / reference


def _summarize_gate(cases: list[dict[str, Any]], gate: Mapping[str, Any]) -> dict[str, Any]:
    grouped: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    identity_fields = (
        "source_id", "density", "budget_id", "background", "amplitude_sigma", "event_seed",
    )
    for row in cases:
        key = tuple(row[name] for name in identity_fields)
        grouped.setdefault(key, {})[str(row["arm"])] = row
    rows = []
    for key, arms in sorted(grouped.items()):
        if set(arms) != set(ALL_ARMS):
            raise ValueError("spatial event case lacks an arm")
        reference_arm = min(
            ("train_mass_static", "round_robin"), key=lambda name: (arms[name]["mean_loss"], name)
        )
        legal_arm = min(
            ("local_direct", "spatial_tracker"), key=lambda name: (arms[name]["mean_loss"], name)
        )
        reference = float(arms[reference_arm]["mean_loss"])
        legal_gain = _relative_gain(reference, float(arms[legal_arm]["mean_loss"]))
        local_direct_gain = _relative_gain(
            reference, float(arms["local_direct"]["mean_loss"])
        )
        tracker_gain = _relative_gain(
            reference, float(arms["spatial_tracker"]["mean_loss"])
        )
        oracle_gain = _relative_gain(reference, float(arms["illegal_target_oracle"]["mean_loss"]))
        privileged_gain = _relative_gain(
            reference, float(arms["privileged_current_signal"]["mean_loss"])
        )
        tracker_spatial_gain = _relative_gain(
            float(arms["wrong_coordinate_tracker"]["mean_loss"]),
            float(arms["spatial_tracker"]["mean_loss"]),
        )
        rows.append({
            **dict(zip(identity_fields, key, strict=True)),
            "reference_arm": reference_arm,
            "reference_loss": reference,
            "best_legal_arm": legal_arm,
            "best_legal_loss": float(arms[legal_arm]["mean_loss"]),
            "legal_gain": legal_gain,
            "local_direct_gain": local_direct_gain,
            "tracker_gain_vs_reference": tracker_gain,
            "privileged_causal_gain": privileged_gain,
            "oracle_gain": oracle_gain,
            "tracker_gain_over_wrong_coordinates": tracker_spatial_gain,
        })
    legal_floor = float(gate["minimum_legal_gain_vs_whole_reference"])
    oracle_floor = float(gate["minimum_oracle_gain_vs_whole_reference"])
    case_fraction = float(gate["minimum_legal_case_fraction"])
    tracker_floor = float(gate["minimum_tracker_gain_over_wrong_coordinates_for_spatial_claim"])
    source_gates: dict[str, dict[str, Any]] = {}
    for source in sorted({str(row["source_id"]) for row in rows}):
        local = [row for row in rows if row["source_id"] == source]
        backgrounds = sorted({str(row["background"]) for row in local})
        passes = sum(float(row["legal_gain"]) >= legal_floor for row in local)
        tracker_passes = sum(
            float(row["tracker_gain_vs_reference"]) >= legal_floor for row in local
        )
        background_gain = {
            name: float(np.mean([
                float(row["legal_gain"]) for row in local if row["background"] == name
            ]))
            for name in backgrounds
        }
        seed_gain = {
            str(seed): float(np.mean([
                float(row["legal_gain"]) for row in local if row["event_seed"] == seed
            ]))
            for seed in sorted({int(row["event_seed"]) for row in local})
        }
        opportunity = all(float(row["oracle_gain"]) >= oracle_floor for row in local)
        legal = passes / len(local) >= case_fraction
        background_positive = all(value > 0.0 for value in background_gain.values())
        tracker_gain = float(np.mean([
            float(row["tracker_gain_over_wrong_coordinates"]) for row in local
        ]))
        tracker_background_gain = {
            name: float(np.mean([
                float(row["tracker_gain_vs_reference"])
                for row in local if row["background"] == name
            ]))
            for name in backgrounds
        }
        tracker_legal = (
            tracker_passes / len(local) >= case_fraction
            and all(value > 0.0 for value in tracker_background_gain.values())
        )
        if opportunity and legal and background_positive:
            source_decision = "GO_SPATIAL" if (
                tracker_legal and tracker_gain >= tracker_floor
            ) else "GO_LOCAL_ONLY"
        else:
            source_decision = "REJECT_SOURCE"
        source_gates[source] = {
            "decision": source_decision,
            "case_count": len(local),
            "oracle_opportunity_all_cases": opportunity,
            "legal_gain_passes": passes,
            "legal_gain_required": int(np.ceil(case_fraction * len(local))),
            "mean_legal_gain": float(np.mean([float(row["legal_gain"]) for row in local])),
            "mean_legal_gain_by_background": background_gain,
            "mean_legal_gain_by_validation_seed": seed_gain,
            "validation_seed_gain_range": [min(seed_gain.values()), max(seed_gain.values())],
            "positive_in_both_backgrounds": background_positive,
            "mean_privileged_causal_gain": float(np.mean([
                float(row["privileged_causal_gain"]) for row in local
            ])),
            "mean_tracker_gain_over_wrong_coordinates": tracker_gain,
            "tracker_gain_passes": tracker_passes,
            "tracker_gain_required": int(np.ceil(case_fraction * len(local))),
            "mean_tracker_gain_vs_reference": float(np.mean([
                float(row["tracker_gain_vs_reference"]) for row in local
            ])),
            "mean_tracker_gain_vs_reference_by_background": tracker_background_gain,
            "tracker_meets_legal_gain_gate": tracker_legal,
        }
    spatial_sources = [name for name, row in source_gates.items() if row["decision"] == "GO_SPATIAL"]
    local_sources = [name for name, row in source_gates.items() if row["decision"] == "GO_LOCAL_ONLY"]
    rejected_sources = [name for name, row in source_gates.items() if row["decision"] == "REJECT_SOURCE"]
    if spatial_sources:
        decision = "GO_PAID_FINITE_HOP_SPATIAL_VALUE_PILOT_SOURCE_SCOPED"
    elif local_sources:
        decision = "NARROW_TO_LOCAL_EVENT_GATING_NO_SPATIAL_CLAIM"
    else:
        decision = "REJECT_COUNTERFACTUAL_TASK_RESEARCH_REAL_LABELLED_SPATIAL_SOURCE"
    return {
        "decision": decision,
        "case_count": len(rows),
        "case_rows": rows,
        "source_gates": source_gates,
        "spatial_sources": spatial_sources,
        "local_only_sources": local_sources,
        "rejected_sources": rejected_sources,
        "mean_tracker_gain_over_wrong_coordinates": float(np.mean([
            float(row["tracker_gain_over_wrong_coordinates"]) for row in rows
        ])),
    }


def run_spatial_event_opportunity(
    prepared: Mapping[str, PreparedSpatialSource], config: Mapping[str, Any]
) -> dict[str, Any]:
    if set(prepared) != set(config["sources"]):
        raise ValueError("prepared spatial source roster differs from the task config")
    cases: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    event = config["event_process"]
    wrong_seed = int(event["wrong_coordinate_seed"])
    for source_id in sorted(prepared):
        source = prepared[source_id]
        if (
            source.source_id != source_id
            or source.channel != config["sources"][source_id]["channel"]
            or source.native_background.shape != source.availability.shape
            or source.resampled_background.shape != source.availability.shape
            or source.native_background.shape[1] != len(source.coords_xy)
            or source.train_pair_availability_rate.shape != (len(source.coords_xy),)
            or np.any((source.train_pair_availability_rate < 0.0)
                      | (source.train_pair_availability_rate > 1.0))
        ):
            raise ValueError("prepared spatial source identity or shape changed")
        rosters = density_rosters(source.coords_xy)
        source_offset = 1009 * list(sorted(prepared)).index(source_id)
        fit = {
            amplitude: tuple(
                generate_event_plan(
                    source.coords_xy, len(source.native_background), source.sigma_m, amplitude,
                    event, seed=int(seed) + source_offset,
                )
                for seed in event["fit_seeds"]
            )
            for amplitude in (float(value) for value in event["peak_amplitudes_in_train_innovation_sigma"])
        }
        validation = {
            amplitude: tuple(
                generate_event_plan(
                    source.coords_xy, len(source.native_background), source.sigma_m, amplitude,
                    event, seed=int(seed) + source_offset,
                )
                for seed in event["validation_seeds"]
            )
            for amplitude in fit
        }
        rng = np.random.default_rng(wrong_seed + source_offset)
        wrong_coords = source.coords_xy[rng.permutation(len(source.coords_xy))]
        source_rows.append({
            "source_id": source_id,
            "channel": source.channel,
            "train_calibrated_node_ids": list(source.node_ids),
            "source_node_indices": list(source.source_node_indices),
            "train_pair_availability_by_node_id": {
                node_id: float(source.train_pair_availability_rate[node])
                for node, node_id in enumerate(source.node_ids)
            },
            "calibration": source.calibration,
            "native_change_diagnostic": source.native_change,
            "density_rosters": {
                name: [source.node_ids[node] for node in nodes] for name, nodes in rosters.items()
            },
            "fit_event_seeds": [int(seed) + source_offset for seed in event["fit_seeds"]],
            "validation_event_seeds": [
                int(seed) + source_offset for seed in event["validation_seeds"]
            ],
        })
        for density, roster_tuple in rosters.items():
            roster = np.asarray(roster_tuple, dtype=np.int64)
            for budget in config["budgets"]:
                k = _budget_k(budget, len(roster))
                for amplitude, plans in validation.items():
                    static = _static_subset(
                        fit[amplitude], roster, k, source.train_pair_availability_rate
                    )
                    for plan in plans:
                        for background_name, background in (
                            ("native_validation", source.native_background),
                            ("train_resampled", source.resampled_background),
                        ):
                            for arm in ALL_ARMS:
                                actions = _arm_actions(
                                    arm, background, source.availability, plan, roster,
                                    source.coords_xy, wrong_coords, k, static,
                                )
                                row = _evaluate_arm(
                                    arm, actions, plan, source.availability,
                                    source.coords_xy, roster, k,
                                )
                                row.update({
                                    "source_id": source_id,
                                    "density": density,
                                    "roster_nodes": int(len(roster)),
                                    "budget_id": str(budget["id"]),
                                    "budget_k": k,
                                    "background": background_name,
                                    "amplitude_sigma": amplitude,
                                    "event_seed": int(plan.seed),
                                    "sigma_m": float(plan.sigma_m),
                                })
                                cases.append(row)
    return {
        "schema": config["schema"],
        "task_id": config["task_id"],
        "development_only": True,
        "synthetic_event_truth": True,
        "test_partition_used": False,
        "sources": source_rows,
        "cases": cases,
        "gate": _summarize_gate(cases, config["gate"]),
        "boundaries": dict(config["boundaries"]),
    }


__all__ = ["ALL_ARMS", "LEGAL_ARMS", "run_spatial_event_opportunity"]
