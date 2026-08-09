"""Paired evaluation utilities for periodic and event-triggered role updates."""

from __future__ import annotations

from dataclasses import asdict
from typing import Dict, Mapping, Sequence

from autorole.data.types import SensorGraphData
from autorole.sim.data_replay import SAMPLING_POLICY
from autorole.sim.replay_faults import SignalHoldoutSpec
from autorole.sim.role_transition import RoleUpdateConfig
from autorole.train.replay_evaluation import RealizedResourceCost, evaluate_replay_policy
from autorole.train.replay_manifest import build_replay_schedule_manifest
from autorole.train.replay_policy import ReplayRolePolicy
from autorole.train.replay_topology import ReplayTopologySpec


def role_update_candidates(
    periods: Sequence[int],
    event_thresholds: Sequence[float],
    *,
    min_hold: int,
    max_hold: int,
    hysteresis_ratio: float,
    update_penalty: float,
    switch_penalty: float,
    include_source_ablation: bool = True,
    include_value_ablation: bool = True,
) -> dict[str, RoleUpdateConfig]:
    """Build a deterministic, auditable schedule comparison set."""

    candidates = {
        "every_step": RoleUpdateConfig(
            mode="every_step",
            update_penalty=update_penalty,
            switch_penalty=switch_penalty,
        )
    }
    for period in sorted(set(int(value) for value in periods)):
        if period <= 1:
            raise ValueError("periodic intervals must be greater than one")
        candidates[f"periodic_k{period}"] = RoleUpdateConfig(
            mode="periodic",
            interval=period,
            min_hold=min_hold,
            max_hold=max(max_hold, period),
            update_penalty=update_penalty,
            switch_penalty=switch_penalty,
        )
    for threshold in sorted(set(float(value) for value in event_thresholds)):
        if threshold <= 0:
            raise ValueError("event thresholds must be positive")
        label = f"event_t{threshold:g}"
        candidates[label] = RoleUpdateConfig(
            mode="event",
            min_hold=min_hold,
            max_hold=max_hold,
            sensor_threshold=threshold,
            hidden_threshold=threshold,
            hysteresis_ratio=hysteresis_ratio,
            update_penalty=update_penalty,
            switch_penalty=switch_penalty,
        )
        if include_source_ablation:
            candidates[f"event_local_t{threshold:g}"] = RoleUpdateConfig(
                mode="event",
                min_hold=min_hold,
                max_hold=max_hold,
                sensor_threshold=threshold,
                hidden_threshold=threshold,
                hysteresis_ratio=hysteresis_ratio,
                use_mailbox_change=False,
                update_penalty=update_penalty,
                switch_penalty=switch_penalty,
            )
        if include_value_ablation:
            candidates[f"event_value_t{threshold:g}"] = RoleUpdateConfig(
                mode="event",
                min_hold=min_hold,
                max_hold=max_hold,
                sensor_threshold=threshold,
                hidden_threshold=threshold,
                hysteresis_ratio=hysteresis_ratio,
                use_sensor_mask_change=False,
                use_mailbox_change=False,
                update_penalty=update_penalty,
                switch_penalty=switch_penalty,
            )
    for config in candidates.values():
        config.validate()
    return candidates


def _pareto_names(
    results: Mapping[str, dict], *, quality_metric: str = "auprc"
) -> list[str]:
    """Return AP-versus-effective-cost non-dominated candidates."""

    names = []
    for name, candidate in results.items():
        quality = float(candidate.get(quality_metric, 0.0))
        cost = float(candidate["mean_hardware_cost"]) + float(
            candidate["mean_transition_cost"]
        )
        dominated = any(
            float(other.get(quality_metric, 0.0)) >= quality
            and float(other["mean_hardware_cost"])
            + float(other["mean_transition_cost"])
            <= cost
            and (
                float(other.get(quality_metric, 0.0)) > quality
                or float(other["mean_hardware_cost"])
                + float(other["mean_transition_cost"])
                < cost
            )
            for other_name, other in results.items()
            if other_name != name
        )
        if not dominated:
            names.append(name)
    return sorted(names)


def evaluate_role_update_sweep(
    policy: ReplayRolePolicy,
    data: SensorGraphData,
    cfg: Dict,
    candidates: Mapping[str, RoleUpdateConfig],
    *,
    split: str,
    episodes: int,
    horizon: int,
    seed: int,
    selection_seed: int,
    topology_kind: str,
    topology_seed: int,
    cost_model: RealizedResourceCost,
    device,
    sampling_policy: str = SAMPLING_POLICY,
    topology_spec: ReplayTopologySpec | None = None,
    signal_holdout: SignalHoldoutSpec | None = None,
) -> dict:
    """Evaluate every schedule on exactly the same source windows."""

    if "every_step" not in candidates:
        raise ValueError("role update sweep requires an every_step baseline")
    manifest = build_replay_schedule_manifest(
        data,
        cfg,
        split=split,
        seeds=[seed + episode for episode in range(episodes)],
        horizon=horizon,
        selection_seed=selection_seed,
        topology_kind=topology_kind,
        topology_seed=topology_seed,
        resource_coefficient=cost_model.coefficient,
        resource_weights=cost_model.weights,
        resource_event_weights=cost_model.event_weights,
        resource_normalization_reference_uj=cost_model.normalization_reference_uj,
        sampling_policy=sampling_policy,
        topology_spec=topology_spec,
        signal_holdout=signal_holdout,
    )
    results: dict[str, dict] = {}
    expected_windows = None
    for name, transition in candidates.items():
        evaluation = evaluate_replay_policy(
            policy,
            data,
            cfg,
            split=split,
            episodes=episodes,
            horizon=horizon,
            seed=seed,
            selection_seed=selection_seed,
            topology_kind=topology_kind,
            topology_seed=topology_seed,
            cost_model=cost_model,
            sampling_policy=sampling_policy,
            device=device,
            role_update_config=transition,
            topology_spec=topology_spec,
            signal_holdout=signal_holdout,
        )
        windows = evaluation.pop("source_windows")
        if expected_windows is None:
            expected_windows = windows
        elif windows != expected_windows:
            raise RuntimeError("role schedule candidates resolved different source windows")
        evaluation.pop("run_ids")
        evaluation["config"] = asdict(transition)
        evaluation["effective_cost_proxy"] = float(
            evaluation["mean_hardware_cost"] + evaluation["mean_transition_cost"]
        )
        results[name] = evaluation

    baseline = results["every_step"]
    deltas = {
        name: {
            "auprc": float(result.get("auprc", 0.0) - baseline.get("auprc", 0.0)),
            "reward": float(result["mean_reward"] - baseline["mean_reward"]),
            "reward_with_transition_cost": float(
                result["mean_reward_with_transition_cost"]
                - baseline["mean_reward_with_transition_cost"]
            ),
            "resource_utilization": float(
                result["mean_resource_utilization"]
                - baseline["mean_resource_utilization"]
            ),
            "role_update_rate": float(
                result["role_update_rate"] - baseline["role_update_rate"]
            ),
        }
        for name, result in results.items()
    }
    if signal_holdout is not None:
        for name, result in results.items():
            deltas[name]["held_auprc"] = float(
                result["held_auprc"] - baseline["held_auprc"]
            )
    periodic = {
        name: result
        for name, result in results.items()
        if result["role_update_mode"] in {"every_step", "periodic"}
    }
    rate_matches = {}
    for name, result in results.items():
        if result["role_update_mode"] not in {"event", "hybrid"}:
            continue
        match_name, match = min(
            periodic.items(),
            key=lambda item: abs(
                item[1]["role_update_rate"] - result["role_update_rate"]
            ),
        )
        rate_matches[name] = {
            "periodic_candidate": match_name,
            "absolute_update_rate_gap": abs(
                float(match["role_update_rate"] - result["role_update_rate"])
            ),
            "auprc_delta": float(result.get("auprc", 0.0) - match.get("auprc", 0.0)),
            "reward_with_transition_cost_delta": float(
                result["mean_reward_with_transition_cost"]
                - match["mean_reward_with_transition_cost"]
            ),
        }
    return {
        "claim_scope": "checkpoint_only_schedule_ablation_not_trained_trigger_or_energy",
        "schedule_manifest": manifest,
        "results": results,
        "deltas_from_every_step": deltas,
        "nearest_periodic_by_update_rate": rate_matches,
        "selection_quality_metric": (
            "held_auprc" if signal_holdout is not None else "auprc"
        ),
        "exploratory_ap_cost_pareto": _pareto_names(
            results,
            quality_metric="held_auprc" if signal_holdout is not None else "auprc",
        ),
    }


__all__ = ["evaluate_role_update_sweep", "role_update_candidates"]
