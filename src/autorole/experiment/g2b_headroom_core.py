"""Pure G2b h1 policies and strict, explicitly unbound metric recomputation.

This module does not roll out the simulator and cannot bind a scientific result.  It
implements the frozen p24/p34 references, the causal prior-only EWMA policy, and every
declared preflight functional so that later authoritative evidence can be recomputed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from types import MappingProxyType
from typing import Final

from autorole.experiment.g2b_persistent_fault_contract import COST_COMPONENTS
from autorole.experiment.g2b_persistent_fault_simulator import EPISODE_STEPS
from autorole.experiment.g2b_persistent_fault_simulator_ledger import NodeAction, ScheduleBinding
from autorole.experiment.g2b_persistent_fault_simulator_runtime import (
    ActorObservation,
    NO_MESSAGE_AGE,
)


REFERENCE_IDS: Final = ("fixed_budget_static_h1_p24", "fixed_budget_static_h1_p34")
CANDIDATE_ID: Final = "causal_ack_mask_ewma_h1"
METHOD_IDS: Final = (*REFERENCE_IDS, CANDIDATE_ID)
PATH_BY_METHOD: Final = dict(zip(REFERENCE_IDS, ("p24", "p34"), strict=True))
SEEDS: Final = (101, 103, 107)
EPISODES_PER_SEED: Final = 32
REMOTE_PATHS: Final = ("p24", "p34")
FAULT_CLASSES: Final = ("no_fault", "persistent_sensor_dropout", "persistent_link_impairment")
ZERO_ROLE: Final = (0.0,) * 5
EWMA_ALPHA: Final = 0.125
INITIAL_DELIVERY: Final = 0.98
TASK_GAIN_MIN: Final = 0.08
RECOVERY_GAIN_MIN: Final = 0.10
JOINT_SEED_WINS_MIN: Final = 2
COST_INCREASE_MAX: Final = 0.02


def _sha(value: object, name: str) -> str:
    if type(value) is not str or len(value) != 64 or value.lower() != value:
        raise ValueError(f"{name} must be lowercase SHA-256")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"{name} must be lowercase SHA-256") from error
    return value


def _finite(value: object, name: str, *, minimum: float = 0.0) -> float:
    if type(value) not in (int, float) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result) or result < minimum:
        raise ValueError(f"{name} must be a finite number >= {minimum}")
    return result


def _xy_series(
    value: object, name: str, *, allow_missing: bool
) -> tuple[tuple[float, float] | None, ...]:
    if not isinstance(value, tuple) or len(value) != EPISODE_STEPS:
        raise ValueError(f"{name} must contain exactly {EPISODE_STEPS} steps")
    output: list[tuple[float, float] | None] = []
    for row in value:
        if row is None and allow_missing:
            output.append(None)
            continue
        if not isinstance(row, tuple) or len(row) != 2:
            raise ValueError(f"{name} rows must be two-value tuples")
        point = tuple(_finite(item, name) for item in row)
        if any(item > 1.0 for item in point):
            raise ValueError(f"{name} coordinates must be inside the closed unit square")
        output.append(point)  # type: ignore[arg-type]
    return tuple(output)


def _counterfactual_key(binding: ScheduleBinding) -> tuple[object, ...]:
    return (
        binding.phase, binding.seed, binding.episode_id,
        binding.scene_schedule_sha256, binding.link_schedule_sha256,
        binding.policy_schedule_sha256, binding.graph_sha256, binding.route_table_sha256,
    )


@dataclass(frozen=True)
class EwmaState:
    delivery: tuple[float, float]
    availability: tuple[float, float]
    last_selected_path: str | None

    def __post_init__(self) -> None:
        for name in ("delivery", "availability"):
            row = getattr(self, name)
            if not isinstance(row, tuple) or len(row) != 2:
                raise ValueError(f"EWMA {name} must contain p24 and p34")
            values = tuple(_finite(item, f"EWMA {name}") for item in row)
            if any(item > 1.0 for item in values):
                raise ValueError(f"EWMA {name} must remain in [0, 1]")
            object.__setattr__(self, name, values)
        if self.last_selected_path is not None and self.last_selected_path not in REMOTE_PATHS:
            raise ValueError("EWMA last selection must be p24, p34, or null")


def initial_ewma_state() -> EwmaState:
    return EwmaState((INITIAL_DELIVERY,) * 2, (1.0,) * 2, None)


def _validate_observations(observations: object) -> tuple[ActorObservation, ...]:
    if not isinstance(observations, tuple) or len(observations) != 5 or any(
        not isinstance(row, ActorObservation) for row in observations
    ):
        raise ValueError("policy requires five actor-legal observations")
    return observations


def _actions_for_path(
    observations: tuple[ActorObservation, ...], path: str | None
) -> tuple[NodeAction, ...]:
    source = None if path is None else int(path[1])
    return tuple(
        NodeAction(
            sense=(node == 4 or (node == source and observations[node].local_sensor_mask)),
            query=path if node == 4 else None,
            respond=path if node == source and observations[node].local_sensor_mask else None,
            relay=(),
            fuse=node == 4,
            role=ZERO_ROLE,
        )
        for node in range(5)
    )


def _updated_ewma(observation: ActorObservation, state: EwmaState) -> EwmaState:
    delivery = list(state.delivery)
    availability = list(state.availability)
    if state.last_selected_path is not None:
        path_index = REMOTE_PATHS.index(state.last_selected_path)
        source = int(state.last_selected_path[1])
        neighbor_index = observation.fixed_neighbor_ids.index(source)
        ack = float(observation.delayed_ack_t_minus_1_or_older[neighbor_index])
        delivery[path_index] = EWMA_ALPHA * ack + (1.0 - EWMA_ALPHA) * delivery[path_index]
        availability[path_index] = float(
            observation.prior_message_age[neighbor_index] == 1
            and observation.prior_message_age[neighbor_index] != NO_MESSAGE_AGE
        )
    return EwmaState(tuple(delivery), tuple(availability), state.last_selected_path)


def policy_actions(
    method_id: str,
    observations: tuple[ActorObservation, ...],
    *,
    state: EwmaState | None,
) -> tuple[tuple[NodeAction, ...], EwmaState | None, str | None]:
    """Return exact proposals using only the frozen actor observation allowlist."""

    views = _validate_observations(observations)
    if method_id in REFERENCE_IDS:
        if state is not None:
            raise ValueError("static reference arms have no policy state")
        path = PATH_BY_METHOD[method_id]
        return _actions_for_path(views, path), None, path
    if method_id != CANDIDATE_ID or not isinstance(state, EwmaState):
        raise ValueError("candidate requires exact causal EWMA state")
    updated = _updated_ewma(views[4], state)
    scores = tuple(a * b for a, b in zip(updated.delivery, updated.availability, strict=True))
    path = None if max(scores) == 0.0 else REMOTE_PATHS[max(range(2), key=lambda i: (scores[i], -i))]
    next_state = EwmaState(updated.delivery, updated.availability, path)
    return _actions_for_path(views, path), next_state, path


@dataclass(frozen=True)
class EpisodeOutcome:
    """Unbound raw episode values; never sufficient to authorize a result."""

    method_id: str
    binding: ScheduleBinding
    fault_class: str
    common_counterfactual_sha256: str
    truth_xy: tuple[tuple[float, float], ...]
    estimate_xy: tuple[tuple[float, float] | None, ...]
    no_fault_binding: ScheduleBinding | None
    no_fault_truth_xy: tuple[tuple[float, float], ...] | None
    no_fault_estimate_xy: tuple[tuple[float, float] | None, ...] | None
    raw_costs: Mapping[str, int | float]
    runtime_event_sha256: str
    executed_action_sha256: str

    def __post_init__(self) -> None:
        if self.method_id not in METHOD_IDS or not isinstance(self.binding, ScheduleBinding):
            raise ValueError("episode method or binding is invalid")
        if self.binding.phase != "preflight" or self.binding.seed not in SEEDS or not (
            0 <= self.binding.episode_id < EPISODES_PER_SEED
        ):
            raise ValueError("episode is outside the frozen preflight schedule")
        if self.fault_class not in FAULT_CLASSES:
            raise ValueError("episode fault class changed")
        _sha(self.common_counterfactual_sha256, "common counterfactual")
        object.__setattr__(self, "truth_xy", _xy_series(self.truth_xy, "truth", allow_missing=False))
        object.__setattr__(self, "estimate_xy", _xy_series(self.estimate_xy, "estimate", allow_missing=True))
        costs = dict(self.raw_costs)
        if tuple(costs) != tuple(COST_COMPONENTS):
            raise ValueError("raw cost vector must use all eight frozen components in order")
        for name, value in costs.items():
            number = _finite(value, f"raw cost {name}")
            if name != "role_switch_l1" and (type(value) is not int or isinstance(value, bool)):
                raise ValueError(f"raw cost {name} must be an exact integer")
            costs[name] = number if name == "role_switch_l1" else int(number)
        object.__setattr__(self, "raw_costs", MappingProxyType(costs))
        _sha(self.runtime_event_sha256, "runtime event")
        _sha(self.executed_action_sha256, "executed action")
        paired = (self.no_fault_binding, self.no_fault_truth_xy, self.no_fault_estimate_xy)
        if self.fault_class == "no_fault":
            if any(item is not None for item in paired):
                raise ValueError("no-fault episode cannot contain a recovery counterfactual")
        else:
            if not isinstance(self.no_fault_binding, ScheduleBinding) or any(
                item is None for item in paired[1:]
            ):
                raise ValueError("persistent fault episode requires a complete no-fault pair")
            if _counterfactual_key(self.no_fault_binding) != _counterfactual_key(self.binding):
                raise ValueError("recovery pair does not share its common schedule")
            if self.no_fault_binding.fault_schedule_sha256 == self.binding.fault_schedule_sha256:
                raise ValueError("recovery pair must replace the realized fault")
            object.__setattr__(
                self, "no_fault_truth_xy",
                _xy_series(self.no_fault_truth_xy, "no-fault truth", allow_missing=False),
            )
            if self.no_fault_truth_xy != self.truth_xy:
                raise ValueError("matched fault/no-fault pair must retain the exact same source truth")
            object.__setattr__(
                self, "no_fault_estimate_xy",
                _xy_series(self.no_fault_estimate_xy, "no-fault estimate", allow_missing=True),
            )

    def identity(self) -> tuple[int, int]:
        return self.binding.seed, self.binding.episode_id


def _losses(
    truth: Sequence[tuple[float, float]], estimate: Sequence[tuple[float, float] | None]
) -> tuple[float, ...]:
    return tuple(
        1.0 if predicted is None else sum((a - b) ** 2 for a, b in zip(actual, predicted)) / 2.0
        for actual, predicted in zip(truth, estimate, strict=True)
    )


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("metric aggregation cannot be empty")
    return math.fsum(values) / len(values)


def _seed_macro(rows: Sequence[EpisodeOutcome], value) -> dict[int, float]:
    return {seed: _mean([value(row) for row in rows if row.binding.seed == seed]) for seed in SEEDS}


def _task(rows: Sequence[EpisodeOutcome]) -> tuple[dict[int, float], float]:
    seed = _seed_macro(rows, lambda row: _mean(_losses(row.truth_xy, row.estimate_xy)))
    return seed, _mean(list(seed.values()))


def _recovery_episode(row: EpisodeOutcome) -> dict[str, float | int | None]:
    faulted = _losses(row.truth_xy, row.estimate_xy)
    healthy = _losses(row.no_fault_truth_xy, row.no_fault_estimate_xy)  # type: ignore[arg-type]
    excess = tuple(max(0.0, faulted[i] - healthy[i]) for i in range(64, 256))
    qualifying = tuple(faulted[i] <= 1.10 * healthy[i] for i in range(64, 256))
    starts = [i for i in range(185) if all(qualifying[i:i + 8])]
    steps = starts[0] if starts else None
    tail = _mean(faulted[192:256]) / max(_mean(healthy[192:256]), 1e-12)
    return {"auc": _mean(excess), "steps_to_recovery": steps, "tail_ratio": tail,
            "unrecovered": float(steps is None)}


def _recovery(rows: Sequence[EpisodeOutcome]) -> tuple[dict[int, float], float, dict[str, float]]:
    by_seed: dict[int, list[dict[str, float | int | None]]] = {seed: [] for seed in SEEDS}
    for row in rows:
        if row.fault_class != "no_fault":
            by_seed[row.binding.seed].append(_recovery_episode(row))
    if any(not values for values in by_seed.values()):
        raise ValueError("every seed requires persistent-fault recovery episodes")
    seed_auc = {seed: _mean([float(row["auc"]) for row in values]) for seed, values in by_seed.items()}
    secondary = {
        "mean_steps_to_recovery_recovered_only": _mean([
            float(row["steps_to_recovery"]) for values in by_seed.values() for row in values
            if row["steps_to_recovery"] is not None
        ]) if any(row["steps_to_recovery"] is not None for values in by_seed.values() for row in values) else 192.0,
        "tail_ratio": _mean([float(row["tail_ratio"]) for values in by_seed.values() for row in values]),
        "unrecovered_fraction": _mean([float(row["unrecovered"]) for values in by_seed.values() for row in values]),
    }
    return seed_auc, _mean(list(seed_auc.values())), secondary


def _episode_document(row: EpisodeOutcome) -> dict[str, object]:
    return {
        "method_id": row.method_id, "binding": row.binding.as_dict(), "fault_class": row.fault_class,
        "common_counterfactual_sha256": row.common_counterfactual_sha256,
        "truth_xy": row.truth_xy, "estimate_xy": row.estimate_xy,
        "no_fault_binding": None if row.no_fault_binding is None else row.no_fault_binding.as_dict(),
        "no_fault_truth_xy": row.no_fault_truth_xy, "no_fault_estimate_xy": row.no_fault_estimate_xy,
        "raw_costs": dict(row.raw_costs), "runtime_event_sha256": row.runtime_event_sha256,
        "executed_action_sha256": row.executed_action_sha256,
    }


def _validate_roster(episodes: Sequence[EpisodeOutcome]) -> dict[str, list[EpisodeOutcome]]:
    if not isinstance(episodes, tuple) or any(not isinstance(row, EpisodeOutcome) for row in episodes):
        raise ValueError("preflight episodes must be an exact tuple of EpisodeOutcome")
    by_method = {method: [row for row in episodes if row.method_id == method] for method in METHOD_IDS}
    expected = {(seed, episode) for seed in SEEDS for episode in range(EPISODES_PER_SEED)}
    for method, rows in by_method.items():
        if len(rows) != 96 or {row.identity() for row in rows} != expected:
            raise ValueError(f"{method} must contain the exact 96-episode schedule")
    for identity in sorted(expected):
        matched = [next(row for row in by_method[method] if row.identity() == identity) for method in METHOD_IDS]
        anchor = matched[0]
        for row in matched[1:]:
            if (
                row.binding != anchor.binding or row.fault_class != anchor.fault_class
                or row.common_counterfactual_sha256 != anchor.common_counterfactual_sha256
                or row.truth_xy != anchor.truth_xy or row.no_fault_binding != anchor.no_fault_binding
                or row.no_fault_truth_xy != anchor.no_fault_truth_xy
            ):
                raise ValueError("all methods require the exact matched schedule and truth")
    return by_method


def recompute_unbound_preflight(episodes: tuple[EpisodeOutcome, ...]) -> dict[str, object]:
    """Recompute all frozen metrics while keeping the output scientifically unbound."""

    by_method = _validate_roster(episodes)
    tasks = {method: _task(rows) for method, rows in by_method.items()}
    recoveries = {method: _recovery(rows) for method, rows in by_method.items()}
    comparisons: dict[str, object] = {}
    for reference in REFERENCE_IDS:
        normalizer = {
            name: (_mean([float(row.raw_costs[name]) for row in by_method[reference]]) or 1.0)
            for name in COST_COMPONENTS
        }
        def scalar(row: EpisodeOutcome) -> float:
            return _mean([float(row.raw_costs[name]) / normalizer[name] for name in COST_COMPONENTS])
        reference_cost = _seed_macro(by_method[reference], scalar)
        candidate_cost = _seed_macro(by_method[CANDIDATE_ID], scalar)
        task_gain = (tasks[reference][1] - tasks[CANDIDATE_ID][1]) / max(tasks[reference][1], 1e-12)
        recovery_gain = (recoveries[reference][1] - recoveries[CANDIDATE_ID][1]) / max(
            recoveries[reference][1], 1e-12
        )
        joint_wins = sum(
            tasks[CANDIDATE_ID][0][seed] < tasks[reference][0][seed]
            and recoveries[CANDIDATE_ID][0][seed] < recoveries[reference][0][seed]
            for seed in SEEDS
        )
        aggregate_increase = _mean(list(candidate_cost.values())) / _mean(list(reference_cost.values())) - 1.0
        violations = _mean([
            float(any(float(row.raw_costs[name]) > normalizer[name] for name in COST_COMPONENTS))
            for row in by_method[CANDIDATE_ID]
        ])
        gate = {
            "task_gain": task_gain >= TASK_GAIN_MIN,
            "recovery_gain": recovery_gain >= RECOVERY_GAIN_MIN,
            "joint_seed_wins": joint_wins >= JOINT_SEED_WINS_MIN,
            "cost_increase": aggregate_increase <= COST_INCREASE_MAX,
        }
        gate["all_conjuncts"] = all(gate.values())
        comparisons[reference] = {
            "task": {"reference_seed_macro": tasks[reference][0],
                     "candidate_seed_macro": tasks[CANDIDATE_ID][0],
                     "reference_overall": tasks[reference][1],
                     "candidate_overall": tasks[CANDIDATE_ID][1],
                     "relative_improvement": task_gain},
            "recovery": {"reference_seed_macro": recoveries[reference][0],
                         "candidate_seed_macro": recoveries[CANDIDATE_ID][0],
                         "reference_overall": recoveries[reference][1],
                         "candidate_overall": recoveries[CANDIDATE_ID][1],
                         "relative_improvement": recovery_gain,
                         "reference_secondary": recoveries[reference][2],
                         "candidate_secondary": recoveries[CANDIDATE_ID][2]},
            "joint_seed_wins": joint_wins,
            "cost": {"normalizer": normalizer, "reference_seed_macro": reference_cost,
                     "candidate_seed_macro": candidate_cost,
                     "aggregate_increase": aggregate_increase,
                     "candidate_violation_rate": violations},
            "gate": gate,
        }
    manifest = sha256(json.dumps(
        [_episode_document(row) for row in episodes], sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()
    return {
        "schema": "autorole.g2b-headroom-unbound.v1", "evidence_state": "unbound_not_executable",
        "execute_authorized": False, "paper_eligible": False, "headroom_established": False,
        "episode_count": len(episodes), "raw_manifest_sha256": manifest,
        "comparisons": comparisons,
        "all_references_pass_unbound": all(
            row["gate"]["all_conjuncts"] for row in comparisons.values()  # type: ignore[index]
        ),
        "decision": "none_unbound_metrics_cannot_authorize_marl",
    }


def validate_unbound_report(
    episodes: tuple[EpisodeOutcome, ...], report: Mapping[str, object]
) -> None:
    if not isinstance(report, Mapping) or dict(report) != recompute_unbound_preflight(episodes):
        raise ValueError("unbound report differs from strict raw-evidence recomputation")


__all__ = [
    "CANDIDATE_ID", "REFERENCE_IDS", "EpisodeOutcome", "EwmaState",
    "initial_ewma_state", "policy_actions", "recompute_unbound_preflight",
    "validate_unbound_report",
]
