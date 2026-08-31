"""Frozen train-only event-region headroom contract on the shared episode seam.

This module contains construction, scoring, accounting, and admission logic only.
It deliberately contains no learner and no scientific-run loop.  Cross-node
features for every admission-eligible arm are made from one node's
``LocalCausalObservation``; consequently peer information can enter only after
the shared episode has delivered a routed packet or hop feedback.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Literal

import numpy as np

from autorole.graph.topology import is_connected
from autorole.experiment.persistent_event_region_headroom_dto import (
    LocalPlannerFeature,
    PlannerHopFeedback,
    PlannerMessage,
    local_planner_feature,
)
from autorole.experiment.persistent_event_region_headroom_policy import (
    FAULT_DELIVERY,
    FAULT_HAZARD,
    MAXIMUM_PROBE_GAP,
    NOMINAL_DELIVERY,
    REPROBE_TRIGGER_AGE,
    S8_CONTRACT_PATH,
    S8_CONTRACT_SHA256,
    S8_INDEX_ID,
)
from autorole.sim.causal_physical_episode import CausalEpisodeSpec, CausalPhysicalEpisode
from autorole.sim.episode_types import (
    FastDecision,
    PowerIntent,
    ResourceState,
)
from autorole.sim.event_network import BurstLossConfig, RadioProfile
from autorole.sim.persistent_fault_tapes import (
    PersistentFaultSpec,
    PersistentFaultTape,
    generate_persistent_fault_tape,
)
from autorole.sim.persistent_link_tapes import (
    PersistentLinkAvailabilitySpec,
    PersistentLinkAvailabilityTape,
    generate_persistent_link_availability_tape,
)
from autorole.sim.persistent_physical_tasks import (
    EventRegionSpec,
    EventRegionTape,
    generate_event_region_tape,
)
from autorole.sim.persistent_resource_tape import (
    PersistentResourceSpec,
    generate_persistent_resource_tape,
)
from autorole.sim.physical_world import (
    PhysicalWorld,
    PhysicalWorldSpec,
    RadioGraphSpec,
)
from autorole.sim.resource_accounting import ResourceCostModel


SCHEMA = "autorole.persistent-event-region-headroom-contract.v1"
FROZEN_DOCUMENT_SHA256 = "7324dc9ca764eb6f70f7ba19dae6c255120a0a4e57db8b8420ac7f7492a59ed3"
BATTERY_PROJECTION = (
    "every recomputed paid/control actor prices its complete desired PowerIntent "
    "from only its own battery, its own previous requested PowerIntent and the "
    "frozen event ResourceCostModel; an unaffordable desired intent becomes "
    "sleeping only when the exact sleeping transition cost is affordable, "
    "otherwise execution fails before current truth; previous requested intent "
    "advances only after the all-node power commit succeeds and local_reset "
    "restores sleeping; no_messages exactly replays target intents"
)
EVENT_RESOURCE_COST_MODEL = ResourceCostModel(
    tiny_compute_units=1,
    rich_compute_units=4,
    relay_compute_units_per_logical_byte_hop=1,
    battery_per_sensing_op=2,
    battery_per_compute_unit=1,
    battery_per_radio_wakeup=1,
    listen_quantum_us=10000,
    battery_per_listen_quantum=1,
    battery_per_tx_byte=1,
    battery_per_mode_switch=1,
)
TARGET_ARM = "paid_h3_persistent"
PRIVILEGED_ARM = "causal_global_union"
FUTURE_ARM = "future_aware_global"
CONTROL_ARMS = (
    "matched_direct",
    "train_best_static",
    "periodic",
    "legal_heuristic",
)
ADMISSION_ARMS = (TARGET_ARM, *CONTROL_ARMS)
RESULT_ARMS = (*ADMISSION_ARMS, "no_messages")
DIAGNOSTIC_ARMS = (PRIVILEGED_ARM, FUTURE_ARM)
REQUESTED_GATE_AXES = (
    "sensing_ops", "compute_units", "radio_listen_us",
    "origin_payload_bytes", "relay_logical_payload_byte_hops",
)
REALIZED_GATE_AXES = REQUESTED_GATE_AXES
PHYSICAL_GATE_AXES = (
    "tx_frame_bytes", "tx_airtime_us", "rx_frame_bytes", "rx_airtime_us",
    "idle_listen_us", "retry_attempts",
)
PLANNED_GATE_AXES = ("planned_frame_byte_hops",)
PRIMARY_COMPONENTS = (
    "presence_brier",
    "node_region_brier",
    "active_region_iou_loss",
    "localization_rmse_fraction",
    "recovery_delay_fraction",
)
ROLE_ACTIONS = ("sentinel", "reporter", "relay", "sleep")


@dataclass(frozen=True)
class TrainCase:
    case_id: str
    split: Literal["fit", "tune", "admission"]
    layout_seed: int
    graph_seed: int
    event_seed: int
    fault_seed: int
    link_seed: int
    resource_seed: int
    transport_seed: int
    expected_active_steps: int
    expected_sensor_intervals: int
    expected_node_intervals: int
    expected_link_intervals: int

    def __post_init__(self) -> None:
        if self.split not in ("fit", "tune", "admission") or not self.case_id.startswith(
            f"{self.split}_"
        ):
            raise ValueError("case_id and split must remain in one train-only namespace")
        for name in self.__dataclass_fields__:
            if name in ("case_id", "split"):
                continue
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True)
class ArmSpec:
    name: str
    kind: Literal[
        "target", "control", "intervention", "privileged_ceiling",
        "noncausal_ceiling",
    ]
    admission_eligible: bool
    telemetry_accounted: bool
    information: str
    noncausal: bool

    def __post_init__(self) -> None:
        if self.kind not in (
            "target", "control", "intervention", "privileged_ceiling",
            "noncausal_ceiling",
        ):
            raise ValueError("unknown arm kind")
        if type(self.admission_eligible) is not bool or type(
            self.telemetry_accounted
        ) is not bool or type(self.noncausal) is not bool:
            raise ValueError("arm eligibility flags must be booleans")
        if not self.information:
            raise ValueError("arm information boundary cannot be empty")


@dataclass(frozen=True)
class EventHeadroomContract:
    contract_id: str
    output_json: str
    review_status: Literal["pending_independent_review", "go"]
    scientific_run_authorized: bool
    fit_cases: tuple[TrainCase, ...]
    tune_cases: tuple[TrainCase, ...]
    admission_cases: tuple[TrainCase, ...]
    arms: tuple[ArmSpec, ...]
    document_sha256: str

    def __post_init__(self) -> None:
        if self.contract_id != "autorole-persistent-event-region-headroom-train-v1":
            raise ValueError("contract_id changed")
        if self.output_json != "outputs/exploratory/persistent_event_region_headroom_train_v1.json":
            raise ValueError("output path changed")
        if type(self.review_status) is not str or type(
            self.scientific_run_authorized
        ) is not bool:
            raise ValueError("review authority fields have invalid types")
        if (self.review_status, self.scientific_run_authorized) not in (
            ("pending_independent_review", False), ("go", True),
        ):
            raise ValueError("review status and scientific authority must change atomically")
        rosters = (self.fit_cases, self.tune_cases, self.admission_cases)
        if tuple(len(row) for row in rosters) != (4, 2, 6):
            raise ValueError("four fit, two tune, and six admission cases are required")
        for split, roster in zip(("fit", "tune", "admission"), rosters):
            if tuple(case.case_id for case in roster) != tuple(
                f"{split}_{index}" for index in range(1, len(roster) + 1)
            ):
                raise ValueError("case roster order changed")
        all_cases = self.all_cases
        seed_rows = tuple(
            tuple(getattr(case, name) for name in TrainCase.__dataclass_fields__ if name != "case_id")
            for case in all_cases
        )
        if len(seed_rows) != len(set(seed_rows)):
            raise ValueError("train seed tuples must be unique")
        names = tuple(arm.name for arm in self.arms)
        if names != (*RESULT_ARMS, *DIAGNOSTIC_ARMS):
            raise ValueError("arm roster or order changed")
        by_name = {arm.name: arm for arm in self.arms}
        if any(
            not by_name[name].admission_eligible
            or not by_name[name].telemetry_accounted
            or by_name[name].noncausal
            for name in ADMISSION_ARMS
        ):
            raise ValueError("paid arms must be admission eligible and accounted")
        intervention = by_name["no_messages"]
        if (
            intervention.admission_eligible or not intervention.telemetry_accounted
            or intervention.noncausal
        ):
            raise ValueError("message intervention is accounted but not admission eligible")
        ceiling = by_name[PRIVILEGED_ARM]
        if ceiling.admission_eligible or ceiling.telemetry_accounted or ceiling.noncausal:
            raise ValueError("free-union ceiling cannot enter admission")
        future = by_name[FUTURE_ARM]
        if (
            future.kind != "noncausal_ceiling" or not future.noncausal
            or future.admission_eligible or future.telemetry_accounted
        ):
            raise ValueError("future-aware ceiling must remain noncausal and unaccounted")

        seed_fields = tuple(name for name in TrainCase.__dataclass_fields__ if name.endswith("_seed"))
        for name in seed_fields:
            values = tuple(getattr(case, name) for case in all_cases)
            if len(values) != len(set(values)):
                raise ValueError(f"{name} must be split-disjoint")

    @property
    def all_cases(self) -> tuple[TrainCase, ...]:
        return self.fit_cases + self.tune_cases + self.admission_cases

    @property
    def actual_authorized(self) -> bool:
        return self.review_status == "go" and self.scientific_run_authorized

    def require_actual_authority(self) -> None:
        if not self.actual_authorized:
            raise RuntimeError(
                "scientific execution requires review_status=go and "
                "scientific_run_authorized=true"
            )


@dataclass(frozen=True)
class CaseRuntime:
    """Evaluator-owned case bundle; actors receive only episode contexts."""

    case: TrainCase
    world: PhysicalWorld
    task_tape: EventRegionTape
    fault_tape: PersistentFaultTape
    link_tape: PersistentLinkAvailabilityTape
    episode: CausalPhysicalEpisode


def apply_role_cadence(
    candidate: str,
    previous: str | None,
    *,
    step: int,
    cadence_steps: int,
    persistent: bool,
) -> str:
    """Exact target/direct distinction: cadence hold versus per-step recompute."""

    if candidate not in ROLE_ACTIONS or (
        previous is not None and previous not in ROLE_ACTIONS
    ):
        raise ValueError("unknown role action")
    if type(step) is not int or step < 0 or type(cadence_steps) is not int or cadence_steps < 1:
        raise ValueError("step and cadence_steps must be valid integers")
    if type(persistent) is not bool:
        raise ValueError("persistent must be boolean")
    if not persistent or step % cadence_steps == 0:
        return candidate
    if previous is None:
        raise ValueError("a held cadence step requires previous state")
    return previous


def load_contract(path: Path) -> EventHeadroomContract:
    raw_bytes = path.read_bytes()
    payload = json.loads(raw_bytes)
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    _exact_keys(payload, {
        "schema", "contract_id", "output_json", "evidence_class", "authorization", "episode",
        "task", "faults", "links", "resources", "radio", "actions_decoder",
        "arms", "fit_cases", "tune_cases", "admission_cases",
        "outcome_closed_cases", "metrics", "gates", "stop_rule",
    }, "contract")
    if payload["schema"] != SCHEMA:
        raise ValueError("contract schema mismatch")
    authorization = payload["authorization"]
    _exact_keys(authorization, {
        "dry_run", "review_status", "scientific_run_authorized", "learner",
        "fresh_cases", "hardware", "reviewer_go_required",
    }, "authorization")
    permanent_authority = {
        name: authorization[name]
        for name in ("dry_run", "learner", "fresh_cases", "hardware", "reviewer_go_required")
    }
    if any(type(value) is not bool for value in permanent_authority.values()) or permanent_authority != {
        "dry_run": True, "learner": False, "fresh_cases": False,
        "hardware": False, "reviewer_go_required": True,
    }:
        raise ValueError("permanent execution boundaries changed")
    review_status = authorization["review_status"]
    scientific_run_authorized = authorization["scientific_run_authorized"]
    if type(review_status) is not str or type(scientific_run_authorized) is not bool:
        raise ValueError("review authority fields have invalid types")
    if (review_status, scientific_run_authorized) not in (
        ("pending_independent_review", False), ("go", True),
    ):
        raise ValueError("review status and scientific authority must change atomically")
    normalized = json.loads(canonical)
    normalized["authorization"]["review_status"] = "pending_independent_review"
    normalized["authorization"]["scientific_run_authorized"] = False
    frozen_canonical = json.dumps(
        normalized, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    if hashlib.sha256(frozen_canonical).hexdigest() != FROZEN_DOCUMENT_SHA256:
        raise ValueError(
            "complete frozen contract document changed; only the paired "
            "review_status/scientific_run_authorized GO transition is mutable"
        )
    actions = payload["actions_decoder"]
    _exact_keys(actions, {
        "causal_cut", "planner_input", "shared_candidate_rule", "persistent_rule",
        "battery_projection", "outage_reset", "power_actions", "fast_action", "decoder",
        "prediction_row", "no_messages_intervention", "strong_legal_history_control",
        "privileged_ceiling", "future_aware_ceiling",
    }, "actions_decoder")
    if actions["battery_projection"] != BATTERY_PROJECTION:
        raise ValueError("event whole-intent battery projection changed")
    expected_legal = {
        "lineage_index_id": S8_INDEX_ID,
        "lineage_contract_path": S8_CONTRACT_PATH,
        "lineage_contract_sha256": S8_CONTRACT_SHA256,
        "nominal_delivery": NOMINAL_DELIVERY,
        "fault_delivery": FAULT_DELIVERY,
        "fault_hazard": FAULT_HAZARD,
        "reprobe_trigger_age": REPROBE_TRIGGER_AGE,
        "maximum_probe_gap": MAXIMUM_PROBE_GAP,
        "posterior_observation": (
            "own-origin task packet exact t+1 path_hop=0 ACK only; first-hop "
            "delivery posterior, never end-to-end delivery truth or relay feedback"
        ),
        "legal_score": (
            "max(previous_local_q7,0)/127 times posterior_expected_delivery; "
            "threshold derives only from fitted fit/tune threshold_q7"
        ),
        "distributed_selection": (
            "each node reports when score passes or local probe age reaches 6; "
            "no free central top-K or peer state"
        ),
        "state_rule": (
            "full causal feedback key deduplicated; local_reset clears posterior, "
            "pending keys and age to initial due state; probe age resets to 0 only "
            "after accepted FastDecision commit and caps at 8"
        ),
    }
    if actions["strong_legal_history_control"] != expected_legal:
        raise ValueError("strong legal-history control differs from frozen S8 lineage")
    case_rosters = tuple(
        tuple(TrainCase(**row) for row in payload[name])
        for name in ("fit_cases", "tune_cases", "admission_cases")
    )
    arms = tuple(ArmSpec(**row) for row in payload["arms"])
    return EventHeadroomContract(
        contract_id=payload["contract_id"],
        output_json=payload["output_json"],
        review_status=review_status,
        scientific_run_authorized=scientific_run_authorized,
        fit_cases=case_rosters[0], tune_cases=case_rosters[1],
        admission_cases=case_rosters[2],
        arms=arms,
        document_sha256=hashlib.sha256(canonical).hexdigest(),
    )


def _exact_keys(value: object, expected: set[str], name: str) -> None:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{name} keys changed")


def build_case_runtime(
    contract: EventHeadroomContract, case: TrainCase
) -> CaseRuntime:
    if not isinstance(contract, EventHeadroomContract) or case not in contract.all_cases:
        raise ValueError("case is not bound to this contract")
    world = PhysicalWorld.generate(PhysicalWorldSpec(
        node_count=20, layout_seed=case.layout_seed, extent_m=(100.0, 100.0),
        sensing_neighbors=4,
    ))
    graph = world.radio_graph(RadioGraphSpec(
        kind="geometric_radius", seed=case.graph_seed, max_range_m=40.0,
    ))
    if not is_connected(graph.topology):
        raise ValueError("train radio graph must be connected")
    task = generate_event_region_tape(world, EventRegionSpec(
        steps=64, event_seed=case.event_seed, region_radius_m=24.0,
        event_sigma_m=15.0, velocity_std_m=0.8, maximum_speed_m=1.5,
    ))
    if int(np.count_nonzero(task.event_active)) != case.expected_active_steps:
        raise ValueError("active-step denominator differs from its frozen case commitment")
    faults = generate_persistent_fault_tape(world, PersistentFaultSpec(
        steps=64, fault_seed=case.fault_seed, sensor_fault_probability=0.12,
        node_fault_probability=0.06, minimum_duration=4, maximum_duration=8,
        recovery_tail_steps=4, sensor_bias_q7=24,
    ))
    links = generate_persistent_link_availability_tape(
        graph, PersistentLinkAvailabilitySpec(
            steps=64, fault_seed=case.link_seed, link_fault_probability=0.025,
            minimum_duration=4, maximum_duration=8, recovery_tail_steps=4,
        )
    )
    resources = generate_persistent_resource_tape(world, PersistentResourceSpec(
        steps=64, resource_seed=case.resource_seed, cadence_steps=8,
        scarcity_probability=0.65, minimum_scarce_epochs=2,
        maximum_scarce_epochs=4, recovery_tail_epochs=1,
        normal_harvest_units=10, scarce_harvest_units=3,
        initial_battery_units=96, battery_capacity_units=128,
    ))
    state = ResourceState(
        sensing_budget=8, compute_budget_units=128, listen_budget_us=800000,
        tx_budget_bytes=128, relay_budget_logical_byte_hops=64,
        max_payload_bytes=4, max_hops=3,
    )
    radio_values = {
        "bitrate_bps": 250000, "frame_overhead_bytes": 9, "ack_bytes": 5,
        "propagation_delay_us": 1, "ack_turnaround_us": 192,
        "interframe_gap_us": 0, "retry_backoff_us": 320, "max_retries": 2,
        "good_drop_probability": 0.08, "bad_drop_probability": 0.45,
        "good_to_bad_probability": 0.08, "bad_to_good_probability": 0.35,
        "initial_bad": False,
    }
    loss = BurstLossConfig(**{
        key: radio_values.pop(key) for key in (
            "good_drop_probability", "bad_drop_probability",
            "good_to_bad_probability", "bad_to_good_probability", "initial_bad",
        )
    })
    episode = CausalPhysicalEpisode(
        world, graph, task, faults, links, resources, (state,) * 20,
        transport_seed=case.transport_seed,
        spec=CausalEpisodeSpec(step_duration_us=100000, ack_delay_steps=1),
        cost_model=EVENT_RESOURCE_COST_MODEL,
        radio=RadioProfile(**radio_values), burst_loss=loss,
    )
    runtime = CaseRuntime(case, world, task, faults, links, episode)
    if case.split == "admission":
        validate_recovery_roster(runtime)
    return runtime


def validate_recovery_roster(runtime: CaseRuntime) -> dict[str, int]:
    """Require every full recovery window to stay inside one event regime."""

    masks = {
        "sensor": tuple(runtime.fault_tape.sensor_fault[:, node] for node in range(20)),
        "node": tuple(runtime.fault_tape.node_fault[:, node] for node in range(20)),
        "link": tuple(
            ~runtime.link_tape.link_available[:, edge]
            for edge in range(runtime.link_tape.link_available.shape[1])
        ),
    }
    counts: dict[str, int] = {}
    for kind, values in masks.items():
        intervals = tuple(bound for value in values for bound in _intervals(value))
        counts[kind] = len(intervals)
        for start, stop in intervals:
            if start < 3 or stop + 4 > runtime.task_tape.spec.steps:
                raise ValueError("recovery interval lacks the frozen full baseline or tail")
            regime = runtime.task_tape.event_active[start - 3 : stop + 4]
            if not np.all(regime == regime[0]):
                raise ValueError("recovery window crosses event activation boundary")
    expected = {
        "sensor": runtime.case.expected_sensor_intervals,
        "node": runtime.case.expected_node_intervals,
        "link": runtime.case.expected_link_intervals,
    }
    if counts != expected or any(value < 1 for value in counts.values()):
        raise ValueError("recovery roster differs from preregistered nonzero coverage")
    return counts


def _intervals(mask: np.ndarray) -> tuple[tuple[int, int], ...]:
    indices = np.flatnonzero(mask)
    if not indices.size:
        return ()
    groups = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
    return tuple((int(group[0]), int(group[-1]) + 1) for group in groups)


__all__ = [
    "ADMISSION_ARMS", "BATTERY_PROJECTION", "CONTROL_ARMS", "DIAGNOSTIC_ARMS",
    "EVENT_RESOURCE_COST_MODEL", "FUTURE_ARM",
    "PHYSICAL_GATE_AXES", "PLANNED_GATE_AXES", "PRIMARY_COMPONENTS",
    "PRIVILEGED_ARM", "REALIZED_GATE_AXES", "REQUESTED_GATE_AXES", "RESULT_ARMS",
    "SCHEMA", "TARGET_ARM", "ArmSpec", "CaseRuntime",
    "EventHeadroomContract", "LocalPlannerFeature", "TrainCase",
    "apply_role_cadence", "build_case_runtime", "load_contract",
    "local_planner_feature", "validate_recovery_roster",
]
