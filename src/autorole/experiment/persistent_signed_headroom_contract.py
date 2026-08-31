"""Frozen contract for the train-only paid-H3 signed-field headroom run.

The contract intentionally contains no task execution.  It makes the privileged
all-node diagnostic structurally ineligible for admission and keeps fit seeds,
admission seeds, and future evaluation as disjoint concepts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Literal, Mapping

from autorole.sim.resource_accounting import ResourceCostModel


SCHEMA = "autorole.persistent-signed-paid-h3-headroom-train.v1"
DESIGN_BASE_COMMIT = "48590f9a8a4cf4009bf4fc2b5272cf90b8bf3166"
# SHA of the complete canonical config after normalizing only the two review-GO
# fields back to their pending values.  Thus review may authorize execution, but
# no task, seed, arm, physical, transport, cost, decoder, or gate field can drift.
FROZEN_DESIGN_SHA256 = "f88f19eac33edc1b4fe25203295ca28ff0f0595745e41ed241d4eb3e5b4aa4f7"
FROZEN_NODE_COUNT = 20
FROZEN_STEPS = 64
POWER_AFFORDABILITY_RULE = (
    "all_paid_arms_exactly_cost_the_complete_desired_PowerIntent_from_own_"
    "pre_sense_battery_own_last_successfully_all_node_committed_requested_"
    "PowerIntent_and_frozen_ResourceCostModel;local_reset_restores_previous_"
    "requested_intent_to_sleeping;if_desired_is_unaffordable_choose_"
    "PowerIntent.sleeping_only_when_its_exact_transition_cost_is_affordable_"
    "else_fail_before_any_current_truth_read;previous_requested_intent_"
    "advances_only_after_successful_all_node_power_commit"
)
ARM_ORDER = (
    "paid_h3_persistent",
    "matched_direct",
    "fit_grid_static_reporters",
    "periodic_round_robin",
    "legal_local_delta_age",
    "paid_h3_no_messages",
    "causal_global_union",
    "future_aware_global",
)
CONTROL_ORDER = (
    "matched_direct",
    "fit_grid_static_reporters",
    "periodic_round_robin",
    "legal_local_delta_age",
)
MESSAGE_ABLATION_ARM = "paid_h3_no_messages"
PERSISTENCE_ABLATION_LABEL = "paid_h3_no_persistence"
ABLATION_SOURCES = (
    (MESSAGE_ABLATION_ARM, MESSAGE_ABLATION_ARM),
    (PERSISTENCE_ABLATION_LABEL, "matched_direct"),
)
SEED_FIELDS = (
    "layout_seed",
    "radio_seed",
    "event_seed",
    "background_seed",
    "fault_seed",
    "link_seed",
    "resource_seed",
    "transport_seed",
)
REQUESTED_AXES = (
    "sensing_ops",
    "compute_units",
    "radio_listen_us",
    "origin_payload_bytes",
    "relay_logical_payload_byte_hops",
    "planned_frame_byte_hops",
)
REALIZED_AXES = REQUESTED_AXES[:-1]
TRANSPORT_AXES = (
    "tx_frame_bytes",
    "rx_frame_bytes",
    "tx_airtime_us",
    "rx_airtime_us",
    "idle_listen_us",
    "retry_attempts",
)


GateRole = Literal["candidate", "control", "ablation", "diagnostic"]
InformationScope = Literal[
    "node_local_paid", "privileged_same_cut_union", "noncausal_future_truth"
]


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or any(type(key) is not str for key in value):
        raise ValueError(f"{name} must be a JSON object with string keys")
    return value


def _sequence(value: object, name: str) -> tuple[object, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a JSON array")
    return tuple(value)


def _keys(value: Mapping[str, object], expected: tuple[str, ...], name: str) -> None:
    if set(value) != set(expected):
        missing = sorted(set(expected) - set(value))
        extra = sorted(set(value) - set(expected))
        raise ValueError(f"{name} keys differ; missing={missing}, extra={extra}")


def _integer(value: object, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _number(value: object, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not low <= result <= high:
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return result


def _boolean(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be boolean")
    return value


@dataclass(frozen=True)
class SeedCase:
    case_id: str
    layout_seed: int
    radio_seed: int
    event_seed: int
    background_seed: int
    fault_seed: int
    link_seed: int
    resource_seed: int
    transport_seed: int

    @classmethod
    def parse(cls, value: object, name: str) -> "SeedCase":
        row = _mapping(value, name)
        _keys(row, ("case_id",) + SEED_FIELDS, name)
        case_id = row["case_id"]
        if type(case_id) is not str or not case_id:
            raise ValueError(f"{name}.case_id must be a nonempty string")
        seeds = {
            field: _integer(row[field], f"{name}.{field}") for field in SEED_FIELDS
        }
        if len(set(seeds.values())) != len(seeds):
            raise ValueError(f"{name} seed domains must be isolated")
        return cls(case_id=case_id, **seeds)

    def seed_values(self) -> tuple[int, ...]:
        return tuple(getattr(self, field) for field in SEED_FIELDS)


@dataclass(frozen=True)
class ArmContract:
    name: str
    gate_role: GateRole
    admission_eligible: bool
    telemetry_accounted: bool
    information_scope: InformationScope
    persistent_state: bool

    @classmethod
    def parse(cls, value: object, index: int) -> "ArmContract":
        row = _mapping(value, f"arms[{index}]")
        fields = tuple(cls.__dataclass_fields__)
        _keys(row, fields, f"arms[{index}]")
        arm = cls(
            name=str(row["name"]),
            gate_role=str(row["gate_role"]),  # type: ignore[arg-type]
            admission_eligible=_boolean(
                row["admission_eligible"], f"arms[{index}].admission_eligible"
            ),
            telemetry_accounted=_boolean(
                row["telemetry_accounted"], f"arms[{index}].telemetry_accounted"
            ),
            information_scope=str(row["information_scope"]),  # type: ignore[arg-type]
            persistent_state=_boolean(
                row["persistent_state"], f"arms[{index}].persistent_state"
            ),
        )
        if arm.gate_role not in ("candidate", "control", "ablation", "diagnostic"):
            raise ValueError(f"arms[{index}].gate_role is unsupported")
        if arm.information_scope not in (
            "node_local_paid", "privileged_same_cut_union", "noncausal_future_truth"
        ):
            raise ValueError(f"arms[{index}].information_scope is unsupported")
        return arm


EXPECTED_ARMS = (
    ArmContract("paid_h3_persistent", "candidate", True, True, "node_local_paid", True),
    ArmContract("matched_direct", "control", True, True, "node_local_paid", False),
    ArmContract("fit_grid_static_reporters", "control", True, True, "node_local_paid", False),
    ArmContract("periodic_round_robin", "control", True, True, "node_local_paid", False),
    ArmContract("legal_local_delta_age", "control", True, True, "node_local_paid", True),
    ArmContract("paid_h3_no_messages", "ablation", False, True, "node_local_paid", True),
    ArmContract("causal_global_union", "diagnostic", False, False, "privileged_same_cut_union", True),
    ArmContract("future_aware_global", "diagnostic", False, False, "noncausal_future_truth", False),
)


@dataclass(frozen=True)
class ExecutionContract:
    review_status: str
    scientific_run_authorized: bool
    cpu_threads: int
    retained_output_path: str

    @property
    def actual_authorized(self) -> bool:
        return self.review_status == "go" and self.scientific_run_authorized


@dataclass(frozen=True)
class ProtocolContract:
    node_count: int
    steps: int
    cadence_steps: int
    sink_node: int
    max_hops: int
    step_duration_us: int
    ack_delay_steps: int
    reporter_quota: int
    probe_stride: int
    listen_window_us: int
    task_payload_bytes: int
    persistent_enter_delta_q7: int
    persistent_exit_delta_q7: int
    minimum_reporter_lease_epochs: int
    retry_debt_q7: int
    legal_current_delta_q7: int
    legal_refresh_age_steps: int
    legal_minimum_attempt_gap_steps: int
    legal_attempt_cap: int
    static_candidate_reporters: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class GateContract:
    minimum_relative_mse_gain: float
    minimum_passing_cases: int
    case_count: int
    minimum_ablation_gain_removed: float
    minimum_ablation_cases: int
    aggregate_relative_mse_gain_required: float


@dataclass(frozen=True)
class SignedHeadroomContract:
    experiment_id: str
    design_base_commit: str
    execution: ExecutionContract
    protocol: ProtocolContract
    resource_cost: ResourceCostModel
    gate: GateContract
    fit_cases: tuple[SeedCase, ...]
    admission_cases: tuple[SeedCase, ...]
    arms: tuple[ArmContract, ...]
    canonical_json: str
    config_sha256: str

    @property
    def document(self) -> dict[str, object]:
        return json.loads(self.canonical_json)

    def case(self, case_id: str) -> SeedCase:
        rows = tuple(case for case in self.fit_cases + self.admission_cases if case.case_id == case_id)
        if len(rows) != 1:
            raise KeyError(case_id)
        return rows[0]

    def arm(self, name: str) -> ArmContract:
        rows = tuple(arm for arm in self.arms if arm.name == name)
        if len(rows) != 1:
            raise KeyError(name)
        return rows[0]

    def require_actual_authority(self) -> None:
        if not self.execution.actual_authorized:
            raise RuntimeError(
                "scientific execution requires review_status=go and "
                "scientific_run_authorized=true"
            )

    def manifest(self) -> dict[str, object]:
        result = {
            "schema": "autorole.persistent-signed-headroom-contract-manifest.v1",
            "experiment_id": self.experiment_id,
            "design_base_commit": self.design_base_commit,
            "config_sha256": self.config_sha256,
            "execution": asdict(self.execution),
            "fit_case_ids": [case.case_id for case in self.fit_cases],
            "admission_case_ids": [case.case_id for case in self.admission_cases],
            "arm_order": [arm.name for arm in self.arms],
            "primary_consumer": "node_0_sink_only",
            "privileged_union_admission_eligible": False,
            "future_aware_admission_eligible": False,
        }
        json.dumps(result, sort_keys=True, allow_nan=False)
        return result


def _parse_execution(document: Mapping[str, object]) -> ExecutionContract:
    value = _mapping(document["execution"], "execution")
    expected = (
        "scope", "review_status", "scientific_run_authorized", "hardware_authorized",
        "learner_authorized", "fresh_evaluation_authorized", "fresh_cases", "cpu_threads",
        "retained_output_path",
    )
    _keys(value, expected, "execution")
    if value["scope"] != "train_only":
        raise ValueError("execution.scope must be train_only")
    for field in ("hardware_authorized", "learner_authorized", "fresh_evaluation_authorized"):
        if _boolean(value[field], f"execution.{field}"):
            raise ValueError(f"execution.{field} must remain false")
    if _sequence(value["fresh_cases"], "execution.fresh_cases"):
        raise ValueError("fresh cases are forbidden in this train-only contract")
    review = value["review_status"]
    if review not in ("pending_independent_review", "go"):
        raise ValueError("execution.review_status is unsupported")
    return ExecutionContract(
        review_status=str(review),
        scientific_run_authorized=_boolean(
            value["scientific_run_authorized"], "execution.scientific_run_authorized"
        ),
        cpu_threads=_integer(value["cpu_threads"], "execution.cpu_threads", 1),
        retained_output_path=str(value["retained_output_path"]),
    )


def _parse_protocol(document: Mapping[str, object]) -> ProtocolContract:
    value = _mapping(document["protocol"], "protocol")
    integer_fields = tuple(ProtocolContract.__dataclass_fields__)[:-1]
    descriptive = (
        "slow_action", "fast_action", "persistent_update", "case_boundary",
        "legal_control_source",
    )
    _keys(value, integer_fields + ("static_candidate_reporters",) + descriptive, "protocol")
    integers = {
        field: _integer(
            value[field], f"protocol.{field}", 0 if field == "sink_node" else 1
        )
        for field in integer_fields
    }
    if (
        integers["node_count"] != FROZEN_NODE_COUNT
        or integers["steps"] != FROZEN_STEPS
    ):
        raise ValueError("the frozen scientific design is N=20 for 64 steps")
    if integers["sink_node"] != 0 or integers["max_hops"] != 3:
        raise ValueError("the frozen consumer is node 0 and transport limit is H=3")
    if integers["steps"] % integers["cadence_steps"]:
        raise ValueError("steps must be divisible by cadence_steps")
    if not 8 <= integers["cadence_steps"] <= 16:
        raise ValueError("cadence_steps must be in [8, 16]")
    if integers["task_payload_bytes"] != 1:
        raise ValueError("signed Q7 payload must be exactly one byte")
    if integers["persistent_exit_delta_q7"] >= integers["persistent_enter_delta_q7"]:
        raise ValueError("persistent exit threshold must be below entry threshold")
    if tuple(
        integers[field] for field in (
            "legal_current_delta_q7", "legal_refresh_age_steps",
            "legal_minimum_attempt_gap_steps", "legal_attempt_cap",
        )
    ) != (31, 12, 6, 6):
        raise ValueError("historical current-local legal control constants differ")
    candidates = tuple(
        tuple(_integer(node, "static reporter", 1) for node in _sequence(row, "static reporter set"))
        for row in _sequence(value["static_candidate_reporters"], "protocol.static_candidate_reporters")
    )
    quota = integers["reporter_quota"]
    if len(candidates) != 5 or any(
        len(row) != quota or len(set(row)) != quota or max(row) >= integers["node_count"]
        for row in candidates
    ):
        raise ValueError("fit grid must contain five distinct valid quota-sized node sets")
    return ProtocolContract(**integers, static_candidate_reporters=candidates)


def _parse_gate(document: Mapping[str, object]) -> GateContract:
    value = _mapping(document["gate"], "gate")
    expected = (
        "reference_control_order", "reference_selection", "minimum_relative_mse_gain",
        "minimum_passing_cases", "case_count", "minimum_ablation_gain_removed",
        "minimum_ablation_cases", "aggregate_relative_mse_gain_required",
        "ablation_sources",
        "casewise_all_accounting_and_latency_nonincrease",
        "aggregate_all_accounting_and_latency_nonincrease",
        "casewise_prediction_availability_nonincrease",
        "aggregate_prediction_availability_nonincrease", "stop_if_not_met",
    )
    _keys(value, expected, "gate")
    if tuple(_sequence(value["reference_control_order"], "gate.reference_control_order")) != CONTROL_ORDER:
        raise ValueError("reference control order differs from the frozen whole-arm envelope")
    ablation_sources = _mapping(value["ablation_sources"], "gate.ablation_sources")
    expected_sources = {
        MESSAGE_ABLATION_ARM: "candidate_exact_trace_payload_hidden",
        PERSISTENCE_ABLATION_LABEL: (
            "matched_direct_same_information_direct_control_reused_no_separate_rollout"
        ),
    }
    if dict(ablation_sources) != expected_sources:
        raise ValueError("gate ablation sources differ from the frozen direct/replay mapping")
    for field in (
        "casewise_all_accounting_and_latency_nonincrease",
        "aggregate_all_accounting_and_latency_nonincrease",
        "casewise_prediction_availability_nonincrease",
        "aggregate_prediction_availability_nonincrease", "stop_if_not_met",
    ):
        if not _boolean(value[field], f"gate.{field}"):
            raise ValueError(f"gate.{field} must remain true")
    gate = GateContract(
        minimum_relative_mse_gain=_number(value["minimum_relative_mse_gain"], "gate.minimum_relative_mse_gain", 0.15, 0.15),
        minimum_passing_cases=_integer(value["minimum_passing_cases"], "gate.minimum_passing_cases", 1),
        case_count=_integer(value["case_count"], "gate.case_count", 1),
        minimum_ablation_gain_removed=_number(value["minimum_ablation_gain_removed"], "gate.minimum_ablation_gain_removed", 0.10, 0.10),
        minimum_ablation_cases=_integer(value["minimum_ablation_cases"], "gate.minimum_ablation_cases", 1),
        aggregate_relative_mse_gain_required=_number(value["aggregate_relative_mse_gain_required"], "gate.aggregate_relative_mse_gain_required", 0.15, 0.15),
    )
    if (gate.case_count, gate.minimum_passing_cases, gate.minimum_ablation_cases) != (6, 5, 5):
        raise ValueError("the frozen gate is 5/6 for task and both ablations")
    return gate


def _parse_resource_cost(document: Mapping[str, object]) -> ResourceCostModel:
    value = _mapping(document["resource_cost"], "resource_cost")
    fields = tuple(ResourceCostModel.__dataclass_fields__)
    _keys(value, fields, "resource_cost")
    return ResourceCostModel(**{
        field: _integer(value[field], f"resource_cost.{field}")
        for field in fields
    })


def _validate_accounting(document: Mapping[str, object]) -> None:
    value = _mapping(document["accounting_contract"], "accounting_contract")
    _keys(value, ("primary_six_requested_axes", "realized_guard_axes", "transport_guard_axes", "layer_rule"), "accounting_contract")
    if tuple(_sequence(value["primary_six_requested_axes"], "requested axes")) != REQUESTED_AXES:
        raise ValueError("primary six requested axes differ from the frozen contract")
    if tuple(_sequence(value["realized_guard_axes"], "realized axes")) != REALIZED_AXES:
        raise ValueError("realized guard axes differ from the frozen contract")
    if tuple(_sequence(value["transport_guard_axes"], "transport axes")) != TRANSPORT_AXES:
        raise ValueError("transport guard axes differ from the frozen contract")


def _validate_prediction_availability(document: Mapping[str, object]) -> None:
    value = _mapping(
        document["prediction_availability_contract"],
        "prediction_availability_contract",
    )
    expected = (
        "population", "available_issue", "unavailable_hold", "application_age",
        "recovery", "gate",
    )
    _keys(value, expected, "prediction_availability_contract")
    required = {
        "population": "every_target_step_including_node_0_outage_or_resource_unavailability",
        "application_age": "zero_on_node_0_issue_else_prior_age_plus_one",
        "recovery": "node_0_local_reset_clears_all_remote_and_local_decoder_cache_before_recovery_issue",
    }
    for key, expected_value in required.items():
        if value[key] != expected_value:
            raise ValueError(f"prediction_availability_contract.{key} differs")


def load_signed_headroom_contract(path: str | Path) -> SignedHeadroomContract:
    source = Path(path)
    try:
        document = json.loads(
            source.read_text(encoding="utf-8"),
            parse_constant=lambda token: (_ for _ in ()).throw(ValueError(f"non-finite JSON token {token}")),
        )
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"unable to load signed headroom config: {source}") from error
    root = _mapping(document, "config")
    expected_root = (
        "schema", "experiment_id", "design_base_commit", "execution",
        "observation_contract", "prediction_availability_contract", "protocol",
        "physical", "transport", "resource_cost", "fit_cases", "admission_cases",
        "arms", "accounting_contract", "latency_contract", "gate",
    )
    _keys(root, expected_root, "config")
    if root["schema"] != SCHEMA:
        raise ValueError(f"schema must be {SCHEMA}")
    if type(root["experiment_id"]) is not str or not root["experiment_id"]:
        raise ValueError("experiment_id must be a nonempty string")
    commit = str(root["design_base_commit"])
    if commit != DESIGN_BASE_COMMIT:
        raise ValueError(f"design_base_commit must remain {DESIGN_BASE_COMMIT}")
    execution = _parse_execution(root)
    if (execution.review_status, execution.scientific_run_authorized) not in (
        ("pending_independent_review", False), ("go", True)
    ):
        raise ValueError("review status and scientific authority must change atomically")
    protocol = _parse_protocol(root)
    resource_cost = _parse_resource_cost(root)
    gate = _parse_gate(root)
    _validate_accounting(root)
    _validate_prediction_availability(root)
    fit = tuple(SeedCase.parse(row, f"fit_cases[{index}]") for index, row in enumerate(_sequence(root["fit_cases"], "fit_cases")))
    admission = tuple(SeedCase.parse(row, f"admission_cases[{index}]") for index, row in enumerate(_sequence(root["admission_cases"], "admission_cases")))
    if len(fit) < 2 or len(admission) != gate.case_count:
        raise ValueError("fit roster needs >=2 cases and admission roster exactly six")
    all_cases = fit + admission
    if len({case.case_id for case in all_cases}) != len(all_cases):
        raise ValueError("case ids must be globally unique")
    for field in SEED_FIELDS:
        fit_values = {getattr(case, field) for case in fit}
        admission_values = {getattr(case, field) for case in admission}
        if fit_values & admission_values:
            raise ValueError(f"fit/admission {field} values must be disjoint")
    flat_seeds = tuple(seed for case in all_cases for seed in case.seed_values())
    if len(set(flat_seeds)) != len(flat_seeds):
        raise ValueError("all case/domain seeds must be globally isolated")
    arms = tuple(ArmContract.parse(row, index) for index, row in enumerate(_sequence(root["arms"], "arms")))
    if arms != EXPECTED_ARMS or tuple(arm.name for arm in arms) != ARM_ORDER:
        raise ValueError("arm roster or hard eligibility metadata differs from the frozen contract")
    observation = _mapping(root["observation_contract"], "observation_contract")
    forbidden = tuple(_sequence(observation.get("forbidden_inputs"), "observation_contract.forbidden_inputs"))
    for token in ("all_node_context_tuple", "sealed_evaluator_results", "case_id_or_any_seed"):
        if token not in forbidden:
            raise ValueError(f"observation contract must forbid {token}")
    if observation.get("consumer") != "node_0_sink_only":
        raise ValueError("the only primary prediction consumer must be node 0")
    if observation.get("power_affordability") != POWER_AFFORDABILITY_RULE:
        raise ValueError("observation_contract.power_affordability differs")
    latency = _mapping(root["latency_contract"], "latency_contract")
    if latency.get("population") != "every_requested_task_route" or latency.get("quantile") != "nearest_rank_p99":
        raise ValueError("latency must include every requested task route with nearest-rank p99")
    canonical = json.dumps(root, sort_keys=True, separators=(",", ":"), allow_nan=False)
    normalized = json.loads(canonical)
    normalized["execution"]["review_status"] = "pending_independent_review"
    normalized["execution"]["scientific_run_authorized"] = False
    frozen_canonical = json.dumps(
        normalized, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    if hashlib.sha256(frozen_canonical.encode("utf-8")).hexdigest() != FROZEN_DESIGN_SHA256:
        raise ValueError(
            "config differs from the frozen signed-headroom design; only the paired "
            "review_status/scientific_run_authorized GO transition is mutable"
        )
    return SignedHeadroomContract(
        experiment_id=str(root["experiment_id"]),
        design_base_commit=commit,
        execution=execution,
        protocol=protocol,
        resource_cost=resource_cost,
        gate=gate,
        fit_cases=fit,
        admission_cases=admission,
        arms=arms,
        canonical_json=canonical,
        config_sha256=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    )


__all__ = [
    "ABLATION_SOURCES", "ARM_ORDER", "CONTROL_ORDER", "MESSAGE_ABLATION_ARM",
    "PERSISTENCE_ABLATION_LABEL", "POWER_AFFORDABILITY_RULE", "REALIZED_AXES",
    "REQUESTED_AXES", "TRANSPORT_AXES", "FROZEN_NODE_COUNT", "FROZEN_STEPS",
    "ArmContract", "GateContract",
    "ProtocolContract", "SeedCase", "SignedHeadroomContract",
    "load_signed_headroom_contract",
]
