"""Frozen train-only contract for the step-end spatial-sketch successor.

This module parses and binds the design; it does not execute an experiment.  Fit
and tune share one independently reviewed authority, while admission always needs
a second explicit review after a retained tune-screen PASS.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Literal, Mapping
import weakref

from autorole.sim.resource_accounting import ResourceCostModel
from autorole.experiment.persistent_signed_spatial_sketch_direct_contract import (
    DirectScreenProtocol,
    parse_direct_screen_protocol,
)


SCHEMA = "autorole.persistent-signed-step-end-spatial-sketch-train.v1"
DESIGN_BASE_COMMIT = "21410dcc0df82dc541341fe9dc60869f725376f3"
FROZEN_DESIGN_SHA256 = "bc2508552bf0a8a97d226e4bb763ef8d394c4626f6ff35377ddae96c07cb9382"
FROZEN_NODE_COUNT = 20
FROZEN_STEPS = 64
EXPECTED_CASE_BASES = (821, 822, 873, 824, 825, 826, 827, 828, 831, 830)
SEED_FIELDS = (
    "layout_seed", "radio_seed", "event_seed", "background_seed",
    "fault_seed", "link_seed", "resource_seed", "transport_seed",
)
REQUESTED_AXES = (
    "sensing_ops", "compute_units", "radio_listen_us", "origin_payload_bytes",
    "relay_logical_payload_byte_hops", "planned_frame_byte_hops",
)
REALIZED_AXES = REQUESTED_AXES[:-1]
TRANSPORT_AXES = (
    "tx_frame_bytes", "rx_frame_bytes", "tx_airtime_us", "rx_airtime_us",
    "idle_listen_us", "retry_attempts",
)
PRIMITIVE_OR_MAC_AXES = (
    "local_basis_projection_mac_ops", "merge_component_add_ops",
    "codec_encode_primitive_ops", "codec_decode_primitive_ops",
    "sink_decoder_mac_ops",
)
CONTROL_ORDER = (
    "matched_direct_same_cut", "fit_grid_static_reporters_same_cut",
    "periodic_round_robin_same_cut", "legal_local_delta_age_same_cut",
)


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


def _boolean(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be boolean")
    return value


def _number(value: object, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not low <= result <= high:
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return result


def _no_duplicate_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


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
        seeds = {field: _integer(row[field], f"{name}.{field}") for field in SEED_FIELDS}
        if len(set(seeds.values())) != len(seeds):
            raise ValueError(f"{name} seed domains must be isolated")
        return cls(case_id=case_id, **seeds)

    def seed_values(self) -> tuple[int, ...]:
        return tuple(getattr(self, field) for field in SEED_FIELDS)


@dataclass(frozen=True)
class ExecutionAuthority:
    tune_screen_review_status: str
    tune_screen_authorized: bool
    admission_review_status: str
    admission_authorized: bool
    cpu_threads: int
    tune_output_path: str
    admission_output_path: str

    @property
    def tune_screen_actual_authorized(self) -> bool:
        return (
            self.tune_screen_review_status == "go"
            and self.tune_screen_authorized
        )

    @property
    def admission_actual_authorized(self) -> bool:
        return (
            self.admission_review_status == "go"
            and self.admission_authorized
        )


@dataclass(frozen=True)
class ProtocolContract:
    node_count: int
    steps: int
    sink_node: int
    max_hops: int
    step_duration_us: int
    ack_delay_steps: int
    listen_window_us: int
    mailbox_delay_steps: int
    maximum_packets_per_nonroot_per_step: int
    sink_decoder_logical_compute_units: int
    header_bytes: int
    contributor_bitmap_bits: int
    maximum_reset_epoch: int
    maximum_source_step: int
    maximum_contribution_age: int


@dataclass(frozen=True)
class DirectCandidateContract:
    name: str
    component_count: int
    geometry_basis: str
    basis_fraction_bits: int
    decoder_ridge_denominator: int
    wire_payload_bytes: int

    @classmethod
    def parse(cls, value: object, index: int, *, header_bytes: int) -> "DirectCandidateContract":
        name = f"direct_candidates[{index}]"
        row = _mapping(value, name)
        fields = tuple(cls.__dataclass_fields__)
        _keys(row, fields, name)
        candidate = cls(
            name=str(row["name"]),
            component_count=_integer(row["component_count"], f"{name}.component_count", 1),
            geometry_basis=str(row["geometry_basis"]),
            basis_fraction_bits=_integer(row["basis_fraction_bits"], f"{name}.basis_fraction_bits", 1),
            decoder_ridge_denominator=_integer(row["decoder_ridge_denominator"], f"{name}.decoder_ridge_denominator", 1),
            wire_payload_bytes=_integer(row["wire_payload_bytes"], f"{name}.wire_payload_bytes", 1),
        )
        if not candidate.name or not candidate.geometry_basis:
            raise ValueError(f"{name} name and geometry_basis must be nonempty")
        if candidate.wire_payload_bytes != header_bytes + 2 * candidate.component_count:
            raise ValueError(f"{name} payload bytes do not match header plus int16 components")
        return candidate


@dataclass(frozen=True)
class ArmContract:
    name: str
    gate_role: Literal["candidate", "control", "diagnostic"]
    admission_eligible: bool
    telemetry_accounted: bool
    information_scope: str
    persistent_state: bool

    @classmethod
    def parse(cls, value: object, index: int) -> "ArmContract":
        name = f"arms[{index}]"
        row = _mapping(value, name)
        _keys(row, tuple(cls.__dataclass_fields__), name)
        role = row["gate_role"]
        if role not in ("candidate", "control", "diagnostic"):
            raise ValueError(f"{name}.gate_role is unsupported")
        for field in ("name", "information_scope"):
            if type(row[field]) is not str or not row[field]:
                raise ValueError(f"{name}.{field} must be a nonempty string")
        return cls(
            name=str(row["name"]),
            gate_role=str(role),  # type: ignore[arg-type]
            admission_eligible=_boolean(row["admission_eligible"], f"{name}.admission_eligible"),
            telemetry_accounted=_boolean(row["telemetry_accounted"], f"{name}.telemetry_accounted"),
            information_scope=str(row["information_scope"]),
            persistent_state=_boolean(row["persistent_state"], f"{name}.persistent_state"),
        )


@dataclass(frozen=True, eq=False)
class SpatialSketchContract:
    experiment_id: str
    design_base_commit: str
    execution: ExecutionAuthority
    protocol: ProtocolContract
    direct_candidates: tuple[DirectCandidateContract, ...]
    direct_screen: DirectScreenProtocol
    resource_cost: ResourceCostModel
    fit_cases: tuple[SeedCase, ...]
    tune_cases: tuple[SeedCase, ...]
    admission_cases: tuple[SeedCase, ...]
    arms: tuple[ArmContract, ...]
    canonical_json: str
    config_sha256: str

    @property
    def document(self) -> dict[str, object]:
        return json.loads(self.canonical_json)

    def case(self, case_id: str) -> SeedCase:
        rows = tuple(row for row in self.fit_cases + self.tune_cases + self.admission_cases if row.case_id == case_id)
        if len(rows) != 1:
            raise KeyError(case_id)
        return rows[0]

    def candidate(self, name: str) -> DirectCandidateContract:
        rows = tuple(row for row in self.direct_candidates if row.name == name)
        if len(rows) != 1:
            raise KeyError(name)
        return rows[0]

    def arm(self, name: str) -> ArmContract:
        rows = tuple(row for row in self.arms if row.name == name)
        if len(rows) != 1:
            raise KeyError(name)
        return rows[0]

    def require_tune_screen_authority(self) -> None:
        if not self.execution.tune_screen_actual_authorized:
            raise RuntimeError("fit/tune execution requires an independent tune-screen GO")

    def require_admission_authority(self, *, retained_tune_screen_passed: bool) -> None:
        if type(retained_tune_screen_passed) is not bool or not retained_tune_screen_passed:
            raise RuntimeError("admission requires a retained direct tune-screen PASS")
        if not self.execution.admission_actual_authorized:
            raise RuntimeError("admission requires a separate independent admission GO")

    def manifest(self) -> dict[str, object]:
        result = {
            "schema": "autorole.persistent-signed-spatial-sketch-contract-manifest.v1",
            "experiment_id": self.experiment_id,
            "design_base_commit": self.design_base_commit,
            "config_sha256": self.config_sha256,
            "execution": asdict(self.execution),
            "fit_case_ids": [row.case_id for row in self.fit_cases],
            "tune_case_ids": [row.case_id for row in self.tune_cases],
            "admission_case_ids": [row.case_id for row in self.admission_cases],
            "candidate_order": [row.name for row in self.direct_candidates],
            "direct_screen": asdict(self.direct_screen),
            "step_end_same_cut_controls": True,
            "fresh_evaluation_present": False,
        }
        json.dumps(result, sort_keys=True, allow_nan=False)
        return result


_LOADED_CONTRACTS: weakref.WeakSet[SpatialSketchContract] = weakref.WeakSet()


def require_loaded_spatial_sketch_contract(
    value: object,
) -> SpatialSketchContract:
    if not isinstance(value, SpatialSketchContract) or value not in _LOADED_CONTRACTS:
        raise TypeError("spatial execution requires a parser-issued contract capability")
    return value


def _parse_execution(root: Mapping[str, object]) -> ExecutionAuthority:
    value = _mapping(root["execution"], "execution")
    expected = (
        "scope", "tune_screen_review_status", "tune_screen_authorized",
        "admission_review_status", "admission_authorized", "hardware_authorized",
        "learner_authorized", "fresh_evaluation_authorized", "q7_authorized",
        "fresh_cases", "cpu_threads", "tune_output_path", "admission_output_path",
    )
    _keys(value, expected, "execution")
    if value["scope"] != "train_only":
        raise ValueError("execution.scope must be train_only")
    for field in ("hardware_authorized", "learner_authorized", "fresh_evaluation_authorized", "q7_authorized"):
        if _boolean(value[field], f"execution.{field}"):
            raise ValueError(f"execution.{field} must remain false")
    if _sequence(value["fresh_cases"], "execution.fresh_cases"):
        raise ValueError("fresh cases are forbidden in this train-only contract")
    tune_status = value["tune_screen_review_status"]
    admission_status = value["admission_review_status"]
    tune_authorized = _boolean(value["tune_screen_authorized"], "execution.tune_screen_authorized")
    admission_authorized = _boolean(value["admission_authorized"], "execution.admission_authorized")
    if (tune_status, tune_authorized) not in (("pending_independent_review", False), ("go", True)):
        raise ValueError("tune-screen review and authority must change atomically")
    if (admission_status, admission_authorized) not in (("pending_independent_review", False), ("go", True)):
        raise ValueError("admission review and authority must change atomically")
    if admission_authorized and not tune_authorized:
        raise ValueError("admission cannot be authorized before the tune screen")
    tune_output = value["tune_output_path"]
    admission_output = value["admission_output_path"]
    if (
        type(tune_output) is not str
        or not tune_output
        or type(admission_output) is not str
        or not admission_output
        or tune_output == admission_output
    ):
        raise ValueError("tune and admission output paths must be distinct nonempty strings")
    threads = _integer(value["cpu_threads"], "execution.cpu_threads", 1)
    if threads != 1:
        raise ValueError("train-only execution is frozen to one CPU thread")
    return ExecutionAuthority(
        str(tune_status), tune_authorized, str(admission_status),
        admission_authorized, threads, str(tune_output), str(admission_output),
    )


def _parse_protocol(root: Mapping[str, object]) -> ProtocolContract:
    value = _mapping(root["protocol"], "protocol")
    integer_fields = (
        "node_count", "steps", "sink_node", "max_hops", "step_duration_us",
        "ack_delay_steps", "listen_window_us", "mailbox_delay_steps",
        "maximum_packets_per_nonroot_per_step", "sink_decoder_logical_compute_units",
        "header_bytes",
        "contributor_bitmap_bits", "maximum_reset_epoch", "maximum_source_step",
        "maximum_contribution_age",
    )
    descriptive = (
        "tree_construction", "tree_hash_semantics", "sink_decoder_compute_tier",
        "store_and_forward_semantics",
        "failure_semantics", "retry_semantics", "route_semantics",
        "payload_semantics", "component_encoding", "saturation_semantics",
        "duplicate_semantics", "age_semantics", "case_boundary",
    )
    _keys(value, integer_fields + descriptive, "protocol")
    integers = {
        field: _integer(value[field], f"protocol.{field}", 0 if field == "sink_node" else 1)
        for field in integer_fields
    }
    if (integers["node_count"], integers["steps"], integers["sink_node"], integers["max_hops"]) != (20, 64, 0, 3):
        raise ValueError("the frozen design is N=20, T=64, sink=0, H=3")
    if (
        integers["mailbox_delay_steps"],
        integers["maximum_packets_per_nonroot_per_step"],
        integers["listen_window_us"],
    ) != (1, 1, 95_000):
        raise ValueError("store-and-forward requires one delayed frame and a 95 ms window")
    if value["sink_decoder_compute_tier"] != "rich" or integers["sink_decoder_logical_compute_units"] != 4:
        raise ValueError("sink decoder must request exactly four rich logical compute units")
    if (integers["header_bytes"], integers["contributor_bitmap_bits"]) != (12, 32):
        raise ValueError("wire header and contributor bitmap differ from codec v1")
    if integers["node_count"] > integers["contributor_bitmap_bits"]:
        raise ValueError("contributor bitmap cannot represent every node")
    return ProtocolContract(**integers)


def _parse_resource_cost(root: Mapping[str, object]) -> ResourceCostModel:
    value = _mapping(root["resource_cost"], "resource_cost")
    fields = tuple(ResourceCostModel.__dataclass_fields__)
    _keys(value, fields, "resource_cost")
    return ResourceCostModel(**{field: _integer(value[field], f"resource_cost.{field}") for field in fields})


def _validate_selection_and_gate(root: Mapping[str, object]) -> None:
    selection = _mapping(root["candidate_selection"], "candidate_selection")
    expected = (
        "fit_use", "tune_use", "selection", "direct_tune_stop_reference",
        "minimum_relative_mse_gain", "aggregate_relative_mse_gain_required",
        "minimum_passing_tune_cases", "tune_case_count",
        "require_finite_full_denominator_and_physical_feasibility",
        "direct_work_latency_and_availability",
        "stop_before_admission_if_not_met", "admission_requires_separate_review_even_after_pass",
    )
    _keys(selection, expected, "candidate_selection")
    if (
        _number(selection["minimum_relative_mse_gain"], "candidate_selection.minimum_relative_mse_gain", 0.15, 0.15),
        _number(selection["aggregate_relative_mse_gain_required"], "candidate_selection.aggregate_relative_mse_gain_required", 0.15, 0.15),
    ) != (0.15, 0.15):
        raise ValueError("direct tune stop must require 15 percent task headroom")
    if (_integer(selection["minimum_passing_tune_cases"], "minimum_passing_tune_cases", 1), _integer(selection["tune_case_count"], "tune_case_count", 1)) != (2, 2):
        raise ValueError("direct tune stop must pass both tune cases")
    for field in (
        "require_finite_full_denominator_and_physical_feasibility",
        "stop_before_admission_if_not_met",
        "admission_requires_separate_review_even_after_pass",
    ):
        if not _boolean(selection[field], f"candidate_selection.{field}"):
            raise ValueError(f"candidate_selection.{field} must remain true")
    if "do_not_use" not in str(selection["direct_work_latency_and_availability"]):
        raise ValueError("direct work must be reported but gate-ineligible")
    gate = _mapping(root["admission_gate"], "admission_gate")
    gate_expected = (
        "reference_control_order", "reference_selection", "minimum_relative_mse_gain",
        "minimum_passing_cases", "case_count", "aggregate_relative_mse_gain_required",
        "maximum_relative_mse_regression_vs_selected_direct",
        "minimum_aggregate_transport_byte_reduction_vs_selected_direct",
        "casewise_all_accounting_latency_failure_and_availability_nonincrease",
        "aggregate_all_accounting_latency_failure_and_availability_nonincrease", "stop_if_not_met",
    )
    _keys(gate, gate_expected, "admission_gate")
    if tuple(_sequence(gate["reference_control_order"], "reference_control_order")) != CONTROL_ORDER:
        raise ValueError("whole-arm control order differs")
    if (_number(gate["minimum_relative_mse_gain"], "minimum_relative_mse_gain", 0.15, 0.15), _number(gate["aggregate_relative_mse_gain_required"], "aggregate_relative_mse_gain_required", 0.15, 0.15)) != (0.15, 0.15):
        raise ValueError("admission gain must remain 15 percent")
    if (
        _number(gate["maximum_relative_mse_regression_vs_selected_direct"], "maximum_relative_mse_regression_vs_selected_direct", 0.05, 0.05),
        _number(gate["minimum_aggregate_transport_byte_reduction_vs_selected_direct"], "minimum_aggregate_transport_byte_reduction_vs_selected_direct", 0.15, 0.15),
    ) != (0.05, 0.15):
        raise ValueError("aggregate must preserve direct task value and reduce transport")
    if (_integer(gate["minimum_passing_cases"], "minimum_passing_cases", 1), _integer(gate["case_count"], "case_count", 1)) != (5, 6):
        raise ValueError("admission gate must remain 5/6")
    for field in gate_expected[8:]:
        if not _boolean(gate[field], f"admission_gate.{field}"):
            raise ValueError(f"admission_gate.{field} must remain true")


def _validate_accounting(root: Mapping[str, object]) -> None:
    value = _mapping(root["accounting_contract"], "accounting_contract")
    _keys(value, ("primary_six_requested_axes", "realized_guard_axes", "transport_guard_axes", "aggregation_rule", "primitive_or_mac_axes", "primitive_rule", "layer_rule"), "accounting_contract")
    if tuple(_sequence(value["primary_six_requested_axes"], "requested axes")) != REQUESTED_AXES:
        raise ValueError("requested accounting axes differ")
    if tuple(_sequence(value["realized_guard_axes"], "realized axes")) != REALIZED_AXES:
        raise ValueError("realized accounting axes differ")
    if tuple(_sequence(value["transport_guard_axes"], "transport axes")) != TRANSPORT_AXES:
        raise ValueError("transport accounting axes differ")
    if tuple(_sequence(value["primitive_or_mac_axes"], "primitive axes")) != PRIMITIVE_OR_MAC_AXES:
        raise ValueError("primitive/MAC accounting axes differ")
    aggregation = str(value["aggregation_rule"])
    if (
        "shared_relay_logical_payload_byte_hops_is_zero" not in aggregation
        or "no_supplementary_aggregation_metric_may_be_added_to_or_substitute" not in aggregation
    ):
        raise ValueError("one-hop aggregation must use the authoritative origin/physical ledgers")
    if "never_add" not in str(value["primitive_rule"]) or "energy" not in str(value["primitive_rule"]):
        raise ValueError("primitive/MAC work must remain separate and non-energy")


def load_spatial_sketch_contract(
    path: str | Path,
    *,
    snapshot_bytes: bytes | None = None,
) -> SpatialSketchContract:
    source = Path(path)
    try:
        if snapshot_bytes is not None and type(snapshot_bytes) is not bytes:
            raise TypeError("snapshot_bytes must be immutable bytes")
        text = (
            source.read_text(encoding="utf-8")
            if snapshot_bytes is None
            else snapshot_bytes.decode("utf-8")
        )
        document = json.loads(
            text, object_pairs_hook=_no_duplicate_object,
            parse_constant=lambda token: (_ for _ in ()).throw(ValueError(f"non-finite JSON token {token}")),
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"unable to load spatial-sketch config: {source}") from error
    root = _mapping(document, "config")
    expected_root = (
        "schema", "experiment_id", "design_base_commit", "execution", "causal_contract",
        "protocol", "direct_candidates", "direct_screen_protocol",
        "candidate_selection", "physical", "transport",
        "resource_cost", "fit_cases", "tune_cases", "admission_cases", "arms",
        "accounting_contract", "latency_contract", "admission_gate",
    )
    _keys(root, expected_root, "config")
    if root["schema"] != SCHEMA or root["design_base_commit"] != DESIGN_BASE_COMMIT:
        raise ValueError("schema or frozen design base commit differs")
    experiment_id = root["experiment_id"]
    if type(experiment_id) is not str or not experiment_id:
        raise ValueError("experiment_id must be a nonempty string")
    execution = _parse_execution(root)
    protocol = _parse_protocol(root)
    resource_cost = _parse_resource_cost(root)
    if resource_cost.rich_compute_units != protocol.sink_decoder_logical_compute_units:
        raise ValueError("sink decoder logical units differ from ResourceCostModel.rich")
    candidates = tuple(DirectCandidateContract.parse(row, index, header_bytes=protocol.header_bytes) for index, row in enumerate(_sequence(root["direct_candidates"], "direct_candidates")))
    if not 1 <= len(candidates) <= 3 or len({row.name for row in candidates}) != len(candidates):
        raise ValueError("one to three uniquely named direct candidates are required")
    direct_screen = parse_direct_screen_protocol(root["direct_screen_protocol"])
    _validate_selection_and_gate(root)
    _validate_accounting(root)
    causal = _mapping(root["causal_contract"], "causal_contract")
    forbidden = tuple(_sequence(causal.get("forbidden_inputs"), "causal_contract.forbidden_inputs"))
    for token in ("current_remote_truth_not_delivered_by_the_paid_tree", "free_causal_global_union", "admission_outcomes_during_fit_or_tune"):
        if token not in forbidden:
            raise ValueError(f"causal contract must forbid {token}")
    if causal.get("consumer") != "node_0_sink_only" or "step_end" not in str(causal.get("same_cut_controls")):
        raise ValueError("consumer and same-cut control rules differ")
    if "requested_and_realized_exactly_as_4" not in str(causal.get("sink_issue_rule")):
        raise ValueError("sink issue must require exact requested and realized rich compute")
    rosters = []
    for key, count in (("fit_cases", 2), ("tune_cases", 2), ("admission_cases", 6)):
        rows = tuple(SeedCase.parse(row, f"{key}[{index}]") for index, row in enumerate(_sequence(root[key], key)))
        if len(rows) != count:
            raise ValueError(f"{key} must contain exactly {count} cases")
        rosters.append(rows)
    fit, tune, admission = rosters
    all_cases = fit + tune + admission
    if len({row.case_id for row in all_cases}) != len(all_cases):
        raise ValueError("case ids must be globally unique")
    flat_seeds = tuple(seed for row in all_cases for seed in row.seed_values())
    if len(flat_seeds) != len(set(flat_seeds)):
        raise ValueError("fit, tune and admission seeds must be globally disjoint")
    expected_seeds = tuple(
        base * 1000 + domain
        for base in EXPECTED_CASE_BASES
        for domain in range(1, 9)
    )
    if flat_seeds != expected_seeds:
        raise ValueError("seed roster differs from the frozen ten-case domain bundles")
    arms = tuple(ArmContract.parse(row, index) for index, row in enumerate(_sequence(root["arms"], "arms")))
    if len(arms) < 6 or arms[1].name != "selected_spatial_sketch_direct_same_cut":
        raise ValueError("selected direct spatial-sketch control is missing")
    if tuple(row.name for row in arms[2:6]) != CONTROL_ORDER:
        raise ValueError("step-end control roster or order differs")
    if arms[0].gate_role != "candidate" or any(row.admission_eligible or row.telemetry_accounted for row in arms if row.gate_role == "diagnostic"):
        raise ValueError("candidate or diagnostic eligibility metadata differs")
    canonical = json.dumps(root, sort_keys=True, separators=(",", ":"), allow_nan=False)
    normalized = json.loads(canonical)
    normalized["execution"].update({
        "tune_screen_review_status": "pending_independent_review",
        "tune_screen_authorized": False,
        "admission_review_status": "pending_independent_review",
        "admission_authorized": False,
    })
    frozen = json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if hashlib.sha256(frozen.encode("utf-8")).hexdigest() != FROZEN_DESIGN_SHA256:
        raise ValueError("config differs from the frozen spatial-sketch design")
    contract = SpatialSketchContract(
        experiment_id=str(experiment_id), design_base_commit=DESIGN_BASE_COMMIT,
        execution=execution, protocol=protocol, direct_candidates=candidates,
        direct_screen=direct_screen,
        resource_cost=resource_cost, fit_cases=fit, tune_cases=tune,
        admission_cases=admission, arms=arms, canonical_json=canonical,
        config_sha256=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    )
    _LOADED_CONTRACTS.add(contract)
    return contract


load_persistent_signed_spatial_sketch_contract = load_spatial_sketch_contract

__all__ = [
    "CONTROL_ORDER", "DESIGN_BASE_COMMIT", "EXPECTED_CASE_BASES",
    "FROZEN_DESIGN_SHA256",
    "FROZEN_NODE_COUNT", "FROZEN_STEPS", "PRIMITIVE_OR_MAC_AXES",
    "REALIZED_AXES", "REQUESTED_AXES",
    "SCHEMA", "SEED_FIELDS", "TRANSPORT_AXES", "ArmContract",
    "DirectCandidateContract", "DirectScreenProtocol", "ExecutionAuthority",
    "ProtocolContract", "SeedCase",
    "SpatialSketchContract", "load_persistent_signed_spatial_sketch_contract",
    "load_spatial_sketch_contract", "require_loaded_spatial_sketch_contract",
]
