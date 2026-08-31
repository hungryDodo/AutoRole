"""Strict contract for the public-geometry A-optimal kernel screen."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import weakref

from autorole.experiment.persistent_signed_a_optimal_schedule import (
    AOptimalScheduleSpec,
)
from autorole.experiment.persistent_signed_kernel_filter_contract import (
    KernelFilterContract,
    _register_kernel_filter_contract,
)
from autorole.experiment.persistent_signed_periodic_kernel_contract import (
    _boolean,
    _keys,
    _mapping,
    _no_duplicates,
    _number,
    _parse_candidate,
    _parse_execution,
    _parse_protocol,
    _parse_resource_cost,
    _sequence,
    _sha,
)
from autorole.experiment.persistent_signed_spatial_sketch_contract import SeedCase
from autorole.experiment.persistent_signed_spatial_sketch_direct_contract import (
    parse_direct_screen_protocol,
)


SCHEMA = "autorole.persistent-signed-public-a-optimal-kernel-contract.v1"
EXPERIMENT_ID = "persistent_signed_public_a_optimal_kernel_train_v1"
DESIGN_BASE_COMMIT = "c9e59eb0e865bbeca5a88f844bedd8d7a15f0d48"
FROZEN_DESIGN_SHA256 = "17cdf371f44b7cb08adadce6a5df665d239a83691e7a89caf618d23b437fe320"
EXPECTED_CASE_BASES = (
    941001,
    941101,
    942001,
    942101,
    942201,
    942301,
    942401,
    942501,
)
SAMPLE_HOLD_ARMS = (
    "matched_direct_sample_hold_same_cut",
    "fit_grid_static_reporters_sample_hold_same_cut",
    "periodic_round_robin_sample_hold_same_cut",
    "legal_local_delta_age_sample_hold_same_cut",
)
KERNEL_CONTROL_ARMS = (
    "matched_direct_kernel_same_cut",
    "fit_grid_static_reporters_kernel_same_cut",
    "periodic_round_robin_kernel_same_cut",
    "legal_local_delta_age_kernel_same_cut",
)
COMPLETE_CONTROL_ORDER = tuple(
    value
    for pair in zip(SAMPLE_HOLD_ARMS, KERNEL_CONTROL_ARMS)
    for value in pair
)
CANDIDATE_ARM = "public_geometry_a_optimal_kernel_same_cut"
SAME_TRACE_ARM = "public_geometry_a_optimal_sample_hold_same_cut"


@dataclass(frozen=True)
class AOptimalGateSpec:
    minimum_gain: float
    minimum_passing_cases: int
    case_count: int

    def __post_init__(self) -> None:
        if (
            self.minimum_gain != 0.15
            or self.minimum_passing_cases != 5
            or self.case_count != 6
        ):
            raise ValueError("A-optimal gate constants differ from the frozen rule")


@dataclass(frozen=True, eq=False)
class PublicAOptimalKernelContract(KernelFilterContract):
    schedule_spec: AOptimalScheduleSpec
    gate: AOptimalGateSpec
    source_result_path: str
    source_result_sha256: str

    @property
    def screen_cases(self) -> tuple[SeedCase, ...]:
        return self.tune_cases

    def require_screen_authority(self) -> None:
        self.require_tune_authority()

    def manifest(self) -> dict[str, object]:
        result = {
            "schema": "autorole.persistent-signed-public-a-optimal-kernel-manifest.v1",
            "experiment_id": self.experiment_id,
            "design_base_commit": self.design_base_commit,
            "config_sha256": self.config_sha256,
            "screen_review_status": self.execution.tune_review_status,
            "screen_authorized": self.execution.tune_authorized,
            "output_path": self.execution.tune_output_path,
            "fixed_candidate": self.candidates[0].name,
            "candidate_arm": CANDIDATE_ARM,
            "same_trace_arm": SAME_TRACE_ARM,
            "complete_control_order": list(COMPLETE_CONTROL_ORDER),
            "fit_case_ids": [row.case_id for row in self.fit_cases],
            "screen_case_ids": [row.case_id for row in self.screen_cases],
            "schedule_spec": asdict(self.schedule_spec),
            "gate": asdict(self.gate),
            "source_result_path": self.source_result_path,
            "source_result_sha256": self.source_result_sha256,
            "learner_fresh_q7_hardware_authorized": False,
        }
        json.dumps(result, sort_keys=True, allow_nan=False)
        return result


_LOADED: weakref.WeakSet[PublicAOptimalKernelContract] = weakref.WeakSet()


def require_loaded_a_optimal_contract(
    value: object,
) -> PublicAOptimalKernelContract:
    if not isinstance(value, PublicAOptimalKernelContract) or value not in _LOADED:
        raise TypeError("A-optimal execution requires a parser-issued contract")
    return value


def _parse_schedule(root: dict[str, object]) -> AOptimalScheduleSpec:
    value = _mapping(root["public_a_optimal_schedule"], "public_a_optimal_schedule")
    numeric = (
        "node_count",
        "epoch_count",
        "cadence_steps",
        "reporter_quota",
        "measurement_noise_q12",
        "process_noise_q12_per_step",
    )
    text = (
        "initial_covariance",
        "greedy_score",
        "virtual_forecast",
        "runtime_form",
        "causal_inputs",
        "forbidden_inputs",
        "nonreporter_rule",
        "deployment_boundary",
    )
    _keys(value, numeric + text, "public_a_optimal_schedule")
    if any(type(value[field]) is not str or not value[field] for field in text):
        raise ValueError("schedule semantics must be nonempty text")
    numbers = {}
    for field in numeric:
        item = value[field]
        if type(item) is not int or item < 1:
            raise ValueError(f"public_a_optimal_schedule.{field} must be positive")
        numbers[field] = item
    return AOptimalScheduleSpec(**numbers)


def _parse_gate(root: dict[str, object]) -> AOptimalGateSpec:
    value = _mapping(root["selection_and_gate"], "selection_and_gate")
    expected = (
        "candidate_arm",
        "same_trace_control",
        "complete_control_order",
        "static_fit_selection",
        "strongest_task_reference",
        "minimum_relative_mse_gain_vs_same_trace",
        "minimum_relative_mse_gain_vs_strongest_task_reference",
        "minimum_passing_cases",
        "screen_case_count",
        "aggregate_relative_mse_gain_required",
        "require_candidate_requested_realized_transport_latency_availability_and_padded_compute_not_worse_than_the_same_whole_reference",
        "require_candidate_not_pareto_dominated_by_any_complete_control_casewise_and_aggregate",
        "require_exact_same_trace_action_requested_realized_transport_latency_availability_and_padded_ops",
        "require_fixed_schedule_generated_only_from_public_geometry_and_frozen_constants",
        "require_finite_full_64x20_denominator_and_physical_feasibility",
        "pass_opens_only_paid_dynamic_assignment_design_not_learner_fresh_q7_or_hardware",
    )
    _keys(value, expected, "selection_and_gate")
    if (
        value["candidate_arm"] != CANDIDATE_ARM
        or value["same_trace_control"] != SAME_TRACE_ARM
        or tuple(_sequence(value["complete_control_order"], "control_order"))
        != COMPLETE_CONTROL_ORDER
    ):
        raise ValueError("A-optimal candidate or complete controls differ")
    for field in ("static_fit_selection", "strongest_task_reference"):
        if type(value[field]) is not str or not value[field]:
            raise ValueError(f"{field} must be nonempty text")
    gains = (
        _number(value["minimum_relative_mse_gain_vs_same_trace"], "same gain"),
        _number(
            value["minimum_relative_mse_gain_vs_strongest_task_reference"],
            "reference gain",
        ),
        _number(value["aggregate_relative_mse_gain_required"], "aggregate gain"),
    )
    if gains != (0.15, 0.15, 0.15):
        raise ValueError("A-optimal task thresholds differ")
    for field in expected:
        if field.startswith("require_") or field.startswith("pass_opens_"):
            if not _boolean(value[field], field):
                raise ValueError(f"{field} must remain true")
    passing = value["minimum_passing_cases"]
    count = value["screen_case_count"]
    if type(passing) is not int or type(count) is not int:
        raise ValueError("case gate values must be integers")
    return AOptimalGateSpec(0.15, passing, count)


def _parse_cases(root: dict[str, object]) -> tuple[
    tuple[SeedCase, ...], tuple[SeedCase, ...]
]:
    rosters = []
    for key, count in (("fit_cases", 2), ("screen_cases", 6)):
        rows = tuple(
            SeedCase.parse(row, f"{key}[{index}]")
            for index, row in enumerate(_sequence(root[key], key))
        )
        if len(rows) != count:
            raise ValueError(f"{key} must contain exactly {count} cases")
        rosters.append(rows)
    fit, screen = rosters
    if tuple(row.case_id for row in fit) != ("fit_0", "fit_1") or tuple(
        row.case_id for row in screen
    ) != tuple(f"screen_{index}" for index in range(6)):
        raise ValueError("A-optimal case ids differ from the frozen roster")
    flat = tuple(seed for row in fit + screen for seed in row.seed_values())
    expected = tuple(
        base + offset for base in EXPECTED_CASE_BASES for offset in range(8)
    )
    if flat != expected or len(flat) != len(set(flat)):
        raise ValueError("A-optimal formal seed roster differs or overlaps")
    return fit, screen


def _parse_lineage(root: dict[str, object]) -> tuple[str, str]:
    value = _mapping(root["lineage"], "lineage")
    expected_keys = (
        "source_contract",
        "source_result",
        "source_result_sha256",
        "source_terminal_decision",
        "source_selected_decoder",
        "source_case_result",
        "allowed_transfer",
        "forbidden_transfer",
    )
    _keys(value, expected_keys, "lineage")
    expected = (
        "configs/experiments/persistent_signed_periodic_kernel_pareto_train_v1.json",
        "outputs/exploratory/persistent_signed_periodic_kernel_pareto_train_v1.json",
        "5c421a4b4367420f269b6ddbecb09582166b23e39014286ac8be9d98f3e4d49f",
        "STOP_NO_PERIODIC_KERNEL_PARETO_HEADROOM",
        "gaussian_sigma12m_q12",
    )
    actual = tuple(
        value[field]
        for field in (
            "source_contract",
            "source_result",
            "source_result_sha256",
            "source_terminal_decision",
            "source_selected_decoder",
        )
    )
    if actual != expected:
        raise ValueError("A-optimal lineage differs from the audited terminal result")
    for field in ("source_case_result", "allowed_transfer", "forbidden_transfer"):
        if type(value[field]) is not str or not value[field]:
            raise ValueError(f"lineage.{field} must be nonempty text")
    return str(value["source_result"]), _sha(
        value["source_result_sha256"], "source_result_sha256"
    )


def load_a_optimal_contract(
    path: str | Path, *, snapshot_bytes: bytes | None = None
) -> PublicAOptimalKernelContract:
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
            text,
            object_pairs_hook=_no_duplicates,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON token {token}")
            ),
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"unable to load A-optimal config: {source}") from error
    root = _mapping(document, "config")
    expected = (
        "schema",
        "experiment_id",
        "design_base_commit",
        "hypothesis",
        "execution",
        "protocol",
        "fixed_kernel",
        "public_a_optimal_schedule",
        "lineage",
        "filter_semantics",
        "selection_and_gate",
        "physical",
        "transport",
        "resource_cost",
        "direct_screen_protocol",
        "fit_cases",
        "screen_cases",
    )
    _keys(root, expected, "config")
    if (
        root["schema"] != SCHEMA
        or root["experiment_id"] != EXPERIMENT_ID
        or root["design_base_commit"] != DESIGN_BASE_COMMIT
        or type(root["hypothesis"]) is not str
        or not root["hypothesis"]
    ):
        raise ValueError("A-optimal identity, base commit or hypothesis differs")
    execution = _parse_execution(root)
    protocol = _parse_protocol(root)
    candidate = _parse_candidate(root)
    schedule = _parse_schedule(root)
    gate = _parse_gate(root)
    direct = parse_direct_screen_protocol(root["direct_screen_protocol"])
    resource = _parse_resource_cost(root)
    fit, screen = _parse_cases(root)
    source_result, source_sha = _parse_lineage(root)
    for section in ("filter_semantics", "physical", "transport"):
        if not _mapping(root[section], section):
            raise ValueError(f"{section} cannot be empty")
    canonical = json.dumps(root, sort_keys=True, separators=(",", ":"), allow_nan=False)
    normalized = json.loads(canonical)
    normalized["execution"].update(
        {"screen_review_status": "pending", "screen_authorized": False}
    )
    frozen = json.dumps(
        normalized, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    if hashlib.sha256(frozen.encode("utf-8")).hexdigest() != FROZEN_DESIGN_SHA256:
        raise ValueError("config differs from the frozen A-optimal design")
    contract = PublicAOptimalKernelContract(
        experiment_id=EXPERIMENT_ID,
        design_base_commit=DESIGN_BASE_COMMIT,
        execution=execution,
        protocol=protocol,
        candidates=(candidate,),
        direct_screen=direct,
        resource_cost=resource,
        fit_cases=fit,
        tune_cases=screen,
        admission_cases=(),
        canonical_json=canonical,
        config_sha256=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        schedule_spec=schedule,
        gate=gate,
        source_result_path=source_result,
        source_result_sha256=source_sha,
    )
    _LOADED.add(contract)
    _register_kernel_filter_contract(contract)
    return contract


__all__ = [
    "CANDIDATE_ARM",
    "COMPLETE_CONTROL_ORDER",
    "DESIGN_BASE_COMMIT",
    "EXPERIMENT_ID",
    "EXPECTED_CASE_BASES",
    "FROZEN_DESIGN_SHA256",
    "KERNEL_CONTROL_ARMS",
    "PublicAOptimalKernelContract",
    "SAME_TRACE_ARM",
    "SAMPLE_HOLD_ARMS",
    "load_a_optimal_contract",
    "require_loaded_a_optimal_contract",
]
