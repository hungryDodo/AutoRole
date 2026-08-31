"""Strict contract for the low-work periodic-kernel Pareto screen."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import weakref

from autorole.experiment.persistent_signed_kernel_filter_contract import (
    CONTROL_ORDER,
    KernelCandidate,
    KernelExecution,
    KernelFilterContract,
    KernelProtocol,
    _register_kernel_filter_contract,
)
from autorole.experiment.persistent_signed_spatial_sketch_contract import SeedCase
from autorole.experiment.persistent_signed_spatial_sketch_direct_contract import (
    parse_direct_screen_protocol,
)
from autorole.sim.resource_accounting import ResourceCostModel


SCHEMA = "autorole.persistent-signed-periodic-kernel-pareto-contract.v1"
EXPERIMENT_ID = "persistent_signed_periodic_kernel_pareto_train_v1"
DESIGN_BASE_COMMIT = "6899fc243a6697339971ab00cbc723e17dfc4d2a"
FROZEN_DESIGN_SHA256 = "40ae5204c9bc6da48ea67fd9954462f43367f66fc9f36d2056da2ca658fbc2e6"
FIXED_TRACE_ARM = "periodic_round_robin_same_cut"
EXPECTED_CASE_BASES = (
    931001, 931101,
    932001, 932101, 932201, 932401, 932501, 932601,
)


def _no_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _mapping(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict) or any(type(key) is not str for key in value):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _sequence(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a JSON array")
    return value


def _keys(value: dict[str, object], expected: tuple[str, ...], name: str) -> None:
    if set(value) != set(expected):
        raise ValueError(f"{name} keys differ from the frozen schema")


def _integer(value: object, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _number(value: object, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _boolean(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be boolean")
    return value


def _sha(value: object, name: str) -> str:
    if type(value) is not str or len(value) != 64:
        raise ValueError(f"{name} must be one lowercase SHA-256")
    try:
        canonical = bytes.fromhex(value).hex()
    except ValueError as error:
        raise ValueError(f"{name} must be one lowercase SHA-256") from error
    if canonical != value:
        raise ValueError(f"{name} must be one lowercase SHA-256")
    return value


@dataclass(frozen=True)
class PeriodicKernelGateSpec:
    minimum_gain: float
    minimum_passing_cases: int
    case_count: int
    maximum_legal_work_ratio: float

    def __post_init__(self) -> None:
        if (
            self.minimum_gain != 0.15
            or self.minimum_passing_cases != 5
            or self.case_count != 6
            or self.maximum_legal_work_ratio != 0.60
        ):
            raise ValueError("periodic-kernel gate constants differ")


@dataclass(frozen=True, eq=False)
class PeriodicKernelContract(KernelFilterContract):
    gate: PeriodicKernelGateSpec
    source_result_path: str
    source_result_sha256: str

    @property
    def screen_cases(self) -> tuple[SeedCase, ...]:
        return self.tune_cases

    def require_screen_authority(self) -> None:
        self.require_tune_authority()

    def manifest(self) -> dict[str, object]:
        result = {
            "schema": "autorole.persistent-signed-periodic-kernel-manifest.v1",
            "experiment_id": self.experiment_id,
            "design_base_commit": self.design_base_commit,
            "config_sha256": self.config_sha256,
            "screen_review_status": self.execution.tune_review_status,
            "screen_authorized": self.execution.tune_authorized,
            "output_path": self.execution.tune_output_path,
            "fixed_candidate": self.candidates[0].name,
            "fixed_trace_arm": FIXED_TRACE_ARM,
            "fit_case_ids": [row.case_id for row in self.fit_cases],
            "screen_case_ids": [row.case_id for row in self.screen_cases],
            "gate": asdict(self.gate),
            "source_result_path": self.source_result_path,
            "source_result_sha256": self.source_result_sha256,
            "learner_fresh_q7_hardware_authorized": False,
        }
        json.dumps(result, sort_keys=True, allow_nan=False)
        return result


_LOADED: weakref.WeakSet[PeriodicKernelContract] = weakref.WeakSet()


def require_loaded_periodic_kernel_contract(
    value: object,
) -> PeriodicKernelContract:
    if not isinstance(value, PeriodicKernelContract) or value not in _LOADED:
        raise TypeError("periodic-kernel execution requires a parser-issued contract")
    return value


def _parse_execution(root: dict[str, object]) -> KernelExecution:
    value = _mapping(root["execution"], "execution")
    _keys(value, (
        "scope", "screen_review_status", "screen_authorized", "cpu_threads",
        "output_path", "learner_authorized", "fresh_evaluation_authorized",
        "q7_authorized", "hardware_authorized",
    ), "execution")
    if value["scope"] != "train_only":
        raise ValueError("periodic-kernel screen must remain train-only")
    pair = (
        value["screen_review_status"],
        _boolean(value["screen_authorized"], "screen_authorized"),
    )
    if pair not in (("pending", False), ("go", True)):
        raise ValueError("screen authority must change as a paired state")
    for field in (
        "learner_authorized", "fresh_evaluation_authorized",
        "q7_authorized", "hardware_authorized",
    ):
        if _boolean(value[field], field):
            raise ValueError(f"execution.{field} must remain false")
    output = value["output_path"]
    if type(output) is not str or not output:
        raise ValueError("screen output path must be nonempty text")
    threads = _integer(value["cpu_threads"], "cpu_threads", 1)
    if threads != 1:
        raise ValueError("periodic-kernel screen requires one CPU thread")
    return KernelExecution(
        str(pair[0]), pair[1], "pending", False, threads, output,
        f"{output}.downstream_closed",
    )


def _parse_protocol(root: dict[str, object]) -> KernelProtocol:
    value = _mapping(root["protocol"], "protocol")
    numeric = (
        "node_count", "steps", "sink_node", "max_hops", "step_duration_us",
        "ack_delay_steps", "listen_window_us", "sink_decoder_logical_compute_units",
        "payload_bytes",
    )
    text = (
        "sink_decoder_compute_tier", "prediction_cut", "mailbox_rule", "reset_rule",
    )
    _keys(value, numeric + text, "protocol")
    values = {
        field: _integer(value[field], field, 0 if field == "sink_node" else 1)
        for field in numeric
    }
    if tuple(values[field] for field in numeric) != (
        20, 64, 0, 3, 100_000, 1, 95_000, 4, 1,
    ) or value["sink_decoder_compute_tier"] != "rich":
        raise ValueError("periodic-kernel protocol differs from N20/T64/H3/scalar/rich4")
    if any(type(value[field]) is not str or not value[field] for field in text):
        raise ValueError("protocol causal-cut descriptions must be nonempty")
    return KernelProtocol(**values)


def _parse_candidate(root: dict[str, object]) -> KernelCandidate:
    value = _mapping(root["fixed_kernel"], "fixed_kernel")
    _keys(value, ("name", "sigma_m", "weight_fraction_bits"), "fixed_kernel")
    candidate = KernelCandidate(
        str(value["name"]), _number(value["sigma_m"], "sigma_m"),
        _integer(value["weight_fraction_bits"], "weight_fraction_bits", 1),
    )
    if (candidate.name, candidate.sigma_m, candidate.weight_fraction_bits) != (
        "gaussian_sigma12m_q12", 12.0, 12,
    ):
        raise ValueError("periodic-kernel candidate must remain fixed sigma12/Q12")
    return candidate


def _parse_gate(root: dict[str, object]) -> PeriodicKernelGateSpec:
    value = _mapping(root["selection_and_gate"], "selection_and_gate")
    expected = (
        "fixed_candidate_trace", "control_order", "static_fit_selection",
        "strongest_task_reference", "minimum_relative_mse_gain_vs_same_trace",
        "minimum_relative_mse_gain_vs_strongest_task_reference",
        "minimum_passing_cases", "screen_case_count",
        "aggregate_relative_mse_gain_required",
        "maximum_aggregate_legal_trace_ratio_for_requested_sensing",
        "maximum_aggregate_legal_trace_ratio_for_realized_sensing",
        "maximum_aggregate_legal_trace_ratio_for_requested_listening",
        "maximum_aggregate_legal_trace_ratio_for_realized_listening",
        "maximum_aggregate_legal_trace_ratio_for_idle_listening",
        "require_aggregate_prediction_age_not_worse_than_legal_trace",
        "require_exact_same_trace_action_requested_realized_transport_latency_availability_and_padded_ops",
        "require_candidate_not_pareto_dominated_by_any_complete_control_casewise_and_aggregate",
        "require_finite_full_64x20_denominator_and_physical_feasibility",
        "pass_opens_only_a_new_learner_design_not_fresh_q7_or_hardware",
    )
    _keys(value, expected, "selection_and_gate")
    if value["fixed_candidate_trace"] != FIXED_TRACE_ARM:
        raise ValueError("candidate trace must remain periodic round robin")
    if tuple(_sequence(value["control_order"], "control_order")) != CONTROL_ORDER:
        raise ValueError("control order differs from the frozen complete arms")
    text = (value["static_fit_selection"], value["strongest_task_reference"])
    if any(type(row) is not str or not row for row in text):
        raise ValueError("selection descriptions must be nonempty")
    gains = (
        _number(value["minimum_relative_mse_gain_vs_same_trace"], "same gain"),
        _number(value["minimum_relative_mse_gain_vs_strongest_task_reference"], "reference gain"),
        _number(value["aggregate_relative_mse_gain_required"], "aggregate gain"),
    )
    ratios = tuple(
        _number(value[field], field)
        for field in expected
        if field.startswith("maximum_aggregate_legal_trace_ratio")
    )
    if gains != (0.15, 0.15, 0.15) or ratios != (0.60,) * 5:
        raise ValueError("task or legal-work repair thresholds differ")
    for field in expected:
        if field.startswith("require_") or field.startswith("pass_opens_"):
            if not _boolean(value[field], field):
                raise ValueError(f"{field} must remain true")
    return PeriodicKernelGateSpec(
        minimum_gain=0.15,
        minimum_passing_cases=_integer(value["minimum_passing_cases"], "minimum_passing_cases", 1),
        case_count=_integer(value["screen_case_count"], "screen_case_count", 1),
        maximum_legal_work_ratio=0.60,
    )


def _parse_resource_cost(root: dict[str, object]) -> ResourceCostModel:
    value = _mapping(root["resource_cost"], "resource_cost")
    fields = tuple(ResourceCostModel.__dataclass_fields__)
    _keys(value, fields, "resource_cost")
    result = ResourceCostModel(**{
        field: _integer(value[field], f"resource_cost.{field}") for field in fields
    })
    if result.rich_compute_units != 4:
        raise ValueError("rich decoder charge must remain four units")
    return result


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
    all_rows = fit + screen
    if tuple(row.case_id for row in fit) != ("fit_0", "fit_1") or tuple(
        row.case_id for row in screen
    ) != tuple(f"screen_{index}" for index in range(6)):
        raise ValueError("periodic-kernel case ids differ from the frozen roster")
    flat = tuple(seed for row in all_rows for seed in row.seed_values())
    expected = tuple(base + offset for base in EXPECTED_CASE_BASES for offset in range(8))
    if flat != expected or len(flat) != len(set(flat)):
        raise ValueError("periodic-kernel formal seed roster differs or overlaps")
    return fit, screen


def _parse_lineage(root: dict[str, object]) -> tuple[str, str]:
    value = _mapping(root["lineage"], "lineage")
    _keys(value, (
        "source_contract", "source_result", "source_result_sha256",
        "source_terminal_decision", "source_selected_decoder",
        "allowed_transfer", "forbidden_transfer",
    ), "lineage")
    expected = (
        "configs/experiments/persistent_signed_causal_kernel_filter_train_v1.json",
        "outputs/exploratory/persistent_signed_causal_kernel_filter_tune_v1.json",
        "1c53b23beaa63b075b84b40792b84f7f18697b71c69dd78370e0927a4adfe114",
        "STOP_NO_CAUSAL_KERNEL_FILTER_HEADROOM",
        "gaussian_sigma12m_q12",
    )
    actual = tuple(value[field] for field in (
        "source_contract", "source_result", "source_result_sha256",
        "source_terminal_decision", "source_selected_decoder",
    ))
    if actual != expected:
        raise ValueError("kernel lineage differs from the audited terminal result")
    for field in ("allowed_transfer", "forbidden_transfer"):
        if type(value[field]) is not str or not value[field]:
            raise ValueError("lineage claim boundaries must be nonempty")
    return str(value["source_result"]), _sha(
        value["source_result_sha256"], "source_result_sha256"
    )


def load_periodic_kernel_contract(
    path: str | Path, *, snapshot_bytes: bytes | None = None
) -> PeriodicKernelContract:
    source = Path(path)
    try:
        if snapshot_bytes is not None and type(snapshot_bytes) is not bytes:
            raise TypeError("snapshot_bytes must be immutable bytes")
        text = (
            source.read_text(encoding="utf-8")
            if snapshot_bytes is None else snapshot_bytes.decode("utf-8")
        )
        document = json.loads(
            text,
            object_pairs_hook=_no_duplicates,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON token {token}")
            ),
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"unable to load periodic-kernel config: {source}") from error
    root = _mapping(document, "config")
    expected = (
        "schema", "experiment_id", "design_base_commit", "hypothesis",
        "execution", "protocol", "fixed_kernel", "lineage", "filter_semantics",
        "selection_and_gate", "physical", "transport", "resource_cost",
        "direct_screen_protocol", "fit_cases", "screen_cases",
    )
    _keys(root, expected, "config")
    if (
        root["schema"] != SCHEMA
        or root["experiment_id"] != EXPERIMENT_ID
        or root["design_base_commit"] != DESIGN_BASE_COMMIT
        or type(root["hypothesis"]) is not str
        or not root["hypothesis"]
    ):
        raise ValueError("periodic-kernel identity, base commit or hypothesis differs")
    execution = _parse_execution(root)
    protocol = _parse_protocol(root)
    candidate = _parse_candidate(root)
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
    normalized["execution"].update({
        "screen_review_status": "pending",
        "screen_authorized": False,
    })
    frozen = json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if hashlib.sha256(frozen.encode("utf-8")).hexdigest() != FROZEN_DESIGN_SHA256:
        raise ValueError("config differs from the frozen periodic-kernel design")
    contract = PeriodicKernelContract(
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
        gate=gate,
        source_result_path=source_result,
        source_result_sha256=source_sha,
    )
    _LOADED.add(contract)
    _register_kernel_filter_contract(contract)
    return contract


__all__ = [
    "DESIGN_BASE_COMMIT", "EXPECTED_CASE_BASES", "EXPERIMENT_ID",
    "FIXED_TRACE_ARM", "FROZEN_DESIGN_SHA256", "PeriodicKernelContract",
    "PeriodicKernelGateSpec", "load_periodic_kernel_contract",
    "require_loaded_periodic_kernel_contract",
]
