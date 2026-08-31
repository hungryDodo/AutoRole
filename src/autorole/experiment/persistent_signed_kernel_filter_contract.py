"""Strict contract for the train-only causal kernel-filter screen."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import weakref

from autorole.experiment.persistent_signed_spatial_sketch_contract import SeedCase
from autorole.experiment.persistent_signed_spatial_sketch_direct_contract import (
    DirectScreenProtocol,
    parse_direct_screen_protocol,
)
from autorole.sim.resource_accounting import ResourceCostModel


SCHEMA = "autorole.persistent-signed-causal-kernel-filter-contract.v1"
EXPERIMENT_ID = "persistent_signed_causal_kernel_filter_train_v1"
DESIGN_BASE_COMMIT = "3f6422d5c0d09b5445bde488c192eabc296431a0"
FROZEN_DESIGN_SHA256 = "3b1b2595164a878ace629bfca7a4a9cfada76542e991d1147038ceb562311c38"
EXPECTED_CASE_BASES = (
    921001, 921101, 922001, 922101,
    923001, 923101, 923201, 923301, 923501, 924001,
)
CONTROL_ORDER = (
    "matched_direct_same_cut",
    "fit_grid_static_reporters_same_cut",
    "periodic_round_robin_same_cut",
    "legal_local_delta_age_same_cut",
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


def _boolean(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be boolean")
    return value


def _number(value: object, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite")
    return float(value)


@dataclass(frozen=True)
class KernelExecution:
    tune_review_status: str
    tune_authorized: bool
    admission_review_status: str
    admission_authorized: bool
    cpu_threads: int
    tune_output_path: str
    admission_output_path: str

    @property
    def tune_actual_authorized(self) -> bool:
        return self.tune_review_status == "go" and self.tune_authorized

    @property
    def admission_actual_authorized(self) -> bool:
        return self.admission_review_status == "go" and self.admission_authorized


@dataclass(frozen=True)
class KernelProtocol:
    node_count: int
    steps: int
    sink_node: int
    max_hops: int
    step_duration_us: int
    ack_delay_steps: int
    listen_window_us: int
    sink_decoder_logical_compute_units: int
    payload_bytes: int


@dataclass(frozen=True)
class KernelCandidate:
    name: str
    sigma_m: float
    weight_fraction_bits: int

    @property
    def scale(self) -> int:
        return 1 << self.weight_fraction_bits


@dataclass(frozen=True, eq=False)
class KernelFilterContract:
    experiment_id: str
    design_base_commit: str
    execution: KernelExecution
    protocol: KernelProtocol
    candidates: tuple[KernelCandidate, ...]
    direct_screen: DirectScreenProtocol
    resource_cost: ResourceCostModel
    fit_cases: tuple[SeedCase, ...]
    tune_cases: tuple[SeedCase, ...]
    admission_cases: tuple[SeedCase, ...]
    canonical_json: str
    config_sha256: str

    @property
    def document(self) -> dict[str, object]:
        value = json.loads(self.canonical_json)
        assert isinstance(value, dict)
        return value

    def candidate(self, name: str) -> KernelCandidate:
        rows = tuple(row for row in self.candidates if row.name == name)
        if len(rows) != 1:
            raise KeyError(name)
        return rows[0]

    def require_tune_authority(self) -> None:
        if not self.execution.tune_actual_authorized:
            raise RuntimeError("kernel fit/tune execution requires go/true authority")

    def require_admission_authority(self, *, retained_tune_passed: bool) -> None:
        if retained_tune_passed is not True:
            raise RuntimeError("kernel admission requires one retained tune PASS")
        if not self.execution.admission_actual_authorized:
            raise RuntimeError("kernel admission requires separate go/true authority")

    def manifest(self) -> dict[str, object]:
        result = {
            "schema": "autorole.persistent-signed-kernel-filter-manifest.v1",
            "experiment_id": self.experiment_id,
            "design_base_commit": self.design_base_commit,
            "config_sha256": self.config_sha256,
            "execution": asdict(self.execution),
            "candidate_order": [row.name for row in self.candidates],
            "fit_case_ids": [row.case_id for row in self.fit_cases],
            "tune_case_ids": [row.case_id for row in self.tune_cases],
            "admission_case_ids": [row.case_id for row in self.admission_cases],
            "fresh_evaluation_present": False,
        }
        json.dumps(result, sort_keys=True, allow_nan=False)
        return result


_LOADED: weakref.WeakSet[KernelFilterContract] = weakref.WeakSet()


def require_loaded_kernel_filter_contract(value: object) -> KernelFilterContract:
    if not isinstance(value, KernelFilterContract) or value not in _LOADED:
        raise TypeError("kernel execution requires a parser-issued contract")
    return value


def _register_kernel_filter_contract(
    value: KernelFilterContract,
) -> KernelFilterContract:
    """Register one contract issued by a strict sibling loader."""

    if not isinstance(value, KernelFilterContract):
        raise TypeError("only KernelFilterContract can enter the trusted loader set")
    _LOADED.add(value)
    return value


def _parse_execution(root: dict[str, object]) -> KernelExecution:
    value = _mapping(root["execution"], "execution")
    _keys(value, (
        "scope", "tune_review_status", "tune_authorized",
        "admission_review_status", "admission_authorized", "cpu_threads",
        "tune_output_path", "admission_output_path", "learner_authorized",
        "fresh_evaluation_authorized", "q7_authorized", "hardware_authorized",
    ), "execution")
    if value["scope"] != "train_only":
        raise ValueError("kernel execution must remain train-only")
    for field in (
        "learner_authorized", "fresh_evaluation_authorized",
        "q7_authorized", "hardware_authorized",
    ):
        if _boolean(value[field], f"execution.{field}"):
            raise ValueError(f"execution.{field} must remain false")
    tune = (value["tune_review_status"], _boolean(value["tune_authorized"], "tune_authorized"))
    admission = (
        value["admission_review_status"],
        _boolean(value["admission_authorized"], "admission_authorized"),
    )
    if tune not in (("pending", False), ("go", True)):
        raise ValueError("tune authority must change as one pending/false or go/true pair")
    if admission not in (("pending", False), ("go", True)):
        raise ValueError("admission authority must change as one pending/false or go/true pair")
    if admission[1] and not tune[1]:
        raise ValueError("admission cannot be authorized before tune")
    outputs = (value["tune_output_path"], value["admission_output_path"])
    if any(type(path) is not str or not path for path in outputs) or outputs[0] == outputs[1]:
        raise ValueError("tune and admission outputs must be distinct paths")
    threads = _integer(value["cpu_threads"], "execution.cpu_threads", 1)
    if threads != 1:
        raise ValueError("kernel execution is frozen to one CPU thread")
    return KernelExecution(
        str(tune[0]), tune[1], str(admission[0]), admission[1], threads,
        str(outputs[0]), str(outputs[1]),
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
    numbers = {
        field: _integer(value[field], f"protocol.{field}", 0 if field == "sink_node" else 1)
        for field in numeric
    }
    exact = tuple(numbers[field] for field in numeric)
    if exact != (20, 64, 0, 3, 100_000, 1, 95_000, 4, 1):
        raise ValueError("kernel protocol differs from N20/T64/H3/scalar/rich4")
    if value["sink_decoder_compute_tier"] != "rich":
        raise ValueError("kernel sink compute tier must remain rich")
    if any(type(value[field]) is not str or not value[field] for field in text):
        raise ValueError("kernel causal-cut descriptions must be nonempty")
    return KernelProtocol(**numbers)


def _parse_candidates(root: dict[str, object]) -> tuple[KernelCandidate, ...]:
    rows = []
    for index, raw in enumerate(_sequence(root["kernel_candidates"], "kernel_candidates")):
        value = _mapping(raw, f"kernel_candidates[{index}]")
        _keys(value, ("name", "sigma_m", "weight_fraction_bits"), f"candidate[{index}]")
        rows.append(KernelCandidate(
            name=str(value["name"]),
            sigma_m=_number(value["sigma_m"], f"candidate[{index}].sigma_m"),
            weight_fraction_bits=_integer(
                value["weight_fraction_bits"], f"candidate[{index}].weight_fraction_bits", 1
            ),
        ))
    result = tuple(rows)
    if tuple((row.name, row.sigma_m, row.weight_fraction_bits) for row in result) != (
        ("gaussian_sigma8m_q12", 8.0, 12),
        ("gaussian_sigma12m_q12", 12.0, 12),
        ("gaussian_sigma18m_q12", 18.0, 12),
    ):
        raise ValueError("kernel candidate grid differs from the frozen three candidates")
    return result


def _parse_resource_cost(root: dict[str, object]) -> ResourceCostModel:
    value = _mapping(root["resource_cost"], "resource_cost")
    fields = tuple(ResourceCostModel.__dataclass_fields__)
    _keys(value, fields, "resource_cost")
    result = ResourceCostModel(**{
        field: _integer(value[field], f"resource_cost.{field}") for field in fields
    })
    if result.rich_compute_units != 4:
        raise ValueError("kernel rich compute charge must remain four logical units")
    return result


def _validate_fixed_sections(root: dict[str, object]) -> None:
    semantics = _mapping(root["filter_semantics"], "filter_semantics")
    _keys(semantics, (
        "prior", "update_order", "weight", "update", "causal_inputs",
        "forbidden_inputs", "same_trace_control", "compute_matching",
    ), "filter_semantics")
    if any(type(value) is not str or not value for value in semantics.values()):
        raise ValueError("all filter semantics must be nonempty strings")
    gate = _mapping(root["selection_and_gate"], "selection_and_gate")
    _keys(gate, (
        "fit_selection", "tune_candidate_trace", "whole_reference_order",
        "whole_reference_selection", "minimum_relative_mse_gain_vs_same_trace",
        "minimum_relative_mse_gain_vs_whole_reference",
        "minimum_passing_tune_cases", "tune_case_count",
        "aggregate_relative_mse_gain_required",
        "require_exact_same_trace_action_work_transport_latency_availability",
        "require_casewise_and_aggregate_nonincrease_vs_whole_reference_for_requested_realized_transport_latency_failure_availability_and_padded_integer_ops",
        "require_finite_full_64x20_denominator", "stop_before_admission_if_not_met",
        "admission_requires_separate_authority", "admission_minimum_passing_cases",
        "admission_case_count",
    ), "selection_and_gate")
    if gate["tune_candidate_trace"] != "legal_local_delta_age_same_cut":
        raise ValueError("kernel candidate must reuse the exact legal-local trace")
    if tuple(_sequence(gate["whole_reference_order"], "whole_reference_order")) != CONTROL_ORDER:
        raise ValueError("whole-arm reference order differs")
    for field in (
        "minimum_relative_mse_gain_vs_same_trace",
        "minimum_relative_mse_gain_vs_whole_reference",
        "aggregate_relative_mse_gain_required",
    ):
        if _number(gate[field], field) != 0.15:
            raise ValueError("kernel task headroom thresholds must remain 15 percent")
    if (
        _integer(gate["minimum_passing_tune_cases"], "minimum_passing_tune_cases", 1),
        _integer(gate["tune_case_count"], "tune_case_count", 1),
        _integer(gate["admission_minimum_passing_cases"], "admission_minimum_passing_cases", 1),
        _integer(gate["admission_case_count"], "admission_case_count", 1),
    ) != (2, 2, 5, 6):
        raise ValueError("kernel tune/admission case gates differ")
    for field, value in gate.items():
        if field.startswith("require_") or field == "stop_before_admission_if_not_met":
            if not _boolean(value, f"selection_and_gate.{field}"):
                raise ValueError(f"selection_and_gate.{field} must remain true")
    probe = _mapping(root["development_probe"], "development_probe")
    expected_probe = tuple((911001 + 100 * index, 911011 + 100 * index, 911012 + 100 * index) for index in range(8))
    actual_probe = tuple(tuple(row) for row in _sequence(probe.get("layout_event_background_seeds"), "probe seeds"))
    if actual_probe != expected_probe or probe.get("formal_roster_overlap") is not False:
        raise ValueError("development probe identity or isolation differs")
    if (
        _number(probe.get("sample_hold_macro_mse"), "probe hold") != 0.004780506237623831
        or _number(probe.get("best_float_sequential_sigma12_macro_mse"), "probe kernel")
        != 0.0030839446969908365
        or probe.get("improved_cases") != 8
        or probe.get("case_count") != 8
    ):
        raise ValueError("development probe summary differs")


def _parse_cases(root: dict[str, object]) -> tuple[
    tuple[SeedCase, ...], tuple[SeedCase, ...], tuple[SeedCase, ...]
]:
    rosters = []
    for key, count in (("fit_cases", 2), ("tune_cases", 2), ("admission_cases", 6)):
        rows = tuple(
            SeedCase.parse(row, f"{key}[{index}]")
            for index, row in enumerate(_sequence(root[key], key))
        )
        if len(rows) != count:
            raise ValueError(f"{key} must contain exactly {count} cases")
        rosters.append(rows)
    fit, tune, admission = rosters
    all_rows = fit + tune + admission
    if len({row.case_id for row in all_rows}) != 10:
        raise ValueError("kernel case ids must be unique")
    flat = tuple(seed for row in all_rows for seed in row.seed_values())
    expected = tuple(base + offset for base in EXPECTED_CASE_BASES for offset in range(8))
    if flat != expected or len(set(flat)) != len(flat):
        raise ValueError("kernel formal seed roster differs or overlaps")
    return fit, tune, admission


def load_kernel_filter_contract(
    path: str | Path, *, snapshot_bytes: bytes | None = None
) -> KernelFilterContract:
    source = Path(path)
    try:
        if snapshot_bytes is not None and type(snapshot_bytes) is not bytes:
            raise TypeError("snapshot_bytes must be immutable bytes")
        text = source.read_text(encoding="utf-8") if snapshot_bytes is None else snapshot_bytes.decode("utf-8")
        document = json.loads(
            text,
            object_pairs_hook=_no_duplicates,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON token {token}")
            ),
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"unable to load kernel-filter config: {source}") from error
    root = _mapping(document, "config")
    expected = (
        "schema", "experiment_id", "design_base_commit", "hypothesis", "execution",
        "protocol", "kernel_candidates", "filter_semantics", "selection_and_gate",
        "development_probe", "physical", "transport", "resource_cost",
        "direct_screen_protocol", "fit_cases", "tune_cases", "admission_cases",
    )
    _keys(root, expected, "config")
    if (
        root["schema"] != SCHEMA
        or root["experiment_id"] != EXPERIMENT_ID
        or root["design_base_commit"] != DESIGN_BASE_COMMIT
        or type(root["hypothesis"]) is not str
        or not root["hypothesis"]
    ):
        raise ValueError("kernel identity, base commit or hypothesis differs")
    execution = _parse_execution(root)
    protocol = _parse_protocol(root)
    candidates = _parse_candidates(root)
    direct = parse_direct_screen_protocol(root["direct_screen_protocol"])
    resource = _parse_resource_cost(root)
    _validate_fixed_sections(root)
    fit, tune, admission = _parse_cases(root)
    for section in ("physical", "transport"):
        if not _mapping(root[section], section):
            raise ValueError(f"{section} cannot be empty")
    canonical = json.dumps(root, sort_keys=True, separators=(",", ":"), allow_nan=False)
    normalized = json.loads(canonical)
    normalized["execution"].update({
        "tune_review_status": "pending",
        "tune_authorized": False,
        "admission_review_status": "pending",
        "admission_authorized": False,
    })
    frozen = json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if hashlib.sha256(frozen.encode("utf-8")).hexdigest() != FROZEN_DESIGN_SHA256:
        raise ValueError("config differs from the frozen kernel-filter design")
    contract = KernelFilterContract(
        experiment_id=EXPERIMENT_ID,
        design_base_commit=DESIGN_BASE_COMMIT,
        execution=execution,
        protocol=protocol,
        candidates=candidates,
        direct_screen=direct,
        resource_cost=resource,
        fit_cases=fit,
        tune_cases=tune,
        admission_cases=admission,
        canonical_json=canonical,
        config_sha256=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    )
    _LOADED.add(contract)
    return contract


__all__ = [
    "CONTROL_ORDER", "DESIGN_BASE_COMMIT", "EXPERIMENT_ID", "EXPECTED_CASE_BASES",
    "FROZEN_DESIGN_SHA256", "KernelCandidate", "KernelExecution",
    "KernelFilterContract", "KernelProtocol", "load_kernel_filter_contract",
    "require_loaded_kernel_filter_contract",
]
