"""Fail-closed release frontier certificate and pure resource validator."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Mapping, Sequence

import numpy as np

REPORT_SHA256 = {
    "cmsis_t16_mb2.json": "53000f07ff71c18aff5f583eeaaa99d7fbf3d69e8f8a9f1f886fadf8af634608",
    "cmsis_t16_mb2_fit.json": "84e9f350843a00d6ba4abaeff88d4d5732c5499baf4f42da03f728f4a2851b53",
    "direct.json": "543996fa44ea1d474f2c1747de788b4425f30ee7c2af96c167d87858418421e9",
    "scalar.json": "740f3d6c3f6e513c110fdfbe87f799e8baa12fef9bd261050e512cc43965d4f8",
}
EXPECTED_CANDIDATE_COUNT = 48
EXPECTED_FIT_COUNT = 28
EXPECTED_UNIQUE_SHAPE_COUNT = 16
EXPECTED_STACK_BYTES = 11_520
PHYSICAL_FLASH_BYTES = 1_048_576
RELEASE_MARGIN_BYTES = 32_768
RELEASE_BUDGET_BYTES = PHYSICAL_FLASH_BYTES - RELEASE_MARGIN_BYTES
FIRMWARE_SOURCE_SHA256 = {
    "firmware/nrf52840/src/dense_q7.cpp": "c415b8ea3475c14537ac7fe12b5279d4c0c761936788e2b051a4973b09802fbe",
    "firmware/nrf52840/include/dense_q7.h": "ff82ead2cee6b8a94b424fe184cf9c34f60b65bce747be4befac2bf66477f871",
    "firmware/nrf52840/include/autorole_config.h": "84d94ba99be4b03fb6d691bc13b930f0e2173adb4d14679cd49bdfce7ac66a53",
    "firmware/nrf52840/src/int8_nn.cpp": "4936348b354fa4e0eb395baa9b694dbd1d5a4fc9166fd77b5e1234a29163a276",
}
RAM_BASE = 0x2000_0000
RAM_CAPACITY_BYTES = 256 * 1024
REQUIRED_STACK_SYMBOLS = (
    "z_main_stack",
    "z_interrupt_stacks",
    "inference_stack",
    "radio_stack",
    "sensor_stack",
    "scheduler_stack",
    "z_idle_stacks",
)
REQUIRED_RAM_SECTIONS = {
    "datas",
    "device_states",
    "k_mutex_area",
    "k_msgq_area",
    "bss",
    "noinit",
}
def _integer(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} is below its minimum")
    return result
def _mapping(value: object, name: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _validate_build_source_snapshot(report: Mapping, repository: Path) -> None:
    snapshot = _mapping(report.get("build_source_snapshot"), "build source snapshot")
    rows = snapshot.get("files")
    if (
        snapshot.get("schema") != "autorole.source-snapshot-v1"
        or not isinstance(rows, list)
        or snapshot.get("file_count") != len(rows)
    ):
        raise ValueError("compiled build source snapshot is malformed")
    for row in rows:
        item = _mapping(row, "build source snapshot file")
        relative = item.get("path")
        expected = item.get("sha256")
        if not isinstance(relative, str) or not isinstance(expected, str):
            raise ValueError("compiled build source snapshot entry is malformed")
        path = (repository / relative).resolve()
        if not path.is_relative_to(repository.resolve()):
            raise ValueError(f"compiled build source snapshot escapes repository: {relative}")
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"compiled build source drifted: {relative}")
@dataclass(frozen=True, order=True)
class ModelShape:
    hidden_dim: int
    sensor_embed_dim: int
    msg_embed_dim: int
    message_dim: int
    state_depth: int

@dataclass(frozen=True, order=True)
class DenseDimension:
    input_dim: int
    output_dim: int

@dataclass(frozen=True)
class KernelVariant:
    kernel: str
    tile: int
    batch: int

    def __post_init__(self) -> None:
        if self.kernel not in {"scalar", "direct", "cmsis"}:
            raise ValueError("kernel variant is unsupported")
        tile = _integer(self.tile, "kernel tile", minimum=1)
        batch = _integer(self.batch, "kernel batch", minimum=1)
        if self.kernel != "cmsis" and (tile != 1 or batch != 1):
            raise ValueError("non-CMSIS variants use the canonical tile1/batch1 identity")

    @property
    def key(self) -> str:
        return (
            self.kernel
            if self.kernel != "cmsis"
            else f"cmsis_t{self.tile}_b{self.batch}"
        )

    @property
    def scratch_bytes(self) -> int:
        return 4 * self.tile * self.batch if self.kernel == "cmsis" else 0

@dataclass(frozen=True)
class NumericCase:
    dimension: DenseDimension
    rows: int
    relu: bool
    with_bias: bool
    pattern: str
    seed: int

    @property
    def key(self) -> str:
        return (
            f"i{self.dimension.input_dim}_o{self.dimension.output_dim}_r{self.rows}_"
            f"relu{int(self.relu)}_bias{int(self.with_bias)}_{self.pattern}"
        )

@dataclass(frozen=True)
class FrontierReportCertificate:
    candidate_count: int
    fit_count: int
    unique_shape_count: int
    dense_dimensions: tuple[DenseDimension, ...]
    minimum_fit_flash_free_bytes: int
    minimum_fit_release_headroom_bytes: int
    maximum_fit_static_ram_bytes: int
    stack_bytes_by_candidate: tuple[int, ...]
    workspace_mismatch_count: int
    release_fit_mismatch_count: int
    report_sha256: tuple[tuple[str, str], ...]

    @property
    def unique_dense_dimension_count(self) -> int:
        return len(self.dense_dimensions)

@dataclass(frozen=True)
class NumericMatrixCertificate:
    variant_count: int
    case_count: int
    max_abs_diff_lsb: int
    execution_evidence: Mapping[str, object]

@dataclass(frozen=True)
class ReleaseFrontierCertificate:
    report: FrontierReportCertificate
    numeric: NumericMatrixCertificate
    release_qualified: bool

def _single_symbol(symbols: Sequence[Mapping], fragment: str) -> Mapping:
    matches = [row for row in symbols if fragment in str(row.get("name", ""))]
    if len(matches) != 1:
        raise ValueError(f"compiled RAM symbols must contain one {fragment}")
    return matches[0]

def _optional_symbol_bytes(symbols: Sequence[Mapping], fragment: str) -> int:
    matches = [row for row in symbols if fragment in str(row.get("name", ""))]
    if len(matches) > 1:
        raise ValueError(f"compiled RAM symbols contain duplicate {fragment}")
    return _integer(matches[0]["bytes"], f"{fragment} bytes") if matches else 0

def _shape_and_dense_dimensions(candidate: Mapping) -> tuple[ModelShape, set[DenseDimension]]:
    raw = _mapping(candidate.get("shape"), "candidate shape")
    shape = ModelShape(
        *(
            _integer(raw.get(name), name, minimum=1)
            for name in (
                "hidden_dim",
                "sensor_embed_dim",
                "msg_embed_dim",
                "message_dim",
                "state_depth",
            )
        )
    )
    if not 2 <= shape.state_depth <= 4:
        raise ValueError("candidate state depth is outside the firmware contract")
    deployment = _mapping(candidate.get("deployment_contract"), "deployment contract")
    io = _mapping(deployment.get("model_io_contract"), "model I/O contract")
    sensor = _integer(io.get("sensor_dim"), "sensor dim", minimum=1)
    meta = _integer(io.get("meta_dim"), "meta dim", minimum=1)
    roles = _integer(io.get("role_count"), "role count", minimum=1)
    task = _integer(io.get("task_dim"), "task dim", minimum=1)
    h, se, me, message = (
        shape.hidden_dim,
        shape.sensor_embed_dim,
        shape.msg_embed_dim,
        shape.message_dim,
    )
    dimensions = {
        DenseDimension(2 * sensor, se),
        DenseDimension(se, se),
        DenseDimension(message + meta, me),
        DenseDimension(me, me),
        DenseDimension(h + se + 2 * me + 2, 2 * h),
        DenseDimension(2 * h, h),
        DenseDimension(h, roles),
        DenseDimension(h + roles, message),
        DenseDimension(h, task),
    }
    if shape.state_depth > 2:
        dimensions.add(DenseDimension(2 * h, 2 * h))
    return shape, dimensions

def _validate_static_ram(candidate: Mapping, resources: Mapping, estimates: Mapping) -> int:
    ram = _mapping(resources.get("ram"), "candidate RAM resources")
    if _integer(ram.get("capacity_bytes"), "RAM capacity") != RAM_CAPACITY_BYTES:
        raise ValueError("candidate RAM capacity drifted")
    static_used = _integer(ram.get("static_used_bytes"), "whole static RAM", minimum=1)
    sections = resources.get("allocated_sections")
    if not isinstance(sections, list):
        raise ValueError("allocated sections must be a list")
    ram_sections = [
        row for row in sections
        if isinstance(row, Mapping) and RAM_BASE <= int(row.get("address", -1)) < RAM_BASE + RAM_CAPACITY_BYTES
    ]
    if len(ram_sections) != len({str(row.get("name")) for row in ram_sections}):
        raise ValueError("whole static RAM sections contain duplicate names")
    for row in ram_sections:
        address = _integer(row.get("address"), "RAM section address")
        size = _integer(row.get("bytes"), "RAM section bytes")
        if size <= 0 or address + size > RAM_BASE + RAM_CAPACITY_BYTES:
            raise ValueError("RAM section exceeds the physical RAM bounds")
    ranges = sorted(
        (
            _integer(row["address"], "RAM section address"),
            _integer(row["address"], "RAM section address")
            + _integer(row["bytes"], "RAM section bytes"),
        )
        for row in ram_sections
    )
    if any(left_end > right_start for (_, left_end), (right_start, _) in zip(ranges, ranges[1:])):
        raise ValueError("RAM sections overlap")
    if {str(row.get("name")) for row in ram_sections} != REQUIRED_RAM_SECTIONS:
        raise ValueError("whole static RAM sections do not match the frozen linker layout")
    span_end = max(
        _integer(row.get("address"), "RAM section address")
        + _integer(row.get("bytes"), "RAM section bytes")
        for row in ram_sections
    )
    if span_end - RAM_BASE != static_used:
        raise ValueError("whole static RAM does not equal the compiled RAM span")

    symbols = resources.get("largest_ram_symbols")
    if not isinstance(symbols, list) or not all(isinstance(row, Mapping) for row in symbols):
        raise ValueError("compiled RAM symbols must be a list")
    stack_rows = [_single_symbol(symbols, name) for name in REQUIRED_STACK_SYMBOLS]
    stack_bytes = sum(_integer(row.get("bytes"), "stack symbol bytes") for row in stack_rows)
    if stack_bytes != EXPECTED_STACK_BYTES:
        raise ValueError("required stack symbol total drifted")
    activation = _single_symbol(symbols, "activation_workspace")
    dense_rows = [row for row in symbols if "dense_accumulator" in str(row.get("name", ""))]
    if len(dense_rows) > 1:
        raise ValueError("compiled RAM symbols contain duplicate dense_accumulator")
    for row in [*stack_rows, activation, *dense_rows]:
        address = _integer(row.get("address"), "stack symbol address")
        size = _integer(row.get("bytes"), "stack symbol bytes")
        if address < RAM_BASE or address + size > RAM_BASE + static_used:
            raise ValueError("required stack/workspace symbol is outside whole static RAM")
        containing = [start <= address and address + size <= end for start, end in ranges]
        if sum(containing) != 1:
            raise ValueError("required stack/workspace symbol is not contained by one RAM section")

    activation_bytes = _integer(activation.get("bytes"), "compiled activation workspace")
    planned_activation = _integer(
        estimates.get("activation_workspace_bytes_estimate"), "planned activation workspace"
    )
    compiled_kernel = _optional_symbol_bytes(symbols, "dense_accumulator")
    planned_kernel = _integer(
        estimates.get("cmsis_accumulator_scratch_bytes"), "planned kernel scratch"
    )
    if activation_bytes != planned_activation or compiled_kernel != planned_kernel:
        raise ValueError("planner and compiled workspace bytes diverged")
    if static_used < stack_bytes + activation_bytes + compiled_kernel:
        raise ValueError("whole static RAM cannot contain its stacks and workspaces")
    return stack_bytes

def validate_frontier_reports(report_root: str | Path) -> FrontierReportCertificate:
    root = Path(report_root)
    repository = Path(__file__).resolve().parents[3]
    for relative, expected in FIRMWARE_SOURCE_SHA256.items():
        actual = hashlib.sha256((repository / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"firmware source SHA-256 drifted: {relative}")
    candidates = 0
    fits: list[tuple[int, int]] = []
    shapes: set[ModelShape] = set()
    dimensions: set[DenseDimension] = set()
    stack_totals: set[int] = set()
    observed_hashes = []
    workspace_mismatches = 0
    release_mismatches = 0
    for name, expected_sha in sorted(REPORT_SHA256.items()):
        path = root / name
        try:
            payload = path.read_bytes()
        except OSError as error:
            raise ValueError(f"retained report is missing: {name}") from error
        actual_sha = hashlib.sha256(payload).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(f"retained report SHA-256 drifted: {name}")
        observed_hashes.append((name, actual_sha))
        try:
            report = json.loads(payload)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"retained report is not valid JSON: {name}") from error
        if report.get("schema") != "autorole.capacity-search":
            raise ValueError("retained report schema drifted")
        _validate_build_source_snapshot(report, repository)
        flash = _mapping(report.get("flash_layout_contract"), "flash layout contract")
        if (
            _integer(flash.get("linker_capacity_bytes"), "linker capacity")
            != PHYSICAL_FLASH_BYTES
            or _integer(flash.get("release_margin_bytes"), "release margin")
            != RELEASE_MARGIN_BYTES
            or _integer(flash.get("release_budget_bytes"), "release budget")
            != RELEASE_BUDGET_BYTES
        ):
            raise ValueError("release Flash contract drifted")
        rows = report.get("candidates")
        if not isinstance(rows, list) or len(rows) != 12:
            raise ValueError("each retained report must contain twelve candidates")
        for candidate in rows:
            row = _mapping(candidate, "candidate")
            candidates += 1
            resources = _mapping(row.get("resources"), "candidate resources")
            estimates = _mapping(row.get("estimates"), "candidate estimates")
            stack_totals.add(_validate_static_ram(row, resources, estimates))
            compiled_flash = _mapping(resources.get("flash"), "compiled Flash resources")
            capacity = _integer(compiled_flash.get("capacity_bytes"), "Flash capacity")
            used = _integer(compiled_flash.get("used_bytes"), "used Flash", minimum=1)
            if capacity != PHYSICAL_FLASH_BYTES or used > capacity:
                raise ValueError("candidate compiled Flash resource drifted")
            build_passed = row.get("build_passed")
            release_fit = row.get("release_budget_fit")
            if not isinstance(build_passed, bool) or not isinstance(release_fit, bool):
                raise ValueError("candidate build/release flags must be booleans")
            recomputed_fit = build_passed and used <= RELEASE_BUDGET_BYTES
            if release_fit != recomputed_fit:
                release_mismatches += 1
            if release_fit:
                shape, row_dimensions = _shape_and_dense_dimensions(row)
                shapes.add(shape)
                dimensions.update(row_dimensions)
                fits.append((capacity - used, _integer(
                    _mapping(resources.get("ram"), "candidate RAM resources").get(
                        "static_used_bytes"
                    ),
                    "whole static RAM",
                )))
    if candidates != EXPECTED_CANDIDATE_COUNT or len(fits) != EXPECTED_FIT_COUNT:
        raise ValueError("retained frontier candidate/fit count drifted")
    if release_mismatches or workspace_mismatches:
        raise ValueError("retained frontier resource recomputation failed")
    if len(shapes) != EXPECTED_UNIQUE_SHAPE_COUNT or len(dimensions) != 76:
        raise ValueError("release-fit shape/dense coverage drifted")
    return FrontierReportCertificate(
        candidate_count=candidates,
        fit_count=len(fits),
        unique_shape_count=len(shapes),
        dense_dimensions=tuple(sorted(dimensions)),
        minimum_fit_flash_free_bytes=min(free for free, _ in fits),
        minimum_fit_release_headroom_bytes=min(free for free, _ in fits)
        - RELEASE_MARGIN_BYTES,
        maximum_fit_static_ram_bytes=max(static for _, static in fits),
        stack_bytes_by_candidate=tuple(sorted(stack_totals)),
        workspace_mismatch_count=workspace_mismatches,
        release_fit_mismatch_count=release_mismatches,
        report_sha256=tuple(observed_hashes),
    )

def kernel_matrix() -> tuple[KernelVariant, ...]:
    return (
        KernelVariant("scalar", 1, 1),
        KernelVariant("direct", 1, 1),
        *(KernelVariant("cmsis", tile, batch) for tile in (4, 16, 64) for batch in (1, 2)),
    )

def expected_numeric_cases(
    dimensions: Sequence[DenseDimension], variant: KernelVariant
) -> tuple[NumericCase, ...]:
    if variant not in kernel_matrix():
        raise ValueError("numeric cases require one frozen kernel-matrix variant")
    rows = (1, 2) if variant.kernel != "cmsis" or variant.batch == 2 else (1,)
    cases = []
    for dimension in dimensions:
        if not isinstance(dimension, DenseDimension):
            raise ValueError("numeric coverage must contain DenseDimension values")
        for row_count in rows:
            cases.extend(
                (
                    NumericCase(dimension, row_count, False, True, "boundary", 0),
                    NumericCase(
                        dimension,
                        row_count,
                        True,
                        False,
                        "seeded",
                        7_000_003
                        + dimension.input_dim * 1009
                        + dimension.output_dim * 917
                        + row_count * 101,
                    ),
                )
            )
    return tuple(cases)

def dense_q7_reference_int32(
    inputs: np.ndarray,
    weights: np.ndarray,
    *,
    bias: np.ndarray | None,
    relu: bool,
) -> np.ndarray:
    x = np.asarray(inputs)
    w = np.asarray(weights)
    if x.dtype != np.int8 or w.dtype != np.int8 or x.ndim != 2 or w.ndim != 2:
        raise ValueError("dense reference requires rank-two int8 input and weights")
    if x.shape[1] != w.shape[1] or not isinstance(relu, (bool, np.bool_)):
        raise ValueError("dense reference dimensions or ReLU flag are invalid")
    accumulators = x.astype(np.int64) @ w.astype(np.int64).T
    if bias is not None:
        values = np.asarray(bias)
        if values.dtype != np.int8 or values.shape != (w.shape[0],):
            raise ValueError("dense reference bias must be one int8 output vector")
        accumulators += values.astype(np.int64)[None, :] * 128
    limits = np.iinfo(np.int32)
    if np.any((accumulators < limits.min) | (accumulators > limits.max)):
        raise ValueError("dense reference accumulator exceeds the int32 contract")
    positive = accumulators >= 0
    rounded = np.where(
        positive,
        (accumulators + 64) >> 7,
        -((-accumulators + 64) >> 7),
    )
    if relu:
        rounded = np.maximum(rounded, 0)
    return np.clip(rounded, -128, 127).astype(np.int8)

def validate_numeric_matrix(
    report: FrontierReportCertificate,
    evidence: Mapping[str, Mapping[str, int]],
) -> NumericMatrixCertificate:
    if not isinstance(report, FrontierReportCertificate) or not isinstance(evidence, Mapping):
        raise ValueError("numeric certificate inputs are invalid")
    variants = kernel_matrix()
    expected_variants = {variant.key for variant in variants}
    if set(evidence) != expected_variants:
        raise ValueError("numeric matrix must exactly cover all eight kernel variants")
    count = 0
    maximum = 0
    for variant in variants:
        rows = evidence[variant.key]
        if not isinstance(rows, Mapping):
            raise ValueError("numeric matrix variant evidence must be a mapping")
        cases = expected_numeric_cases(report.dense_dimensions, variant)
        expected_cases = {case.key for case in cases}
        if set(rows) != expected_cases or len(rows) != len(cases):
            raise ValueError(f"numeric matrix coverage is incomplete for {variant.key}")
        for key in sorted(rows):
            difference = _integer(rows[key], "numeric max absolute LSB difference")
            maximum = max(maximum, difference)
            count += 1
    if maximum != 0:
        raise ValueError("numeric matrix is not bit-exact at zero LSB")
    return NumericMatrixCertificate(
        len(variants),
        count,
        maximum,
        {"source": "pure_validation_helper", "release_qualified": False},
    )

def certify_release_frontier(
    report_root: str | Path,
) -> ReleaseFrontierCertificate:
    report = validate_frontier_reports(report_root)
    from autorole.hardware.release_frontier_host import execute_numeric_matrix
    with tempfile.TemporaryDirectory(prefix="autorole-release-frontier-") as temporary:
        evidence, execution = execute_numeric_matrix(report, temporary)
        from autorole.hardware.release_frontier_numeric import validate_execution_contract
        numeric = validate_execution_contract(execution, evidence, report, temporary)
    return ReleaseFrontierCertificate(report, numeric, release_qualified=True)

__all__ = [
    "EXPECTED_CANDIDATE_COUNT", "EXPECTED_FIT_COUNT", "EXPECTED_STACK_BYTES",
    "EXPECTED_UNIQUE_SHAPE_COUNT", "DenseDimension", "FrontierReportCertificate",
    "KernelVariant", "NumericCase", "NumericMatrixCertificate", "REPORT_SHA256",
    "ReleaseFrontierCertificate", "certify_release_frontier", "dense_q7_reference_int32",
    "expected_numeric_cases", "kernel_matrix", "validate_frontier_reports",
    "validate_numeric_matrix",
]
