from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import re
import statistics
from typing import Any

from autorole.hardware.runtime_operator_cost_validation import PROSPECTIVE_SHAPES
from autorole.hardware.runtime_shape_benchmark import SHAPES, RuntimeShapeSpec


PRIMITIVE_SHAPES = SHAPES + PROSPECTIVE_SHAPES
PRIMITIVE_BATCHES = (2, 4)
COMPOSITION_OCCUPANCIES = (4, 6)
MAX_COMPOSITION_ERROR_CYCLES = 96.0
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CHECKSUM_RE = re.compile(r"^[0-9a-f]{8}$")
_LABEL_RE = re.compile(r"^[a-z0-9_]+$")


@dataclass(frozen=True)
class DensePrimitiveSpec:
    label: str
    shape_label: str
    checkpoint_sha256: str
    layer_index: int
    input_dim: int
    output_dim: int

    def __post_init__(self) -> None:
        shape = next(
            (row for row in PRIMITIVE_SHAPES if row.label == self.shape_label), None
        )
        if shape is None:
            raise ValueError("dense primitive has an unknown shape")
        expected_label = (
            f"dense_{self.shape_label.removeprefix('shape_')}_l{self.layer_index}"
        )
        if self.label != expected_label or self.layer_index not in (0, 2):
            raise ValueError("dense primitive label or layer is not canonical")
        if _SHA256_RE.fullmatch(self.checkpoint_sha256) is None:
            raise ValueError("checkpoint_sha256 must be 64 lowercase hex digits")
        expected_input = shape.message_dim + 4 if self.layer_index == 0 else shape.message_embed_dim
        if self.input_dim != expected_input or self.output_dim != shape.message_embed_dim:
            raise ValueError("dense primitive dimensions disagree with its shape")

    @property
    def operator_name(self) -> str:
        return f"message_encoder_{self.layer_index}"


def dense_primitive_specs(
    checkpoint_by_shape: Mapping[str, str],
) -> tuple[DensePrimitiveSpec, ...]:
    if set(checkpoint_by_shape) != {shape.label for shape in PRIMITIVE_SHAPES}:
        raise ValueError("checkpoint map does not match primitive shapes")
    rows = []
    for shape in PRIMITIVE_SHAPES:
        for layer_index in (0, 2):
            rows.append(
                DensePrimitiveSpec(
                    label=(
                        f"dense_{shape.label.removeprefix('shape_')}_l{layer_index}"
                    ),
                    shape_label=shape.label,
                    checkpoint_sha256=checkpoint_by_shape[shape.label],
                    layer_index=layer_index,
                    input_dim=(
                        shape.message_dim + 4
                        if layer_index == 0
                        else shape.message_embed_dim
                    ),
                    output_dim=shape.message_embed_dim,
                )
            )
    return tuple(rows)


@dataclass(frozen=True)
class DensePrimitiveCapture:
    schema: str
    artifact: str
    checkpoint_sha256: str
    kernel: str
    operator: str
    layer_index: int
    input_dim: int
    output_dim: int
    warmup_steps: int
    scored_steps: int
    profile_hz: int
    workspace_bytes: int
    kernel_scratch_bytes: int
    schedule_rows: int
    cycles: tuple[int, ...]
    checksum: str

    def __post_init__(self) -> None:
        if self.schema != "dense_primitive_profile_v1":
            raise ValueError("unsupported dense primitive schema")
        if any(_LABEL_RE.fullmatch(value) is None for value in (self.artifact, self.kernel, self.operator)):
            raise ValueError("invalid dense primitive label")
        if _SHA256_RE.fullmatch(self.checkpoint_sha256) is None:
            raise ValueError("invalid dense primitive checkpoint")
        if _CHECKSUM_RE.fullmatch(self.checksum) is None:
            raise ValueError("invalid dense primitive checksum")
        if self.layer_index not in (0, 2) or self.schedule_rows not in PRIMITIVE_BATCHES:
            raise ValueError("invalid dense primitive layer or schedule")
        for field in (
            "input_dim",
            "output_dim",
            "warmup_steps",
            "scored_steps",
            "profile_hz",
        ):
            if getattr(self, field) <= 0:
                raise ValueError(f"{field} must be positive")
        if self.workspace_bytes <= 0 or self.kernel_scratch_bytes < 0:
            raise ValueError("invalid dense primitive workspace")
        if len(self.cycles) != self.scored_steps or any(value <= 0 for value in self.cycles):
            raise ValueError("dense primitive cycle ledger is incomplete")

    def summary(self) -> dict[str, Any]:
        return _cycle_summary(self.cycles)


def _canonical_uint(value: str, field: str, *, positive: bool) -> int:
    if not value.isdecimal() or (len(value) > 1 and value.startswith("0")):
        raise ValueError(f"{field} is not a canonical integer")
    parsed = int(value)
    if (positive and parsed <= 0) or (not positive and parsed < 0):
        raise ValueError(f"{field} is out of range")
    return parsed


def _tokens(line: str, prefix: str, expected: set[str]) -> dict[str, str]:
    if not line.startswith(prefix):
        raise ValueError("dense primitive record has an invalid prefix")
    values: dict[str, str] = {}
    for token in line[len(prefix) :].split():
        if "=" not in token:
            raise ValueError("malformed dense primitive token")
        key, value = token.split("=", 1)
        if not key or not value or key in values:
            raise ValueError("duplicate or empty dense primitive token")
        values[key] = value
    if values.keys() != expected:
        raise ValueError("dense primitive record keys changed")
    return values


def parse_dense_primitive_capture(text: str) -> DensePrimitiveCapture:
    lines = [line.strip() for line in text.splitlines() if line.strip().startswith("ADP ")]
    boots = [line for line in lines if line.startswith("ADP BOOT ")]
    rows = [line for line in lines if line.startswith("ADP ROW ")]
    done = [line for line in lines if line.startswith("ADP DONE ")]
    unknown = [
        line
        for line in lines
        if not line.startswith(("ADP BOOT ", "ADP ROW ", "ADP DONE "))
    ]
    if unknown:
        raise ValueError("dense primitive capture contains an unknown record")
    if len(boots) != 1 or len(done) != 1:
        raise ValueError("dense primitive capture requires one BOOT and DONE")
    boot = _tokens(
        boots[0],
        "ADP BOOT ",
        {
            "schema",
            "artifact",
            "checkpoint",
            "kernel",
            "operator",
            "layer",
            "input",
            "output",
            "warmup",
            "steps",
            "profile_hz",
            "workspace",
            "kernel_scratch",
            "schedule_rows",
        },
    )
    scored_steps = _canonical_uint(boot["steps"], "steps", positive=True)
    cycles: list[int | None] = [None] * scored_steps
    for line in rows:
        row = _tokens(line, "ADP ROW ", {"index", "cycles"})
        index = _canonical_uint(row["index"], "index", positive=False)
        if index >= scored_steps or cycles[index] is not None:
            raise ValueError("dense primitive row index is duplicate or out of range")
        cycles[index] = _canonical_uint(row["cycles"], "cycles", positive=True)
    if any(value is None for value in cycles):
        raise ValueError("dense primitive capture is missing cycle rows")
    checksum = _tokens(done[0], "ADP DONE ", {"checksum"})["checksum"]
    return DensePrimitiveCapture(
        schema=boot["schema"],
        artifact=boot["artifact"],
        checkpoint_sha256=boot["checkpoint"],
        kernel=boot["kernel"],
        operator=boot["operator"],
        layer_index=_canonical_uint(boot["layer"], "layer", positive=False),
        input_dim=_canonical_uint(boot["input"], "input", positive=True),
        output_dim=_canonical_uint(boot["output"], "output", positive=True),
        warmup_steps=_canonical_uint(boot["warmup"], "warmup", positive=True),
        scored_steps=scored_steps,
        profile_hz=_canonical_uint(boot["profile_hz"], "profile_hz", positive=True),
        workspace_bytes=_canonical_uint(boot["workspace"], "workspace", positive=True),
        kernel_scratch_bytes=_canonical_uint(
            boot["kernel_scratch"], "kernel_scratch", positive=False
        ),
        schedule_rows=_canonical_uint(
            boot["schedule_rows"], "schedule_rows", positive=True
        ),
        cycles=tuple(value for value in cycles if value is not None),
        checksum=checksum,
    )


def _cycle_summary(cycles: Sequence[int]) -> dict[str, Any]:
    if not cycles or any(value <= 0 for value in cycles):
        raise ValueError("cycle summary requires positive observations")
    ordered = sorted(cycles)
    return {
        "count": len(ordered),
        "min_cycles": ordered[0],
        "mean_cycles": statistics.fmean(ordered),
        "median_cycles": statistics.median(ordered),
        "p95_cycles_nearest_rank": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "max_cycles": ordered[-1],
    }


@dataclass(frozen=True)
class WholeOperatorObservation:
    label: str
    occupancy: int
    primitive_labels: tuple[str, ...]
    reference_median_cycles: float
    target_median_cycles: float
    reference_p95_cycles: float
    target_p95_cycles: float
    source_sha256: str

    def __post_init__(self) -> None:
        if not self.label or self.occupancy not in COMPOSITION_OCCUPANCIES:
            raise ValueError("invalid whole-operator observation identity")
        if not self.primitive_labels or len(set(self.primitive_labels)) != len(self.primitive_labels):
            raise ValueError("whole-operator primitive roster is empty or duplicated")
        values = (
            self.reference_median_cycles,
            self.target_median_cycles,
            self.reference_p95_cycles,
            self.target_p95_cycles,
        )
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError("whole-operator cycles must be finite and positive")
        if _SHA256_RE.fullmatch(self.source_sha256) is None:
            raise ValueError("whole-operator source SHA-256 is invalid")

    @property
    def median_saved_cycles(self) -> float:
        return self.reference_median_cycles - self.target_median_cycles

    @property
    def p95_saved_cycles(self) -> float:
        return self.reference_p95_cycles - self.target_p95_cycles


def composition_primitive_map() -> dict[str, tuple[str, ...]]:
    result = {}
    for shape in SHAPES:
        suffix = shape.label.removeprefix("shape_")
        result[shape.label] = (f"dense_{suffix}_l0", f"dense_{suffix}_l2")
        result[f"one_layer_{suffix}"] = (f"dense_{suffix}_l0",)
    result["trained_current"] = ("dense_current_l0", "dense_current_l2")
    result["trained_trajectory"] = ("dense_current_l0", "dense_current_l2")
    for suffix in ("mid12", "mid24"):
        result[f"1layer_{suffix}"] = (f"dense_{suffix}_l0",)
        result[f"2layer_{suffix}"] = (
            f"dense_{suffix}_l0",
            f"dense_{suffix}_l2",
        )
    if len(result) != 12:
        raise RuntimeError("composition primitive map changed")
    return result


def _observation_from_cell(
    *,
    label: str,
    occupancy: int,
    primitive_labels: tuple[str, ...],
    cell: Mapping[str, Any],
    source_sha256: str,
) -> WholeOperatorObservation:
    reference = cell["batch2_bracket"]
    target = cell["batch4"]
    return WholeOperatorObservation(
        label=label,
        occupancy=occupancy,
        primitive_labels=primitive_labels,
        reference_median_cycles=float(reference["median_cycles"]),
        target_median_cycles=float(target["median_cycles"]),
        reference_p95_cycles=float(reference["p95_cycles_nearest_rank"]),
        target_p95_cycles=float(target["p95_cycles_nearest_rank"]),
        source_sha256=source_sha256,
    )


def whole_operator_observations(
    frontier: Mapping[str, Any],
    schedule: Mapping[str, Any],
    prospective: Mapping[str, Any],
    *,
    frontier_sha256: str,
    schedule_sha256: str,
    prospective_sha256: str,
) -> tuple[WholeOperatorObservation, ...]:
    rows = []
    for shape in SHAPES:
        suffix = shape.label.removeprefix("shape_")
        pair = (f"dense_{suffix}_l0", f"dense_{suffix}_l2")
        for occupancy in COMPOSITION_OCCUPANCIES:
            rows.append(
                _observation_from_cell(
                    label=shape.label,
                    occupancy=occupancy,
                    primitive_labels=pair,
                    cell=frontier["frontier"]["shapes"][shape.label]["occupancies"][str(occupancy)],
                    source_sha256=frontier_sha256,
                )
            )
    schedule_map = composition_primitive_map()
    for label in (
        "one_layer_small",
        "one_layer_current",
        "one_layer_wide",
        "trained_current",
        "trained_trajectory",
    ):
        primitives = schedule_map[label]
        for occupancy in COMPOSITION_OCCUPANCIES:
            rows.append(
                _observation_from_cell(
                    label=label,
                    occupancy=occupancy,
                    primitive_labels=primitives,
                    cell=schedule["summary"]["artifacts"][label]["occupancies"][str(occupancy)],
                    source_sha256=schedule_sha256,
                )
            )
    for label in ("1layer_mid12", "2layer_mid12", "1layer_mid24", "2layer_mid24"):
        suffix = label.split("_", 1)[1]
        primitives = (f"dense_{suffix}_l0",)
        if label.startswith("2layer"):
            primitives += (f"dense_{suffix}_l2",)
        for occupancy in COMPOSITION_OCCUPANCIES:
            rows.append(
                _observation_from_cell(
                    label=label,
                    occupancy=occupancy,
                    primitive_labels=primitives,
                    cell=prospective["summary"]["artifacts"][label]["occupancies"][str(occupancy)],
                    source_sha256=prospective_sha256,
                )
            )
    result = tuple(rows)
    identities = {(row.label, row.occupancy) for row in result}
    expected_identities = {
        (label, occupancy)
        for label in composition_primitive_map()
        for occupancy in COMPOSITION_OCCUPANCIES
    }
    if len(result) != 24 or identities != expected_identities:
        raise ValueError("whole-operator comparison roster changed")
    return result


def summarize_dense_primitive_decomposition(
    specs: Sequence[DensePrimitiveSpec],
    captures: Mapping[int, Mapping[str, Sequence[DensePrimitiveCapture]]],
    observations: Sequence[WholeOperatorObservation],
) -> dict[str, Any]:
    ordered_specs = tuple(specs)
    expected_specs = dense_primitive_specs(
        {spec.shape_label: spec.checkpoint_sha256 for spec in ordered_specs}
    )
    if ordered_specs != expected_specs:
        raise ValueError("dense primitive roster or order changed")
    labels = {spec.label for spec in ordered_specs}
    if set(captures) != set(PRIMITIVE_BATCHES):
        raise ValueError("dense primitive schedules changed")
    if any(set(captures[batch]) != labels for batch in PRIMITIVE_BATCHES):
        raise ValueError("dense primitive capture roster changed")

    primitive_rows: dict[str, Any] = {}
    savings: dict[str, tuple[float, float]] = {}
    exact: list[bool] = []
    stable: list[bool] = []
    positive: list[bool] = []
    for spec in ordered_specs:
        batch2 = tuple(captures[2][spec.label])
        batch4 = tuple(captures[4][spec.label])
        if len(batch2) != 2 or len(batch4) != 1:
            raise ValueError("dense primitive requires a batch2-batch4-batch2 bracket")
        all_rows = batch2 + batch4
        identity = {
            (
                row.schema,
                row.artifact,
                row.checkpoint_sha256,
                row.kernel,
                row.operator,
                row.layer_index,
                row.input_dim,
                row.output_dim,
                row.warmup_steps,
                row.scored_steps,
                row.profile_hz,
            )
            for row in all_rows
        }
        expected_identity = (
            "dense_primitive_profile_v1",
            spec.label,
            spec.checkpoint_sha256,
            "cmsis_s8_s32_tile",
            spec.operator_name,
            spec.layer_index,
            spec.input_dim,
            spec.output_dim,
            64,
            2048,
            64_000_000,
        )
        if identity != {expected_identity}:
            raise ValueError("dense primitive capture identity changed")
        if any(row.schedule_rows != 2 for row in batch2) or any(
            row.schedule_rows != 4 for row in batch4
        ):
            raise ValueError("dense primitive schedule metadata changed")
        reference = _cycle_summary(tuple(value for row in batch2 for value in row.cycles))
        target = _cycle_summary(batch4[0].cycles)
        boot_medians = [float(row.summary()["median_cycles"]) for row in batch2]
        is_exact = len({row.checksum for row in all_rows}) == 1
        is_stable = max(boot_medians) / min(boot_medians) <= 1.02
        median_saved = float(reference["median_cycles"] - target["median_cycles"])
        p95_saved = float(
            reference["p95_cycles_nearest_rank"] - target["p95_cycles_nearest_rank"]
        )
        savings[spec.label] = (median_saved, p95_saved)
        exact.append(is_exact)
        stable.append(is_stable)
        positive.append(median_saved > 0 and p95_saved > 0)
        primitive_rows[spec.label] = {
            "shape_label": spec.shape_label,
            "checkpoint_sha256": spec.checkpoint_sha256,
            "layer_index": spec.layer_index,
            "input_dim": spec.input_dim,
            "output_dim": spec.output_dim,
            "batch2_bracket": reference,
            "batch4": target,
            "actual_median_saved_cycles": median_saved,
            "actual_p95_saved_cycles": p95_saved,
            "batch2_boot_median_max_over_min": max(boot_medians) / min(boot_medians),
            "exact_output": is_exact,
        }

    comparison_rows = []
    errors = []
    seen = set()
    expected_map = composition_primitive_map()
    for observation in observations:
        key = (observation.label, observation.occupancy)
        if (
            key in seen
            or observation.label not in expected_map
            or observation.primitive_labels != expected_map[observation.label]
            or any(label not in savings for label in observation.primitive_labels)
        ):
            raise ValueError("whole-operator observation is duplicate or unbound")
        seen.add(key)
        predicted_median = sum(savings[label][0] for label in observation.primitive_labels)
        predicted_p95 = sum(savings[label][1] for label in observation.primitive_labels)
        median_error = abs(predicted_median - observation.median_saved_cycles)
        p95_error = abs(predicted_p95 - observation.p95_saved_cycles)
        errors.extend((median_error, p95_error))
        comparison_rows.append(
            {
                "label": observation.label,
                "occupancy": observation.occupancy,
                "primitive_labels": list(observation.primitive_labels),
                "primitive_checkpoint_binding": (
                    "dimension_matched_initialized_proxy"
                    if observation.label in {"trained_current", "trained_trajectory"}
                    else "exact_shape_checkpoint"
                ),
                "source_sha256": observation.source_sha256,
                "actual_median_saved_cycles": observation.median_saved_cycles,
                "actual_p95_saved_cycles": observation.p95_saved_cycles,
                "composed_median_saved_cycles": predicted_median,
                "composed_p95_saved_cycles": predicted_p95,
                "median_absolute_error_cycles": median_error,
                "p95_absolute_error_cycles": p95_error,
                "within_96_cycles": (
                    median_error <= MAX_COMPOSITION_ERROR_CYCLES
                    and p95_error <= MAX_COMPOSITION_ERROR_CYCLES
                ),
            }
        )
    expected_keys = {
        (label, occupancy)
        for label in expected_map
        for occupancy in COMPOSITION_OCCUPANCIES
    }
    if seen != expected_keys:
        raise ValueError("whole-operator observation denominator changed")
    composition_ok = all(row["within_96_cycles"] for row in comparison_rows)
    gates = {
        "primitive_output_exact_every_cell": all(exact),
        "primitive_batch2_brackets_within_2_percent": all(stable),
        "primitive_median_and_p95_savings_positive_every_cell": all(positive),
        "all_24_whole_operator_median_and_p95_errors_at_most_96_cycles": composition_ok,
    }
    return {
        "primitives": primitive_rows,
        "composition": {
            "rows": comparison_rows,
            "row_count": len(comparison_rows),
            "max_absolute_error_cycles": max(errors),
            "mean_absolute_error_cycles": statistics.fmean(errors),
        },
        "gates": gates,
        "primary_gate_passed": all(gates.values()),
    }


__all__ = [
    "COMPOSITION_OCCUPANCIES",
    "MAX_COMPOSITION_ERROR_CYCLES",
    "PRIMITIVE_BATCHES",
    "PRIMITIVE_SHAPES",
    "DensePrimitiveCapture",
    "DensePrimitiveSpec",
    "WholeOperatorObservation",
    "composition_primitive_map",
    "dense_primitive_specs",
    "parse_dense_primitive_capture",
    "summarize_dense_primitive_decomposition",
    "whole_operator_observations",
]
