from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
import math
import re
import statistics
from typing import Any

from autorole.hardware.runtime_dense_decomposition import (
    COMPOSITION_OCCUPANCIES,
    WholeOperatorObservation,
    composition_primitive_map,
)
from autorole.hardware.runtime_profile import (
    RuntimeProfileCapture,
    parse_runtime_profile_capture,
)


PROFILE_OCCUPANCY = 6
PROFILE_BATCHES = (2, 4)
PROFILE_WARMUP_STEPS = 64
PROFILE_SCORED_STEPS = 512
MAX_ACCOUNTING_ERROR_CYCLES = 96.0
MIN_FUSION_SHARE = 0.10
MIN_FUSION_LABELS = 8
STAGE_NAMES = ("setup", "fill", "dense0", "dense2", "reduce", "finalize")
ARTIFACT_LABELS = tuple(composition_primitive_map())
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CHECKSUM_RE = re.compile(r"^[0-9a-f]{8}$")
_LABEL_RE = re.compile(r"^[a-z0-9_]+$")


@dataclass(frozen=True)
class StageArtifactSpec:
    label: str
    checkpoint_sha256: str
    message_operator: str

    def __post_init__(self) -> None:
        expected = composition_primitive_map()
        if self.label not in expected:
            raise ValueError("unknown stage-accounting artifact")
        if _SHA256_RE.fullmatch(self.checkpoint_sha256) is None:
            raise ValueError("stage checkpoint must be 64 lowercase hex digits")
        layer_count = len(expected[self.label])
        operator = {
            1: "one_layer_relu_mean_sum",
            2: "two_layer_relu_mean_max",
        }[layer_count]
        if self.message_operator != operator:
            raise ValueError("stage operator disagrees with its frozen layer count")


@dataclass(frozen=True)
class StageCycleRow:
    aggregate_total: int
    setup: int
    fill: int
    dense0: int
    dense2: int
    reduce: int
    finalize: int

    def __post_init__(self) -> None:
        if self.aggregate_total <= 0:
            raise ValueError("aggregate_total must be positive")
        if any(getattr(self, field.name) < 0 for field in fields(self)):
            raise ValueError("stage cycles must be nonnegative")

    @property
    def component_sum(self) -> int:
        return sum(getattr(self, name) for name in STAGE_NAMES)


@dataclass(frozen=True)
class RuntimeStageCapture:
    schema: str
    artifact: str
    checkpoint_sha256: str
    kernel: str
    message_operator: str
    neighbors: int
    warmup_steps: int
    scored_steps: int
    profile_hz: int
    message_batch: int
    output_tile: int
    rows: tuple[StageCycleRow, ...]
    checksum: str
    counter: str = "out_of_line_zephyr_timing"

    def __post_init__(self) -> None:
        if self.schema not in {
            "message_aware_runtime_stage_profile_v1",
            "message_aware_runtime_stage_profile_v2",
        }:
            raise ValueError("unsupported runtime stage schema")
        expected_counter = {
            "message_aware_runtime_stage_profile_v1": "out_of_line_zephyr_timing",
            "message_aware_runtime_stage_profile_v2": "inline_dwt_cyccnt",
        }[self.schema]
        if self.counter != expected_counter:
            raise ValueError("runtime stage counter disagrees with its schema")
        for value in (self.artifact, self.kernel, self.message_operator):
            if _LABEL_RE.fullmatch(value) is None:
                raise ValueError("invalid runtime stage label")
        if _SHA256_RE.fullmatch(self.checkpoint_sha256) is None:
            raise ValueError("invalid runtime stage checkpoint")
        if _CHECKSUM_RE.fullmatch(self.checksum) is None:
            raise ValueError("invalid runtime stage checksum")
        for name in (
            "neighbors",
            "warmup_steps",
            "scored_steps",
            "profile_hz",
            "message_batch",
            "output_tile",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if len(self.rows) != self.scored_steps:
            raise ValueError("runtime stage row count changed")


@dataclass(frozen=True)
class RuntimeStageRun:
    runtime: RuntimeProfileCapture
    stage: RuntimeStageCapture

    def __post_init__(self) -> None:
        left = (
            self.runtime.artifact,
            self.runtime.checkpoint_sha256,
            self.runtime.kernel,
            self.runtime.message_operator,
            self.runtime.neighbors,
            self.runtime.warmup_steps,
            self.runtime.scored_steps,
            self.runtime.profile_hz,
            self.runtime.message_batch,
            self.runtime.output_tile,
            self.runtime.checksum,
        )
        right = (
            self.stage.artifact,
            self.stage.checkpoint_sha256,
            self.stage.kernel,
            self.stage.message_operator,
            self.stage.neighbors,
            self.stage.warmup_steps,
            self.stage.scored_steps,
            self.stage.profile_hz,
            self.stage.message_batch,
            self.stage.output_tile,
            self.stage.checksum,
        )
        if self.runtime.schema != "message_aware_runtime_profile_v2" or left != right:
            raise ValueError("runtime and stage records are not the same execution")


def _canonical_uint(value: str, field: str, *, positive: bool) -> int:
    if not value.isdecimal() or (len(value) > 1 and value.startswith("0")):
        raise ValueError(f"{field} is not a canonical integer")
    parsed = int(value)
    if (positive and parsed <= 0) or (not positive and parsed < 0):
        raise ValueError(f"{field} is out of range")
    return parsed


def _tokens(line: str, prefix: str, expected: set[str]) -> dict[str, str]:
    if not line.startswith(prefix):
        raise ValueError("runtime stage record has an invalid prefix")
    values: dict[str, str] = {}
    for token in line[len(prefix) :].split():
        if "=" not in token:
            raise ValueError("malformed runtime stage token")
        key, value = token.split("=", 1)
        if not key or not value or key in values:
            raise ValueError("duplicate or empty runtime stage token")
        values[key] = value
    if values.keys() != expected:
        raise ValueError("runtime stage record keys changed")
    return values


def parse_runtime_stage_capture(text: str) -> RuntimeStageCapture:
    lines = [line.strip() for line in text.splitlines() if line.strip().startswith("ARS ")]
    boots = [line for line in lines if line.startswith("ARS BOOT ")]
    rows = [line for line in lines if line.startswith("ARS ROW ")]
    done = [line for line in lines if line.startswith("ARS DONE ")]
    unknown = [
        line
        for line in lines
        if not line.startswith(("ARS BOOT ", "ARS ROW ", "ARS DONE "))
    ]
    if unknown:
        raise ValueError("runtime stage capture contains an unknown record")
    if len(boots) != 1 or len(done) != 1:
        raise ValueError("runtime stage capture requires one BOOT and DONE")
    schema_prefix = "schema="
    schema_tokens = [
        token for token in boots[0].split() if token.startswith(schema_prefix)
    ]
    if len(schema_tokens) != 1:
        raise ValueError("runtime stage BOOT requires one schema")
    schema = schema_tokens[0].split("=", 1)[1]
    boot_keys = {
        "schema",
        "artifact",
        "checkpoint",
        "kernel",
        "operator",
        "neighbors",
        "warmup",
        "steps",
        "profile_hz",
        "batch",
        "tile",
    }
    if schema == "message_aware_runtime_stage_profile_v2":
        boot_keys.add("counter")
    boot = _tokens(
        boots[0],
        "ARS BOOT ",
        boot_keys,
    )
    scored_steps = _canonical_uint(boot["steps"], "steps", positive=True)
    parsed_rows: list[StageCycleRow | None] = [None] * scored_steps
    for line in rows:
        row = _tokens(
            line,
            "ARS ROW ",
            {"index", "aggregate", *STAGE_NAMES},
        )
        index = _canonical_uint(row["index"], "index", positive=False)
        if index >= scored_steps or parsed_rows[index] is not None:
            raise ValueError("runtime stage row is duplicate or out of range")
        parsed_rows[index] = StageCycleRow(
            aggregate_total=_canonical_uint(
                row["aggregate"], "aggregate", positive=True
            ),
            **{
                name: _canonical_uint(row[name], name, positive=False)
                for name in STAGE_NAMES
            },
        )
    if any(row is None for row in parsed_rows):
        raise ValueError("runtime stage capture is missing rows")
    checksum = _tokens(done[0], "ARS DONE ", {"checksum"})["checksum"]
    return RuntimeStageCapture(
        schema=boot["schema"],
        artifact=boot["artifact"],
        checkpoint_sha256=boot["checkpoint"],
        kernel=boot["kernel"],
        message_operator=boot["operator"],
        neighbors=_canonical_uint(boot["neighbors"], "neighbors", positive=True),
        warmup_steps=_canonical_uint(boot["warmup"], "warmup", positive=True),
        scored_steps=scored_steps,
        profile_hz=_canonical_uint(boot["profile_hz"], "profile_hz", positive=True),
        message_batch=_canonical_uint(boot["batch"], "batch", positive=True),
        output_tile=_canonical_uint(boot["tile"], "tile", positive=True),
        rows=tuple(row for row in parsed_rows if row is not None),
        checksum=checksum,
        counter=boot.get("counter", "out_of_line_zephyr_timing"),
    )


def parse_runtime_stage_run(text: str) -> RuntimeStageRun:
    return RuntimeStageRun(
        runtime=parse_runtime_profile_capture(text),
        stage=parse_runtime_stage_capture(text),
    )


def _summary(values: Sequence[int], *, positive: bool) -> dict[str, Any]:
    if not values or any(value < (1 if positive else 0) for value in values):
        raise ValueError("invalid stage-accounting observations")
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "min_cycles": ordered[0],
        "mean_cycles": statistics.fmean(ordered),
        "median_cycles": statistics.median(ordered),
        "p95_cycles_nearest_rank": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "max_cycles": ordered[-1],
    }


def _run_values(runs: Sequence[RuntimeStageRun], name: str) -> tuple[int, ...]:
    if name == "runtime_total":
        return tuple(value for run in runs for value in run.runtime.cycles)
    return tuple(
        getattr(row, name) for run in runs for row in run.stage.rows
    )


def _median(run: RuntimeStageRun, name: str) -> float:
    return float(_summary(_run_values((run,), name), positive=name in {"runtime_total", "aggregate_total"})["median_cycles"])


def summarize_runtime_stage_accounting(
    specs: Sequence[StageArtifactSpec],
    captures: Mapping[str, Mapping[int, Sequence[RuntimeStageRun]]],
    observations: Sequence[WholeOperatorObservation],
) -> dict[str, Any]:
    ordered_specs = tuple(specs)
    if tuple(spec.label for spec in ordered_specs) != ARTIFACT_LABELS:
        raise ValueError("stage-accounting artifact order changed")
    if len({spec.label for spec in ordered_specs}) != len(ordered_specs):
        raise ValueError("stage-accounting artifact labels are duplicated")
    if set(captures) != set(ARTIFACT_LABELS):
        raise ValueError("stage-accounting capture roster changed")

    rows: dict[str, Any] = {}
    aggregate_deltas: dict[str, tuple[float, float]] = {}
    exact_flags: list[bool] = []
    stable_flags: list[bool] = []
    ledger_errors: list[float] = []
    instrumented_errors: list[float] = []
    fusion_labels: list[str] = []
    metric_names = ("runtime_total", "aggregate_total", *STAGE_NAMES)
    for spec in ordered_specs:
        cell = captures[spec.label]
        if set(cell) != set(PROFILE_BATCHES):
            raise ValueError("stage-accounting batches changed")
        batch2 = tuple(cell[2])
        batch4 = tuple(cell[4])
        if len(batch2) != 2 or len(batch4) != 1:
            raise ValueError("stage accounting requires a B2-B4-B2 bracket")
        all_runs = batch2 + batch4
        for batch, run_rows in ((2, batch2), (4, batch4)):
            for run in run_rows:
                identity = (
                    run.runtime.artifact,
                    run.runtime.checkpoint_sha256,
                    run.runtime.kernel,
                    run.runtime.message_operator,
                    run.runtime.neighbors,
                    run.runtime.warmup_steps,
                    run.runtime.scored_steps,
                    run.runtime.profile_hz,
                    run.runtime.message_batch,
                    run.runtime.output_tile,
                )
                expected = (
                    spec.label,
                    spec.checkpoint_sha256,
                    "cmsis_s8_s32_tile",
                    spec.message_operator,
                    PROFILE_OCCUPANCY,
                    PROFILE_WARMUP_STEPS,
                    PROFILE_SCORED_STEPS,
                    64_000_000,
                    batch,
                    64,
                )
                if identity != expected:
                    raise ValueError("stage capture identity changed")
                if (
                    run.stage.schema != "message_aware_runtime_stage_profile_v2"
                    or run.stage.counter != "inline_dwt_cyccnt"
                ):
                    raise ValueError("stage accounting requires the v2 inline counter")
                dense2 = tuple(row.dense2 for row in run.stage.rows)
                if (len(composition_primitive_map()[spec.label]) == 1) != all(
                    value == 0 for value in dense2
                ):
                    raise ValueError("dense2 ledger disagrees with operator depth")
        exact = len({run.runtime.checksum for run in all_runs}) == 1
        runtime_boot = [_median(run, "runtime_total") for run in batch2]
        aggregate_boot = [_median(run, "aggregate_total") for run in batch2]
        stable = (
            max(runtime_boot) / min(runtime_boot) <= 1.02
            and max(aggregate_boot) / min(aggregate_boot) <= 1.02
        )
        exact_flags.append(exact)
        stable_flags.append(stable)

        reference = {
            name: _summary(
                _run_values(batch2, name),
                positive=name in {"runtime_total", "aggregate_total"},
            )
            for name in metric_names
        }
        target = {
            name: _summary(
                _run_values(batch4, name),
                positive=name in {"runtime_total", "aggregate_total"},
            )
            for name in metric_names
        }
        saved = {
            name: {
                "median_cycles": float(
                    reference[name]["median_cycles"] - target[name]["median_cycles"]
                ),
                "p95_cycles": float(
                    reference[name]["p95_cycles_nearest_rank"]
                    - target[name]["p95_cycles_nearest_rank"]
                ),
            }
            for name in metric_names
        }
        accounted_median = sum(saved[name]["median_cycles"] for name in STAGE_NAMES)
        accounted_p95 = sum(saved[name]["p95_cycles"] for name in STAGE_NAMES)
        aggregate_median = saved["aggregate_total"]["median_cycles"]
        aggregate_p95 = saved["aggregate_total"]["p95_cycles"]
        runtime_median = saved["runtime_total"]["median_cycles"]
        runtime_p95 = saved["runtime_total"]["p95_cycles"]
        ledger_pair = (
            abs(accounted_median - aggregate_median),
            abs(accounted_p95 - aggregate_p95),
        )
        instrumented_pair = (
            abs(runtime_median - aggregate_median),
            abs(runtime_p95 - aggregate_p95),
        )
        ledger_errors.extend(ledger_pair)
        instrumented_errors.extend(instrumented_pair)
        aggregate_deltas[spec.label] = (aggregate_median, aggregate_p95)
        fusion_share = (
            target["reduce"]["median_cycles"]
            + target["finalize"]["median_cycles"]
        ) / target["aggregate_total"]["median_cycles"]
        if fusion_share >= MIN_FUSION_SHARE:
            fusion_labels.append(spec.label)
        rows[spec.label] = {
            "checkpoint_sha256": spec.checkpoint_sha256,
            "message_operator": spec.message_operator,
            "reference_batch2_bracket": reference,
            "target_batch4": target,
            "saved_cycles": saved,
            "component_sum_saved_cycles": {
                "median_cycles": accounted_median,
                "p95_cycles": accounted_p95,
            },
            "stage_ledger_absolute_error_cycles": {
                "median_cycles": ledger_pair[0],
                "p95_cycles": ledger_pair[1],
            },
            "instrumented_runtime_absolute_error_cycles": {
                "median_cycles": instrumented_pair[0],
                "p95_cycles": instrumented_pair[1],
            },
            "batch2_boot_runtime_median_max_over_min": max(runtime_boot) / min(runtime_boot),
            "batch2_boot_aggregate_median_max_over_min": max(aggregate_boot) / min(aggregate_boot),
            "exact_output": exact,
            "reduction_finalize_fraction_of_batch4_aggregate": fusion_share,
        }

    expected_observations = {
        (label, occupancy)
        for label in ARTIFACT_LABELS
        for occupancy in COMPOSITION_OCCUPANCIES
    }
    if (
        len(observations) != 24
        or {(row.label, row.occupancy) for row in observations}
        != expected_observations
        or any(
            row.primitive_labels != composition_primitive_map()[row.label]
            for row in observations
        )
    ):
        raise ValueError("retained whole-operator denominator changed")
    comparisons = []
    retained_errors = []
    for observation in observations:
        predicted_median, predicted_p95 = aggregate_deltas[observation.label]
        median_error = abs(predicted_median - observation.median_saved_cycles)
        p95_error = abs(predicted_p95 - observation.p95_saved_cycles)
        retained_errors.extend((median_error, p95_error))
        comparisons.append(
            {
                "label": observation.label,
                "occupancy": observation.occupancy,
                "source_sha256": observation.source_sha256,
                "actual_median_saved_cycles": observation.median_saved_cycles,
                "actual_p95_saved_cycles": observation.p95_saved_cycles,
                "stage_aggregate_median_saved_cycles": predicted_median,
                "stage_aggregate_p95_saved_cycles": predicted_p95,
                "median_absolute_error_cycles": median_error,
                "p95_absolute_error_cycles": p95_error,
                "within_96_cycles": (
                    median_error <= MAX_ACCOUNTING_ERROR_CYCLES
                    and p95_error <= MAX_ACCOUNTING_ERROR_CYCLES
                ),
            }
        )

    gates = {
        "exact_output_every_bracket": all(exact_flags),
        "batch2_runtime_and_aggregate_brackets_within_2_percent": all(stable_flags),
        "all_stage_component_sums_within_96_cycles_of_aggregate": max(ledger_errors) <= MAX_ACCOUNTING_ERROR_CYCLES,
        "all_instrumented_runtime_deltas_within_96_cycles_of_aggregate": max(instrumented_errors) <= MAX_ACCOUNTING_ERROR_CYCLES,
        "all_24_retained_runtime_deltas_within_96_cycles_of_aggregate": max(retained_errors) <= MAX_ACCOUNTING_ERROR_CYCLES,
    }
    fusion_signal = len(fusion_labels) >= MIN_FUSION_LABELS
    return {
        "artifacts": rows,
        "retained_comparisons": comparisons,
        "retained_comparison_count": len(comparisons),
        "max_stage_ledger_error_cycles": max(ledger_errors),
        "max_instrumented_runtime_error_cycles": max(instrumented_errors),
        "max_retained_runtime_error_cycles": max(retained_errors),
        "fusion_signal": {
            "threshold_fraction": MIN_FUSION_SHARE,
            "minimum_label_count": MIN_FUSION_LABELS,
            "passing_labels": fusion_labels,
            "passing_label_count": len(fusion_labels),
            "passed": fusion_signal,
        },
        "gates": gates,
        "primary_accounting_gate_passed": all(gates.values()),
        "fused_epilogue_prototype_warranted": all(gates.values()) and fusion_signal,
    }


__all__ = [
    "ARTIFACT_LABELS",
    "MAX_ACCOUNTING_ERROR_CYCLES",
    "MIN_FUSION_LABELS",
    "MIN_FUSION_SHARE",
    "PROFILE_BATCHES",
    "PROFILE_OCCUPANCY",
    "PROFILE_SCORED_STEPS",
    "PROFILE_WARMUP_STEPS",
    "STAGE_NAMES",
    "RuntimeStageCapture",
    "RuntimeStageRun",
    "StageArtifactSpec",
    "StageCycleRow",
    "parse_runtime_stage_capture",
    "parse_runtime_stage_run",
    "summarize_runtime_stage_accounting",
]
