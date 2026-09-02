from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import statistics
from typing import Any

from autorole.hardware.runtime_operator_cost_model import (
    DenseLayerSpec,
    OperatorCallCostModel,
    OperatorSpec,
    ScheduleObservation,
    predicted_saved_cycles,
)
from autorole.hardware.runtime_profile import RuntimeProfileCapture
from autorole.hardware.runtime_shape_benchmark import RuntimeShapeSpec


PROSPECTIVE_SHAPES = (
    RuntimeShapeSpec("shape_mid12", 92011, 2, 2, 12, 6, 12, 12),
    RuntimeShapeSpec("shape_mid24", 92024, 2, 2, 24, 12, 24, 24),
)
PROSPECTIVE_OCCUPANCIES = (4, 6)
PROSPECTIVE_BATCHES = (2, 4)
MAX_PREDICTION_ERROR_CYCLES = 96.0
FROZEN_COST_MODEL = OperatorCallCostModel(
    fixed_cycles_per_eliminated_call=83.7384645601744,
    log_weight_span_cycles=43.82232943898046,
)


@dataclass(frozen=True)
class ProspectiveArtifactSpec:
    label: str
    shape_label: str
    checkpoint_sha256: str
    message_operator: str
    message_input_dim: int
    message_embed_dim: int
    layer_count: int

    def __post_init__(self) -> None:
        if self.shape_label not in {shape.label for shape in PROSPECTIVE_SHAPES}:
            raise ValueError("prospective artifact has an unknown shape")
        if len(self.checkpoint_sha256) != 64 or any(
            value not in "0123456789abcdef" for value in self.checkpoint_sha256
        ):
            raise ValueError("checkpoint_sha256 must be 64 lowercase hex digits")
        expected_operator = {
            1: "one_layer_relu_mean_sum",
            2: "two_layer_relu_mean_max",
        }.get(self.layer_count)
        if self.message_operator != expected_operator:
            raise ValueError("message operator and layer count disagree")
        if self.label != f"{self.layer_count}layer_{self.shape_label.removeprefix('shape_')}":
            raise ValueError("prospective artifact label is not canonical")
        if self.message_input_dim <= 0 or self.message_embed_dim <= 0:
            raise ValueError("prospective artifact dimensions must be positive")

    def operator_spec(self) -> OperatorSpec:
        layers = [DenseLayerSpec(self.message_input_dim, self.message_embed_dim)]
        if self.layer_count == 2:
            layers.append(
                DenseLayerSpec(self.message_embed_dim, self.message_embed_dim)
            )
        return OperatorSpec(self.label, tuple(layers))


def prospective_artifact_specs(
    checkpoint_by_shape: Mapping[str, str],
) -> tuple[ProspectiveArtifactSpec, ...]:
    if set(checkpoint_by_shape) != {shape.label for shape in PROSPECTIVE_SHAPES}:
        raise ValueError("checkpoint map does not match prospective shapes")
    rows = []
    for shape in PROSPECTIVE_SHAPES:
        for layer_count in (1, 2):
            rows.append(
                ProspectiveArtifactSpec(
                    label=f"{layer_count}layer_{shape.label.removeprefix('shape_')}",
                    shape_label=shape.label,
                    checkpoint_sha256=checkpoint_by_shape[shape.label],
                    message_operator=(
                        "one_layer_relu_mean_sum"
                        if layer_count == 1
                        else "two_layer_relu_mean_max"
                    ),
                    message_input_dim=shape.message_dim + 4,
                    message_embed_dim=shape.message_embed_dim,
                    layer_count=layer_count,
                )
            )
    return tuple(rows)


def _cycle_summary(captures: Sequence[RuntimeProfileCapture]) -> dict[str, Any]:
    if not captures:
        raise ValueError("prospective cycle summary cannot be empty")
    cycles = tuple(cycle for capture in captures for cycle in capture.cycles)
    ordered = sorted(cycles)
    boot_medians = tuple(
        float(capture.summary()["median_cycles"]) for capture in captures
    )
    return {
        "boot_count": len(captures),
        "pooled_count": len(cycles),
        "min_cycles": ordered[0],
        "mean_cycles": statistics.fmean(ordered),
        "median_cycles": statistics.median(ordered),
        "p95_cycles_nearest_rank": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "max_cycles": ordered[-1],
        "boot_median_cycles": list(boot_medians),
        "boot_median_max_over_min": max(boot_medians) / min(boot_medians),
    }


def _resource_row(value: Mapping[str, int]) -> dict[str, int]:
    if set(value) != {"flash_bytes", "static_ram_bytes"}:
        raise ValueError("prospective resource row has unexpected keys")
    result = {key: int(item) for key, item in value.items()}
    if any(item <= 0 for item in result.values()):
        raise ValueError("prospective resource values must be positive")
    return result


def summarize_prospective_cost_validation(
    specs: Sequence[ProspectiveArtifactSpec],
    captures: Mapping[
        str, Mapping[int, Mapping[int, Sequence[RuntimeProfileCapture]]]
    ],
    resources: Mapping[str, Mapping[int, Mapping[int, Mapping[str, int]]]],
) -> dict[str, Any]:
    ordered_specs = tuple(specs)
    expected_specs = prospective_artifact_specs(
        {spec.shape_label: spec.checkpoint_sha256 for spec in ordered_specs}
    )
    if ordered_specs != expected_specs:
        raise ValueError("prospective artifact roster or order changed")
    labels = tuple(spec.label for spec in ordered_specs)
    if set(captures) != set(labels) or set(resources) != set(labels):
        raise ValueError("prospective results do not match artifact roster")

    rows: dict[str, Any] = {}
    exact_cells: list[bool] = []
    stable_cells: list[bool] = []
    positive_cells: list[bool] = []
    prediction_cells: list[bool] = []
    ram_cells: list[bool] = []
    flash_cells: list[bool] = []
    deadline_cells: list[bool] = []
    profile_hz: int | None = None
    actual_savings: dict[tuple[str, int, int], tuple[float, float]] = {}

    for spec in ordered_specs:
        if set(captures[spec.label]) != set(PROSPECTIVE_OCCUPANCIES):
            raise ValueError("prospective capture occupancies changed")
        if set(resources[spec.label]) != set(PROSPECTIVE_OCCUPANCIES):
            raise ValueError("prospective resource occupancies changed")
        artifact_rows: dict[str, Any] = {}
        operator = spec.operator_spec()
        for occupancy in PROSPECTIVE_OCCUPANCIES:
            cell = captures[spec.label][occupancy]
            if set(cell) != set(PROSPECTIVE_BATCHES):
                raise ValueError("prospective cell requires batch-2 and batch-4")
            batch2 = tuple(cell[2])
            batch4 = tuple(cell[4])
            if len(batch2) != 2 or len(batch4) != 1:
                raise ValueError("prospective cell requires a batch2-batch4-batch2 bracket")
            all_captures = batch2 + batch4
            expected_identity = (
                "message_aware_runtime_profile_v2",
                spec.label,
                spec.checkpoint_sha256,
                spec.message_operator,
                occupancy,
                64,
                2048,
                64_000_000,
                64,
                "cmsis_s8_s32_tile",
            )
            identities = {
                (
                    row.schema,
                    row.artifact,
                    row.checkpoint_sha256,
                    row.message_operator,
                    row.neighbors,
                    row.warmup_steps,
                    row.scored_steps,
                    row.profile_hz,
                    row.output_tile,
                    row.kernel,
                )
                for row in all_captures
            }
            if identities != {expected_identity}:
                raise ValueError("prospective capture identity changed")
            if any(row.message_batch != 2 for row in batch2) or any(
                row.message_batch != 4 for row in batch4
            ):
                raise ValueError("prospective capture batch metadata changed")
            if profile_hz is None:
                profile_hz = batch2[0].profile_hz
            elif profile_hz != batch2[0].profile_hz:
                raise ValueError("prospective profile frequency changed")

            reference = _cycle_summary(batch2)
            target = _cycle_summary(batch4)
            observation = ScheduleObservation(
                operator_label=spec.label,
                occupancy=occupancy,
                reference_batch=2,
                target_batch=4,
                reference_median_cycles=float(reference["median_cycles"]),
                target_median_cycles=float(target["median_cycles"]),
                reference_p95_cycles=float(reference["p95_cycles_nearest_rank"]),
                target_p95_cycles=float(target["p95_cycles_nearest_rank"]),
            )
            predicted = predicted_saved_cycles(FROZEN_COST_MODEL, operator, observation)
            median_saved = observation.median_saved_cycles
            p95_saved = observation.reference_p95_cycles - observation.target_p95_cycles
            median_error = abs(predicted - median_saved)
            p95_error = abs(predicted - p95_saved)
            resource2 = _resource_row(resources[spec.label][occupancy][2])
            resource4 = _resource_row(resources[spec.label][occupancy][4])
            ram_delta = resource4["static_ram_bytes"] - resource2["static_ram_bytes"]
            flash_delta = resource4["flash_bytes"] - resource2["flash_bytes"]
            exact = len({row.checksum for row in all_captures}) == 1
            stable = reference["boot_median_max_over_min"] <= 1.02
            prediction_ok = (
                median_error <= MAX_PREDICTION_ERROR_CYCLES
                and p95_error <= MAX_PREDICTION_ERROR_CYCLES
            )
            assert profile_hz is not None
            worst_us = (
                max(row.summary()["max_cycles"] for row in all_captures)
                * 1_000_000
                / profile_hz
            )
            exact_cells.append(exact)
            stable_cells.append(stable)
            positive_cells.append(median_saved > 0 and p95_saved > 0)
            prediction_cells.append(prediction_ok)
            ram_cells.append(ram_delta <= 1024)
            flash_cells.append(flash_delta <= 5120)
            deadline_cells.append(worst_us < 20_000)
            actual_savings[(spec.shape_label, spec.layer_count, occupancy)] = (
                median_saved,
                p95_saved,
            )
            artifact_rows[str(occupancy)] = {
                "predicted_saved_cycles": predicted,
                "actual_median_saved_cycles": median_saved,
                "actual_p95_saved_cycles": p95_saved,
                "median_prediction_error_cycles": median_error,
                "p95_prediction_error_cycles": p95_error,
                "prediction_within_96_cycles": prediction_ok,
                "batch2_bracket": reference,
                "batch4": target,
                "batch4_over_batch2": {
                    "median_reduction_fraction": (
                        median_saved / observation.reference_median_cycles
                    ),
                    "p95_reduction_fraction": (
                        p95_saved / observation.reference_p95_cycles
                    ),
                    "flash_delta_bytes": flash_delta,
                    "static_ram_delta_bytes": ram_delta,
                },
                "exact_output": exact,
                "bracket_stable": stable,
                "worst_profiled_step_us": worst_us,
                "resources": {"batch2": resource2, "batch4": resource4},
                "checksums": sorted({row.checksum for row in all_captures}),
            }
        rows[spec.label] = {
            "spec": {
                "shape_label": spec.shape_label,
                "checkpoint_sha256": spec.checkpoint_sha256,
                "message_operator": spec.message_operator,
                "message_input_dim": spec.message_input_dim,
                "message_embed_dim": spec.message_embed_dim,
                "layer_count": spec.layer_count,
            },
            "occupancies": artifact_rows,
        }

    ordering = []
    for shape in PROSPECTIVE_SHAPES:
        for occupancy in PROSPECTIVE_OCCUPANCIES:
            one = actual_savings[(shape.label, 1, occupancy)]
            two = actual_savings[(shape.label, 2, occupancy)]
            ordering.append(two[0] > one[0] and two[1] > one[1])
    gates = {
        "exact_output_in_every_cell": all(exact_cells),
        "batch2_bracketing_boot_medians_within_2_percent": all(stable_cells),
        "batch4_median_and_p95_savings_positive_every_cell": all(positive_cells),
        "median_and_p95_prediction_error_at_most_96_cycles_every_cell": all(
            prediction_cells
        ),
        "two_layer_savings_exceed_one_layer_same_shape_every_cell": all(ordering),
        "batch4_static_ram_delta_at_most_1024_bytes_every_cell": all(ram_cells),
        "batch4_flash_delta_at_most_5120_bytes_every_cell": all(flash_cells),
        "every_profiled_step_under_20_ms": all(deadline_cells),
    }
    return {
        "profile_hz": profile_hz,
        "frozen_model": {
            "fixed_cycles_per_eliminated_call": (
                FROZEN_COST_MODEL.fixed_cycles_per_eliminated_call
            ),
            "log_weight_span_cycles": FROZEN_COST_MODEL.log_weight_span_cycles,
            "fit_source": "pre_rule_two_layer_batch4_frontier_only",
            "prospective_refit": False,
        },
        "artifacts": rows,
        "gates": gates,
        "primary_gate_passed": all(gates.values()),
    }


__all__ = [
    "FROZEN_COST_MODEL",
    "MAX_PREDICTION_ERROR_CYCLES",
    "PROSPECTIVE_BATCHES",
    "PROSPECTIVE_OCCUPANCIES",
    "PROSPECTIVE_SHAPES",
    "ProspectiveArtifactSpec",
    "prospective_artifact_specs",
    "summarize_prospective_cost_validation",
]
