from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import statistics
from typing import Any

from autorole.hardware.runtime_profile import RuntimeProfileCapture


VALIDATION_OCCUPANCIES = (4, 6)
VALIDATION_BATCHES = (2, 4)
MAX_BATCH4_EXTRA_STATIC_RAM_BYTES = 1024
MAX_BATCH4_MESSAGE_EMBED_DIM = 16


@dataclass(frozen=True)
class ScheduleArtifactSpec:
    label: str
    checkpoint_sha256: str
    message_operator: str
    message_input_dim: int
    message_embed_dim: int
    task_trained: bool

    def __post_init__(self) -> None:
        if not self.label or not self.label.replace("_", "").isalnum():
            raise ValueError("schedule artifact label must be alphanumeric/underscore")
        if len(self.checkpoint_sha256) != 64 or any(
            char not in "0123456789abcdef" for char in self.checkpoint_sha256
        ):
            raise ValueError("checkpoint_sha256 must be 64 lowercase hex digits")
        if self.message_operator not in {
            "two_layer_relu_mean_max",
            "one_layer_relu_mean_sum",
        }:
            raise ValueError("unsupported schedule artifact operator")
        if self.message_input_dim <= 0 or self.message_embed_dim <= 0:
            raise ValueError("message dimensions must be positive")


def estimated_batch4_extra_static_ram_bytes(spec: ScheduleArtifactSpec) -> int:
    dense_accumulator_delta = (4 - 2) * 64 * 4
    mailbox_row_bytes = max(spec.message_input_dim, spec.message_embed_dim)
    activation_delta = (4 - 2) * (mailbox_row_bytes + spec.message_embed_dim)
    return max(576, dense_accumulator_delta + activation_delta)


def select_message_batch(
    spec: ScheduleArtifactSpec,
    occupancy: int,
    *,
    max_extra_static_ram_bytes: int = MAX_BATCH4_EXTRA_STATIC_RAM_BYTES,
) -> int:
    if occupancy <= 0:
        raise ValueError("mailbox occupancy must be positive")
    if max_extra_static_ram_bytes < 0:
        raise ValueError("static RAM budget must be nonnegative")
    if occupancy == 1:
        return 1
    if occupancy < 4:
        return 2
    if (
        spec.message_embed_dim <= MAX_BATCH4_MESSAGE_EMBED_DIM
        and estimated_batch4_extra_static_ram_bytes(spec)
        <= max_extra_static_ram_bytes
    ):
        return 4
    return 2


def _cycle_summary(captures: Sequence[RuntimeProfileCapture]) -> dict[str, Any]:
    if not captures:
        raise ValueError("schedule-rule cycle summary cannot be empty")
    cycles = tuple(value for capture in captures for value in capture.cycles)
    ordered = sorted(cycles)
    medians = [float(capture.summary()["median_cycles"]) for capture in captures]
    return {
        "boot_count": len(captures),
        "pooled_count": len(cycles),
        "min_cycles": ordered[0],
        "mean_cycles": statistics.fmean(ordered),
        "median_cycles": statistics.median(ordered),
        "p95_cycles_nearest_rank": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "max_cycles": ordered[-1],
        "boot_median_cycles": medians,
        "boot_median_max_over_min": max(medians) / min(medians),
    }


def _resource_row(value: Mapping[str, int]) -> dict[str, int]:
    if set(value) != {"flash_bytes", "static_ram_bytes"}:
        raise ValueError("schedule-rule resource row has unexpected keys")
    row = {key: int(item) for key, item in value.items()}
    if any(item <= 0 for item in row.values()):
        raise ValueError("schedule-rule resource values must be positive")
    return row


def summarize_schedule_rule_validation(
    specs: Sequence[ScheduleArtifactSpec],
    captures: Mapping[
        str, Mapping[int, Mapping[int, Sequence[RuntimeProfileCapture]]]
    ],
    resources: Mapping[str, Mapping[int, Mapping[int, Mapping[str, int]]]],
) -> dict[str, Any]:
    ordered_specs = tuple(specs)
    labels = [spec.label for spec in ordered_specs]
    if len(labels) != 5 or len(set(labels)) != 5:
        raise ValueError("schedule-rule validation requires five unique artifacts")
    if set(captures) != set(labels) or set(resources) != set(labels):
        raise ValueError("schedule-rule results do not match the artifact roster")
    if sum(spec.task_trained for spec in ordered_specs) != 2:
        raise ValueError("schedule-rule roster requires exactly two trained artifacts")
    if sum(not spec.task_trained for spec in ordered_specs) != 3:
        raise ValueError("schedule-rule roster requires exactly three initialized artifacts")

    rows: dict[str, Any] = {}
    exact_cells: list[bool] = []
    stable_cells: list[bool] = []
    selected_cells: list[bool] = []
    rejected_regret_cells: list[bool] = []
    ram_cells: list[bool] = []
    estimate_cells: list[bool] = []
    flash_cells: list[bool] = []
    deadline_cells: list[bool] = []
    profile_hz: int | None = None

    for spec in ordered_specs:
        if set(captures[spec.label]) != set(VALIDATION_OCCUPANCIES):
            raise ValueError("schedule-rule capture occupancies mismatch")
        if set(resources[spec.label]) != set(VALIDATION_OCCUPANCIES):
            raise ValueError("schedule-rule resource occupancies mismatch")
        artifact_rows: dict[str, Any] = {}
        for occupancy in VALIDATION_OCCUPANCIES:
            cell = captures[spec.label][occupancy]
            if set(cell) != set(VALIDATION_BATCHES):
                raise ValueError("schedule-rule cell requires batch-2 and batch-4")
            batch2 = tuple(cell[2])
            batch4 = tuple(cell[4])
            if len(batch2) != 2 or len(batch4) != 1:
                raise ValueError("each cell requires a batch2-batch4-batch2 bracket")
            all_captures = batch2 + batch4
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
            if identities != {expected_identity}:
                raise ValueError("schedule-rule captures do not share frozen identity")
            if any(row.message_batch != 2 for row in batch2) or any(
                row.message_batch != 4 for row in batch4
            ):
                raise ValueError("schedule-rule capture batch metadata mismatch")
            if profile_hz is None:
                profile_hz = batch2[0].profile_hz
            elif profile_hz != batch2[0].profile_hz:
                raise ValueError("schedule-rule profile frequency changed")

            reference = _cycle_summary(batch2)
            target = _cycle_summary(batch4)
            median_ratio = target["median_cycles"] / reference["median_cycles"]
            p95_ratio = (
                target["p95_cycles_nearest_rank"]
                / reference["p95_cycles_nearest_rank"]
            )
            resource2 = _resource_row(resources[spec.label][occupancy][2])
            resource4 = _resource_row(resources[spec.label][occupancy][4])
            flash_delta = resource4["flash_bytes"] - resource2["flash_bytes"]
            ram_delta = resource4["static_ram_bytes"] - resource2["static_ram_bytes"]
            estimated_delta = estimated_batch4_extra_static_ram_bytes(spec)
            selected_batch = select_message_batch(spec, occupancy)
            exact = len({row.checksum for row in all_captures}) == 1
            stable = reference["boot_median_max_over_min"] <= 1.02
            if selected_batch == 4:
                selection_passed = median_ratio <= 0.98 and p95_ratio <= 0.98
                selected_cells.append(selection_passed)
                missed_benefit_below_threshold = None
            else:
                selection_passed = True
                missed_benefit_below_threshold = (
                    median_ratio > 0.98 and p95_ratio > 0.98
                )
                rejected_regret_cells.append(missed_benefit_below_threshold)
            assert profile_hz is not None
            worst_us = max(row.summary()["max_cycles"] for row in all_captures)
            worst_us = worst_us * 1_000_000 / profile_hz

            exact_cells.append(exact)
            stable_cells.append(stable)
            ram_cells.append(ram_delta <= MAX_BATCH4_EXTRA_STATIC_RAM_BYTES)
            estimate_cells.append(ram_delta <= estimated_delta)
            flash_cells.append(flash_delta <= 5120)
            deadline_cells.append(worst_us < 20_000)
            artifact_rows[str(occupancy)] = {
                "selected_batch": selected_batch,
                "selection_passed": selection_passed,
                "rejected_batch4_missed_benefit_below_2_percent": (
                    missed_benefit_below_threshold
                ),
                "estimated_batch4_extra_static_ram_bytes": estimated_delta,
                "batch2_bracket": reference,
                "batch4": target,
                "batch4_over_batch2": {
                    "median_cycle_ratio": median_ratio,
                    "median_reduction_fraction": 1.0 - median_ratio,
                    "p95_cycle_ratio": p95_ratio,
                    "p95_reduction_fraction": 1.0 - p95_ratio,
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
                "checkpoint_sha256": spec.checkpoint_sha256,
                "message_operator": spec.message_operator,
                "message_input_dim": spec.message_input_dim,
                "message_embed_dim": spec.message_embed_dim,
                "task_trained": spec.task_trained,
            },
            "occupancies": artifact_rows,
        }

    gates = {
        "exact_output_in_every_cell": all(exact_cells),
        "batch2_bracketing_boot_medians_within_2_percent": all(stable_cells),
        "selected_batch4_median_and_p95_at_least_2_percent_faster_every_cell": all(
            selected_cells
        ),
        "rejected_batch4_missed_median_and_p95_benefit_below_2_percent_every_cell": all(
            rejected_regret_cells
        ),
        "batch4_static_ram_delta_at_most_1024_bytes_every_cell": all(ram_cells),
        "conservative_static_ram_estimate_covers_actual_every_cell": all(
            estimate_cells
        ),
        "batch4_flash_delta_at_most_5120_bytes_every_cell": all(flash_cells),
        "every_profiled_step_under_20_ms": all(deadline_cells),
    }
    return {
        "profile_hz": profile_hz,
        "rule": {
            "occupancy_1": 1,
            "occupancy_2_or_3": 2,
            "occupancy_at_least_4": (
                "batch4 iff message_embed_dim<=16 and estimated extra static RAM<=1024; "
                "otherwise batch2"
            ),
            "max_batch4_message_embed_dim": MAX_BATCH4_MESSAGE_EMBED_DIM,
            "max_batch4_extra_static_ram_bytes": (
                MAX_BATCH4_EXTRA_STATIC_RAM_BYTES
            ),
        },
        "artifacts": rows,
        "gates": gates,
        "primary_gate_passed": all(gates.values()),
    }


__all__ = [
    "MAX_BATCH4_EXTRA_STATIC_RAM_BYTES",
    "MAX_BATCH4_MESSAGE_EMBED_DIM",
    "ScheduleArtifactSpec",
    "VALIDATION_BATCHES",
    "VALIDATION_OCCUPANCIES",
    "estimated_batch4_extra_static_ram_bytes",
    "select_message_batch",
    "summarize_schedule_rule_validation",
]
