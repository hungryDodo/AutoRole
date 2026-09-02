from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
from typing import Any, Mapping, Sequence

from autorole.hardware.runtime_board_profile import sha256_path
from autorole.hardware.runtime_profile import RuntimeProfileCapture
from autorole.hardware.runtime_shape_benchmark import SHAPES


FRONTIER_OCCUPANCIES = (4, 6)
FRONTIER_BATCHES = (2, 4)
RETAINED_SHAPE_RESULT_SHA256 = (
    "3fb997a10f5c71e19dd0ff99262b7b98b8d2f239f007d212c5ed956db9d63f7c"
)
RETAINED_SHAPE_RESULT_HEAD = "b49b1b0280f41c2ed8146c32d95c2a4235ff0463"


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key in retained result: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant in retained result: {value}")


def load_retained_shape_result(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("retained shape result must be a regular file")
    if sha256_path(path) != RETAINED_SHAPE_RESULT_SHA256:
        raise ValueError("retained shape result SHA-256 mismatch")
    value = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )
    if not isinstance(value, dict):
        raise ValueError("retained shape result must be a JSON object")
    if (
        value.get("schema") != "autorole.message-aware-runtime-shape-occupancy.v1"
        or value.get("audit_id")
        != "message-aware-runtime-shape-occupancy-audit-v1"
        or value.get("decision") != "GO_MESSAGE_AWARE_LOWERING_DESIGN"
        or value.get("matrix", {}).get("primary_gate_passed") is not True
        or value.get("provenance", {}).get("git_head")
        != RETAINED_SHAPE_RESULT_HEAD
    ):
        raise ValueError("retained shape result identity or decision mismatch")
    labels = {shape.label for shape in SHAPES}
    if set(value.get("matrix", {}).get("shapes", {})) != labels:
        raise ValueError("retained result shape roster mismatch")
    if set(value.get("captures", {})) != labels:
        raise ValueError("retained capture roster mismatch")
    return value


def _cycle_summary(captures: Sequence[RuntimeProfileCapture]) -> dict[str, Any]:
    cycles = tuple(value for capture in captures for value in capture.cycles)
    if not cycles:
        raise ValueError("frontier cycle summary cannot be empty")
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
        raise ValueError("frontier resource row has unexpected keys")
    row = {key: int(item) for key, item in value.items()}
    if any(item <= 0 for item in row.values()):
        raise ValueError("frontier resource values must be positive")
    return row


def summarize_batch4_frontier(
    captures: Mapping[
        str, Mapping[int, Mapping[int, Sequence[RuntimeProfileCapture]]]
    ],
    resources: Mapping[str, Mapping[int, Mapping[int, Mapping[str, int]]]],
    retained: Mapping[str, Any],
) -> dict[str, Any]:
    labels = {shape.label for shape in SHAPES}
    if set(captures) != labels or set(resources) != labels:
        raise ValueError("batch-4 frontier does not match the frozen shape roster")
    rows: dict[str, Any] = {}
    exact_cells: list[bool] = []
    stable_cells: list[bool] = []
    incremental_cells: list[bool] = []
    total_cells: list[bool] = []
    ram_cells: list[bool] = []
    flash_cells: list[bool] = []
    deadline_cells: list[bool] = []
    profile_hz: int | None = None

    for spec in SHAPES:
        label = spec.label
        if set(captures[label]) != set(FRONTIER_OCCUPANCIES):
            raise ValueError(f"{label} capture occupancies mismatch")
        if set(resources[label]) != set(FRONTIER_OCCUPANCIES):
            raise ValueError(f"{label} resource occupancies mismatch")
        shape_rows: dict[str, Any] = {}
        retained_shape = retained["matrix"]["shapes"][label]
        expected_checkpoint = retained_shape["checkpoint_sha256"]
        for occupancy in FRONTIER_OCCUPANCIES:
            cell = captures[label][occupancy]
            if set(cell) != set(FRONTIER_BATCHES):
                raise ValueError("frontier cell requires batch-2 and batch-4")
            batch2 = tuple(cell[2])
            batch4 = tuple(cell[4])
            if len(batch2) != 2 or len(batch4) != 1:
                raise ValueError("frontier requires two batch-2 boots and one batch-4 boot")
            all_captures = batch2 + batch4
            identities = {
                (
                    row.schema,
                    row.artifact,
                    row.checkpoint_sha256,
                    row.neighbors,
                    row.warmup_steps,
                    row.scored_steps,
                    row.profile_hz,
                    row.output_tile,
                )
                for row in all_captures
            }
            expected_identity = (
                "message_aware_runtime_profile_v1",
                label,
                expected_checkpoint,
                occupancy,
                64,
                2048,
                64_000_000,
                64,
            )
            if identities != {expected_identity}:
                raise ValueError("frontier captures do not share the frozen identity")
            if any(row.kernel != "cmsis_s8_s32_tile" for row in all_captures):
                raise ValueError("frontier captures require the CMSIS kernel")
            if any(row.message_batch != 2 for row in batch2) or any(
                row.message_batch != 4 for row in batch4
            ):
                raise ValueError("frontier capture batch metadata mismatch")
            if profile_hz is None:
                profile_hz = batch2[0].profile_hz
            elif profile_hz != batch2[0].profile_hz:
                raise ValueError("frontier profile frequency changed")

            retained_cell = retained_shape["occupancies"][str(occupancy)]
            retained_checksum = retained["captures"][label][
                f"n{occupancy}_batch1"
            ]["checksum"]
            exact = {row.checksum for row in all_captures} == {retained_checksum}
            reference = _cycle_summary(batch2)
            target = _cycle_summary(batch4)
            median_ratio = target["median_cycles"] / reference["median_cycles"]
            p95_ratio = (
                target["p95_cycles_nearest_rank"]
                / reference["p95_cycles_nearest_rank"]
            )
            total_median_ratio = (
                target["median_cycles"] / retained_cell["batch1"]["median_cycles"]
            )
            total_p95_ratio = (
                target["p95_cycles_nearest_rank"]
                / retained_cell["batch1"]["p95_cycles_nearest_rank"]
            )
            if set(resources[label][occupancy]) != set(FRONTIER_BATCHES):
                raise ValueError("frontier resource batches mismatch")
            resource2 = _resource_row(resources[label][occupancy][2])
            resource4 = _resource_row(resources[label][occupancy][4])
            flash_delta = resource4["flash_bytes"] - resource2["flash_bytes"]
            ram_delta = resource4["static_ram_bytes"] - resource2["static_ram_bytes"]
            assert profile_hz is not None
            worst_us = max(row.summary()["max_cycles"] for row in all_captures)
            worst_us = worst_us * 1_000_000 / profile_hz

            exact_cells.append(exact)
            stable_cells.append(reference["boot_median_max_over_min"] <= 1.02)
            incremental_cells.append(median_ratio <= 0.98 and p95_ratio <= 0.98)
            total_cells.append(total_median_ratio <= 0.95 and total_p95_ratio <= 0.95)
            ram_cells.append(ram_delta <= 1024)
            flash_cells.append(flash_delta <= 5120)
            deadline_cells.append(worst_us < 20_000)
            shape_rows[str(occupancy)] = {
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
                "batch4_over_retained_batch1": {
                    "median_cycle_ratio": total_median_ratio,
                    "median_reduction_fraction": 1.0 - total_median_ratio,
                    "p95_cycle_ratio": total_p95_ratio,
                    "p95_reduction_fraction": 1.0 - total_p95_ratio,
                },
                "exact_output": exact,
                "worst_profiled_step_us": worst_us,
                "resources": {"batch2": resource2, "batch4": resource4},
                "checksums": sorted({row.checksum for row in all_captures}),
            }
        rows[label] = {"checkpoint_sha256": expected_checkpoint, "occupancies": shape_rows}

    gates = {
        "exact_output_in_every_cell": all(exact_cells),
        "batch2_bracketing_boot_medians_within_2_percent": all(stable_cells),
        "batch4_median_and_p95_at_least_2_percent_faster_every_cell": all(
            incremental_cells
        ),
        "batch4_total_median_and_p95_at_least_5_percent_faster_every_cell": all(
            total_cells
        ),
        "batch4_static_ram_delta_at_most_1024_bytes_every_cell": all(ram_cells),
        "batch4_flash_delta_at_most_5120_bytes_every_cell": all(flash_cells),
        "every_profiled_step_under_20_ms": all(deadline_cells),
    }
    return {
        "profile_hz": profile_hz,
        "shapes": rows,
        "gates": gates,
        "primary_gate_passed": all(gates.values()),
    }


__all__ = [
    "FRONTIER_BATCHES",
    "FRONTIER_OCCUPANCIES",
    "RETAINED_SHAPE_RESULT_SHA256",
    "load_retained_shape_result",
    "summarize_batch4_frontier",
]
