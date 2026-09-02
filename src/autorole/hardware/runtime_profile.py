from __future__ import annotations

from dataclasses import dataclass
import math
import re
import statistics
from collections.abc import Mapping, Sequence
from typing import Any


_CHECKPOINT_RE = re.compile(r"^[0-9a-f]{64}$")
_CHECKSUM_RE = re.compile(r"^[0-9a-f]{8}$")
_LABEL_RE = re.compile(r"^[a-z0-9_]+$")


def _tokens(line: str, prefix: str, expected: set[str]) -> dict[str, str]:
    if not line.startswith(prefix):
        raise ValueError(f"runtime profile line does not start with {prefix!r}")
    values: dict[str, str] = {}
    for token in line[len(prefix) :].split():
        if "=" not in token:
            raise ValueError(f"malformed runtime profile token: {token!r}")
        key, value = token.split("=", 1)
        if not key or not value or key in values:
            raise ValueError(f"invalid or duplicate runtime profile key: {key!r}")
        values[key] = value
    if values.keys() != expected:
        missing = sorted(expected - values.keys())
        extra = sorted(values.keys() - expected)
        raise ValueError(f"runtime profile keys mismatch: missing={missing}, extra={extra}")
    return values


def _positive_int(value: str, field: str) -> int:
    if not value.isdecimal() or value.startswith("0"):
        raise ValueError(f"{field} must be a canonical positive integer")
    parsed = int(value)
    if parsed <= 0:
        raise ValueError(f"{field} must be positive")
    return parsed


def _nonnegative_int(value: str, field: str) -> int:
    if not value.isdecimal() or (len(value) > 1 and value.startswith("0")):
        raise ValueError(f"{field} must be a canonical nonnegative integer")
    return int(value)


@dataclass(frozen=True)
class RuntimeProfileCapture:
    schema: str
    artifact: str
    checkpoint_sha256: str
    kernel: str
    neighbors: int
    warmup_steps: int
    scored_steps: int
    profile_hz: int
    workspace_bytes: int
    kernel_scratch_bytes: int
    message_batch: int
    output_tile: int
    cycles: tuple[int, ...]
    checksum: str
    message_operator: str = "two_layer_relu_mean_max"

    def __post_init__(self) -> None:
        if self.schema not in {
            "message_aware_runtime_profile_v1",
            "message_aware_runtime_profile_v2",
        }:
            raise ValueError("unsupported runtime profile schema")
        for label, value in (
            ("artifact", self.artifact),
            ("kernel", self.kernel),
            ("operator", self.message_operator),
        ):
            if _LABEL_RE.fullmatch(value) is None:
                raise ValueError(f"invalid {label} label")
        if (
            self.schema == "message_aware_runtime_profile_v1"
            and self.message_operator != "two_layer_relu_mean_max"
        ):
            raise ValueError("v1 runtime profiles require the historical operator")
        if _CHECKPOINT_RE.fullmatch(self.checkpoint_sha256) is None:
            raise ValueError("checkpoint_sha256 must be 64 lowercase hex digits")
        if _CHECKSUM_RE.fullmatch(self.checksum) is None:
            raise ValueError("checksum must be eight lowercase hex digits")
        for field in ("neighbors", "warmup_steps", "scored_steps", "profile_hz", "message_batch", "output_tile"):
            if getattr(self, field) <= 0:
                raise ValueError(f"{field} must be positive")
        for field in ("workspace_bytes", "kernel_scratch_bytes"):
            if getattr(self, field) < 0:
                raise ValueError(f"{field} must be nonnegative")
        if len(self.cycles) != self.scored_steps:
            raise ValueError("cycle row count does not match scored_steps")
        if any(value <= 0 for value in self.cycles):
            raise ValueError("all retained cycle counts must be positive")

    def summary(self) -> dict[str, Any]:
        return _cycle_summary(self.cycles)


def parse_runtime_profile_capture(text: str) -> RuntimeProfileCapture:
    lines = [line.strip() for line in text.splitlines() if line.strip().startswith("ARP ")]
    boot_lines = [line for line in lines if line.startswith("ARP BOOT ")]
    done_lines = [line for line in lines if line.startswith("ARP DONE ")]
    row_lines = [line for line in lines if line.startswith("ARP ROW ")]
    unknown = [
        line
        for line in lines
        if not line.startswith(("ARP BOOT ", "ARP ROW ", "ARP DONE "))
    ]
    if unknown:
        raise ValueError(f"unknown runtime profile records: {unknown[:1]}")
    if len(boot_lines) != 1 or len(done_lines) != 1:
        raise ValueError("capture must contain exactly one BOOT and one DONE record")

    boot_prefix = "ARP BOOT "
    raw_boot_tokens = boot_lines[0][len(boot_prefix) :].split()
    schema_tokens = [token for token in raw_boot_tokens if token.startswith("schema=")]
    if len(schema_tokens) != 1:
        raise ValueError("runtime profile BOOT must contain one schema")
    schema = schema_tokens[0].split("=", 1)[1]
    expected_boot_keys = {
        "schema",
        "artifact",
        "checkpoint",
        "kernel",
        "neighbors",
        "warmup",
        "steps",
        "profile_hz",
        "workspace",
        "kernel_scratch",
        "batch",
        "tile",
    }
    if schema == "message_aware_runtime_profile_v2":
        expected_boot_keys.add("operator")
    boot = _tokens(boot_lines[0], boot_prefix, expected_boot_keys)
    scored_steps = _positive_int(boot["steps"], "steps")
    cycles: list[int | None] = [None] * scored_steps
    for line in row_lines:
        row = _tokens(line, "ARP ROW ", {"index", "cycles"})
        index = _nonnegative_int(row["index"], "index")
        if index >= scored_steps or cycles[index] is not None:
            raise ValueError("runtime profile row index is duplicate or out of range")
        cycles[index] = _positive_int(row["cycles"], "cycles")
    if any(value is None for value in cycles):
        raise ValueError("runtime profile capture is missing cycle rows")
    done = _tokens(done_lines[0], "ARP DONE ", {"checksum"})

    return RuntimeProfileCapture(
        schema=boot["schema"],
        artifact=boot["artifact"],
        checkpoint_sha256=boot["checkpoint"],
        kernel=boot["kernel"],
        neighbors=_positive_int(boot["neighbors"], "neighbors"),
        warmup_steps=_positive_int(boot["warmup"], "warmup"),
        scored_steps=scored_steps,
        profile_hz=_positive_int(boot["profile_hz"], "profile_hz"),
        workspace_bytes=_nonnegative_int(boot["workspace"], "workspace"),
        kernel_scratch_bytes=_nonnegative_int(boot["kernel_scratch"], "kernel_scratch"),
        message_batch=_positive_int(boot["batch"], "batch"),
        output_tile=_positive_int(boot["tile"], "tile"),
        cycles=tuple(value for value in cycles if value is not None),
        checksum=done["checksum"],
        message_operator=boot.get("operator", "two_layer_relu_mean_max"),
    )


def _cycle_summary(cycles: Sequence[int]) -> dict[str, Any]:
    if not cycles or any(value <= 0 for value in cycles):
        raise ValueError("cycle summaries require positive observations")
    ordered = sorted(cycles)
    p95 = ordered[math.ceil(0.95 * len(ordered)) - 1]
    return {
        "count": len(ordered),
        "min_cycles": ordered[0],
        "mean_cycles": statistics.fmean(ordered),
        "median_cycles": statistics.median(ordered),
        "p95_cycles_nearest_rank": p95,
        "max_cycles": ordered[-1],
    }


def summarize_runtime_artifact(
    captures: Mapping[str, Sequence[RuntimeProfileCapture]],
    resources: Mapping[str, Mapping[str, int]],
) -> dict[str, Any]:
    expected_counts = {
        "scalar": 1,
        "direct": 1,
        "cmsis_batch1": 2,
        "cmsis_batch2": 2,
    }
    expected_kernels = {
        "scalar": ("scalar_q7", 1),
        "direct": ("direct_smlad_q7", 1),
        "cmsis_batch1": ("cmsis_s8_s32_tile", 1),
        "cmsis_batch2": ("cmsis_s8_s32_tile", 2),
    }
    if captures.keys() != expected_counts.keys() or resources.keys() != expected_counts.keys():
        raise ValueError("runtime artifact arms do not match the frozen four-arm matrix")

    flattened: list[RuntimeProfileCapture] = []
    arm_rows: dict[str, Any] = {}
    for arm, expected_count in expected_counts.items():
        rows = tuple(captures[arm])
        if len(rows) != expected_count:
            raise ValueError(f"{arm} requires exactly {expected_count} boot capture(s)")
        kernel, batch = expected_kernels[arm]
        if any(row.kernel != kernel or row.message_batch != batch for row in rows):
            raise ValueError(f"{arm} capture metadata disagrees with its frozen kernel")
        pooled = tuple(value for row in rows for value in row.cycles)
        boot_medians = [float(row.summary()["median_cycles"]) for row in rows]
        arm_rows[arm] = {
            "boot_count": len(rows),
            "pooled_cycles": _cycle_summary(pooled),
            "boot_median_cycles": boot_medians,
            "boot_median_max_over_min": max(boot_medians) / min(boot_medians),
        }
        flattened.extend(rows)

    identity = {
        (
            row.schema,
            row.artifact,
            row.checkpoint_sha256,
            row.message_operator,
            row.neighbors,
            row.warmup_steps,
            row.scored_steps,
            row.profile_hz,
        )
        for row in flattened
    }
    if len(identity) != 1:
        raise ValueError("runtime captures do not describe one matched artifact contract")
    (
        schema,
        artifact,
        checkpoint,
        message_operator,
        neighbors,
        warmup,
        steps,
        profile_hz,
    ) = next(iter(identity))
    resource_rows: dict[str, dict[str, int]] = {}
    for arm, row in resources.items():
        if row.keys() != {"flash_bytes", "static_ram_bytes"}:
            raise ValueError(f"{arm} resource row has unexpected keys")
        parsed = {key: int(value) for key, value in row.items()}
        if any(value <= 0 for value in parsed.values()):
            raise ValueError(f"{arm} resource values must be positive")
        resource_rows[arm] = parsed

    reference = arm_rows["cmsis_batch1"]["pooled_cycles"]
    target = arm_rows["cmsis_batch2"]["pooled_cycles"]
    median_ratio = target["median_cycles"] / reference["median_cycles"]
    p95_ratio = (
        target["p95_cycles_nearest_rank"]
        / reference["p95_cycles_nearest_rank"]
    )
    flash_delta = (
        resource_rows["cmsis_batch2"]["flash_bytes"]
        - resource_rows["cmsis_batch1"]["flash_bytes"]
    )
    ram_delta = (
        resource_rows["cmsis_batch2"]["static_ram_bytes"]
        - resource_rows["cmsis_batch1"]["static_ram_bytes"]
    )
    exact_output = len({row.checksum for row in flattened}) == 1
    stable_boots = all(
        arm_rows[arm]["boot_median_max_over_min"] <= 1.02
        for arm in ("cmsis_batch1", "cmsis_batch2")
    )
    worst_step_us = max(row.summary()["max_cycles"] for row in flattened) * 1_000_000 / profile_hz
    gates = {
        "exact_output_across_all_arms": exact_output,
        "cmsis_batch2_median_at_least_5_percent_faster": median_ratio <= 0.95,
        "cmsis_batch2_p95_at_least_5_percent_faster": p95_ratio <= 0.95,
        "paired_boot_medians_within_2_percent": stable_boots,
        "static_ram_delta_at_most_1024_bytes": ram_delta <= 1024,
        "flash_delta_at_most_5120_bytes": flash_delta <= 5120,
        "every_profiled_step_under_20_ms": worst_step_us < 20_000,
    }
    return {
        "schema": schema,
        "artifact": artifact,
        "checkpoint_sha256": checkpoint,
        "message_operator": message_operator,
        "neighbors": neighbors,
        "warmup_steps": warmup,
        "scored_steps_per_boot": steps,
        "profile_hz": profile_hz,
        "arms": arm_rows,
        "resources": resource_rows,
        "batch2_over_batch1": {
            "median_cycle_ratio": median_ratio,
            "median_reduction_fraction": 1.0 - median_ratio,
            "p95_cycle_ratio": p95_ratio,
            "p95_reduction_fraction": 1.0 - p95_ratio,
            "flash_delta_bytes": flash_delta,
            "static_ram_delta_bytes": ram_delta,
        },
        "worst_profiled_step_us": worst_step_us,
        "checksums": sorted({row.checksum for row in flattened}),
        "gates": gates,
        "primary_gate_passed": all(gates.values()),
    }


__all__ = [
    "RuntimeProfileCapture",
    "parse_runtime_profile_capture",
    "summarize_runtime_artifact",
]
