from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Mapping

import serial

from autorole.hardware.boot_contract import validate_boot_quantization


_BOOT_PREFIX = "AR1 BOOT "
_STEP_RE = re.compile(r"^AR1 STEP node=(\d+) seq=(\d+) neighbors=(\d+) cycles=(\d+)\b")
_MEM_RE = re.compile(
    r"^AR1 MEM node=(\d+) stack_free=([0-9,]+) stack_size=([0-9,]+)$"
)
_CLEAR_RE = re.compile(r"^AR1 CLEAR_OK node=(\d+)$")
_ROLE_MODES = frozenset({"continuous", "legacy_discrete"})
_MAILBOX_SLOT_ORDER = "sender_id_ascending_compact_v1"
_MAILBOX_LINK_MODE = "firmware_constant_q7_127"
_ROLE_ACTION_CONTRACTS = frozenset(
    {"continuous_q7_role_decoder_v1", "legacy_q8_role_table_v1"}
)
_BOOT_FIELDS = frozenset(
    {
        "node", "quant", "task_scale_log2", "role_mode", "role_action_contract",
        "mailbox_schema", "mailbox_slot_order", "mailbox_link_mode",
        "message_dim", "max_neighbors", "meta_dim", "cycle_hz", "profile_hz",
        "base_ms", "inference_stride", "state_depth", "identify_leds",
        "identify_pattern", "identify_period_ms", "identify_on_ms", "kernel",
        "kernel_scratch", "activation_workspace", "inference_scratch", "cmsis_nn",
        "cmsis_tile", "cmsis_message_batch",
    }
)


@dataclass(frozen=True)
class MailboxPhaseConfig:
    node_id: int
    min_steps: int = 16
    min_mem: int = 2
    deadline_ms: float = 20.0
    minimum_stack_free_bytes: int = 256
    expected_stride: int = 4
    expected_kernel: str = "cmsis_s8_s32_tile"
    expected_cmsis_tile: int = 16
    expected_cmsis_message_batch: int = 2
    expected_role_mode: str = "continuous"
    expected_quantization_contract: str = "continuous_q7_v2"
    expected_task_output_scale_log2: int = 0
    expected_role_action_contract: str = "continuous_q7_role_decoder_v1"
    expected_mailbox_schema: int = 1
    expected_mailbox_slot_order: str = _MAILBOX_SLOT_ORDER
    expected_mailbox_link_mode: str = _MAILBOX_LINK_MODE
    message_dim: int = 12
    max_neighbors: int = 6
    meta_dim: int = 4
    phase_timeout_s: float = 360.0
    boot_timeout_s: float = 30.0
    clear_timeout_s: float = 3.0
    refresh_delay_s: float = 0.025

    def validate(self) -> None:
        if self.node_id < 0:
            raise ValueError("node_id must be non-negative")
        if self.min_steps <= 0 or self.min_mem <= 0:
            raise ValueError("sample minimums must be positive")
        if self.deadline_ms <= 0 or self.minimum_stack_free_bytes < 0:
            raise ValueError("deadline and stack threshold must be valid")
        if (
            self.message_dim <= 0
            or self.max_neighbors <= 0
            or self.meta_dim < 4
            or self.expected_mailbox_schema <= 0
            or self.phase_timeout_s <= 0
        ):
            raise ValueError("message dimension and phase timeout must be positive")
        if self.boot_timeout_s <= 0 or self.clear_timeout_s <= 0:
            raise ValueError("BOOT and CLEAR timeouts must be positive")
        if self.refresh_delay_s < 0:
            raise ValueError("refresh delay must be non-negative")
        if self.expected_role_mode not in _ROLE_MODES:
            raise ValueError("expected_role_mode must be canonical")
        validate_boot_quantization(
            self.expected_quantization_contract,
            self.expected_role_mode,
            self.expected_task_output_scale_log2,
        )
        if self.expected_role_action_contract not in _ROLE_ACTION_CONTRACTS:
            raise ValueError("expected_role_action_contract must be canonical")
        if self.expected_mailbox_slot_order != _MAILBOX_SLOT_ORDER:
            raise ValueError("expected_mailbox_slot_order must be canonical")
        if self.expected_mailbox_link_mode != _MAILBOX_LINK_MODE:
            raise ValueError("expected_mailbox_link_mode must be deployable")


def _fields(line: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for token in line.split()[2:]:
        if "=" not in token:
            raise ValueError("AR1 BOOT contains a malformed field")
        key, value = token.split("=", 1)
        if key not in _BOOT_FIELDS or not value or key in fields:
            raise ValueError("AR1 BOOT contains an unknown, empty, or duplicate field")
        fields[key] = value
    return fields


def parse_boot_contract(line: str) -> dict[str, int | str]:
    if not line.startswith(_BOOT_PREFIX):
        raise ValueError("expected AR1 BOOT")
    fields = _fields(line)
    if "role_mode" not in fields:
        raise ValueError("AR1 BOOT lacks required role_mode")
    if "quant" not in fields:
        raise ValueError("AR1 BOOT lacks required quantization contract")
    if "task_scale_log2" not in fields:
        raise ValueError("AR1 BOOT lacks required task output scale")
    numeric = (
        "node",
        "task_scale_log2",
        "profile_hz",
        "inference_stride",
        "cmsis_nn",
        "cmsis_tile",
        "cmsis_message_batch",
        "mailbox_schema",
        "message_dim",
        "max_neighbors",
        "meta_dim",
    )
    try:
        contract: dict[str, int | str] = {name: int(fields[name]) for name in numeric}
        contract["kernel"] = fields["kernel"]
        contract["role_mode"] = fields["role_mode"]
        contract["quant"] = fields["quant"]
        contract["role_action_contract"] = fields["role_action_contract"]
        contract["mailbox_slot_order"] = fields["mailbox_slot_order"]
        contract["mailbox_link_mode"] = fields["mailbox_link_mode"]
    except (KeyError, ValueError) as exc:
        raise ValueError("AR1 BOOT lacks the required runtime contract") from exc
    if contract["role_mode"] not in _ROLE_MODES:
        raise ValueError("AR1 BOOT role_mode is not canonical")
    validate_boot_quantization(
        contract["quant"], contract["role_mode"], contract["task_scale_log2"]
    )
    if contract["role_action_contract"] not in _ROLE_ACTION_CONTRACTS:
        raise ValueError("AR1 BOOT role action contract is not canonical")
    expected_action = (
        "continuous_q7_role_decoder_v1"
        if contract["role_mode"] == "continuous"
        else "legacy_q8_role_table_v1"
    )
    if contract["role_action_contract"] != expected_action:
        raise ValueError("AR1 BOOT role mode and action contract disagree")
    if contract["mailbox_slot_order"] != _MAILBOX_SLOT_ORDER:
        raise ValueError("AR1 BOOT mailbox slot order is not canonical")
    if contract["mailbox_link_mode"] != _MAILBOX_LINK_MODE:
        raise ValueError("AR1 BOOT mailbox link mode is not deployable")
    return contract


def _percentile(values: list[int], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return float(ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower))


class MailboxPhaseProfiler:
    def __init__(
        self,
        port,
        config: MailboxPhaseConfig,
        *,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        wall_time: Callable[[], float] = time.time,
    ):
        config.validate()
        self.port = port
        self.config = config
        self.sleep = sleep
        self.monotonic = monotonic
        self.wall_time = wall_time
        self._sequences = [0, 0, 0, 0]

    def _write_record(self, stream, phase: str, line: str) -> None:
        stream.write(
            json.dumps(
                {
                    "time": self.wall_time(),
                    "port_node": self.config.node_id,
                    "phase": phase,
                    "line": line,
                },
                sort_keys=True,
            )
            + "\n"
        )
        stream.flush()

    def _readline(self, stream, phase: str) -> str | None:
        raw = self.port.readline()
        if not raw:
            return None
        line = raw.decode("utf-8", errors="replace").strip()
        self._write_record(stream, phase, line)
        return line

    def _check_boot(self, contract: Mapping[str, int | str]) -> None:
        expected = {
            "node": self.config.node_id,
            "inference_stride": self.config.expected_stride,
            "kernel": self.config.expected_kernel,
            "cmsis_nn": 1,
            "cmsis_tile": self.config.expected_cmsis_tile,
            "cmsis_message_batch": self.config.expected_cmsis_message_batch,
            "role_mode": self.config.expected_role_mode,
            "quant": self.config.expected_quantization_contract,
            "task_scale_log2": self.config.expected_task_output_scale_log2,
            "role_action_contract": self.config.expected_role_action_contract,
            "mailbox_schema": self.config.expected_mailbox_schema,
            "mailbox_slot_order": self.config.expected_mailbox_slot_order,
            "mailbox_link_mode": self.config.expected_mailbox_link_mode,
            "message_dim": self.config.message_dim,
            "max_neighbors": self.config.max_neighbors,
            "meta_dim": self.config.meta_dim,
        }
        for key, value in expected.items():
            if contract.get(key) != value:
                raise ValueError(
                    f"AR1 BOOT {key}={contract.get(key)!r}, expected {value!r}"
                )
        if int(contract["profile_hz"]) <= 0:
            raise ValueError("AR1 BOOT profile_hz must be positive")

    def _wait_for_boot(self, stream) -> dict[str, int | str]:
        deadline = self.monotonic() + self.config.boot_timeout_s
        self._discarded_preboot_lines = 0
        while self.monotonic() < deadline:
            raw = self.port.readline()
            if not raw:
                continue
            line = raw.decode("utf-8", errors="replace").strip()
            if line.startswith(_BOOT_PREFIX):
                self._write_record(stream, "boot", line)
                contract = parse_boot_contract(line)
                self._check_boot(contract)
                return contract
            self._discarded_preboot_lines += 1
        raise TimeoutError("timed out waiting for the expected AR1 BOOT")

    def _clear(self, stream, phase: str) -> None:
        self.port.write(b"AR1 CLEAR\n")
        deadline = self.monotonic() + self.config.clear_timeout_s
        while self.monotonic() < deadline:
            line = self._readline(stream, phase)
            if line is None:
                continue
            if line.startswith(_BOOT_PREFIX):
                raise ValueError("second AR1 BOOT invalidates the same-boot profile")
            match = _CLEAR_RE.match(line)
            if match is not None and int(match.group(1)) == self.config.node_id:
                return
        raise TimeoutError(f"timed out waiting for AR1 CLEAR_OK during {phase}")

    def _refresh_neighbors(self) -> None:
        payload = ",".join("0" for _ in range(self.config.message_dim))
        for source in range(4):
            self._sequences[source] += 1
            command = (
                f"AR1 RX src={source} seq={self._sequences[source]} payload={payload}\n"
            )
            self.port.write(command.encode("ascii"))
            self.sleep(self.config.refresh_delay_s)

    def _collect_phase(self, stream, name: str, neighbors: int) -> dict[str, Any]:
        cycles: list[int] = []
        stack_minima: list[int] = []
        mem_count = 0
        deadline = self.monotonic() + self.config.phase_timeout_s
        while self.monotonic() < deadline:
            line = self._readline(stream, name)
            if line is None:
                continue
            if line.startswith(_BOOT_PREFIX):
                raise ValueError("second AR1 BOOT invalidates the same-boot profile")
            step = _STEP_RE.match(line)
            if step is not None and int(step.group(1)) == self.config.node_id:
                observed_neighbors = int(step.group(3))
                if name == "empty" and observed_neighbors != 0:
                    raise ValueError("empty phase observed a non-empty mailbox")
                if observed_neighbors == neighbors:
                    cycles.append(int(step.group(4)))
                if name == "full":
                    self._refresh_neighbors()
            mem = _MEM_RE.match(line)
            if mem is not None and int(mem.group(1)) == self.config.node_id:
                free = [int(value) for value in mem.group(2).split(",")]
                sizes = [int(value) for value in mem.group(3).split(",")]
                if not free or len(free) != len(sizes):
                    raise ValueError("AR1 MEM has inconsistent stack vectors")
                stack_minima.append(min(free))
                mem_count += 1
            if len(cycles) >= self.config.min_steps and mem_count >= self.config.min_mem:
                break
        else:
            raise TimeoutError(
                f"{name} phase timed out with {len(cycles)} STEP and {mem_count} MEM rows"
            )

        profile_hz = int(self._boot_contract["profile_hz"])
        p95_cycles = _percentile(cycles, 0.95)
        p95_ms = p95_cycles * 1000.0 / profile_hz
        minimum_stack = min(stack_minima)
        return {
            "neighbors": neighbors,
            "step_count": len(cycles),
            "mem_count": mem_count,
            "cycles": {
                "min": min(cycles),
                "p50": _percentile(cycles, 0.50),
                "p95": p95_cycles,
                "max": max(cycles),
            },
            "p50_latency_ms": _percentile(cycles, 0.50) * 1000.0 / profile_hz,
            "p95_latency_ms": p95_ms,
            "max_latency_ms": max(cycles) * 1000.0 / profile_hz,
            "minimum_stack_free_bytes": minimum_stack,
            "passed": (
                p95_ms < self.config.deadline_ms
                and minimum_stack >= self.config.minimum_stack_free_bytes
            ),
        }

    def run(self, output: str | Path) -> dict[str, Any]:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        reset_input = getattr(self.port, "reset_input_buffer", None)
        if reset_input is not None:
            reset_input()
        with path.open("x", encoding="utf-8") as stream:
            self._boot_contract = self._wait_for_boot(stream)
            self._clear(stream, "empty_setup")
            empty = self._collect_phase(stream, "empty", 0)
            self._clear(stream, "full_setup")
            self._refresh_neighbors()
            full = self._collect_phase(stream, "full", 4)
            result = {
                "schema": "autorole.mailbox_phase_profile.v1",
                "same_boot": True,
                "discarded_preboot_lines": self._discarded_preboot_lines,
                "boot_contract": self._boot_contract,
                "contract": {
                    "min_steps": self.config.min_steps,
                    "min_mem": self.config.min_mem,
                    "deadline_ms_strictly_less_than": self.config.deadline_ms,
                    "minimum_stack_free_bytes": self.config.minimum_stack_free_bytes,
                    "neighbor_phases": [0, 4],
                },
                "phases": {"empty": empty, "full": full},
                "passed": empty["passed"] and full["passed"],
            }
            stream.write(
                json.dumps({"event": "mailbox_phase_summary", **result}, sort_keys=True)
                + "\n"
            )
            stream.flush()
        return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Profile one nRF52840 image with empty and exact-four-neighbor mailboxes"
    )
    parser.add_argument("--port", required=True)
    parser.add_argument("--node-id", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baudrate", type=int, default=115200)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    config = MailboxPhaseConfig(node_id=args.node_id)
    config.validate()
    if args.dry_run:
        print(
            json.dumps(
                {"port": args.port, "output": str(args.output), "config": config.__dict__},
                sort_keys=True,
            )
        )
        return
    with serial.Serial(args.port, args.baudrate, timeout=0.05) as port:
        result = MailboxPhaseProfiler(port, config).run(args.output)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()


__all__ = ["MailboxPhaseConfig", "MailboxPhaseProfiler", "parse_boot_contract"]
