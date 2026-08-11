from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from autorole.hardware.boot_contract import validate_boot_quantization


_STACK_NAMES = ("sensor", "inference", "radio", "scheduler", "main")
_TELEMETRY_KINDS = {"BOOT", "STEP", "TX", "RX_OK", "MEM"}
_ROLE_MODES = frozenset({"continuous", "legacy_discrete"})
_MAILBOX_SLOT_ORDER = "sender_id_ascending_compact_v1"
_MAILBOX_LINK_MODE = "firmware_constant_q7_127"
_ROLE_ACTION_CONTRACTS = frozenset(
    {"continuous_q7_role_decoder_v1", "legacy_q8_role_table_v1"}
)
_TELEMETRY_FIELDS = {
    "BOOT": frozenset(
        {
            "node", "quant", "task_scale_log2", "role_mode", "role_action_contract",
            "mailbox_schema", "mailbox_slot_order", "mailbox_link_mode",
            "message_dim", "max_neighbors", "meta_dim", "cycle_hz", "profile_hz",
            "base_ms", "inference_stride", "state_depth", "identify_leds",
            "identify_pattern", "identify_period_ms", "identify_on_ms", "kernel",
            "kernel_scratch", "activation_workspace", "inference_scratch", "cmsis_nn",
            "cmsis_tile", "cmsis_message_batch",
        }
    ),
    "STEP": frozenset(
        {"node", "seq", "neighbors", "cycles", "role_legacy", "latent", "action", "head_active", "task0"}
    ),
    "TX": frozenset({"node", "seq", "payload"}),
    "RX_OK": frozenset({"node", "src", "seq", "neighbors"}),
    "MEM": frozenset({"node", "stack_free", "stack_size"}),
}


def _percentile(values: list[int], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return float(ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower))


def _stats(values: list[int]) -> dict[str, int | float | None]:
    if not values:
        return {"count": 0, "min": None, "mean": None, "p50": None, "p95": None, "max": None}
    return {
        "count": len(values),
        "min": min(values),
        "mean": sum(values) / len(values),
        "p50": _percentile(values, 0.50),
        "p95": _percentile(values, 0.95),
        "max": max(values),
    }


def _stack_names(count: int) -> tuple[str, ...]:
    return tuple(
        _STACK_NAMES[index] if index < len(_STACK_NAMES) else f"stack_{index}"
        for index in range(count)
    )


@dataclass
class _NodeProfile:
    boot_count: int = 0
    tx_count: int = 0
    rx_count: int = 0
    cycles: list[int] = field(default_factory=list)
    neighbors: list[int] = field(default_factory=list)
    stack_free_min: list[int] | None = None
    stack_sizes: tuple[int, ...] | None = None
    mem_count: int = 0
    boot_contract: dict[str, int | str] | None = None
    last_step_sequence: int | None = None

    def add_boot(self, fields: Mapping[str, str]) -> None:
        numeric = (
            "cycle_hz",
            "profile_hz",
            "base_ms",
            "inference_stride",
            "kernel_scratch",
            "activation_workspace",
            "cmsis_tile",
            "cmsis_message_batch",
            "mailbox_schema",
            "message_dim",
            "max_neighbors",
            "meta_dim",
            "task_scale_log2",
        )
        contract: dict[str, int | str] = {}
        for name in numeric:
            if name in fields:
                contract[name] = _integer(fields, name, "BOOT")
        for name in ("mailbox_schema", "message_dim", "max_neighbors", "meta_dim"):
            if name not in contract or contract[name] <= 0:
                raise ValueError(f"AR1 BOOT requires positive {name}")
        if "kernel" in fields:
            contract["kernel"] = fields["kernel"]
        role_mode = fields.get("role_mode")
        if role_mode not in _ROLE_MODES:
            raise ValueError("AR1 BOOT role_mode is missing or noncanonical")
        contract["role_mode"] = role_mode
        quant = fields.get("quant")
        contract["quant"], contract["task_scale_log2"] = validate_boot_quantization(
            quant, role_mode, contract.get("task_scale_log2")
        )
        for name, expected in (
            ("role_action_contract", _ROLE_ACTION_CONTRACTS),
            ("mailbox_slot_order", {_MAILBOX_SLOT_ORDER}),
            ("mailbox_link_mode", {_MAILBOX_LINK_MODE}),
        ):
            value = fields.get(name)
            if value not in expected:
                raise ValueError(f"AR1 BOOT {name} is missing or noncanonical")
            contract[name] = value
        expected_action = (
            "continuous_q7_role_decoder_v1"
            if role_mode == "continuous"
            else "legacy_q8_role_table_v1"
        )
        if contract["role_action_contract"] != expected_action:
            raise ValueError("AR1 BOOT role mode and action contract disagree")
        if self.boot_contract is not None and contract != self.boot_contract:
            raise ValueError("AR1 BOOT contract changed within one node profile")
        self.boot_contract = contract
        self.boot_count += 1
        self.last_step_sequence = None

    def add_step(self, fields: Mapping[str, str]) -> None:
        sequence = _integer(fields, "seq", "STEP")
        if sequence > 0xffff:
            raise ValueError("AR1 STEP seq exceeds uint16 wire domain")
        if self.last_step_sequence is not None:
            delta = (sequence - self.last_step_sequence) & 0xffff
            if delta == 0 or delta >= 0x8000:
                raise ValueError("AR1 STEP sequence is stale or out of order")
        self.last_step_sequence = sequence
        self.cycles.append(_integer(fields, "cycles", "STEP"))
        self.neighbors.append(_integer(fields, "neighbors", "STEP"))

    def add_mem(self, free: tuple[int, ...], sizes: tuple[int, ...]) -> None:
        if not free or len(free) != len(sizes):
            raise ValueError("AR1 MEM stack_free and stack_size must have equal non-zero lengths")
        if any(value < 0 for value in (*free, *sizes)):
            raise ValueError("AR1 MEM stack values must be non-negative")
        if self.stack_sizes is not None and sizes != self.stack_sizes:
            raise ValueError("AR1 MEM stack_size changed within one node profile")
        self.stack_sizes = sizes
        if self.stack_free_min is None:
            self.stack_free_min = list(free)
        else:
            self.stack_free_min = [min(old, new) for old, new in zip(self.stack_free_min, free)]
        self.mem_count += 1

    def as_dict(self) -> dict[str, Any]:
        neighbor_stats = _stats(self.neighbors)
        neighbor_stats["histogram"] = {
            str(value): self.neighbors.count(value) for value in sorted(set(self.neighbors))
        }
        names = _stack_names(len(self.stack_free_min or ()))
        stack_free = dict(zip(names, self.stack_free_min or ()))
        stack_sizes = dict(zip(names, self.stack_sizes or ()))
        return {
            "boot_count": self.boot_count,
            "boot_contract": self.boot_contract,
            "tx_count": self.tx_count,
            "rx_count": self.rx_count,
            "step": {
                "count": len(self.cycles),
                "cycles": _stats(self.cycles),
                "neighbors": neighbor_stats,
            },
            "mem": {
                "sample_count": self.mem_count,
                "minimum_stack_free_bytes": min(self.stack_free_min) if self.stack_free_min else None,
                "minimum_stack_free_by_thread": stack_free,
                "stack_size_by_thread": stack_sizes,
            },
        }


def _telemetry_fields(line: str) -> tuple[str, dict[str, str]] | None:
    parts = line.strip().split()
    if len(parts) < 2 or parts[0] != "AR1" or parts[1] not in _TELEMETRY_KINDS:
        return None
    kind = parts[1]
    fields = {}
    for token in parts[2:]:
        if "=" not in token:
            raise ValueError(f"AR1 {kind} contains a malformed field")
        key, value = token.split("=", 1)
        if key not in _TELEMETRY_FIELDS[kind] or not value or key in fields:
            raise ValueError(f"AR1 {kind} contains an unknown, empty, or duplicate field")
        fields[key] = value
    return kind, fields


def _integer(fields: Mapping[str, str], key: str, kind: str) -> int:
    try:
        value = int(fields[key])
    except (KeyError, ValueError) as exc:
        raise ValueError(f"AR1 {kind} requires integer {key}") from exc
    if value < 0:
        raise ValueError(f"AR1 {kind} {key} must be non-negative")
    return value


def _csv_integers(fields: Mapping[str, str], key: str, kind: str) -> tuple[int, ...]:
    try:
        return tuple(int(value) for value in fields[key].split(","))
    except (KeyError, ValueError) as exc:
        raise ValueError(f"AR1 {kind} requires comma-separated integer {key}") from exc


def summarize_profile_records(
    records: Iterable[Mapping[str, Any]], *, source: str | None = None
) -> dict[str, Any]:
    nodes: dict[int, _NodeProfile] = {}
    record_count = line_count = telemetry_count = unparsed_count = 0
    relay_summaries: list[dict[str, Any]] = []

    for record in records:
        record_count += 1
        if record.get("event") == "relay_summary":
            relay_summaries.append(dict(record))
        line = record.get("line")
        if line is None:
            continue
        if not isinstance(line, str):
            raise ValueError("board-farm record line must be a string when present")
        line_count += 1
        parsed = _telemetry_fields(line)
        if parsed is None:
            unparsed_count += 1
            continue
        kind, fields = parsed
        node_id = _integer(fields, "node", kind)
        node = nodes.setdefault(node_id, _NodeProfile())
        telemetry_count += 1
        if kind == "BOOT":
            node.add_boot(fields)
        elif kind == "STEP":
            node.add_step(fields)
        elif kind == "TX":
            node.tx_count += 1
        elif kind == "RX_OK":
            node.rx_count += 1
        elif kind == "MEM":
            node.add_mem(
                _csv_integers(fields, "stack_free", kind),
                _csv_integers(fields, "stack_size", kind),
            )

    coverage = {
        "observed_nodes": sorted(nodes),
        "boot_nodes": sorted(node for node, row in nodes.items() if row.boot_count),
        "step_nodes": sorted(node for node, row in nodes.items() if row.cycles),
        "tx_nodes": sorted(node for node, row in nodes.items() if row.tx_count),
        "rx_nodes": sorted(node for node, row in nodes.items() if row.rx_count),
        "mem_nodes": sorted(node for node, row in nodes.items() if row.mem_count),
    }
    return {
        "schema": "autorole.board_profile_summary",
        "schema_version": 1,
        "source": source,
        "record_count": record_count,
        "line_record_count": line_count,
        "telemetry_line_count": telemetry_count,
        "unparsed_line_count": unparsed_count,
        "coverage": coverage,
        "nodes": {str(node): nodes[node].as_dict() for node in sorted(nodes)},
        "relay_summary_count": len(relay_summaries),
        "relay_summary": relay_summaries[-1] if relay_summaries else None,
    }


def summarize_profile_jsonl(path: str | Path) -> dict[str, Any]:
    source = Path(path)

    def records() -> Iterable[Mapping[str, Any]]:
        with source.open(encoding="utf-8") as stream:
            for line_number, text in enumerate(stream, 1):
                if not text.strip():
                    continue
                try:
                    record = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{source.name}:{line_number}: invalid JSON") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"{source.name}:{line_number}: expected a JSON object")
                yield record

    return summarize_profile_records(records(), source=str(source))


__all__ = ["summarize_profile_jsonl", "summarize_profile_records"]
