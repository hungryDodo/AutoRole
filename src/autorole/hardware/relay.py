from __future__ import annotations

from dataclasses import dataclass
import heapq
import json
import random
import re
import time
from typing import Iterable

import serial

from autorole.graph.topology import Topology
from autorole.hardware.inventory import BoardRecord


_TX_RE = re.compile(r"^AR1 TX node=(\d+) seq=(\d+) payload=([-0-9,]+)$")
_RX_OK_RE = re.compile(r"^AR1 RX_OK node=(\d+) src=(\d+) seq=(\d+) neighbors=(\d+)$")
_STEP_RE = re.compile(r"^AR1 STEP node=(\d+) seq=(\d+) neighbors=(\d+) cycles=(\d+)")
_CLEAR_OK_RE = re.compile(r"^AR1 CLEAR_OK node=(\d+)$")


@dataclass(frozen=True)
class RelayPacket:
    sender: int
    sequence: int
    payload: tuple[int, ...]


def parse_tx_line(line: str) -> RelayPacket | None:
    match = _TX_RE.match(line.strip())
    if not match:
        return None
    payload = tuple(int(value) for value in match.group(3).split(","))
    if any(value < -128 or value > 127 for value in payload):
        raise ValueError("AR1 payload value outside int8 range")
    return RelayPacket(int(match.group(1)), int(match.group(2)), payload)


def encode_rx(packet: RelayPacket) -> bytes:
    payload = ",".join(str(value) for value in packet.payload)
    return f"AR1 RX src={packet.sender} seq={packet.sequence} payload={payload}\n".encode("ascii")


def route_table(topology: Topology) -> dict[int, tuple[int, ...]]:
    routes: dict[int, list[int]] = {node: [] for node in range(topology.num_nodes)}
    for receiver in range(topology.num_nodes):
        for sender_raw in topology.neighbors[receiver]:
            sender = int(sender_raw)
            if sender >= 0:
                routes.setdefault(sender, []).append(receiver)
    return {sender: tuple(sorted(receivers)) for sender, receivers in routes.items()}


class SerialRelay:
    def __init__(
        self,
        boards: Iterable[BoardRecord],
        topology: Topology,
        *,
        baudrate: int = 115200,
        drop_probability: float = 0.0,
        delay_ms: int = 0,
        seed: int = 0,
    ):
        self.boards = {board.node_id: board for board in boards}
        self.routes = route_table(topology)
        self.baudrate = int(baudrate)
        self.drop_probability = float(drop_probability)
        self.delay_ms = int(delay_ms)
        if not 0 <= self.drop_probability <= 1:
            raise ValueError("drop_probability must be in [0, 1]")
        if self.delay_ms < 0:
            raise ValueError("delay_ms must be non-negative")
        self.rng = random.Random(seed)

    @staticmethod
    def _clear_mailboxes(ports, timeout_s: float = 1.0) -> list[int]:
        for port in ports.values():
            port.write(b"AR1 CLEAR\n")
        acknowledged: set[int] = set()
        buffers = {node: bytearray() for node in ports}
        deadline = time.monotonic() + timeout_s
        next_retry = time.monotonic() + 0.2
        while time.monotonic() < deadline and len(acknowledged) < len(ports):
            for node, port in ports.items():
                buffers[node].extend(port.readline())
                while b"\n" in buffers[node]:
                    raw, _, remainder = buffers[node].partition(b"\n")
                    buffers[node] = bytearray(remainder)
                    line = raw.decode("utf-8", errors="replace").strip()
                    match = _CLEAR_OK_RE.match(line)
                    if match is not None and int(match.group(1)) == node:
                        acknowledged.add(node)
            if time.monotonic() >= next_retry:
                for node in set(ports) - acknowledged:
                    ports[node].write(b"AR1 CLEAR\n")
                next_retry = time.monotonic() + 0.2
        for port in ports.values():
            port.reset_input_buffer()
        return sorted(acknowledged)

    def run(
        self,
        duration_s: float,
        log_sink=print,
        *,
        disconnect_node: int | None = None,
        recover_after_s: float | None = None,
    ) -> dict:
        ports = {
            node: serial.Serial(board.serial_port, self.baudrate, timeout=0.01)
            for node, board in self.boards.items()
        }
        for port in ports.values():
            port.reset_input_buffer()
        mailbox_clear_nodes = self._clear_mailboxes(ports)
        pending: list[tuple[float, int, bytes]] = []
        start = time.monotonic()
        deadline = start + float(duration_s)
        base_routes = self.routes
        recovered = disconnect_node is None
        if disconnect_node is not None:
            self.routes = {
                sender: tuple(receiver for receiver in receivers if receiver != disconnect_node)
                if sender != disconnect_node else ()
                for sender, receivers in base_routes.items()
            }
            log_sink(json.dumps({"event": "relay_disconnect", "node": disconnect_node}))
        stats = {
            "lines": 0,
            "tx_packets": 0,
            "scheduled_deliveries": 0,
            "delivered_packets": 0,
            "dropped_packets": 0,
            "rx_acks": 0,
            "tx_nodes": set(),
            "step_nodes": set(),
            "mailbox_clear_nodes": mailbox_clear_nodes,
            "max_neighbors": {},
            "disconnect_events": 1 if disconnect_node is not None else 0,
            "recovery_events": 0,
        }
        try:
            while time.monotonic() < deadline:
                now = time.monotonic()
                if (
                    not recovered
                    and recover_after_s is not None
                    and now - start >= recover_after_s
                ):
                    self.routes = base_routes
                    recovered = True
                    stats["recovery_events"] += 1
                    log_sink(json.dumps({"event": "relay_recover", "node": disconnect_node}))
                while pending and pending[0][0] <= now:
                    _, receiver, payload = heapq.heappop(pending)
                    if receiver in ports:
                        ports[receiver].write(payload)
                        stats["delivered_packets"] += 1
                for node, port in ports.items():
                    raw = port.readline()
                    if not raw:
                        continue
                    line = raw.decode("utf-8", errors="replace").strip()
                    log_sink(json.dumps({"time": time.time(), "port_node": node, "line": line}))
                    stats["lines"] += 1
                    rx_ok = _RX_OK_RE.match(line)
                    if rx_ok is not None:
                        stats["rx_acks"] += 1
                        receiver = int(rx_ok.group(1))
                        neighbors = int(rx_ok.group(4))
                        stats["max_neighbors"][receiver] = max(
                            neighbors, stats["max_neighbors"].get(receiver, 0)
                        )
                    step = _STEP_RE.match(line)
                    if step is not None:
                        node_id = int(step.group(1))
                        neighbors = int(step.group(3))
                        stats["step_nodes"].add(node_id)
                        stats["max_neighbors"][node_id] = max(
                            neighbors, stats["max_neighbors"].get(node_id, 0)
                        )
                    packet = parse_tx_line(line)
                    if packet is None:
                        continue
                    stats["tx_packets"] += 1
                    stats["tx_nodes"].add(packet.sender)
                    for receiver in self.routes.get(packet.sender, ()):
                        if self.rng.random() < self.drop_probability:
                            log_sink(json.dumps({"event": "relay_drop", "src": packet.sender, "dst": receiver, "seq": packet.sequence}))
                            stats["dropped_packets"] += 1
                            continue
                        due = time.monotonic() + self.delay_ms / 1000.0
                        heapq.heappush(pending, (due, receiver, encode_rx(packet)))
                        stats["scheduled_deliveries"] += 1
        finally:
            self.routes = base_routes
            for port in ports.values():
                port.close()
        stats["tx_nodes"] = sorted(stats["tx_nodes"])
        stats["step_nodes"] = sorted(stats["step_nodes"])
        stats["max_neighbors"] = {
            str(node): count for node, count in sorted(stats["max_neighbors"].items())
        }
        log_sink(json.dumps({"event": "relay_summary", **stats}, sort_keys=True))
        return stats


__all__ = ["RelayPacket", "SerialRelay", "encode_rx", "parse_tx_line", "route_table"]
