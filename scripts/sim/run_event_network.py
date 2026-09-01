#!/usr/bin/env python3
"""Run the deterministic microsecond event-network acceptance smoke."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.graph.topology import named_topology
from autorole.sim.event_network import (
    BurstLossConfig,
    DetailedEventNetworkBackend,
    NetworkScenario,
    RadioProfile,
    TxRequest,
)
from autorole.sim.network_trace import trace_sha256, write_trace_jsonl


TOPOLOGIES = ("line", "star", "ring", "mesh", "random_connected")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=5)
    parser.add_argument("--topology", choices=TOPOLOGIES, default="ring")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--payload-bytes", type=int, default=8)
    parser.add_argument("--round-spacing-us", type=int, default=2_500)
    parser.add_argument("--deadline-window-us", type=int, default=20_000)
    parser.add_argument("--bitrate-bps", type=int, default=250_000)
    parser.add_argument("--frame-overhead-bytes", type=int, default=9)
    parser.add_argument("--ack-bytes", type=int, default=5)
    parser.add_argument("--propagation-delay-us", type=int, default=1)
    parser.add_argument("--ack-turnaround-us", type=int, default=192)
    parser.add_argument("--interframe-gap-us", type=int, default=0)
    parser.add_argument("--retry-backoff-us", type=int, default=320)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--good-drop-probability", type=float, default=0.02)
    parser.add_argument("--bad-drop-probability", type=float, default=0.60)
    parser.add_argument("--good-to-bad-probability", type=float, default=0.05)
    parser.add_argument("--bad-to-good-probability", type=float, default=0.50)
    parser.add_argument("--disconnect-node", type=int, default=2)
    parser.add_argument("--disconnect-at-us", type=int, default=2_000)
    parser.add_argument("--recover-at-us", type=int, default=4_000)
    parser.add_argument("--no-ack", action="store_true")
    parser.add_argument("--trace-jsonl", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _validate(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    positive = {
        "--nodes": args.nodes,
        "--rounds": args.rounds,
        "--payload-bytes": args.payload_bytes,
        "--round-spacing-us": args.round_spacing_us,
        "--bitrate-bps": args.bitrate_bps,
    }
    for label, value in positive.items():
        if value <= 0:
            parser.error(f"{label} must be positive")
    non_negative = {
        "--deadline-window-us": args.deadline_window_us,
        "--frame-overhead-bytes": args.frame_overhead_bytes,
        "--ack-bytes": args.ack_bytes,
        "--propagation-delay-us": args.propagation_delay_us,
        "--ack-turnaround-us": args.ack_turnaround_us,
        "--interframe-gap-us": args.interframe_gap_us,
        "--retry-backoff-us": args.retry_backoff_us,
        "--max-retries": args.max_retries,
        "--disconnect-at-us": args.disconnect_at_us,
        "--recover-at-us": args.recover_at_us,
    }
    for label, value in non_negative.items():
        if value < 0:
            parser.error(f"{label} must be non-negative")
    if args.nodes < 2:
        parser.error("--nodes must be at least two")
    if args.disconnect_node < -1 or args.disconnect_node >= args.nodes:
        parser.error("--disconnect-node must be -1 or identify an existing node")
    if args.disconnect_node >= 0 and args.recover_at_us < args.disconnect_at_us:
        parser.error("--recover-at-us must not precede --disconnect-at-us")
    probabilities = (
        args.good_drop_probability,
        args.bad_drop_probability,
        args.good_to_bad_probability,
        args.bad_to_good_probability,
    )
    if any(not 0.0 <= value <= 1.0 for value in probabilities):
        parser.error("all burst-loss probabilities must be in [0, 1]")


def _plan(args: argparse.Namespace) -> tuple[dict, NetworkScenario, RadioProfile, BurstLossConfig]:
    topology = named_topology(
        args.nodes,
        args.topology,
        max_neighbors=max(args.nodes - 1, 1),
        seed=args.seed,
    )
    scenario = NetworkScenario.from_topology(
        topology,
        seed=args.seed,
        run_id=f"event-smoke-{args.topology}-{args.seed}",
    )
    radio = RadioProfile(
        bitrate_bps=args.bitrate_bps,
        frame_overhead_bytes=args.frame_overhead_bytes,
        ack_bytes=args.ack_bytes,
        propagation_delay_us=args.propagation_delay_us,
        ack_turnaround_us=args.ack_turnaround_us,
        interframe_gap_us=args.interframe_gap_us,
        retry_backoff_us=args.retry_backoff_us,
        max_retries=args.max_retries,
    )
    burst_loss = BurstLossConfig(
        good_drop_probability=args.good_drop_probability,
        bad_drop_probability=args.bad_drop_probability,
        good_to_bad_probability=args.good_to_bad_probability,
        bad_to_good_probability=args.bad_to_good_probability,
    )
    scenario.validate()
    radio.validate()
    burst_loss.validate()
    document = {
        "nodes": args.nodes,
        "topology": args.topology,
        "directed_links": len(scenario.directed_links),
        "rounds": args.rounds,
        "requests": len(scenario.directed_links) * args.rounds,
        "seed": args.seed,
        "payload_bytes": args.payload_bytes,
        "ack": not args.no_ack,
        "bitrate_bps": args.bitrate_bps,
        "deadline_window_us": args.deadline_window_us,
        "disconnect_node": args.disconnect_node,
        "disconnect_at_us": args.disconnect_at_us,
        "recover_at_us": args.recover_at_us,
        "trace_jsonl": str(args.trace_jsonl) if args.trace_jsonl else None,
    }
    return document, scenario, radio, burst_loss


def _requests(args: argparse.Namespace, scenario: NetworkScenario) -> list[TxRequest]:
    requests = []
    for round_index in range(args.rounds):
        time_us = round_index * args.round_spacing_us
        deadline = time_us + args.deadline_window_us if args.deadline_window_us else None
        for source, destination in scenario.directed_links:
            packet_id = f"r{round_index}-n{source}-n{destination}"
            payload = bytes(
                (source * 31 + destination * 17 + round_index + offset) % 256
                for offset in range(args.payload_bytes)
            )
            requests.append(
                TxRequest(
                    packet_id,
                    time_us,
                    source,
                    destination,
                    payload,
                    ack=not args.no_ack,
                    deadline_us=deadline,
                )
            )
    return requests


def _latency_summary(latencies: list[int]) -> dict[str, int] | None:
    if not latencies:
        return None
    values = sorted(latencies)
    return {
        "min": values[0],
        "median": values[len(values) // 2],
        "p95": values[int(0.95 * (len(values) - 1))],
        "max": values[-1],
    }


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    _validate(parser, args)
    plan, scenario, radio, burst_loss = _plan(args)
    if args.dry_run:
        print(json.dumps({"dry_run": True, **plan}, sort_keys=True))
        return

    trace: list[dict] = []
    backend = DetailedEventNetworkBackend(
        scenario,
        radio,
        burst_loss,
        trace_sink=trace.append,
    )
    if args.disconnect_node >= 0:
        backend.disconnect(args.disconnect_node, at_us=args.disconnect_at_us)
        backend.recover(args.disconnect_node, at_us=args.recover_at_us)
    requests = _requests(args, scenario)
    backend.submit(requests)
    outcomes = backend.run_until_idle()
    if args.trace_jsonl:
        write_trace_jsonl(args.trace_jsonl, trace)

    status_counts = Counter(outcome.status for outcome in outcomes)
    event_counts = Counter(record["event"] for record in trace)
    summary = {
        "dry_run": False,
        **plan,
        "scenario_hash": backend.scenario_hash,
        "status_counts": dict(sorted(status_counts.items())),
        "event_counts": dict(sorted(event_counts.items())),
        "latency_us": _latency_summary([outcome.latency_us for outcome in outcomes]),
        "retries": sum(outcome.retries for outcome in outcomes),
        "airtime_us": sum(outcome.airtime_us for outcome in outcomes),
        "final_time_us": backend.now_us,
        "trace_records": len(trace),
        "trace_sha256": trace_sha256(trace),
    }
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
