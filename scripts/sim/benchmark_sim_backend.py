#!/usr/bin/env python3
"""Reproducible transport and batched-tensor simulation microbenchmarks."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from autorole.graph.topology import named_topology
from autorole.sim.network_backend import InMemoryNetworkBackend


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_transport(nodes: int, steps: int, message_dim: int) -> dict:
    topology = named_topology(nodes, "ring", max_neighbors=min(2, max(nodes - 1, 1)))
    backend = InMemoryNetworkBackend(topology, seed=23)
    outgoing = np.zeros((nodes, message_dim), dtype=np.float32)
    start = time.perf_counter()
    for sequence in range(steps):
        backend.send(outgoing, sequence)
        backend.deliver(sequence)
    elapsed = time.perf_counter() - start
    return {
        "benchmark": "python_transport_ring",
        "nodes": nodes,
        "steps": steps,
        "elapsed_s": elapsed,
        "steps_per_s": steps / elapsed,
        "directed_messages_per_s": steps * nodes * min(2, max(nodes - 1, 1)) / elapsed,
    }


def benchmark_tensor(
    nodes: int,
    iterations: int,
    message_dim: int,
    batch_size: int,
    device: torch.device,
) -> dict:
    messages = torch.zeros(batch_size, nodes, message_dim, device=device)
    send_mask = torch.ones(batch_size, nodes, 1, device=device)
    for _ in range(10):
        messages = (
            torch.roll(messages, 1, dims=1) + torch.roll(messages, -1, dims=1)
        ) * (0.5 * send_mask)
    _sync(device)
    start = time.perf_counter()
    for _ in range(iterations):
        messages = (
            torch.roll(messages, 1, dims=1) + torch.roll(messages, -1, dims=1)
        ) * (0.5 * send_mask)
    _sync(device)
    elapsed = time.perf_counter() - start
    env_steps = batch_size * iterations
    return {
        "benchmark": "tensor_ring_kernel",
        "device": str(device),
        "nodes": nodes,
        "batch_size": batch_size,
        "iterations": iterations,
        "elapsed_s": elapsed,
        "env_steps_per_s": env_steps / elapsed,
        "directed_messages_per_s": env_steps * nodes * 2 / elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", nargs="+", type=int, default=[5, 64])
    parser.add_argument("--message-dim", type=int, default=8)
    parser.add_argument("--transport-steps", type=int, default=2_000)
    parser.add_argument("--tensor-nodes", type=int, default=64)
    parser.add_argument("--tensor-iterations", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if any(nodes < 2 for nodes in args.nodes) or args.tensor_nodes < 2:
        parser.error("all node counts must be at least two")
    if min(args.transport_steps, args.tensor_iterations, args.batch_size, args.message_dim) <= 0:
        parser.error("step, iteration, batch and message sizes must be positive")
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    plan = {
        "nodes": args.nodes,
        "transport_steps": args.transport_steps,
        "tensor_nodes": args.tensor_nodes,
        "tensor_iterations": args.tensor_iterations,
        "batch_size": args.batch_size,
        "device": device_name,
    }
    if args.dry_run:
        print(json.dumps({"dry_run": True, **plan}, sort_keys=True))
        return
    for nodes in args.nodes:
        print(json.dumps(benchmark_transport(nodes, args.transport_steps, args.message_dim), sort_keys=True))
    result = benchmark_tensor(
        args.tensor_nodes,
        args.tensor_iterations,
        args.message_dim,
        args.batch_size,
        torch.device(device_name),
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
