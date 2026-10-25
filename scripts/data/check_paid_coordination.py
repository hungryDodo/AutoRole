#!/usr/bin/env python3
"""Finite two-node paid-coordination validity instrument (offline toy only)."""
from __future__ import annotations
import argparse, hashlib, itertools, json, os, resource, subprocess, sys, threading, time
from pathlib import Path
from typing import Any
import yaml
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from autorole.utils.provenance import committed_bytes, file_evidence, generator_provenance, repository_state, safe_ignored_output, write_exclusive_json  # noqa: E402

EPOCHS, FAST_STEPS, NODES = 2, 2, 2
BITS = tuple(itertools.product((0, 1), repeat=2)); CONTEXTS = tuple(itertools.product(BITS, repeat=EPOCHS)); DELIVERIES = tuple(itertools.product(BITS, repeat=EPOCHS))
DECISION_TABLE = {(belief, node): int(belief == node) for belief in range(2) for node in range(2)}
REQUIRED_CONFIG = {"schema": "autorole.paid_coordination_validity.v1", "nodes": 2, "epochs": 2, "fast_steps_per_epoch": 2, "context_bits_per_node": 1, "payload_bytes_per_message": 1, "initial_peer_bit": 0, "logical_state_bytes_per_node": 5}
RESOURCE_CAPS = {"stage_seconds": 25, "virtual_memory_mib": 1024, "numeric_threads": 1, "nice": 19, "io": "idle", "minimum_memavailable_gib": 3, "maximum_memory_psi_avg10_percent": 0.1, "maximum_output_bytes": 8388608}

def _pairs(value: object, label: str) -> tuple[tuple[int, int], ...]:
    if not isinstance(value, (tuple, list)) or len(value) != EPOCHS: raise ValueError(f"{label} must have exactly two epochs")
    if any(not isinstance(row, (tuple, list)) or len(row) != NODES or any(bit not in (0, 1) for bit in row) for row in value): raise ValueError(f"{label} must contain two-bit rows")
    return tuple((int(row[0]), int(row[1])) for row in value)

def _state(labels: tuple[int, int]) -> list[dict[str, int]]:
    return [{"own_bit": 0, "peer_bit": 0, "owner_belief": 0, "timer": 0, "role_byte": labels[0]} for _ in range(NODES)]

def _named_transition(old: dict[str, int], own: int, received_peer: int | None, epoch: int, labels: tuple[int, int]) -> dict[str, int]:
    peer = old["peer_bit"] if received_peer is None else received_peer; owner = own ^ peer
    return {"own_bit": own, "peer_bit": peer, "owner_belief": owner, "timer": epoch + 1, "role_byte": labels[owner]}

def _compiled_transition(old: dict[str, int], own: int, received_peer: int | None, epoch: int, labels: tuple[int, int]) -> dict[str, int]:
    """Execute copied state transitions using fixed logical byte slots."""
    keys = ("own_bit", "peer_bit", "owner_belief", "timer", "role_byte")
    z = [old[key] for key in keys]
    z[0] = own
    if received_peer is not None:
        z[1] = received_peer
    z[2], z[3] = z[0] ^ z[1], epoch + 1
    z[4] = labels[z[2]]
    return dict(zip(keys, z, strict=True))

def run_trajectory(contexts: object, deliveries: object, *, controller: str = "role", labels: tuple[int, int] = (0, 1), decoder: dict[int, int] | None = None) -> dict[str, object]:
    contexts, deliveries = _pairs(contexts, "contexts"), _pairs(deliveries, "deliveries")
    if controller not in {"role", "compiled", "no_info"}: raise ValueError("unknown controller")
    decoder = {label: index for index, label in enumerate(labels)} if decoder is None else decoder
    if set(labels) != set(decoder) or {decoder[x] for x in labels} != {0, 1}: raise ValueError("labels and decoder must be bijective")
    state, messages, fast = _state(labels), [], []
    initial = [dict(row) for row in state]
    costs = {key: 0 for key in ("context_attempts", "tx_payload_bytes", "rx_listen_slots", "successful_receipts", "fast_decision_calls", "actual_activations", "update_calls", "fast_decision_comparisons")}
    transition = _named_transition if controller == "role" else _compiled_transition
    for epoch, ((b0, b1), (to1, to0)) in enumerate(zip(contexts, deliveries, strict=True)):
        bits, masks = (b0, b1), (to1, to0); costs["context_attempts"] += 2; costs["tx_payload_bytes"] += 2; costs["rx_listen_slots"] += 2
        for sender, receiver, delivered in ((0, 1, to1), (1, 0, to0)):
            messages.append({"epoch": epoch, "sender": sender, "receiver": receiver, "payload_bytes": 1, "payload_bit": bits[sender], "delivered": bool(delivered)}); costs["successful_receipts"] += int(delivered)
        for node in range(NODES):
            delivered = masks[1 - node] if controller != "no_info" else 0
            state[node] = transition(state[node], bits[node], bits[1 - node] if delivered else None, epoch, labels); costs["update_calls"] += 1
        owner = b0 ^ b1
        for fast_step in range(FAST_STEPS):
            actions = [bool(DECISION_TABLE[(decoder[state[node]["role_byte"]], node)]) for node in range(NODES)]
            costs["fast_decision_calls"] += 2; costs["fast_decision_comparisons"] += 2; costs["actual_activations"] += sum(actions); one = sum(actions) == 1
            fast.append({"epoch": epoch, "fast_step": fast_step, "true_owner": owner, "actions": actions, "correct_owner": actions[owner], "exactly_one_active": one, "valid_task_success": actions[owner] and one, "active_count": sum(actions), "state": [dict(row) for row in state]})
    costs["logical_state_bytes"] = 10  # Logical state bytes, not Python RAM or physical memory.
    return {"contexts": contexts, "deliveries": deliveries, "controller": controller, "initial_state": initial, "messages": messages, "fast_steps": fast, "costs": costs, "final_state": state}

def _decoded(trace: dict[str, Any], decoder: dict[int, int] | None = None) -> dict[str, object]:
    decoder = decoder or {0: 0, 1: 1}
    def state(row: dict[str, int]) -> dict[str, int]:
        return {**{key: value for key, value in row.items() if key != "role_byte"}, "decoded_role": decoder[row["role_byte"]]}
    return {"messages": trace["messages"], "costs": trace["costs"], "initial_state": [state(row) for row in trace["initial_state"]], "final_state": [state(row) for row in trace["final_state"]], "fast_steps": [{**row, "state": [state(item) for item in row["state"]]} for row in trace["fast_steps"]]}

def _same_trace(left: dict[str, object], right: dict[str, object]) -> bool:
    return all(left[key] == right[key] for key in ("initial_state", "messages", "fast_steps", "costs", "final_state"))

def memoryless_baseline() -> dict[str, object]:
    rows = []
    for m0, m1 in itertools.product(itertools.product((0, 1), repeat=2), repeat=2):
        steps = [(m0[b0], m1[b1], b0 ^ b1) for b0, b1 in BITS]; legal = all(a + b == 1 for a, b, _ in steps)
        rows.append({"node_maps": [list(m0), list(m1)], "legal_all_inputs": legal, "success": sum(a + b == 1 and (a, b)[owner] for a, b, owner in steps) / 4})
    legal = [row for row in rows if row["legal_all_inputs"]]
    return {"policies": rows, "legal_policy_count": len(legal), "legal_successes": [row["success"] for row in legal]}

def evaluate() -> dict[str, object]:
    trajectories, compiled, permuted, delivered, loss, cut_valid = [], True, True, True, False, True
    fast_steps = exact_one_correct = actual_activations = 0
    for contexts, deliveries in itertools.product(CONTEXTS, DELIVERIES):
        role = run_trajectory(contexts, deliveries); direct = run_trajectory(contexts, deliveries, controller="compiled"); swapped = run_trajectory(contexts, deliveries, labels=(1, 0), decoder={1: 0, 0: 1})
        compiled &= _same_trace(role, direct); permuted &= _decoded(role) == _decoded(swapped, {1: 0, 0: 1})
        good, all_delivered = all(row["valid_task_success"] for row in role["fast_steps"]), all(bit for pair in deliveries for bit in pair)
        delivered &= good if all_delivered else True; loss |= not good and not all_delivered
        fast_steps += len(role["fast_steps"])
        exact_one_correct += sum(row["valid_task_success"] for row in role["fast_steps"])
        actual_activations += role["costs"]["actual_activations"]
        cut = run_trajectory(contexts, deliveries, controller="no_info")
        cut_valid &= role["messages"] == cut["messages"] and all(role["costs"][k] == cut["costs"][k] for k in role["costs"] if k != "actual_activations")
        cut_valid &= all(s["peer_bit"] == 0 and s["own_bit"] == contexts[row["epoch"]][i] for row in cut["fast_steps"] for i, s in enumerate(row["state"]))
        trajectories.append({"role": role, "compiled": direct, "no_info": cut})
    return {"schema": "autorole.paid-coordination-validity.v1", "scope": "offline_two_node_toy_not_role_necessity_novelty_or_int8_mlp_evidence", "enumeration": {"context_sequences": 16, "delivery_masks": 16, "trajectories": 256}, "checks": {"exact_compilation": compiled, "role_label_copermutation_decoded_state": permuted, "all_delivered_correct_exactly_one": delivered, "losses_produce_violations": loss, "no_info_is_causal_edge_cut_paid_comm_retained": cut_valid}, "primary_metric": "valid_task_success_requires_correct_owner_and_exactly_one_active", "summary": {"fast_steps": fast_steps, "exactly_one_correct_fast_steps": exact_one_correct, "actual_activations": actual_activations}, "memoryless_no_current_communication": memoryless_baseline(), "trajectories": trajectories}

def validate_config(config: object) -> dict[str, object]:
    if not isinstance(config, dict): raise ValueError("config must be a mapping")
    for key, expected in REQUIRED_CONFIG.items():
        if config.get(key) != expected: raise ValueError(f"config {key} must equal {expected!r}")
    if config.get("resources") != RESOURCE_CAPS: raise ValueError("config resources must freeze tiny-run limits")
    return config

def _resource_gate() -> dict[str, object]:
    current = os.nice(0)
    if current < 19: os.nice(19 - current)
    psi = {line.split()[0]: float(line.split("avg10=")[1].split()[0]) for line in Path("/proc/pressure/memory").read_text().splitlines()}
    ram = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:")))
    limit = resource.getrlimit(resource.RLIMIT_AS)[0]
    env = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    io = subprocess.check_output(["ionice", "-p", str(os.getpid())], text=True).strip()
    if threading.active_count() != 1 or os.nice(0) != 19 or max(psi.values()) > .1 or ram < 3 * 1024 ** 2 or not 0 < limit <= 1024 ** 3 or set(env.values()) != {"1"} or not io.startswith("idle"):
        raise RuntimeError("fresh resource envelope not satisfied")
    return {"nice": os.nice(0), "threads": threading.active_count(), "io": io, "memory_psi_avg10_percent": psi, "mem_available_kib": ram, "rlimit_as_bytes": limit, "thread_env": env}

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--config", type=Path, default=ROOT / "configs/tasks/paid_coordination_validity.yaml"); parser.add_argument("--output-json", type=Path); args = parser.parse_args()
    raw = args.config.read_bytes(); config = validate_config(yaml.safe_load(raw)); head, _ = repository_state(ROOT)
    if committed_bytes(args.config, ROOT, head) != raw or committed_bytes(Path(__file__), ROOT, head) != Path(__file__).read_bytes(): raise RuntimeError("frozen config/code mismatch")
    if args.output_json is None: parser.error("--output-json is required")
    candidate = args.output_json.absolute()
    if not candidate.parent.resolve().is_relative_to((ROOT / "outputs").resolve()):
        raise ValueError("output must remain inside repository outputs")
    output = safe_ignored_output(candidate, candidate.parent, ROOT)
    gate, started, before = _resource_gate(), time.monotonic(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; result = evaluate(); elapsed, after = time.monotonic() - started, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; peak_mib = max(before, after) / 1024
    if elapsed > 25 or peak_mib > 1024: raise RuntimeError("tiny-run resource cap exceeded")
    result["provenance"] = {"generator": generator_provenance(ROOT, Path(__file__).resolve()), "config": file_evidence(args.config, purpose="frozen_task_config"), "config_sha256": hashlib.sha256(raw).hexdigest(), "resources": {**gate, "elapsed_seconds": elapsed, "peak_rss_mib": peak_mib, "random_seeds": "none; exhaustive enumeration"}}
    if len(json.dumps(result, indent=2, sort_keys=True, allow_nan=False).encode()) > 8 * 1024 * 1024: raise RuntimeError("output exceeds 8 MiB cap")
    result["complete"] = all(result["checks"].values())
    write_exclusive_json(output, result); print(json.dumps({"output_json": str(output), "checks": result["checks"]}, sort_keys=True))
    return 0 if result["complete"] else 1
if __name__ == "__main__": raise SystemExit(main())
