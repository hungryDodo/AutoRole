"""Cold-aware paid two-node LOCATA admission screen; frozen readouts, no fitting."""
import argparse
import csv
import itertools
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/data"))
import locata_k2_oracle as oracle
import run_locata_paid_k1 as paid
import run_locata_linear_convergence as linear

SCHEMA = "autorole.locata_paid_k2.v1"
TOTAL, NODES, HISTORY, LEASE = 2975, 15, 10, 50
READOUTS = ("raw_mean", "stationary_linear")
PAIRS = np.asarray(list(itertools.combinations(range(NODES), 2)), np.int8)
PAIR_IDS = {tuple(pair): i for i, pair in enumerate(PAIRS.tolist())}
FIT = ROOT / "outputs/p1r_spatial/locata_linear_convergence_v1/fit.json"
FIT_SHA = "be267f44fc65f7b2d9cc3575302d9f5f239cfd4d2550d39c6bdab0ccc8980fdf"
MODEL_SHA = "19f3f04ac4999809cf9134e6fdfab1efe0c9f219467358e3ddaf1fc2bb7411f5"
CAP = 8 * 1024 * 1024
STATIC = {"static_pair", "static_single_full", "static_single_dedup"}
COST_AXES = ("sample_values", "frontend_calls", "total_declared_macs", "total_declared_payload_bytes",
             "activation_events", "calibration_parameter_bytes")


def load_linear():
    report = json.loads(paid.pilot._read_pinned(FIT, FIT_SHA, 256 * 1024))
    if report.get("npz_artifact", {}).get("sha256") != MODEL_SHA:
        raise ValueError("frozen linear model pin mismatch")
    model = linear.load_successor(FIT, FIT_SHA, report["fold_bindings"])
    return model, {"report": str(FIT), "sha256": FIT_SHA, "npz_artifact": report["npz_artifact"],
                   "optimizer": report["optimizer"], "fit_provenance": report["provenance_before"]}


def build_tables(p, model):
    """Privileged environment tables; controllers never receive these arrays."""
    result = {name: {"single": np.empty((len(p), NODES), np.uint8),
                     "pair": np.empty((len(p), len(PAIRS)), np.uint8)} for name in READOUTS}
    for nodes in [*(tuple([i]) for i in range(NODES)), *(tuple(pair) for pair in PAIRS.tolist())]:
        active = p[:, nodes, :]
        kind, index = ("single", nodes[0]) if len(nodes) == 1 else ("pair", PAIR_IDS[nodes])
        result["raw_mean"][kind][:, index] = active.astype(np.float64).mean(1).argmax(1).astype(np.uint8)
        result["stationary_linear"][kind][:, index] = linear.learned.predict(active, "linear", model)
    return result


def compiled_actions(total):
    return np.asarray([PAIR_IDS[0, 1 + i % (NODES - 1)] for i in range((total + LEASE - 1) // LEASE)], np.int16)


def direct_actions(p):
    """At each next-lease boundary access only both previous paid, warm reports."""
    if LEASE < HISTORY:
        raise ValueError("lease must finish warming before another change")
    states = [PAIR_IDS[0, 1]]; cursor = 2
    for start in range(LEASE, len(p), LEASE):
        old = PAIRS[states[-1]].tolist()
        confidence = [float(np.max(p[start - 1, node])) for node in old]
        keep = min(old, key=lambda node: (-confidence[old.index(node)], node))
        while cursor in old:
            cursor = (cursor + 1) % NODES
        scout, cursor = cursor, (cursor + 1) % NODES
        states.append(PAIR_IDS[tuple(sorted((keep, scout)))])
    return np.asarray(states, np.int16)


def _costs(nodes, ready, emit, readout, switches, compiled, dedup=False):
    total = len(nodes); active = nodes >= 0
    width = int(active[0].sum())
    if not np.all(active.sum(1) == width):
        raise ValueError("changing active width")
    calls, reports = int(ready.sum()), int(emit.sum())
    readout_calls = total + reports if dedup else total
    readout_macs = 12 * readout_calls if readout == "stationary_linear" else 0
    controls = 4 * width + (0 if compiled else 4 * switches)
    copies = (2 if dedup else 1) if readout == "stationary_linear" else 0
    return {"sample_values": width * (12000 + 960 * (total - 1)), "frontend_calls": calls,
            "classifier_calls": calls, "classifier_macs": 23264 * calls, "readout_calls": readout_calls,
            "readout_macs": readout_macs, "total_declared_macs": 23264 * calls + readout_macs,
            "posterior_bytes": 12 * reports, "control_bytes": controls,
            "total_declared_payload_bytes": 12 * reports + controls, "activation_events": width + switches,
            "switches": switches, "cold_node_steps": int((active & ~ready).sum()),
            "calibration_parameter_bytes": 184 * copies, "sender_class_cache_bytes": int(dedup)}


def simulate_pair(table, states, readout, compiled):
    total = len(table["pair"]); states = np.asarray(states)
    if (total < 1 or HISTORY < 2 or LEASE < HISTORY or states.shape != ((total + LEASE - 1) // LEASE,)
            or states.dtype.kind not in "iu" or np.any(states < 0) or np.any(states >= len(PAIRS))):
        raise ValueError("invalid pair lease trajectory")
    nodes = np.repeat(PAIRS[states], LEASE, axis=0)[:total]
    if np.all(states == states[0]):
        age = np.full((total, 2), HISTORY, np.uint8); ready = np.ones((total, 2), bool)
        return {"nodes": nodes, "age": age, "ready": ready, "emit": ready.copy(),
                "prediction": table["pair"][:, int(states[0])].copy(),
                "costs": _costs(nodes, ready, ready, readout, 0, compiled)}
    age = np.empty((total, 2), np.uint8); ready = np.empty((total, 2), bool)
    prediction = np.empty(total, np.uint8); previous, ages, switches = set(), {}, 0
    for tick, current in enumerate(nodes):
        current_set = set(map(int, current))
        if tick and current_set != previous:
            if len(current_set & previous) != 1:
                raise ValueError("pair change must retain one warm node")
            switches += 1
        ages = {node: HISTORY if tick == 0 else min(HISTORY, ages[node] + 1) if node in ages else 1
                for node in current_set}
        age[tick] = [ages[int(node)] for node in current]
        ready[tick] = age[tick] >= HISTORY
        if ready[tick].sum() == 2:
            prediction[tick] = table["pair"][tick, int(states[tick // LEASE])]
        elif ready[tick].sum() == 1:
            prediction[tick] = table["single"][tick, int(current[ready[tick]][0])]
        else:
            raise ValueError("no warm node available")
        previous = current_set
    emit = ready.copy()
    return {"nodes": nodes, "age": age, "ready": ready, "emit": emit, "prediction": prediction,
            "costs": _costs(nodes, ready, emit, readout, switches, compiled)}


def simulate_single(table, node, readout, dedup):
    prediction = table["single"][:, node].copy(); total = len(prediction)
    nodes = np.full((total, 2), -1, np.int8); nodes[:, 0] = node
    age = np.zeros((total, 2), np.uint8); age[:, 0] = HISTORY
    ready = nodes >= 0; emit = ready.copy()
    if dedup:
        emit[1:, 0] = prediction[1:] != prediction[:-1]
    return {"nodes": nodes, "age": age, "ready": ready, "emit": emit, "prediction": prediction,
            "costs": _costs(nodes, ready, emit, readout, 0, True, dedup)}


def oracle_costs(table, labels):
    """One all-warm pair state per lease; only this readout/action family's error bound."""
    total = len(labels); blocks = [(start, min(total, start + LEASE)) for start in range(0, total, LEASE)]
    if HISTORY < 2 or LEASE < HISTORY:
        raise ValueError("oracle lease/history mismatch")
    initial = np.zeros((len(PAIRS), 3), np.int64)
    first_end = blocks[0][1]
    initial[:, 0] = (table["pair"][:first_end] != labels[:first_end, None]).sum(0)
    initial[:, 1] = 24 * first_end + 8
    edges = np.zeros((len(blocks) - 1, len(PAIRS), len(PAIRS), 3), np.int64)
    edges[..., 0] = -1
    old_ids, new_ids, retained = [], [], []
    for old_id, old in enumerate(PAIRS):
        for new_id, new in enumerate(PAIRS):
            overlap = set(map(int, old)) & set(map(int, new))
            if old_id == new_id or len(overlap) == 1:
                old_ids.append(old_id); new_ids.append(new_id)
                retained.append(0 if old_id == new_id else overlap.pop())
    old_ids, new_ids, retained = map(np.asarray, (old_ids, new_ids, retained))
    change = old_ids != new_ids
    for block, (start, end) in enumerate(blocks[1:]):
        cold = min(HISTORY - 1, end - start)
        all_ready_error = (table["pair"][start:end] != labels[start:end, None]).sum(0)
        cold_error = (table["single"][start:start+cold] != labels[start:start+cold, None]).sum(0)
        tail_error = (table["pair"][start+cold:end] != labels[start+cold:end, None]).sum(0)
        errors = np.where(change, cold_error[retained] + tail_error[new_ids], all_ready_error[new_ids])
        payload = np.where(change, 12*(2*(end-start)-cold)+4, 24*(end-start))
        edges[block, old_ids, new_ids, 0] = errors
        edges[block, old_ids, new_ids, 1] = payload
        edges[block, old_ids, new_ids, 2] = change.astype(np.int64)
    return initial, edges


def _quality(row):
    return row["macro_f1"], row["accuracy"], row["per_class_f1"][1]


def mark_gates(rows, total):
    for row in rows:
        if (row["sample_values"] > 2*(12000+960*(total-1)) or row["frontend_calls"] > 2*total
                or row["classifier_calls"] > 2*total
                or row["total_declared_macs"] > (2*23264+12)*total
                or row["total_declared_payload_bytes"] > 24*total+8):
            raise ValueError("K2 accounting cap exceeded")
    static = [row for row in rows if row["family"] in STATIC]
    best = min(static, key=lambda r: (-r["macro_f1"], -r["accuracy"], -r["per_class_f1"][1],
                                      tuple(r["initial_nodes"]), READOUTS.index(r["readout"]),
                                      int(r["family"] == "static_single_dedup"), r["policy"]))
    legal = [row for row in rows if row["family"] != "hindsight_pair"]
    for row in rows:
        eligible = row["family"] in {"compiled_anchor", "direct_retention"}
        eligible &= row["macro_f1"] > best["macro_f1"] + .01 and row["accuracy"] >= best["accuracy"]
        eligible &= row["per_class_f1"][1] >= best["per_class_f1"][1]
        dominated = any(other is not row and all(a >= b for a, b in zip(_quality(other), _quality(row)))
                        and all(other[key] <= row[key] for key in COST_AXES)
                        and (any(a > b for a, b in zip(_quality(other), _quality(row)))
                             or any(other[key] < row[key] for key in COST_AXES)) for other in legal)
        row["legal_utility_flag"] = bool(eligible and not dominated)
    return {"best_static": {key: best[key] for key in ("readout", "policy", "macro_f1", "accuracy", "per_class_f1")},
            "eligible": [f"{r['readout']}:{r['policy']}" for r in rows if r["legal_utility_flag"]],
            "legal_information_utility": any(row["legal_utility_flag"] for row in rows),
            "macro_f1_is_not_oracle_objective": True, "compiled_positive_is_not_role_necessity": True}


def evaluate(trace, model):
    labels, p = trace["labels"], trace["mlp_posterior"]
    if labels.shape != (TOTAL,) or not np.array_equal(trace["cuts"], 12000 + 960*np.arange(TOTAL)):
        raise ValueError("trace cohort mismatch")
    tables = build_tables(p, model); direct, compiled = direct_actions(p), compiled_actions(TOTAL)
    rows, saved, bounds = [], {}, {}
    def retain(readout, name, family, run):
        key = readout + "__" + name
        for field in ("nodes", "age", "ready", "emit", "prediction"):
            saved[key + "__" + field] = run[field]
        initial = [int(node) for node in run["nodes"][0] if node >= 0]
        rows.append({"readout": readout, "policy": name, "family": family, "initial_nodes": initial,
                     **paid._metrics(labels, run["prediction"]), **run["costs"]})
    for readout, table in tables.items():
        saved[readout + "__single_table"] = table["single"]; saved[readout + "__pair_table"] = table["pair"]
        for pair_id, pair in enumerate(PAIRS):
            states = np.full(len(direct), pair_id, np.int16)
            retain(readout, f"static_pair_n{pair[0]}_n{pair[1]}", "static_pair", simulate_pair(table, states, readout, True))
        for node in range(NODES):
            for dedup in (False, True):
                family = "static_single_dedup" if dedup else "static_single_full"
                retain(readout, f"{family}_n{node}", family, simulate_single(table, node, readout, dedup))
        for name, family, states, precompiled in (("compiled_anchor", "compiled_anchor", compiled, True),
                                                  ("direct_retention", "direct_retention", direct, False)):
            retain(readout, name, family, simulate_pair(table, states, readout, precompiled))
        initial, edges = oracle_costs(table, labels); result = oracle.solve(initial, edges)
        saved[readout + "__oracle_states"] = result["states"]
        run = simulate_pair(table, result["states"], readout, False)
        actual = {"errors": int(np.count_nonzero(run["prediction"] != labels)),
                  "tx_bytes": run["costs"]["total_declared_payload_bytes"], "switches": run["costs"]["switches"]}
        if actual != result["objective"]:
            raise ValueError("oracle/common replay objective mismatch")
        retain(readout, "hindsight_pair", "hindsight_pair", run)
        min_static = min(row["errors"] for row in rows if row["readout"] == readout and row["family"] == "static_pair")
        if actual["errors"] > min_static:
            raise ValueError("oracle failed fixed-pair error bound")
        bounds[readout] = {"min_fixed_pair_errors": min_static, **actual,
                           "error_gain": min_static-actual["errors"], "byte_optimality_only_explicit_commands": True}
    if len(rows) != 276:
        raise ValueError("unexpected K2 row count")
    return saved, rows, mark_gates(rows, TOTAL), bounds


def _hashes():
    return {"runner": paid._sha_path(__file__), "oracle": paid._sha_path(oracle.__file__),
            "linear": paid._sha_path(linear.__file__), "learned": paid._sha_path(linear.learned.__file__),
            **{"paid_" + key: value for key, value in paid._module_hashes().items()}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actual", action="store_true"); parser.add_argument("--manifest"); parser.add_argument("--manifest-sha256")
    parser.add_argument("--output-json"); parser.add_argument("--output-npz"); parser.add_argument("--output-csv")
    command = list(sys.argv[1:] if argv is None else argv); args = parser.parse_args(command)
    if not args.actual:
        print(json.dumps({"mode": "dry_run", "writes_output": False, "source_pcm_opened": False, "rows": 276})); return 0
    if not all((args.manifest, args.manifest_sha256, args.output_json, args.output_npz, args.output_csv)) or args.manifest_sha256 != paid.MANIFEST_SHA:
        parser.error("actual requires frozen manifest pin and exclusive outputs")
    paths = [Path(value).resolve() for value in (args.output_json, args.output_npz, args.output_csv)]
    if len(set(paths)) != 3 or any(ROOT not in path.parents or path.exists() for path in paths):
        raise ValueError("outputs must be distinct absent repository paths")
    fd = paid.fusion.exclusive(paths[0]); started = time.monotonic()
    report = {"schema": SCHEMA, "complete": False, "argv": command, "source_pcm_opened": False,
              "recording2_opened": False, "recording3_opened": False, "model_training": False,
              "scope": "in-fit R1 dense-array paid-information admission; no role, confirmation, int8, energy, radio or latency claim"}
    try:
        report["resource_gate"] = paid.source._resources(paths[0].parent, CAP)
        before, hashes = paid.pilot.provenance(), _hashes(); report.update(provenance_before=before, module_sha256_before=hashes)
        model, binding = load_linear(); trace, inputs = paid.load_full_trace(args.manifest, args.manifest_sha256)
        saved, rows, gates, bounds = evaluate(trace, model)
        npz_fd, csv_fd = paid.fusion.exclusive(paths[1]), paid.fusion.exclusive(paths[2])
        with os.fdopen(npz_fd, "wb") as stream:
            np.savez_compressed(stream, cuts=trace["cuts"], labels=trace["labels"], pairs=PAIRS, **saved)
        with os.fdopen(csv_fd, "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        report.update(input=inputs, linear_binding=binding, summaries=rows, gate=gates, oracle_bounds=bounds,
                      contract={"lease_steps": LEASE, "history_intervals": HISTORY, "initial_samples_per_active_node": 12000,
                      "action_before_current_outcome": True, "inactive_buffers_discarded": True, "base_posterior_bytes": 12,
                      "activation_command_bytes_per_node": 4, "sender_receiver_linear_macs_per_call": 12,
                      "environment_tables_not_free_controller_input": True, "k1_dedup_class_only_not_confidence": True,
                      "ideal_zero_delay_reliable_payload_proxy_not_physical_energy": True,
                      "readout_cost_sums_sender_and_receiver": True, "pareto_cost_axes": list(COST_AXES)},
                      npz_artifact={"path": str(paths[1]), "size_bytes": paths[1].stat().st_size, "sha256": paid._sha_path(paths[1])},
                      csv_artifact={"path": str(paths[2]), "size_bytes": paths[2].stat().st_size, "sha256": paid._sha_path(paths[2])})
        after, after_hashes = paid.pilot.provenance(), _hashes(); report.update(provenance_after=after, module_sha256_after=after_hashes)
        if before != after or hashes != after_hashes:
            raise ValueError("provenance or instrument changed")
        report["complete"] = True
    except Exception as exc:
        report["terminal_error"] = f"{type(exc).__name__}: {exc}"
    report.update(elapsed_seconds=time.monotonic()-started, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    raw = (json.dumps(report, sort_keys=True, allow_nan=False) + "\n").encode()
    if report["complete"] and len(raw) + sum(path.stat().st_size for path in paths[1:]) > CAP:
        report.update(complete=False, terminal_error="output cap exceeded"); raw = (json.dumps(report, sort_keys=True, allow_nan=False)+"\n").encode()
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
