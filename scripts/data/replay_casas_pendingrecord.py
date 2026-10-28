#!/usr/bin/env python3
"""Independent replay of frozen CASAS pending-record evidence stages."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np

import replay_casas_local_observations as projection
import run_casas_pendingrecord as runner
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state, write_exclusive_json


ROOT, BASE, C, N, W = runner.ROOT, runner.BASE, 11, 31, 30
SELF = Path(__file__).relative_to(ROOT).as_posix()


def req(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plain(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)): return [plain(item) for item in value]
    return value


def log_probs(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def feature_sha(obs):
    return projection.feature_sha256(obs)


def fields(trace, policy, split):
    """Replay receiver knowledge from public grants and retained raw wire only."""
    ticks = 86400 if split == "train" else 34560; offset = 0 if split == "train" else 86400
    wire, offsets, coords = np.asarray(trace["wire"], np.uint8), np.asarray(trace["offsets"]), np.asarray(trace["coords"])
    req(coords.shape == (len(offsets) - 1, 2) and offsets[0] == 0 and offsets[-1] == len(wire)
        and np.all(np.diff(offsets.astype(np.int64)) > 0), "wire layout")
    event, source_ticks = {}, []
    tx = np.zeros(ticks, np.uint32)
    for index, (local, node) in enumerate(coords):
        local, node = int(local), int(node)
        scheduled = sorted(((2 * (offset + local)) % N, (2 * (offset + local) + 1) % N))
        req(0 <= local < ticks and node in scheduled and (local, node) not in event, "wire coordinate")
        raw = projection.decode(bytes(wire[offsets[index]:offsets[index + 1]]), "raw")
        req(raw[0] == node and raw[2] + raw[3] > 0, "raw identity")
        delivery = offset + local
        req(max(offset, delivery - 29) <= raw[1] <= delivery, "raw live source")
        event[local, node] = raw
        source_ticks.append(raw[1]); tx[local] += int(offsets[index + 1] - offsets[index])
    known = np.zeros((ticks, N), bool)
    received_on, received_off = np.zeros((ticks, N), np.uint16), np.zeros((ticks, N), np.uint16)
    obs = {"observed_on": np.zeros((ticks, N), np.uint16), "observed_off": np.zeros((ticks, N), np.uint16),
           "current_known": np.zeros((ticks, N), bool), "context_cache": np.full((ticks, N), 255, np.uint8),
           "context_source_age": np.full((ticks, N), 30, np.uint8),
           "history_age_on": np.full((ticks, N), 30, np.uint8), "history_age_off": np.full((ticks, N), 30, np.uint8),
           "history_rolling_on": np.zeros((ticks, N), np.uint32), "history_rolling_off": np.zeros((ticks, N), np.uint32),
           "history_known_fraction": np.zeros((ticks, N), np.float32), "history_source_age": np.zeros((ticks, N), np.uint8),
           "reportmask": np.zeros((ticks, N), bool), "TXreports": np.zeros((ticks, N), bool)}
    for local in range(ticks):
        lo, delivery = max(0, local - 29), offset + local
        scheduled = sorted(((2 * delivery) % N, (2 * delivery + 1) % N))
        for node in scheduled:
            raw = event.get((local, node))
            if raw is None:
                window = known[lo:local + 1, node]
                window[~window] = True
            else:
                source = raw[1] - offset
                known[source, node] = True
                received_on[source, node], received_off[source, node] = raw[2:]
                obs["reportmask"][local, node] = obs["TXreports"][local, node] = True
        view, kview = received_on[lo:local + 1], known[lo:local + 1]
        oview = received_off[lo:local + 1]
        obs["current_known"][local] = known[local]
        obs["observed_on"][local] = received_on[local] * known[local]
        obs["observed_off"][local] = received_off[local] * known[local]
        obs["history_rolling_on"][local] = view.sum(0, dtype=np.uint32)
        obs["history_rolling_off"][local] = oview.sum(0, dtype=np.uint32)
        obs["history_known_fraction"][local] = kview.sum(0).astype(np.float32) / len(kview)
        for suffix, values in (("on", view), ("off", oview)):
            hit = kview & (values > 0)
            obs["history_age_" + suffix][local] = np.where(hit.any(0), np.argmax(hit[::-1], axis=0), 30)
    req(set(event) == {(int(t), int(n)) for t, n in coords}, "extra or missing wire event")
    req(np.array_equal(np.asarray(source_ticks, np.int64), trace["source_ticks"]), "saved per-report sources")
    return obs, tx


def check_stream(policy, split, bindings):
    trace, report = runner.load_trace(policy, split, bindings)
    bindings.append(file_evidence(BASE / ("stream_" + policy + "_" + split) / "trace.npz", purpose="authenticated retained raw receiver trace"))
    obs, tx = fields(trace, policy, split)
    for key in runner.FIELDS:
        req(key in trace and obs[key].dtype == trace[key].dtype and np.array_equal(obs[key], trace[key]), "trace field " + key)
    for key in ("reportmask", "TXreports"):
        if key in trace:
            req(obs[key].dtype == trace[key].dtype and np.array_equal(obs[key], trace[key]), "trace field " + key)
    req(np.array_equal(tx, trace["tx_bytes_per_tick"]) and feature_sha(obs) == report["all_tick_feature_sha256"], "stream accounting or feature SHA")
    # Source/host diagnostics are an offline cost audit, never receiver inputs.
    directory = BASE / ("stream_" + policy + "_" + split)
    path = directory / "stdout.records.gz"
    jobs, expired, final, clock = runner.sender.parse(gzip.decompress(path.read_bytes()))
    bindings.append(file_evidence(path, purpose="authenticated C work diagnostics; offline cost audit only"))
    source_path = directory / "stdin.u16le.gz"
    raw_source = np.frombuffer(gzip.decompress(source_path.read_bytes()), dtype='<u2')
    ticks = len(obs["observed_on"])
    req(raw_source.size == ticks*N*2 and len(jobs) == ticks*2, "cost audit source/job roster")
    raw_source = raw_source.reshape(ticks, N, 2)
    bindings.append(file_evidence(source_path, purpose="authenticated source counts; offline enqueue count only"))
    cost = report["costs"]
    actual = {"all_ticks": ticks, "all_node_counter_updates": ticks*N, "all_node_H30_updates": ticks*N,
              "history_scalar_proxy": 20*ticks*N, "fixed_query_grants": 2*ticks,
              "pending_expiry_tests": ticks*N, "pending_slot_clears": ticks*N,
              "pending_slot_sets": int(np.count_nonzero((raw_source[:, :, 0] > 0) | (raw_source[:, :, 1] > 0))),
              "actual_slot_tests": sum(j[10] for j in jobs), "actual_content_checks": sum(j[11] for j in jobs),
              "preferred_selections": sum(j[12] for j in jobs), "reports": len(trace["coords"]),
              "expired_records": len(expired),
              "terminal_pending_records": sum(int.from_bytes(final[n*139+135:n*139+139], 'little').bit_count() for n in range(N)),
              "TX_bytes": int(tx.sum()), "RX_bytes": int(tx.sum()), "B12_overflows": int(np.count_nonzero(tx > 12)),
              "max_bytes_per_tick": int(tx.max()), "private_persistent_payload_bytes_per_node": 143,
              "private_persistent_host_bytes_per_node": report["layout"]["charged_host_bytes"], "local_NN_calls": 0}
    req(all(cost[k] == v for k, v in actual.items()) and set(cost) == set(actual) | {"scope"}, "all stream cost fields")
    req(clock == (0 if split == 'train' else 86400)+ticks, "cost audit terminal clock")
    return obs, report


def model(path):
    value = json.loads(Path(path).read_text())
    for key in ("theta", "mean", "std", "class_weights"): value[key] = np.asarray(value[key], np.float64)
    return value


def feature_rows(obs, rows=None):
    return projection.receiver_features(obs, np.arange(len(obs["observed_on"])) if rows is None else rows)


def objective(fitted, X, y):
    design = np.column_stack((np.clip((X - fitted["mean"]) / fitted["std"], -6., 6.) / 6., np.ones(len(X))))
    lp = log_probs(design @ fitted["theta"])
    weights = fitted["class_weights"][y]
    loss = -np.mean(weights * lp[np.arange(len(y)), y]) + .0005 * np.sum(fitted["theta"] ** 2)
    residual = np.exp(lp); residual[np.arange(len(y)), y] -= 1
    gradient = design.T @ (residual * (weights / len(y))[:, None]) + .001 * fitted["theta"]
    return float(loss), gradient


def certify(fitted, X, y):
    counts = np.bincount(y, minlength=C); weights = len(y) / (C * counts)
    req(fitted["theta"].shape == (807, C) and fitted["mean"].shape == fitted["std"].shape == (806,) and np.all(fitted["std"] >= 1e-6), "model shapes")
    req(np.allclose(fitted["mean"], X.mean(0), rtol=0, atol=1e-12) and np.allclose(fitted["std"], np.maximum(X.std(0), 1e-6), rtol=0, atol=1e-12)
        and np.allclose(fitted["class_weights"], weights, rtol=0, atol=1e-12), "common scaler or weights")
    loss, gradient = objective(fitted, X, y); norm = float(np.linalg.norm(gradient)); gap = float(np.sum(gradient * gradient) / .002)
    req(fitted["success"] and np.isclose(loss, fitted["final_objective"], rtol=2e-12, atol=2e-13)
        and np.isclose(norm, fitted["gradient_norm"], rtol=2e-12, atol=2e-13)
        and np.isclose(gap, fitted["gap_upper_bound"], rtol=2e-12, atol=2e-13) and gap <= 1e-6, "full-ridge certificate")
    req(fitted["cost"]["storage_elements"] == 10489 and fitted["cost"]["storage_bytes_float64"] == 83912 and fitted["cost"]["classifier_macs_excluding_bias"] == 806 * C, "model storage")
    return {"objective": loss, "gradient_norm": norm, "gap_upper_bound": gap, "rows": len(X)}


def probabilities(fitted, obs):
    blocks = []
    for start in range(0, len(obs['observed_on']), 512):
        x = feature_rows(obs, np.arange(start, min(start+512, len(obs['observed_on']))))
        logits = np.column_stack((np.clip((x - fitted["mean"]) / fitted["std"], -6., 6.) / 6., np.ones(len(x)))) @ fitted["theta"]
        blocks.append(np.exp(log_probs(logits)))
    return np.vstack(blocks)


def metrics(y, probability):
    pred = probability.argmax(1); matrix = np.bincount(C * y.astype(int) + pred, minlength=C*C).reshape(C, C)
    denominator = matrix.sum(0) + matrix.sum(1); f1 = np.divide(2*np.diag(matrix), denominator, out=np.zeros(C), where=denominator > 0)
    return {"macroF1": float(f1.mean()), "NLL_nats_per_onset": float(-np.log(np.maximum(probability[np.arange(len(y)), y], 1e-300)).mean()), "confusion": matrix.tolist(), "onsets": len(y)}


def close(left, right):
    if isinstance(left, dict): return left.keys() == right.keys() and all(close(left[key], right[key]) for key in left)
    if isinstance(left, list): return len(left) == len(right) and all(close(a, b) for a, b in zip(left, right))
    return bool(np.isclose(left, right, rtol=2e-12, atol=2e-13)) if isinstance(left, float) else left == right


def stage_name(mode, policy=None, split=None):
    return "replay_" + mode + ("_" + policy if policy else "") + ("_" + split if split else "")


def replay(mode, policy, split, cfg, bindings):
    if mode == "stream":
        obs, report = check_stream(policy, split, bindings)
        return {"policy": policy, "split": split, "all_receiver_fields_exact": True, "all_tick_feature_sha256": feature_sha(obs),
                "reports": int(report["costs"]["reports"]), "source": "authenticated stream trace public K2+wire only"}
    if mode == "fit":
        Xs = []; ys = []
        y, scored, edge = runner.common.labels(cfg, "train"); bindings.append(edge)
        for name in runner.POLICIES:
            previous = json.loads((BASE / stage_name("stream", name, "train") / "result.json").read_text())
            req(previous.get("complete") and previous.get("all_receiver_fields_exact"), "missing independent stream replay")
            bindings.append(file_evidence(BASE / stage_name("stream", name, "train") / "result.json", purpose="independent stream proof"))
            trace, _ = runner.load_trace(name, "train", bindings)
            bindings.append(file_evidence(BASE / ("stream_" + name + "_train") / "trace.npz", purpose="authenticated train trace"))
            Xs.append(feature_rows(trace, np.flatnonzero(scored))); ys.append(y[scored])
        X, Y = np.vstack(Xs), np.concatenate(ys); fitted = model(BASE / "fit/model.json")
        bindings.append(file_evidence(BASE / "fit/model.json", purpose="frozen shared readout"))
        check = certify(fitted, X, Y); report = runner.prior("fit", bindings)
        req(report["rows"] == len(X) and report["class_counts"] == np.bincount(Y, minlength=C).tolist() and report["policy_order"] == list(runner.POLICIES) and report["model_sha256"] == sha(BASE / "fit/model.json"), "fit report")
        return {"fit_certificate": check, "policy_order": list(runner.POLICIES), "private_train_onsets": int(scored.sum())}
    if mode == "evaluate":
        fit = runner.prior("fit", bindings); req(fit["success"] and fit["gap_upper_bound"] <= 1e-6 and fit["model_sha256"] == sha(BASE / "fit/model.json"), "uncertified fit")
        previous = json.loads((BASE / stage_name("stream", policy, "assessment") / "result.json").read_text())
        req(previous.get("complete") and previous.get("all_receiver_fields_exact"), "missing assessment stream replay")
        bindings.append(file_evidence(BASE / stage_name("stream", policy, "assessment") / "result.json", purpose="independent assessment stream proof"))
        obs, source = runner.load_trace(policy, "assessment", bindings); bindings.append(file_evidence(BASE / ("stream_" + policy + "_assessment") / "trace.npz", purpose="authenticated assessment trace")); fitted = model(BASE / "fit/model.json")
        p = probabilities(fitted, obs); req(feature_sha(obs) == source["all_tick_feature_sha256"], "all-tick feature SHA")
        y, scored, edge = runner.common.labels(cfg, "assessment"); bindings.append(edge)
        saved = BASE / ("evaluate_" + policy) / "predictions.npz"; bindings.append(file_evidence(saved, purpose="saved all-tick probabilities"))
        with np.load(saved, allow_pickle=False) as z:
            req(np.array_equal(z["scored_mask"], scored) and np.array_equal(z["target_ids_private"], y[scored]) and np.allclose(z["probabilities"], p, rtol=2e-12, atol=2e-13), "all probabilities")
        all_metrics = metrics(y[scored], p[scored]); days = [metrics(y[start:start+8640][scored[start:start+8640]], p[start:start+8640][scored[start:start+8640]]) for start in range(0, len(y), 8640)]
        report = runner.prior("evaluate_" + policy, bindings)
        costs = {**source["costs"], "all_tick_readout_MACs": len(y) * 806 * C, "readout_model_scaler_bytes_float64": (807 * C + 2 * 806) * 8}
        req(close(all_metrics, report["metrics"]) and close(days, report["days"]) and costs == report["costs"] and report["model_sha256"] == sha(BASE / "fit/model.json"), "manual evaluation")
        return {"policy": policy, "metrics": all_metrics, "days": days, "all_tick_feature_sha256": feature_sha(obs), "model_sha256": sha(BASE / "fit/model.json"),
                "costs": costs, "scope": "manual C11 probability and 11-class metrics replay"}
    rows = {}
    for name in runner.POLICIES:
        report = runner.prior("evaluate_" + name, bindings)
        replayed = json.loads((BASE / stage_name("evaluate", name) / "result.json").read_text())
        req(replayed.get("complete") and close(replayed["metrics"], report["metrics"]) and close(replayed["days"], report["days"]), "missing independent evaluation")
        bindings.append(file_evidence(BASE / stage_name("evaluate", name) / "result.json", purpose="independent evaluation proof")); rows[name] = replayed
    strong, edge = runner.pilot.prior("assess_lifo"); bindings.append(edge)
    path = runner.pilot.BASE / "assess_lifo/predictions.npz"; bindings.append(file_evidence(path, purpose="authenticated original610 LIFO probabilities"))
    with np.load(path, allow_pickle=False) as z: probability, mask = z["probabilities"], z["scored_mask"]
    y, scored, edge = runner.common.labels(cfg, "assessment"); bindings.append(edge)
    req(np.array_equal(mask, scored), "strong comparator roster")
    reference = {"metrics": metrics(y[scored], probability[scored]), "days": [metrics(y[s:s+8640][scored[s:s+8640]], probability[s:s+8640][scored[s:s+8640]]) for s in range(0, len(y), 8640)]}
    req(close(reference["metrics"], strong["metrics"]) and close(reference["days"], strong["days"]), "strong probabilities")
    def contrast(candidate, baseline):
        daily = [candidate["days"][i]["macroF1"] - baseline["days"][i]["macroF1"] for i in range(4)]
        f1 = candidate["metrics"]["macroF1"] - baseline["metrics"]["macroF1"]; nll = candidate["metrics"]["NLL_nats_per_onset"] - baseline["metrics"]["NLL_nats_per_onset"]
        return {"macroF1_change": f1, "NLL_change_nats_per_onset": nll, "daily_macroF1_changes": daily, "positive_days": sum(value > 0 for value in daily), "quality_gate": bool(f1 >= .02 and nll <= 0 and sum(value > 0 for value in daily) >= 2)}
    gates = {}
    for name in runner.POLICIES[1:]:
        own, guard = contrast(rows[name], rows["lifo"]), contrast(rows[name], reference)
        resources = rows[name]["costs"]["B12_overflows"] == 0 and rows[name]["costs"]["private_persistent_host_bytes_per_node"] <= 247
        gates[name] = {"vs_new_common_LIFO": own, "vs_original_separate_LIFO": guard, "resource_cap_gate": bool(resources), "positive": bool(own["quality_gate"] and guard["quality_gate"] and resources)}
    report = runner.prior("summarize", bindings)
    req(close(gates, report["gates"]) and report["any_positive"] == any(value["positive"] for value in gates.values()), "summary contrasts")
    return {"gates": gates, "strong_comparator": reference, "any_positive": any(value["positive"] for value in gates.values()),
            "source_fields": "all policy metrics/days/cost caps; authenticated original610 LIFO probabilities", "units": "macroF1 unitless; NLL nats/onset; bytes"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("stream", "fit", "evaluate", "summary"), required=True)
    parser.add_argument("--policy", choices=runner.POLICIES); parser.add_argument("--split", choices=("train", "assessment"))
    args = parser.parse_args(); req((args.mode in ("stream", "evaluate")) == (args.policy is not None) and (args.mode == "stream") == (args.split is not None), "mode arguments")
    runner.pilot.source.sources.headers.metadata.archive.establish_resources(); resources = runner.pilot.source.sources.headers.metadata.archive.resource_gate()
    head, dirty = repository_state(ROOT); req(sha(ROOT / SELF) == hashlib.sha256(committed_bytes(ROOT / SELF, ROOT, head)).hexdigest(), "replay script must be committed")
    cfg, provenance = runner.cfgload(); helper = Path(projection.__file__).relative_to(ROOT)
    helper_sha = hashlib.sha256(committed_bytes(ROOT / helper, ROOT, head)).hexdigest()
    req(sha(ROOT / helper) == helper_sha, "projection helper must be committed")
    out = BASE / stage_name(args.mode, args.policy, args.split); req(not out.exists(), "append-only replay") ; out.mkdir(parents=True)
    bindings = [file_evidence(ROOT / SELF, purpose="committed replay source"), file_evidence(ROOT / helper, purpose="frozen independent projection helper")]
    report = {"schema": "autorole.casas.pendingrecord-independent-replay.v1", "mode": args.mode, "policy": args.policy, "split": args.split, "complete": False,
              "resources": resources, "provenance": {**provenance, "replay_commit": head, "replay_sha256": sha(ROOT / SELF), "projection_helper_committed_sha256": helper_sha, "git_status": dirty.splitlines()}, "input_bindings": bindings,
              "scope": "independent saved-wire/model/metric replay; no optimizer trajectory, physical, or C re-execution claim"}
    started = time.monotonic()
    try: report.update(replay(args.mode, args.policy, args.split, cfg, bindings), complete=True)
    except Exception as error: report["terminal_error"] = type(error).__name__ + ": " + str(error)
    report.update(elapsed_seconds=time.monotonic() - started, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  artifacts=[file_evidence(item, purpose="pending-record replay artifact") for item in sorted(out.iterdir()) if item.is_file()])
    if report["elapsed_seconds"] > 25: report.update(complete=False, terminal_error="StageBudgetExceeded")
    req(len(json.dumps(plain(report))) + sum(item.stat().st_size for item in out.iterdir()) <= 8 << 20, "output cap")
    write_exclusive_json(out / "result.json", plain(report)); print(json.dumps({key: report.get(key) for key in ("mode", "complete", "terminal_error")}))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
