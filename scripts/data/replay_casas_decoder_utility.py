#!/usr/bin/env python3
"""Independent, committed-source replay of one CASAS decoder-utility arm."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

# Set before NumPy/SciPy are transitively imported by the runner.
for _thread_env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_env, "1")

import numpy as np

import run_casas_decoder_utility as utility
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state, write_exclusive_json


ROOT, BASE = utility.ROOT, utility.BASE
NODES, CLASSES, BOUNDS = 31, 11, (31, 31, 30, 30, 1023, 1023)
SELF = Path(__file__).relative_to(ROOT).as_posix()


def req(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def log_probs(logits):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def sources(scene_ticks):
    """Independently derive each node's last public 2t/2t+1 source tick."""
    scene_ticks = np.asarray(scene_ticks, dtype=np.int64)
    clock = np.arange(86400, dtype=np.int64)
    out = np.empty((len(scene_ticks), NODES), np.int64)
    for node in range(NODES):
        eligible = clock[((2 * clock) % NODES == node) | ((2 * clock + 1) % NODES == node)]
        pos = np.searchsorted(eligible, scene_ticks, side="right") - 1
        out[:, node] = np.where(pos >= 0, eligible[np.maximum(pos, 0)], -1)
    return out


def history(on, off):
    """Manual causal 30-tick prefix sums and last-positive-event ages."""
    def one(values):
        prefix = np.vstack((np.zeros((1, NODES), np.uint64), np.cumsum(values, axis=0, dtype=np.uint64)))
        rolling = (prefix[1:] - prefix[np.maximum(np.arange(len(values)) + 1 - 30, 0)]).astype(np.uint32)
        age = np.empty(values.shape, np.uint8); last = np.full(NODES, -30, np.int64)
        for tick in range(len(values)):
            last[values[tick] > 0] = tick
            age[tick] = np.minimum(tick - last, 30)
        return age, rolling
    age_on, rolling_on = one(on); age_off, rolling_off = one(off)
    return (on, off, age_on, age_off, rolling_on, rolling_off)


def encoder_features(hist, coords, use_history):
    rows, nodes = coords[:, 0], coords[:, 1]
    columns = [np.minimum(value[rows, nodes], bound) / bound for value, bound in zip(hist, BOUNDS)]
    result = np.column_stack(columns + [nodes == node for node in range(NODES)]).astype(np.float64)
    if not use_history:
        result[:, 2:6] = 0.
    return result


def receiver_features(obs):
    on, off, known, cache = (np.asarray(obs[key]) for key in ("observed_on", "observed_off", "current_known", "context_cache"))
    count = len(on); result = np.zeros((count, NODES, 26), np.float64)
    result[:, :, 0] = np.minimum(on, 31) / 31
    result[:, :, 1] = np.minimum(off, 31) / 31
    result[:, :, 2] = known
    for dest, key, bound, default in ((3, "history_age_on", 30, 0), (4, "history_age_off", 30, 0),
                                      (5, "history_rolling_on", 1023, 0), (6, "history_rolling_off", 1023, 0),
                                      (8, "history_source_age", 30, 30), (9, "context_source_age", 30, 30)):
        result[:, :, dest] = np.minimum(obs.get(key, np.full(on.shape, default)), bound) / bound
    result[:, :, 7] = obs.get("history_known_fraction", np.zeros(on.shape))
    for code in range(16):
        result[:, :, 10 + code] = (cache != 255) & (cache == code)
    return result.reshape(count, 806)


def decoder_logits(model, features):
    scaled = np.clip((features - model["mean"]) / model["std"], -6., 6.) / 6.
    return np.column_stack((scaled, np.ones(len(features)))) @ model["theta"]


def teacher_targets(model, features, labels, scene_rows, node_rows):
    """Literal 806-field counterfactuals, independent of production deltas."""
    logits = decoder_logits(model, features); result = np.empty((len(scene_rows), CLASSES))
    for node in range(NODES):
        where = np.flatnonzero(node_rows == node)
        if not len(where):
            continue
        rows, start = scene_rows[where], node * 26 + 10
        changed = np.broadcast_to(features[rows, None], (len(rows), CLASSES, 806)).copy()
        changed[:, :, start:start + 16] = 0.
        changed[np.arange(len(rows))[:, None], np.arange(CLASSES)[None], start + np.arange(CLASSES)[None]] = 1.
        scaled = np.clip((changed - model["mean"]) / model["std"], -6., 6.) / 6.
        changed_logits = scaled @ model["theta"][:-1] + model["theta"][-1]
        lp = log_probs(changed_logits)
        result[where] = lp[np.arange(len(rows))[:, None], np.arange(CLASSES), labels[rows, None]]
    return np.exp(log_probs(result))


def objective(theta, design, targets, weights, ridge):
    lp = log_probs(design @ theta)
    value = -np.mean(weights * np.sum(targets * lp, axis=1)) + .5 * ridge * np.sum(theta * theta)
    gradient = design.T @ ((np.exp(lp) - targets) * (weights / len(design))[:, None]) + ridge * theta
    return float(value), gradient


def quantized(model):
    weights, bias = model["theta"][:-1], model["theta"][-1]
    maximum = float(np.abs(weights).max())
    scale = maximum / 127. if maximum else 1. / 127.
    W = np.clip(np.rint(weights / scale), -127, 127).astype(np.int8)
    b = np.rint(bias / ((1. / 127.) * scale)).astype(np.int32)
    return W, b


def tables(model):
    result = []
    for column, bound in enumerate(BOUNDS):
        raw = np.arange(bound + 1, dtype=np.float64) / bound
        value = np.clip((raw - model["mean"][column]) / model["std"][column], -6., 6.) / 6.
        result.append(np.rint(np.clip(value, -1., 1.) * 127).astype(np.int8))
    for column in range(6, 37):
        raw = np.arange(2, dtype=np.float64)
        value = np.clip((raw - model["mean"][column]) / model["std"][column], -6., 6.) / 6.
        result.append(np.rint(np.clip(value, -1., 1.) * 127).astype(np.int8))
    return result


def int8_codes(model, X, use_history):
    lookup = tables(model); qx = np.empty(X.shape, np.int8)
    for column, bound in enumerate(BOUNDS):
        index = np.rint(X[:, column] * bound).astype(np.int64)
        qx[:, column] = lookup[column][0 if (not use_history and column >= 2) else index]
    for column in range(6, 37): qx[:, column] = lookup[column][X[:, column].astype(np.int64)]
    W, bias = quantized(model)
    accum = qx.astype(np.int64) @ W.astype(np.int64) + bias.astype(np.int64)
    req(np.all((accum >= np.iinfo(np.int32).min) & (accum <= np.iinfo(np.int32).max)), "int32 accumulator bound")
    return qx, accum.astype(np.int32).argmax(axis=1).astype(np.uint8)


def replace_codes(features, cache):
    out = features.copy().reshape(-1, NODES, 26); out[:, :, 10:] = 0
    for code in range(CLASSES): out[:, :, 10 + code] = cache == code
    return out.reshape(-1, 806)


def model(path):
    value = json.loads(Path(path).read_text())
    for key in ("theta", "mean", "std", "row_weights"): value[key] = np.asarray(value[key], np.float64)
    return value


def replay(arm, bindings):
    prepared_report = utility.prior("prepare_" + arm, bindings)
    utility.prior("evaluate_" + arm, bindings)
    teacher_report, edge = utility.pilot.prior("receiver_" + arm); bindings.append(edge)
    teacher = utility.pilot.model_read(utility.pilot.BASE / ("receiver_" + arm) / "model.json")
    training_path = BASE / ("prepare_" + arm) / "training.npz"
    joint_path = BASE / ("evaluate_" + arm) / "joint_predictions.npz"
    bindings.extend((file_evidence(training_path, purpose="saved utility training rows"), file_evidence(joint_path, purpose="saved joint predictions")))
    with np.load(training_path, allow_pickle=False) as z: saved = {key: z[key].copy() for key in z.files}
    cfg, _ = utility.cfgload()
    path = ROOT / cfg["source"]["path"]
    req(sha(path) == cfg["source"]["sha256"], "source archive identity")
    bindings.append(file_evidence(path, purpose="first-ten-day authenticated source interval"))
    on, off = (utility.interval(path, key, (NODES,)) for key in ("on_counts", "off_counts"))
    labels_all, scored = (utility.interval(path, key, ()) for key in ("target_ids", "scored_mask"))
    scenes, labels = np.flatnonzero(scored), labels_all[scored].astype(np.int64)
    trace_path = utility.pilot.BASE / ("receiver_" + arm) / "trace.npz"
    bindings.append(file_evidence(trace_path, purpose="authenticated original receiver trace"))
    with np.load(trace_path, allow_pickle=False) as z: obs = {key: z[key][scenes].copy() for key in utility.OBS_KEYS if key in z.files}
    features = receiver_features(obs); source = sources(scenes); valid = source >= 0
    sr, nr = np.nonzero(valid); coords = np.column_stack((source[valid], nr)).astype(np.int64)
    hist = history(on.astype(np.uint16), off.astype(np.uint16))
    X = encoder_features(hist, coords, arm == "HIST")
    req(np.array_equal(features, saved["original_features"]), "receiver feature reconstruction")
    req(np.array_equal(source[valid], saved["source_ticks"][valid]) and np.all(saved["source_ticks"][~valid] < 0) and np.array_equal(coords, saved["source_coords"]), "source coordinates")
    req(np.array_equal(scenes, saved["scene_ticks"]) and np.array_equal(sr, saved["scene_rows"]) and np.array_equal(nr, saved["node_rows"]), "scene or row coordinates")
    req(np.array_equal(obs["context_cache"], saved["original_cache"]), "cached codes")
    req(np.array_equal(valid, obs["context_cache"] != 255) and np.array_equal(np.where(valid, np.minimum(scenes[:, None] - source, 30), 30), obs["context_source_age"]), "source cache ages")
    req(np.array_equal(labels, saved["labels_private"]) and np.array_equal(X, saved["X"]), "private labels or encoder features")
    old, old_edge = utility.pilot.encoder(arm); bindings.append(old_edge)
    _, old_codes = int8_codes(old, X, arm == "HIST")
    req(np.array_equal(old_codes, obs["context_cache"][valid]), "own-source original encoder cache")
    counts = np.bincount(labels, minlength=CLASSES); scene_weights = len(labels) / (CLASSES * counts[labels])
    weights = scene_weights[sr]; weights /= weights.mean()
    req(np.allclose(scene_weights, saved["scene_weights"], rtol=1e-14, atol=1e-14) and np.allclose(weights, saved["row_weights"], rtol=1e-14, atol=1e-14), "row weights")
    soft = teacher_targets(teacher, features, labels, sr, nr)
    req(np.allclose(soft, saved["soft_targets"], rtol=2e-13, atol=2e-14), "teacher soft targets")
    entropy = float(-np.mean(np.sum(soft * np.log(np.maximum(soft, 1e-300)), axis=1)))
    req(prepared_report["rows"] == len(X) and prepared_report["scenes"] == len(scenes) and prepared_report["uninitialized_rows"] == int((~valid).sum())
        and prepared_report["teacher_sha256"] == sha(utility.pilot.BASE / ("receiver_" + arm) / "model.json")
        and np.isclose(prepared_report["target_mean_entropy_nats"], entropy, rtol=2e-13, atol=2e-14)
        and prepared_report["target_argmax_histogram"] == np.bincount(saved["soft_targets"].argmax(1), minlength=CLASSES).tolist()
        and prepared_report["costs"] == {"teacher_counterfactual_alternatives": len(X) * CLASSES, "teacher_fused_classes": CLASSES,
                                          "teacher_replaced_features": 16, "source_history_node_updates": 86400 * NODES}, "prepare report")
    saved_argmax = saved["soft_targets"].argmax(1)
    literal_argmax = soft.argmax(1)
    maximum_regret = float(np.max(soft.max(1)-soft[np.arange(len(soft)), saved_argmax]))
    req(maximum_regret <= 2e-14, "saved target argmax outside independent numerical maximum")
    runtime_codes, float_codes = {}, {}
    scalers = []
    for objective_name in utility.OBJECTIVES:
        name = "fit_" + arm + "_" + objective_name
        utility.prior(name, bindings)
        fitted = model(BASE / name / "model.json")
        runtime = BASE / name / "runtime.npz"; bindings.append(file_evidence(runtime, purpose="saved student int8 runtime"))
        targets = soft if objective_name == "decoder_utility_soft" else np.eye(CLASSES)[labels[sr]]
        mean, std = X.mean(axis=0), np.maximum(X.std(axis=0), 1e-6)
        req(np.array_equal(fitted["mean"], mean) and np.array_equal(fitted["std"], std), "student frozen scaler")
        actual_weights = saved["row_weights"] / saved["row_weights"].mean()
        req(np.allclose(fitted["row_weights"], actual_weights, rtol=1e-14, atol=1e-14), "student normalized weights")
        design = np.column_stack((np.clip((X - mean) / std, -6., 6.) / 6., np.ones(len(X))))
        value, gradient = objective(fitted["theta"], design, targets, actual_weights, .001)
        norm, gap = float(np.linalg.norm(gradient)), float(np.sum(gradient * gradient) / .002)
        req(np.isclose(value, fitted["final_objective"], rtol=2e-12, atol=2e-13) and np.isclose(norm, fitted["gradient_norm"], rtol=2e-12, atol=2e-13) and np.isclose(gap, fitted["gap_upper_bound"], rtol=2e-12, atol=2e-13) and fitted["success"] and gap <= 1e-6, "student certificate")
        W, bias = quantized(fitted)
        with np.load(runtime, allow_pickle=False) as z:
            req(np.array_equal(W, z["W"]) and np.array_equal(bias, z["bias"]), "head quantization")
            for index, table in enumerate(tables(fitted)): req(np.array_equal(table, z["lut_" + str(index)]), "frontend LUT")
        logits = design @ fitted["theta"]
        probability = np.exp(logits-logits.max(1, keepdims=True))
        probability /= probability.sum(1, keepdims=True)
        float_codes[objective_name] = probability.argmax(1).astype(np.uint8)
        _, runtime_codes[objective_name] = int8_codes(fitted, X, arm == "HIST")
        scalers.append((mean, std))
    req(np.array_equal(scalers[0][0], scalers[1][0]) and np.array_equal(scalers[0][1], scalers[1][1]), "hard soft scalers")
    base_lp = log_probs(decoder_logits(teacher, features)); logq = np.log(np.maximum(soft, 1e-300)); scores = {}
    with np.load(joint_path, allow_pickle=False) as z: recorded = {key: z[key].copy() for key in z.files}
    cache_sets = {"original": saved["original_cache"]}
    for objective_name in utility.OBJECTIVES:
        for kind, codes in (("float", float_codes[objective_name]), ("int8", runtime_codes[objective_name])):
            cache = saved["original_cache"].copy(); cache[valid] = codes; cache_sets[objective_name + "_" + kind] = cache
    for name, cache in cache_sets.items():
        changed = replace_codes(features, cache)
        req(np.array_equal(changed.reshape(-1, NODES, 26)[:, :, :10], features.reshape(-1, NODES, 26)[:, :, :10]) and np.array_equal(cache[~valid], saved["original_cache"][~valid]), "noncode or unknown changed")
        lp = log_probs(decoder_logits(teacher, changed)); nll = -lp[np.arange(len(labels)), labels]
        req(np.allclose(lp, recorded[name], rtol=2e-13, atol=2e-14) and np.array_equal(cache, recorded[name + "_cache"]), "saved joint output")
        selected, old = cache[valid], saved["original_cache"][valid]
        one = -base_lp[sr, labels[sr]] + logq[np.arange(len(sr)), old] - logq[np.arange(len(sr)), selected]
        scores[name] = {"joint_classbalanced_NLL_nats_per_training_onset": float(np.mean(scene_weights * nll)), "joint_unweighted_NLL_nats_per_training_onset": float(nll.mean()), "single_node_replacement_classbalanced_NLL_nats_per_valid_row": float(np.mean(weights * one))}
    report = json.loads((BASE / ("evaluate_" + arm) / "result.json").read_text())
    req(all(np.isclose(scores[key][metric], report["scores"][key][metric], rtol=2e-12, atol=2e-13) for key in scores for metric in scores[key]), "all scores")
    hard, utility_nll, original = (scores[key]["joint_classbalanced_NLL_nats_per_training_onset"] for key in ("aligned_hard_class_int8", "decoder_utility_soft_int8", "original"))
    gate = utility_nll <= hard - .01 and utility_nll <= original - .01
    gate_key = "HIST_primary_gate" if arm == "HIST" else "CUR_descriptive_same_contrast"
    req(gate == report[gate_key], "saved gate")
    return {"arm": arm, "prepared_fields_exact_except_negative_unknown_source_sentinel": True,
            "initialized_sources_exact_and_unknown_mask_negative": True, "teacher_targets_exact": True,
            "saved_target_histogram_exact_from_saved_array": True,
            "literal_target_argmax_mismatch_rows_at_numerical_ties": int(np.count_nonzero(saved_argmax != literal_argmax)),
            "maximum_independent_probability_regret_of_saved_argmax": maximum_regret,
            "original_own_source_encoder_cache_exact": True, "both_student_certificates_exact": True,
            "runtime_head_and_all_37_luts_exact": True, "float_and_int8_caches_logprobabilities_scores_and_gate_exact": True,
            "gate": bool(gate), "scores": scores, "scope": "independent Python math replay; no optimizer trajectory or C-runtime proof claim"}


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--arm", choices=utility.ARMS, required=True)
    arm = parser.parse_args().arm
    utility.pilot.source.sources.headers.metadata.archive.establish_resources()
    resource_gate = utility.pilot.source.sources.headers.metadata.archive.resource_gate()
    head, dirty = repository_state(ROOT)
    req(sha(ROOT / SELF) == hashlib.sha256(committed_bytes(ROOT / SELF, ROOT, head)).hexdigest(), "replay script must be committed")
    cfg, provenance = utility.cfgload()
    _ = cfg
    out = BASE / ("replay_" + arm); req(not out.exists(), "append-only replay exists"); out.mkdir(parents=True)
    bindings = [file_evidence(ROOT / SELF, purpose="committed independent replay source")]; started = time.monotonic()
    report = {"schema": "autorole.casas.decoder-utility-replay.v1", "stage": "replay_" + arm, "complete": False,
              "provenance": {**provenance, "replay_commit": head, "replay_sha256": sha(ROOT / SELF), "git_status": dirty.splitlines()},
              "resources": resource_gate, "input_bindings": bindings}
    try: report.update(replay(arm, bindings), complete=True)
    except Exception as error: report["terminal_error"] = type(error).__name__ + ": " + str(error)
    report.update(elapsed_seconds=time.monotonic() - started, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  artifacts=[file_evidence(p, purpose="utility replay artifact") for p in sorted(out.iterdir()) if p.is_file()])
    if report["elapsed_seconds"] > 25: report.update(complete=False, terminal_error="StageBudgetExceeded")
    req(len(json.dumps(utility.pilot.plain(report))) + sum(p.stat().st_size for p in out.iterdir()) <= 8 << 20, "replay output cap")
    write_exclusive_json(out / "result.json", utility.pilot.plain(report))
    print(json.dumps({key: report.get(key) for key in ("stage", "complete", "terminal_error", "gate")}))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
