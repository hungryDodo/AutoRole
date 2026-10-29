#!/usr/bin/env python3
"""Independent literal replay of all eight frozen Widar header-reference fits."""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from autorole.utils.provenance import (
    committed_bytes, file_evidence, repository_state, verify_file_evidence,
    write_exclusive_json,
)
from fit_widar_reference import load_reference_inputs

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/tasks/widar_header_reference_v1.yaml"
BASE = ROOT / "outputs/p1r_activity/widar_header_reference_v1"
CASES = tuple(f"{fold}_{profile}_{arm}" for fold in ("f12", "f21")
              for profile in ("cheap", "full") for arm in ("raw", "centered"))
VALUE = np.asarray((6, 7, 8, 12), np.int64)
COUNT = np.asarray((3, 4, 5, 0), np.int64)


def req(value, message):
    if not value:
        raise ValueError(message)


def plain(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [plain(v) for v in value]
    return value


def close(left, right, label):
    if isinstance(left, dict):
        req(isinstance(right, dict) and set(left) == set(right), label + " keys")
        for key in left: close(left[key], right[key], label + "." + str(key))
    elif isinstance(left, (list, tuple)):
        req(isinstance(right, (list, tuple)) and len(left) == len(right), label + " length")
        for a, b in zip(left, right): close(a, b, label + "[]")
    elif isinstance(left, (float, np.floating)) or isinstance(right, (float, np.floating)):
        req(abs(float(left) - float(right)) <= 1e-12, label)
    else: req(left == right, label)


def evidence(path, purpose, bindings):
    item = file_evidence(Path(path), purpose=purpose)
    bindings.append(item)
    return item


def load_json(path, purpose, bindings):
    evidence(path, purpose, bindings)
    return json.loads(Path(path).read_text())


def load_npz(path, purpose, bindings):
    evidence(path, purpose, bindings)
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    value = np.exp(shifted)
    return value / value.sum(axis=1, keepdims=True)


def literal_rows(cheap, heavy, profile, arm):
    """Causal four-window transcript, reference tail, and direct centering."""
    req(cheap.dtype == np.int32 and cheap.ndim == 2 and cheap.shape[1] == 13 and len(cheap) >= 4,
        "cheap source shape")
    full = profile == "full"
    req(profile in ("cheap", "full") and arm in ("raw", "centered"), "fixed case")
    if full:
        req(heavy.dtype == np.int8 and heavy.shape == (len(cheap), 16), "heavy source shape")
        step = np.concatenate((cheap, heavy), axis=1).astype(np.float64)
    else: step = cheap.astype(np.float64)
    width = 29 if full else 13
    values = cheap[0, VALUE].astype(np.int32, copy=True)
    flags = (cheap[0, COUNT] > 0).astype(np.uint8, copy=True)
    rows = []
    direct_subtractions = 0
    for end in range(3, len(cheap)):
        part = step[end - 3:end + 1].copy()
        if arm == "centered":
            for tick in range(4):
                for j, (value, count) in enumerate(zip(VALUE, COUNT)):
                    if flags[j] and cheap[end - 3 + tick, count] > 0:
                        part[tick, value] -= values[j]
                        direct_subtractions += 1
        rows.append(np.concatenate((part.reshape(-1), values.astype(np.float64), flags.astype(np.float64))))
    X = np.asarray(rows, dtype=np.float64)
    req(X.shape == (len(cheap) - 3, 4 * width + 8), "literal reference layout")
    stream_subtractions = (sum(bool(flags[j] and cheap[tick, count] > 0)
                               for tick in range(len(cheap)) for j, count in enumerate(COUNT))
                           if arm == "centered" else 0)
    return X, values, flags, int(stream_subtractions), int(direct_subtractions)


def compiled_from_raw(raw, profile):
    raw = np.asarray(raw, np.float64)
    step = 29 if profile == "full" else 13
    req(profile in ("cheap", "full") and raw.ndim == 2 and raw.shape[1] == 4 * step + 8
        and np.isfinite(raw).all(), "raw reference matrix")
    out = raw.copy(); values = out[:, -8:-4]; flags = out[:, -4:]
    req(np.all((flags == 0) | (flags == 1)), "reference flags")
    for row in range(len(out)):
        for tick in range(4):
            for j, (value, count) in enumerate(zip(VALUE, COUNT)):
                if flags[row, j] and out[row, tick * step + count] > 0:
                    out[row, tick * step + value] -= values[row, j]
    return out


def objective(theta, phi, y, weights, ridge):
    design = np.column_stack((phi, np.ones(len(phi))))
    logit = design @ theta; shifted = logit - logit.max(1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(1, keepdims=True))
    loss = float(-np.mean(weights[y] * logp[np.arange(len(y)), y]) + .5 * ridge * np.sum(theta * theta))
    residual = np.exp(logp); residual[np.arange(len(y)), y] -= 1
    gradient = design.T @ (residual * weights[y, None] / len(y)) + ridge * theta
    return loss, gradient


def quantize(theta, phi):
    W = theta[:-1]; maximum = float(np.abs(W).max()); weight_scale = maximum / 127 if maximum else 1 / 127
    input_scale = 1 / 127
    qx = np.rint(np.clip(phi, -1, 1) / input_scale).astype(np.int8)
    qW = np.clip(np.rint(W / weight_scale), -127, 127).astype(np.int8)
    bias = np.rint(theta[-1] / (input_scale * weight_scale)).astype(np.int32)
    bound = np.abs(bias.astype(np.int64)) + 127 * np.abs(qW.astype(np.int64)).sum(0)
    req(np.all(bound <= np.iinfo(np.int32).max), "int32 accumulator bound")
    acc64 = qx.astype(np.int64) @ qW.astype(np.int64) + bias.astype(np.int64)
    req(np.all((acc64 >= np.iinfo(np.int32).min) & (acc64 <= np.iinfo(np.int32).max)), "int32 accumulators")
    return qx, qW, bias, input_scale, weight_scale, acc64.astype(np.int32)


def score(y, p, trials):
    req(y.shape == trials.shape and p.shape == (len(y), 6), "metric shapes")
    cm = np.zeros((6, 6)); values = []; per_trial = {}
    for trial in sorted(set(trials.tolist())):
        ix = trials == trial; label = y[ix]; probability = p[ix]
        req(len(np.unique(label)) == 1, "constant trial label")
        nll = float(-np.log(np.maximum(probability[np.arange(len(label)), label], 1e-12)).mean())
        values.append(nll); np.add.at(cm, (label, probability.argmax(1)), 1 / len(label))
        per_trial[str(trial)] = {"NLL_nats": nll, "rows": int(ix.sum()), "label": int(label[0])}
    den = cm.sum(0) + cm.sum(1); f1 = np.divide(2 * np.diag(cm), den, out=np.zeros(6), where=den > 0)
    return {"trial_NLL_nats": float(np.mean(values)), "macroF1": float(f1.mean()),
            "confusion": cm.tolist(), "node_trials": len(values), "per_node_trial": per_trial}


def case_arrays(inputs, profile, arm):
    data = {key: [] for key in ("X", "raw", "compiled", "labels", "repetitions", "receivers", "trials", "ends", "unit", "refs", "flags")}
    unit_costs = []
    for index, unit in enumerate(inputs["units"]):
        meta, arrays = unit["meta"], unit["arrays"]
        X, values, flags, stream, direct = literal_rows(arrays["cheap_i32"], arrays["heavy_i8"], profile, arm)
        raw, _, _, _, _ = literal_rows(arrays["cheap_i32"], arrays["heavy_i8"], profile, "raw")
        compiled = compiled_from_raw(raw, profile) if arm == "centered" else raw.copy()
        data["X"].append(X); data["raw"].append(raw); data["compiled"].append(compiled)
        n = len(X); data["labels"].extend([meta["gesture"] - 1] * n); data["repetitions"].extend([meta["repetition"]] * n)
        data["receivers"].extend([meta["receiver"]] * n); data["trials"].extend([meta["trial_id"] + "_r" + str(meta["receiver"])] * n)
        data["ends"].extend(arrays["window_ends_us"][3:].tolist()); data["unit"].extend([index] * n)
        data["refs"].append(values); data["flags"].append(flags)
        unit_costs.append(dict(**meta, readouts=n, stream_centering_subtractions=stream,
                               actual_host_direct_subtractions=direct,
                               actual_host_compiled_subtractions=direct if arm == "centered" else 0))
    result = dict(rawX=np.vstack(data["X"]), rawReferenceX=np.vstack(data["raw"]), compiledX=np.vstack(data["compiled"]),
                  labels=np.asarray(data["labels"], np.int64), repetitions=np.asarray(data["repetitions"], np.int8),
                  receivers=np.asarray(data["receivers"], np.int8), trials=np.asarray(data["trials"]),
                  window_ends_us=np.asarray(data["ends"], np.int64), row_unit=np.asarray(data["unit"], np.int32),
                  reference_values=np.stack(data["refs"]), reference_valid=np.stack(data["flags"]))
    expected = inputs["config"]["representation"]["profiles"][profile]
    req(result["rawX"].shape == (366, expected), "fixed 366 reference rows")
    return result, unit_costs


def authenticate_fit(case, bindings):
    folder = BASE / "fits" / case
    report = load_json(folder / "result.json", "completed reference fit report", bindings)
    req(report.get("complete") is True and report.get("case") == case, "completed matching fit")
    req(report.get("original_DEV_numeric_files_opened") == 0 and report.get("old_pooled_models_loaded") == 0,
        "fit scope")
    req(isinstance(report.get("input_bindings"), list) and isinstance(report.get("artifacts"), list), "fit evidence lists")
    for item in (*report["input_bindings"], *report["artifacts"]):
        verify_file_evidence(item)
    # Reports and their evidence must authenticate before any model/array archive is opened.
    required = ("float_model.npz", "quantized_model.npz", "arrays.npz", "optimization.json", "cacc.bin", "int8_head")
    names = {Path(item["path"]).name for item in report["artifacts"]}
    req(set(required) <= names, "required fit artifacts")
    return folder, report


def costs(inputs, profile, dimension, units, trainrep, model, q, folder):
    groups = {}
    for role, repetition in (("TRAIN", trainrep), ("ASSESS", 3 - trainrep)):
        selected = [unit for unit in units if unit["repetition"] == repetition]
        work = [inputs["source_work"][(u["gesture"], u["repetition"], u["receiver"])] for u in selected]
        full = profile == "full"
        groups[role] = dict(node_trials=12, whole_trials=6, records=sum(x["observed_logged_records"] for x in work),
            logged_bytes=sum(x["logged_bytes"] for x in work), initial_records=sum(x["initial_record_count"] for x in work),
            terminal_partialwindow_records=sum(x["terminal_partialwindow_records"] for x in work),
            cheap_numeric_header_field_reads=sum(x["cheap_numeric_header_field_reads"] for x in work),
            closed_windows=sum(x["windows"] for x in selected), readouts=sum(x["readouts"] for x in selected), warmup_closed_windows=36,
            heavy_jobs=sum(x["heavy_jobs"] for x in work) if full else 0,
            heavy_decode_calls=sum(x["heavy_counts"]["packet_decode_calls"] for x in work) if full else 0,
            seed_redecodes=sum(x["seed_redecode_calls"] for x in work) if full else 0,
            FFT_transforms=sum(x["heavy_counts"]["FFT_transforms"] for x in work) if full else 0,
            FFT_API_invocations=sum(x["heavy_counts"]["FFT_API_invocations"] for x in work) if full else 0,
            proposed_stream_centering_subtractions=sum(x["stream_centering_subtractions"] for x in selected),
            actual_host_direct_reconstruction_subtractions=sum(x["actual_host_direct_subtractions"] for x in selected),
            actual_host_compiled_reconstruction_subtractions=sum(x["actual_host_compiled_subtractions"] for x in selected))
    return dict(source_by_role=groups, named_reference_state_bytes=20, reference_value_copies_once_per_trial=4,
        reference_validity_checks_once_per_trial=4, reference_tail_input_dimensions=8,
        named_recent_history_bytes=208 + (64 if profile == "full" else 0),
        named_history_plus_reference_bytes=228 + (64 if profile == "full" else 0), head_MACs_per_readout=dimension * 6,
        bias_adds_per_readout=6, scaler_dimensions=dimension, scaler_subtract_divide_clip_and_RNE_per_readout_each=dimension,
        head_parameter_bytes=q[1].nbytes + q[2].nbytes, scale_parameter_bytes=16,
        scaler_float64_bytes=model["mean"].nbytes + model["std"].nbytes,
        float_model_parameter_bytes=(model["theta"].size + model["mean"].size + model["std"].size) * 8,
        host_C_executable_bytes=(folder / "int8_head").stat().st_size,
        proposed_streaming_counts_are_not_actual_host_reconstruction=True,
        unknown_components=["physical acquisition", "userspace availability", "radio energy", "MCU peakRAM", "physical cycles/latency", "actor/handover"])


def replay_case(inputs, case, bindings):
    fold, profile, arm = case.split("_")
    folder, saved = authenticate_fit(case, bindings)
    # Only authenticated producer artifacts are read below.
    model = load_npz(folder / "float_model.npz", "saved float head", bindings)
    qmodel = load_npz(folder / "quantized_model.npz", "saved quantized head", bindings)
    stored = load_npz(folder / "arrays.npz", "saved fit arrays", bindings)
    optimization = load_json(folder / "optimization.json", "saved optimizer diagnostics", bindings)
    evidence(folder / "cacc.bin", "saved C accumulators", bindings)
    arrays, unit_costs = case_arrays(inputs, profile, arm)
    close(unit_costs, saved["unit_costs"], "per-unit cost rows")
    for key in ("rawReferenceX", "compiledX", "rawX", "labels", "repetitions", "trials", "receivers", "window_ends_us", "row_unit", "reference_values", "reference_valid"):
        req(key in stored and np.array_equal(stored[key], arrays[key]), "literal " + key)
    req(np.array_equal(arrays["compiledX"], arrays["rawX"]), "direct/compiled feature parity")
    trainrep = inputs["config"]["folds"][fold]["train_repetition"]; fit = arrays["repetitions"] == trainrep
    req(saved["profile"] == profile and saved["arm"] == arm and saved["fold"] == fold
        and saved["train_repetition"] == trainrep and saved["assess_repetition"] == 3-trainrep
        and saved["train_rows"] == int(fit.sum()) and saved["assess_rows"] == int((~fit).sum())
        and saved["dimension"] == arrays["rawX"].shape[1], "case identity and denominators")
    y, X = arrays["labels"], arrays["rawX"]; theta = model["theta"].astype(np.float64)
    mean, std, weights = (model[k].astype(np.float64) for k in ("mean", "std", "class_weights"))
    counts = np.bincount(y[fit], minlength=6)
    req(theta.shape == (X.shape[1] + 1, 6) and np.array_equal(mean, X[fit].mean(0))
        and np.array_equal(std, np.maximum(X[fit].std(0), 1e-6)) and np.array_equal(weights, len(y[fit]) / (6 * counts)),
        "TRAIN-only scaler/class weights")
    phi = np.clip((X - mean) / std, -6, 6) / 6
    loss, gradient = objective(theta, phi[fit], y[fit], weights, inputs["config"]["models"]["ridge"])
    gap = float(np.sum(gradient * gradient) / (2 * inputs["config"]["models"]["ridge"]))
    close(loss, optimization["final_objective"], "objective"); close(float(np.linalg.norm(gradient)), optimization["gradient_norm"], "gradient")
    close(gap, saved["gap_upper_bound"], "gap")
    qx, W, bias, ins, ws, acc = quantize(theta, phi); pfloat = softmax(np.column_stack((phi, np.ones(len(phi)))) @ theta)
    pint8 = softmax(acc.astype(np.float64) * ins * ws)
    cq = np.rint(np.clip(np.clip((arrays["compiledX"] - mean) / std, -6, 6) / 6, -1, 1) / ins).astype(np.int8)
    cacc64 = cq.astype(np.int64) @ W.astype(np.int64) + bias.astype(np.int64); req(np.all(cacc64 == cacc64.astype(np.int32)), "compiled int32")
    cacc = cacc64.astype(np.int32)
    req(np.array_equal(qx, stored["qx"]) and np.array_equal(acc, stored["acc"]) and np.array_equal(cq, stored["compiled_qx"])
        and np.array_equal(cacc, stored["compiled_acc"]), "all q inputs/accumulators")
    req(np.array_equal(W, qmodel["W"]) and np.array_equal(bias, qmodel["bias"]), "quantized tensors")
    close(float(qmodel["input_scale"]), ins, "input scale"); close(float(qmodel["weight_scale"]), ws, "weight scale")
    req(np.allclose(pfloat, stored["pfloat"], rtol=0, atol=1e-12) and np.allclose(pint8, stored["pint8"], rtol=0, atol=1e-12), "float/int8 probabilities")
    raw_c = (folder / "cacc.bin").read_bytes(); req(raw_c == acc.astype("<i4").tobytes(), "C accumulator bytes")
    req(np.array_equal(cq, qx) and np.array_equal(cacc, acc) and np.array_equal(cacc.argmax(1), acc.argmax(1)), "compiled candidate parity")
    metrics = {}
    for role, mask in (("TRAIN", fit), ("ASSESS", ~fit)):
        metrics[role] = {kind: score(y[mask], p[mask], arrays["trials"][mask]) for kind, p in
                         (("float", pfloat), ("int8", pint8), ("uniform", np.full_like(pfloat, 1 / 6)))}
        metrics[role]["per_receiver"] = {str(r): {kind: score(y[mask & (arrays["receivers"] == r)], p[mask & (arrays["receivers"] == r)], arrays["trials"][mask & (arrays["receivers"] == r)])
            for kind, p in (("float", pfloat), ("int8", pint8))} for r in (1, 2)}
        req(metrics[role]["int8"]["node_trials"] == 12, "role trial denominator")
    guard = inputs["config"]["evaluation"]["all8_int8_guards"]
    own_guard = dict(NLL_increase_nats=metrics["ASSESS"]["int8"]["trial_NLL_nats"] - metrics["ASSESS"]["float"]["trial_NLL_nats"],
                     macroF1_loss=metrics["ASSESS"]["float"]["macroF1"] - metrics["ASSESS"]["int8"]["macroF1"])
    own_guard["passed"] = bool(own_guard["NLL_increase_nats"] <= guard["maximum_NLL_increase_vs_float_nats"] and own_guard["macroF1_loss"] <= guard["maximum_macroF1_loss_vs_float"])
    close(metrics, saved["metrics"], "metrics"); close(own_guard, saved["int8_guard"], "int8 guard")
    own_costs = costs(inputs, profile, X.shape[1], unit_costs, trainrep, model, (qx, W, bias, ins, ws, acc), folder)
    close(own_costs, saved["costs"], "costs")
    return dict(case=case, profile=profile, arm=arm, fold=fold, complete=True, flags=dict(
        literal_reference_history=True, saved_arrays_exact=True, train_only_scaler_classweights=True,
        objective_gradient_gap_exact=True, int8_tensors_and_probabilities_exact=True,
        C_accumulator_bytes_exact=True, compiled_qinput_accumulator_argmax_exact=True,
        metrics_and_costs_exact=True), gap_upper_bound=gap, int8_guard=own_guard, metrics=metrics,
        costs=own_costs, source_bindings=inputs["input_bindings"] + [x for x in bindings if x not in inputs["input_bindings"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    args = parser.parse_args(); requested = tuple(args.cases)
    req(len(requested) == len(CASES) and set(requested) == set(CASES), "all eight unique cases required")
    out = BASE / "replay"; req(not out.exists(), "append-only replay")
    out.mkdir(parents=True); started = time.monotonic(); head, dirty = repository_state(ROOT); bindings = []
    result = dict(schema="autorole.widar-header-reference-independent-replay.v1", stage="replay", complete=False,
        all_required_proofs_complete=False,
        requested_cases=list(requested), original_DEV_numeric_files_opened=0, old_pooled_models_loaded=0, new_network_requests=0,
        provenance=dict(commit=head, git_status=dirty.splitlines(), argv=sys.argv), source_bindings=bindings, case_reports=[])
    try:
        cfg = yaml.safe_load(committed_bytes(CONFIG, ROOT, head)); req(cfg["schema"] == "autorole.widar-header-reference.v1", "frozen config")
        evidence(CONFIG, "frozen matched-reference config", bindings)
        inputs = load_reference_inputs()  # The sole allowed producer import: authenticated FIT-only source arrays.
        req(inputs["config"] == cfg and len(inputs["units"]) == 24 and all(set(u["arrays"]) == {"cheap_i32", "heavy_i8", "window_ends_us"} for u in inputs["units"]), "FIT-only helper inputs")
        bindings.extend(inputs["input_bindings"])
        reports = []
        for case in requested:
            local = []
            try: reports.append(replay_case(inputs, case, local))
            except Exception as error: reports.append(dict(case=case, complete=False, error_type=type(error).__name__, error=str(error), source_bindings=local))
        result["case_reports"] = reports
        result["all_required_proofs_complete"] = len(reports) == 8 and all(x["complete"] for x in reports)
        result["complete"] = bool(result["all_required_proofs_complete"])
    except Exception as error:
        result["terminal_error"] = type(error).__name__ + ": " + str(error)
        result["case_reports"] = [dict(case=case, complete=False, error_type=type(error).__name__,
                                       error=str(error), source_bindings=[]) for case in requested]
    result.update(elapsed_seconds=time.monotonic() - started, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if result["elapsed_seconds"] > 25: result.update(complete=False, terminal_error="StageBudgetExceeded")
    req(len(json.dumps(plain(result))) <= 8 << 20, "derived output cap")
    write_exclusive_json(out / "result.json", plain(result))
    print(json.dumps({"complete": result["complete"], "cases": len(result["case_reports"]), "error": result.get("terminal_error")}))
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
