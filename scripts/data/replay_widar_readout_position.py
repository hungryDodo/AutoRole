#!/usr/bin/env python3
"""Independent replay for the frozen Widar readout-position audit.

This module deliberately contains the numerical operations rather than importing the
producer's metric or cost helpers.  The executable wiring is completed against the
primary audit's retained artifact schema.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from autorole.utils.provenance import committed_bytes, file_evidence, repository_state, verify_file_evidence, write_exclusive_json
from audit_widar_readout_position import load_inputs

TIMES_US = (400000, 700000, 1000000)
ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/tasks/widar_readout_position_v1.yaml"
BASE = ROOT / "outputs/p1r_activity/widar_readout_position_v1"


def req(value, message):
    if not value:
        raise ValueError(message)


def score(labels, probabilities, trials):
    """Equal-node-trial NLL and six-class weighted confusion/F1."""
    labels = np.asarray(labels); probabilities = np.asarray(probabilities); trials = np.asarray(trials)
    req(labels.ndim == 1 and trials.shape == labels.shape and probabilities.shape == (len(labels), 6), "score shapes")
    req(np.isfinite(probabilities).all() and np.all(probabilities >= 0)
        and np.allclose(probabilities.sum(1), 1, rtol=0, atol=1e-12), "probabilities")
    confusion = np.zeros((6, 6)); per_trial = {}; losses = []
    for trial in sorted(set(trials.tolist())):
        ix = trials == trial; y = labels[ix]; p = probabilities[ix]
        req(len(np.unique(y)) == 1 and len(y) == 1, "one selected row per node trial")
        nll = float(-np.log(max(float(p[0, y[0]]), 1e-12)))
        losses.append(nll); confusion[y[0], int(p.argmax(1)[0])] += 1
        per_trial[str(trial)] = dict(NLL_nats=nll, rows=1, label=int(y[0]))
    denominator = confusion.sum(0) + confusion.sum(1)
    f1 = np.divide(2 * np.diag(confusion), denominator, out=np.zeros(6), where=denominator > 0)
    return dict(trial_NLL_nats=float(np.mean(losses)), macroF1=float(f1.mean()), confusion=confusion.tolist(),
                node_trials=len(losses), per_node_trial=per_trial)



def point_indices(arrays, fold, deadline):
    req(fold in ("f12", "f21") and deadline in TIMES_US, "fixed point")
    assess = 2 if fold == "f12" else 1
    selected = np.flatnonzero((arrays["repetitions"] == assess) & (arrays["window_ends_us"] == deadline))
    req(len(selected) == 12, "all assessment node trials")
    selected = np.asarray(sorted(selected, key=lambda row: str(arrays["trials"][row])), np.int64)
    wanted = {f"g{gesture:02d}_d{assess:02d}_r{receiver}" for gesture in range(1, 7) for receiver in (1, 2)}
    req(set(arrays["trials"][selected].tolist()) == wanted, "complete roster")
    for row in selected:
        gesture = int(arrays["labels"][row]) + 1; receiver = int(arrays["receivers"][row])
        req(arrays["trials"][row] == f"g{gesture:02d}_d{assess:02d}_r{receiver}" and receiver in (1, 2), "metadata identity")
    return selected


def point_quality(arrays, indices):
    selected = {key: np.asarray(arrays[key])[indices] for key in ("labels", "pint8", "trials", "receivers")}
    overall = score(selected["labels"], selected["pint8"], selected["trials"])
    return dict(overall=overall, per_receiver={str(receiver): score(selected["labels"][selected["receivers"] == receiver],
        selected["pint8"][selected["receivers"] == receiver], selected["trials"][selected["receivers"] == receiver]) for receiver in (1, 2)})



def prefix_cost(source, profile, deadline_us):
    """Analytical through-deadline source and processing counters for one node trial."""
    req(profile in ("cheap", "full") and deadline_us in TIMES_US, "cost case")
    arrays, meta, work = source["arrays"], source["meta"], source["work"]
    times = np.asarray(arrays["elapsed_us"]); cheap = np.asarray(arrays["cheap_i32"]); ends = np.asarray(arrays["window_ends_us"])
    k = deadline_us // 100000; dimension = 60 if profile == "cheap" else 124
    req(times.dtype == np.int64 and times.shape == (meta["records"],) and times[0] == 0 and np.all(np.diff(times) >= 0), "source times")
    req(cheap.dtype == np.int32 and cheap.shape == (meta["windows"], 13) and len(ends) >= k
        and np.array_equal(ends, np.arange(1, len(ends) + 1) * 100000), "source windows")
    req(work["logged_bytes"] == meta["records"] * 215, "fixed record bytes")
    captured = int(np.searchsorted(times, deadline_us, side="right")); initial = int(np.count_nonzero(times == 0)); packets = int(cheap[:k, 0].sum())
    req(captured == initial + packets, "initial plus prefix packets")
    full = profile == "full"; jobs = k if full else 0; decodes = packets + k if full else 0; reads = k - 3
    return dict(captured_records=captured, logged_bytes=215 * captured, initial_records=initial, window_packets=packets,
        cheap_numeric_header_field_reads=6 * captured, closed_windows=k, warmup_windows=3, scheduled_head_readouts=reads,
        heavy_jobs=jobs, heavy_packet_decode_calls=decodes, seed_redecodes=k - 1 if full else 0,
        FFT_transforms=60 * jobs, FFT_API_invocations=jobs, energy_real_multiplications=180 * decodes,
        energy_real_additions=179 * decodes, conjugate_real_multiplications=240 * decodes,
        conjugate_real_addsubtract=120 * decodes, normalization_real_divisions=120 * decodes,
        taper_real_multiplications=12000 * jobs, head_MACs=dimension * 6 * reads, bias_adds=6 * reads,
        scaler_coordinates=dimension * reads, scaler_fixedscale_coordinates=dimension * reads,
        quantizer_RNE_coordinates=dimension * reads, reference_value_copies=4, reference_validity_checks=4)


def compare_groups(groups, thresholds):
    lookup = {(group["fold"], group["profile"], group["deadline_us"]): group for group in groups}; result = {}
    for fold in ("f12", "f21"):
        points = {}
        for deadline in TIMES_US:
            cheap = lookup[fold, "cheap", deadline]["quality"]["overall"]; full = lookup[fold, "full", deadline]["quality"]["overall"]
            repetition = 2 if fold == "f12" else 1; paired = []
            for gesture in range(1, 7):
                trial = f"g{gesture:02d}_d{repetition:02d}"
                delta = sum(cheap["per_node_trial"][trial + f"_r{rx}"]["NLL_nats"] - full["per_node_trial"][trial + f"_r{rx}"]["NLL_nats"] for rx in (1, 2)) / 2
                paired.append(dict(trial_id=trial, cheap_minus_full_NLL_gain_nats=delta))
            points[str(deadline)] = dict(cheap_NLL_nats=cheap["trial_NLL_nats"], full_NLL_nats=full["trial_NLL_nats"],
                cheap_minus_full_NLL_gain_nats=cheap["trial_NLL_nats"] - full["trial_NLL_nats"], cheap_macroF1=cheap["macroF1"],
                full_macroF1=full["macroF1"], cheap_minus_full_F1_loss=cheap["macroF1"] - full["macroF1"], paired_wholetrial=paired)
        early, late = points["400000"], points["1000000"]
        nll_gain = early["full_NLL_nats"] - late["full_NLL_nats"]; f1_loss = early["full_macroF1"] - late["full_macroF1"]
        flags = dict(later_full_NLL_gain=nll_gain >= thresholds["minimum_full_NLL_gain_t04_to_t10_nats"],
            later_full_F1_guard=f1_loss <= thresholds["maximum_full_F1_loss_t04_to_t10"],
            late_full_overcheap_NLL=late["cheap_minus_full_NLL_gain_nats"] >= thresholds["minimum_cheap_minus_full_NLL_at_t10_nats"],
            late_full_overcheap_F1=late["cheap_minus_full_F1_loss"] <= thresholds["maximum_full_F1_loss_vs_cheap_t10"],
            late_full_minimum_F1=late["full_macroF1"] >= thresholds["minimum_full_F1_t10"])
        full_nll = [points[str(t)]["full_NLL_nats"] for t in TIMES_US]; full_f1 = [points[str(t)]["full_macroF1"] for t in TIMES_US]
        result[fold] = dict(points=points, full_NLL_gain_t04_to_t10_nats=nll_gain, full_F1_loss_t04_to_t10=f1_loss,
            support_flags=flags, support=all(flags.values()), full_NLL_monotone_nonincreasing=all(a >= b for a, b in zip(full_nll, full_nll[1:])),
            full_F1_monotone_nondecreasing=all(a <= b for a, b in zip(full_f1, full_f1[1:])))
    return result


def plain(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)): return [plain(item) for item in value]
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


def state(profile):
    dimension = 60 if profile == "cheap" else 124
    return dict(named_reference_bytes=20, named_recent_history_bytes=208 + (64 if profile == "full" else 0),
        named_history_plus_reference_bytes=228 + (64 if profile == "full" else 0), head_parameter_bytes=6 * dimension + 24,
        scaler_float64_bytes=16 * dimension, scale_parameter_bytes=16, head_input_int8_bytes=dimension,
        accumulator_payload_bytes=24)


def replay(inputs):
    groups = []; collected = []
    for case_index, (case, item) in enumerate(inputs["cases"].items()):
        fold, profile, arm = case.split("_"); req(arm == "raw", "raw-only case")
        arrays = item["arrays"]
        for deadline in TIMES_US:
            indices = point_indices(arrays, fold, deadline); quality = point_quality(arrays, indices); rows = []
            for index in indices:
                key = str(arrays["trials"][index]); req(key in inputs["sources"], "FIT source roster")
                rows.append(dict(member_key=key, **prefix_cost(inputs["sources"][key], profile, deadline)))
                collected.append(dict(case_index=case_index, deadline_us=deadline, labels=int(arrays["labels"][index]),
                    repetitions=int(arrays["repetitions"][index]), receivers=int(arrays["receivers"][index]), trials=str(arrays["trials"][index]),
                    source_row_index=int(index), probabilities=np.asarray(arrays["pint8"][index], np.float64)))
            totals = {key: sum(row[key] for row in rows) for key in rows[0] if key != "member_key"}
            groups.append(dict(case=case, fold=fold, profile=profile, deadline_us=deadline, quality=quality,
                costs=dict(execution_totals=totals, state_per_node=state(profile)), per_node_costs=rows,
                source_row_indices=indices.tolist()))
    arrays = dict(case_index=np.asarray([row["case_index"] for row in collected], np.int8),
        deadline_us=np.asarray([row["deadline_us"] for row in collected], np.int64), labels=np.asarray([row["labels"] for row in collected], np.int64),
        repetitions=np.asarray([row["repetitions"] for row in collected], np.int8), receivers=np.asarray([row["receivers"] for row in collected], np.int8),
        trials=np.asarray([row["trials"] for row in collected]), source_row_index=np.asarray([row["source_row_index"] for row in collected], np.int64),
        probabilities=np.asarray([row["probabilities"] for row in collected], np.float64))
    req(len(groups) == 12 and len(collected) == 144, "all fixed point rows")
    contrasts = compare_groups(groups, inputs["config"]["evaluation"]["support_bothfolds_required"])
    return groups, arrays, contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.parse_args()
    out = BASE / "replay"; req(not out.exists(), "append-only replay"); out.mkdir(parents=True)
    started = time.monotonic(); head, dirty = repository_state(ROOT); bindings = []
    result = dict(schema="autorole.widar-readout-position-independent-replay.v1", stage="replay", complete=False,
        all_required_proofs_complete=False, original_DEV_numeric_files_opened=0, old_pooled_models_loaded=0, new_fits=0,
        new_network_requests=0, source_bindings=bindings, provenance=dict(commit=head, git_status=dirty.splitlines(), argv=sys.argv))
    try:
        cfg = yaml.safe_load(committed_bytes(CONFIG, ROOT, head)); req(cfg["schema"] == "autorole.widar-readout-position.v1", "frozen config")
        bindings.append(file_evidence(CONFIG, purpose="frozen readout-position config"))
        inputs = load_inputs()  # The only allowed producer import; it authenticates FIT-only source/prediction archives.
        req(inputs["config"] == cfg and len(inputs["cases"]) == 4 and len(inputs["sources"]) == 24, "authenticated fixed inputs")
        bindings.extend(inputs["input_bindings"])
        primary_path = BASE / "primary" / "result.json"; bindings.append(file_evidence(primary_path, purpose="primary audit report"))
        primary = json.loads(primary_path.read_text()); req(primary.get("complete") is True and len(primary.get("groups", ())) == 12, "completed primary")
        req(primary.get("original_DEV_numeric_files_opened") == 0 and primary.get("new_fits") == 0
            and primary.get("parameter_archives_opened") == 0 and primary.get("centered_archives_opened") == 0, "primary scope")
        for item in primary.get("input_bindings", ()): verify_file_evidence(item)
        point = primary.get("point_arrays"); req(isinstance(point, dict), "point array evidence"); verify_file_evidence(point)
        bindings.append(file_evidence(point["path"], purpose="authenticated selected primary rows"))
        with np.load(point["path"], allow_pickle=False) as archive:
            saved_rows = {key: archive[key].copy() for key in archive.files}
        groups, own_rows, contrasts = replay(inputs)
        req(set(saved_rows) == set(own_rows), "point array columns")
        for key in own_rows: req(np.array_equal(saved_rows[key], own_rows[key]), "point rows " + key)
        close(groups, primary["groups"], "all quality/cost groups"); close(contrasts, primary["contrasts"], "contrasts/support")
        req(primary["case_order"] == list(inputs["cases"]) and primary["selected_rows"] == 144 and primary["points_percase"] == 3, "primary cardinality")
        result.update(complete=True, all_required_proofs_complete=True, groups=groups, contrasts=contrasts,
            support_bothfolds=all(row["support"] for row in contrasts.values()), point_rows_exact=True,
            primary_groups_quality_prefix_costs_contrasts_support_exact=True,
            flags=dict(exact_12_assessment_nodes_every_case_time=True, metadata_exact=True, trial_equal_scores_exact=True,
                per_receiver_scores_exact=True, paired_wholetrial_contrasts_exact=True, prefix_costs_exact=True,
                support_flags_exact=True, no_model_centered_or_DEV_archives_opened=True),
            scope="Shared authentication plus independent row selection, scoring, prefix accounting, and comparisons; not native optimizer, full CPU, physical energy, latency, RAM, or role confirmation.")
    except Exception as error:
        result["terminal_error"] = type(error).__name__ + ": " + str(error)
    result.update(elapsed_seconds=time.monotonic() - started, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if result["elapsed_seconds"] > 25: result.update(complete=False, all_required_proofs_complete=False, terminal_error="StageBudgetExceeded")
    req(len(json.dumps(plain(result))) <= 8 << 20, "derived output cap")
    write_exclusive_json(out / "result.json", plain(result))
    print(json.dumps({key: result.get(key) for key in ("complete", "support_bothfolds", "terminal_error")}))
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
