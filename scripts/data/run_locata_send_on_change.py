"""Replay fixed-node send-on-class-change reporting over the frozen R1 paid trace."""
import argparse
import csv
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/data"))
import run_locata_activity_pilot as pilot
import run_locata_paid_k1 as paid
import analyze_locata_fusion as fusion
from autorole.data import locata_audio_source as source

SCHEMA = "autorole.locata_send_on_change.v1"; CAUSAL_SCHEMA = "autorole.locata_causal_temporal.v1"
PARENT = ROOT / "outputs/p1r_spatial/locata_paid_k1_v1/analysis.json"
PARENT_SHA = "6d7203962e12b0f6daadf8ecdfb39d495a225ace0c92438c52b2d2d48d781787"
PARENT_SIZE = 93695
OUTDIR = ROOT / "outputs/p1r_spatial/locata_send_on_change_v1"
CAUSAL_OUTDIR = ROOT / "outputs/p1r_spatial/locata_causal_mean5_v1"
BASELINE = ROOT / "outputs/p1r_spatial/locata_send_on_change_v1/analysis.json"
BASELINE_SHA = "b747b450a3291b20ea2d3cc3fda68dee926e7d7d3d5ece16014201cd17f8a085"
TOTAL, NODES, CLASSES, STRIDE, INITIAL = 2975, 15, 3, 960, 12000


def _sha(path):
    return paid._sha_path(path)


def simulate(posteriors, node, decoder="raw"):
    """Selected-node-only send-on-class-change replay; labels are intentionally absent."""
    values = posteriors
    if (getattr(values, "ndim", len(getattr(values, "shape", ()))) != 3
            or values.shape[1:] != (NODES, CLASSES) or values.dtype != np.float32
            or not 0 <= node < NODES):
        raise ValueError("invalid posterior or fixed node")
    total = len(values)
    if not total:
        raise ValueError("empty posterior trace")
    if decoder not in {"raw", "causal_mean5"}: raise ValueError("unknown decoder")
    active = np.full(total, node, np.uint8); infer = np.ones(total, bool)
    prediction = np.empty(total, np.uint8); send = np.empty(total, bool); gap = np.empty(total, np.int16)
    decoded = np.empty((total, CLASSES), np.float32) if decoder == "causal_mean5" else None
    ring = np.zeros((5, CLASSES), np.float32) if decoder == "causal_mean5" else None; cursor = valid = 0; scalar_adds = 0
    delivered = None; since = 0
    for tick in range(total):
        current_p = values[tick, node]
        if decoder == "raw": current = int(current_p.argmax())
        else:
            ring[cursor] = current_p; cursor = (cursor + 1) % 5; valid = min(valid + 1, 5)
            begin = 0 if valid < 5 else cursor; summed = ring[begin].astype(np.float64)
            for offset in range(1, valid): summed += ring[(begin + offset) % 5]
            summed /= valid
            mean = summed.astype(np.float32); decoded[tick] = mean; current = int(mean.argmax())
            scalar_adds += CLASSES * (valid - 1)
        sent = tick == 0 or current != delivered
        if sent:
            delivered, since = current, 0
        else:
            since += 1
        prediction[tick], send[tick], gap[tick] = delivered, sent, since
        if prediction[tick] != current: raise ValueError("class-change hold diverged from current class")
    count = int(send.sum())
    result = {"active": active, "infer": infer, "prediction": prediction, "send": send,
            "steps_since_payload": gap,
            "costs": {"sample_values": INITIAL + STRIDE * (total - 1), "frontend_calls": total,
                      "classifier_calls": total, "payload_bytes": 12 * count + 4,
                      "send_count": count, "static_descriptor_bytes": 4, "switches": 0,
                      "comparisons": total - 1, "local_class_cache_bytes": 1,
                      "scalar_adds": scalar_adds, "divisions": CLASSES * total if decoder == "causal_mean5" else 0,
                      "buffer_writes": CLASSES * total if decoder == "causal_mean5" else 0,
                      "persistent_decoder_state_bytes": 66 if decoder == "causal_mean5" else 1,
                      "temporary_decoder_scratch_bytes": 36 if decoder == "causal_mean5" else 0}}
    if decoded is not None: result["decoded_posterior"] = decoded
    return result


def _quality_fields(row):
    return {key: row[key] for key in ("accuracy", "macro_f1", "per_class_f1", "confusion", "errors", "class_counts")}


def load_parent(path=PARENT, sha=PARENT_SHA):
    if sha != PARENT_SHA:
        raise ValueError("parent report SHA pin mismatch")
    path = Path(path).resolve()
    if path != PARENT.resolve() or path.stat().st_size != PARENT_SIZE:
        raise ValueError("parent report path or size mismatch")
    report = json.loads(pilot._read_pinned(path, sha, 256 * 1024))
    if (report.get("schema") != "autorole.locata_paid_k1.v1" or report.get("complete") is not True
            or report.get("source_pcm_opened") is not False or report.get("recording2_opened") is not False
            or report.get("recording3_opened") is not False or report.get("model_training") is not False
            or report.get("provenance_before") != report.get("provenance_after")
            or report.get("input", {}).get("sha256") != paid.MANIFEST_SHA):
        raise ValueError("parent report identity mismatch")
    rows = {(row["head"], row["policy"]): row for row in report.get("summaries", [])}
    if len(rows) != 98:
        raise ValueError("parent summary cardinality mismatch")
    static = {}
    for head in ("energy", "mlp"):
        for node in range(NODES):
            row = rows.get((head, f"static_everyready_n{node}"))
            if row is None or row.get("family") != "static_everyready":
                raise ValueError("parent static baseline missing")
            static[head, node] = row
    return report, static


def _assert_parent_parity(parent_row, run, labels, head):
    actual = pilot.metrics(labels, run["prediction"])
    actual.update(errors=int(np.count_nonzero(labels != run["prediction"])),
                  class_counts=np.bincount(labels, minlength=CLASSES).astype(int).tolist())
    if _quality_fields(parent_row) != actual:
        raise ValueError("parent static quality parity mismatch")
    _assert_common_cost(parent_row, run, head, True)
    return actual


def _assert_common_cost(cost, run, head, payload_bound):
    mac = 12 if head == "energy" else 23264
    if (cost["sample_values"] != run["costs"]["sample_values"]
            or cost["frontend_calls"] != run["costs"]["frontend_calls"]
            or cost["classifier_calls"] != run["costs"]["classifier_calls"]
            or cost["classifier_macs"] != run["costs"]["classifier_calls"] * mac
            or cost["control_bytes"] != run["costs"]["static_descriptor_bytes"]
            or cost["switches"] != 0 or cost["activation_events"] != 1
            or (payload_bound and run["costs"]["payload_bytes"] > cost["total_declared_payload_bytes"])):
        raise ValueError("parent cost parity or payload bound mismatch")


def load_baseline(path=BASELINE, sha=BASELINE_SHA):
    if sha != BASELINE_SHA: raise ValueError("baseline report SHA pin mismatch")
    path = Path(path).resolve()
    if path != BASELINE.resolve() or path.stat().st_size != 48453: raise ValueError("baseline report path or size mismatch")
    raw = pilot._read_pinned(path, sha, 256 * 1024); report = json.loads(raw)
    if (report.get("schema") != SCHEMA or report.get("complete") is not True
            or report.get("source_pcm_opened") is not False or report.get("recording2_opened") is not False
            or report.get("recording3_opened") is not False or report.get("model_training") is not False
            or report.get("provenance_before") != report.get("provenance_after")
            or report.get("input", {}).get("sha256") != paid.MANIFEST_SHA
            or report.get("parent_report", {}).get("sha256") != PARENT_SHA
            or report.get("module_sha256_before") != report.get("module_sha256_after")):
        raise ValueError("baseline report identity mismatch")
    rows = {(row["head"], row["node"]): row for row in report.get("summaries", [])}
    if len(rows) != 30 or set(rows) != {(head, node) for head in ("energy", "mlp") for node in range(NODES)}: raise ValueError("baseline row cardinality mismatch")
    return report, rows


def evaluate(trace, static, decoder="raw", baseline=None):
    cuts, labels = trace.get("cuts"), trace.get("labels")
    expected = INITIAL + STRIDE * np.arange(TOTAL, dtype=np.int64)
    if (not isinstance(cuts, np.ndarray) or not isinstance(labels, np.ndarray) or cuts.shape != (TOTAL,)
            or labels.shape != (TOTAL,) or labels.dtype != np.uint8 or np.any(labels >= CLASSES)
            or not np.array_equal(cuts, expected)):
        raise ValueError("full trace cuts or labels mismatch")
    saved, summaries = {}, []
    for head in ("energy", "mlp"):
        for node in range(NODES):
            run = simulate(trace[f"{head}_posterior"], node, decoder)
            quality = _assert_parent_parity(static[head, node], run, labels, head) if decoder == "raw" else _quality(run, labels)
            if decoder == "causal_mean5": _assert_common_cost(static[head, node], run, head, False)
            key = f"{head}__n{node}"
            for name in ("send", "infer", "prediction", "steps_since_payload", "active"):
                saved[key + "__" + name] = run[name]
            if decoder == "causal_mean5": saved[key + "__decoded_posterior"] = run["decoded_posterior"]
            mac = 12 if head == "energy" else 23264
            costs = run["costs"] if decoder == "causal_mean5" else {key: value for key, value in run["costs"].items() if key not in {"scalar_adds", "divisions", "buffer_writes", "persistent_decoder_state_bytes", "temporary_decoder_scratch_bytes"}}
            row = {"head": head, "node": node, "policy": "fixed_send_on_class_change" if decoder == "raw" else "fixed_causal_mean5_send_on_change", "family": "send_on_change" if decoder == "raw" else "causal_temporal_mean5",
                   **quality, **costs, "classifier_macs": TOTAL * mac,
                   "reporting_gap_is_not_delay_or_current_confidence": True}
            if decoder == "causal_mean5":
                raw = baseline[head, node]
                if _quality_fields(raw) != _quality_fields(static[head, node]):
                    raise ValueError("raw reporting/static comparator quality mismatch")
                row.update(raw_macro_f1=raw["macro_f1"], raw_accuracy=raw["accuracy"], raw_class1_f1=raw["per_class_f1"][1],
                           delta_macro_f1=row["macro_f1"]-raw["macro_f1"], delta_accuracy=row["accuracy"]-raw["accuracy"],
                           delta_class1_f1=row["per_class_f1"][1]-raw["per_class_f1"][1], raw_payload_bytes=raw["payload_bytes"],
                           payload_delta_bytes=row["payload_bytes"]-raw["payload_bytes"])
            summaries.append(row)
    if len(summaries) != 30:
        raise ValueError("unexpected send-on-change row count")
    return saved, summaries


def _quality(run, labels):
    value = pilot.metrics(labels, run["prediction"])
    value.update(errors=int(np.count_nonzero(labels != run["prediction"])), class_counts=np.bincount(labels, minlength=CLASSES).tolist())
    return value


def _gate(summaries, static):
    """Per-head frozen comparator: F1/accuracy/lower-node ties, then same-node payload."""
    result, any_row = {}, False
    for head in ("energy", "mlp"):
        choices = [(static[head, node], node) for node in range(NODES)]
        best, node = max(choices, key=lambda item: (item[0]["macro_f1"], item[0]["accuracy"], -item[1]))
        rows = [row for row in summaries if row["head"] == head]
        eligible = [row for row in rows if row["macro_f1"] > best["macro_f1"] + .01 and row["accuracy"] >= best["accuracy"] and row["per_class_f1"][1] >= best["per_class_f1"][1] and row["payload_bytes"] <= row["raw_payload_bytes"]]
        result[head] = {"best_static_node": node, "best_static_macro_f1": best["macro_f1"], "eligible_rows": [f"n{r['node']}" for r in eligible]}
        any_row |= bool(eligible)
    return {"any_row": any_row, "per_head": result, "f1_only_descriptive": True}


def _module_hashes():
    return {"runner": _sha(__file__),
            **{"paid_" + key: value for key, value in paid._module_hashes().items()}}


def _write_csv(fd, rows):
    fields = ["head", "node", "policy", "family", "accuracy", "macro_f1", "per_class_f1", "confusion",
              "errors", "class_counts", "sample_values", "frontend_calls", "classifier_calls", "classifier_macs",
              "payload_bytes", "send_count", "static_descriptor_bytes", "switches", "comparisons",
              "local_class_cache_bytes", "reporting_gap_is_not_delay_or_current_confidence"]
    if any("raw_macro_f1" in row for row in rows): fields += ["scalar_adds", "divisions", "buffer_writes", "persistent_decoder_state_bytes",
              "temporary_decoder_scratch_bytes", "raw_macro_f1",
              "raw_accuracy", "raw_class1_f1", "delta_macro_f1", "delta_accuracy", "delta_class1_f1",
              "raw_payload_bytes", "payload_delta_bytes"]
    with os.fdopen(fd, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise"); writer.writeheader(); writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actual", action="store_true"); parser.add_argument("--manifest")
    parser.add_argument("--manifest-sha256"); parser.add_argument("--parent-report", default=str(PARENT))
    parser.add_argument("--parent-sha256", default=PARENT_SHA); parser.add_argument("--decoder", choices=("raw", "causal_mean5"), default="raw")
    parser.add_argument("--baseline-report", default=str(BASELINE)); parser.add_argument("--baseline-sha256", default=BASELINE_SHA)
    parser.add_argument("--output-json"); parser.add_argument("--output-npz"); parser.add_argument("--output-csv")
    command = list(sys.argv[1:] if argv is None else argv); args = parser.parse_args(command)
    if not args.actual:
        print(json.dumps({"mode": "dry_run", "decoder": args.decoder, "source_pcm_opened": False, "writes_output": False, "rows": 30}))
        return 0
    if not args.manifest or args.manifest_sha256 != paid.MANIFEST_SHA:
        parser.error("actual requires the frozen full-trace manifest pin")
    outdir = OUTDIR if args.decoder == "raw" else CAUSAL_OUTDIR
    values = (args.output_json or outdir / "analysis.json", args.output_npz or outdir / "trajectories.npz", args.output_csv or outdir / "summary.csv")
    paths = [Path(value).resolve() for value in values]
    if len(set(paths)) != 3 or any(ROOT not in path.parents for path in paths) or any(path.exists() for path in paths):
        raise ValueError("outputs must be distinct absent repository paths")
    report_fd = fusion.exclusive(paths[0]); started = time.monotonic()
    result = {"schema": SCHEMA if args.decoder == "raw" else CAUSAL_SCHEMA, "decoder": args.decoder, "complete": False, "argv": command, "source_pcm_opened": False,
              "recording2_opened": False, "recording3_opened": False, "model_training": False,
              "scope": "R1 in-fit fixed-node reporting diagnostic; not novelty, role, confirmation, energy, radio, or latency evidence"}
    try:
        result["resource_gate"] = source._resources(paths[0].parent, 4 * 1024 * 1024)
        before, hashes = pilot.provenance(), _module_hashes()
        result.update(provenance_before=before, module_sha256_before=hashes)
        parent, static = load_parent(args.parent_report, args.parent_sha256)
        baseline_report, baseline = load_baseline(args.baseline_report, args.baseline_sha256) if args.decoder == "causal_mean5" else (None, None)
        trace, binding = paid.load_full_trace(args.manifest, args.manifest_sha256)
        saved, summaries = evaluate(trace, static, args.decoder, baseline)
        npz_fd, csv_fd = fusion.exclusive(paths[1]), fusion.exclusive(paths[2])
        with os.fdopen(npz_fd, "wb") as stream:
            np.savez_compressed(stream, cuts=trace["cuts"], labels=trace["labels"], **saved)
        _write_csv(csv_fd, summaries)
        result.update(input=binding, parent_report={"path": str(Path(args.parent_report).resolve()),
                      "sha256": args.parent_sha256, "size_bytes": PARENT_SIZE},
                      reporting_contract={"first_payload_mandatory": True, "posterior_bytes_per_payload": 12,
                      "static_descriptor_bytes": 4, "selected_current_posterior_only": True,
                      "sender_cache_task_class_only": args.decoder == "raw", "reliable_zero_delay_lossless_silence": True,
                      "silence_informative_no_idle_listening_cost_claim": True,
                      "reporting_gap_is_not_delay_or_current_confidence": True,
                      "local_class_cache_one_byte_is_logical_uint8_state_not_python_rss_saving": True,
                      "no_compute_or_sensing_savings": True,
                      "decoder_contract": {"selected_current_only": True, "history_ms": 200 if args.decoder == "raw" else 280, "endpoint_span_ms": 0 if args.decoder == "raw" else 80, "past_paid_mean5": args.decoder == "causal_mean5", "persistent_state_includes_last_class_cache": True, "state_and_scratch_are_logical_not_python_rss": True}}, summaries=summaries,
                      npz_artifact={"path": str(paths[1]), "sha256": _sha(paths[1]), "size_bytes": paths[1].stat().st_size},
                      csv_artifact={"path": str(paths[2]), "sha256": _sha(paths[2]), "size_bytes": paths[2].stat().st_size})
        if args.decoder == "causal_mean5":
            result["baseline_report"] = {"path": str(Path(args.baseline_report).resolve()), "sha256": args.baseline_sha256, "size_bytes": 48453}
            result["global_gate"] = _gate(summaries, static)
        after, after_hashes = pilot.provenance(), _module_hashes()
        result.update(provenance_after=after, module_sha256_after=after_hashes)
        if before != after or hashes != after_hashes:
            raise ValueError("provenance or instrument changed")
        result["complete"] = True
    except Exception as exc:
        result["terminal_error"] = f"{type(exc).__name__}: {exc}"
    result.update(elapsed_seconds=time.monotonic() - started,
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    raw = (json.dumps(result, sort_keys=True, allow_nan=False) + "\n").encode()
    if result["complete"] and len(raw) + paths[1].stat().st_size + paths[2].stat().st_size > 4 * 1024 * 1024:
        result.update(complete=False, terminal_error="output size cap exceeded")
        raw = (json.dumps(result, sort_keys=True, allow_nan=False) + "\n").encode()
    with os.fdopen(report_fd, "wb") as stream:
        stream.write(raw)
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
