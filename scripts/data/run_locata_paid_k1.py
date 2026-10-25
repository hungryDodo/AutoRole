"""Replay frozen R1 LOCATA posteriors under declared paid K=1 controls.

This is an exploratory R1 opportunity screen, not model fitting, PCM decoding, or
an efficacy/energy/radio claim.
"""
import argparse
import csv
import hashlib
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
import analyze_locata_fusion as fusion
from autorole.data import locata_audio_source as source

try:
    import locata_k1_oracle
except ImportError:  # The separately owned oracle helper is required only for --actual.
    locata_k1_oracle = None

SCHEMA = "autorole.locata_paid_k1.v1"
MANIFEST_SHA = "05e46fb3e1bfea9f6b8b1835fa50925ba55720a39acd1bcdb3e8375191093803"
TOTAL, NODES, CLASSES, HISTORY, STRIDE, INITIAL_SAMPLES = 2975, 15, 3, 10, 960, 12000
POSTERIOR_BYTES, ACTIVATION_BYTES = 12, 4
REQUIRED_MEMBERS = ("cuts", "labels", "energy_posterior", "mlp_posterior",
                    "energy_predictions", "mlp_predictions")


def _sha_path(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(65536):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path, expected, cap=512 * 1024):
    raw = pilot._read_pinned(path, expected, cap)
    return json.loads(raw)


def _inside(path):
    value = Path(path).resolve()
    if ROOT != value and ROOT not in value.parents:
        raise ValueError("artifact lies outside repository")
    return value


def _artifact(path, binding, cap=8 * 1024 * 1024):
    value = _inside(path)
    if value.stat().st_size != binding.get("size_bytes") or value.stat().st_size > cap:
        raise ValueError("artifact size mismatch")
    if _sha_path(value) != binding.get("sha256"):
        raise ValueError("artifact SHA-256 mismatch")
    return value


def _same_identity(first, later):
    keys = ("input", "source_verification", "model_bindings", "semantic_bindings")
    if any(later.get(key) != first.get(key) for key in keys):
        raise ValueError("trace source/model/semantic identity mismatch")
    if (later.get("source_pcm_opened") is not True or later.get("recording2_opened") is not False
            or later.get("recording3_opened") is not False or later.get("model_training") is not False):
        raise ValueError("trace scope flags mismatch")


def load_full_trace(manifest_path, manifest_sha=MANIFEST_SHA):
    """Load only the six declared non-feature members from the pinned 47-part trace."""
    manifest_path = _inside(manifest_path)
    manifest = _read_json(manifest_path, manifest_sha, 512 * 1024)
    chunks = manifest.get("chunks")
    if (manifest.get("schema") != "autorole.locata_continuous_trace_full.v1"
            or manifest.get("complete") is not True or manifest.get("model_training") is not False
            or manifest.get("source_pcm_opened") is not True
            or manifest.get("recording2_opened") is not False or manifest.get("recording3_opened") is not False
            or not isinstance(chunks, list) or len(chunks) != 47):
        raise ValueError("full trace manifest identity mismatch")
    collected = {name: [] for name in REQUIRED_MEMBERS}
    first_report = None
    previous = None
    for index, chunk in enumerate(chunks):
        start, count = chunk.get("start_index"), chunk.get("count")
        if not isinstance(start, int) or not isinstance(count, int) or start != sum(len(x) for x in collected["cuts"]):
            raise ValueError("noncontiguous trace chunks")
        report_binding, npz_binding = chunk.get("report", {}), chunk.get("npz_artifact", {})
        report_path = _artifact(ROOT / report_binding.get("path", ""), report_binding)
        report = _read_json(report_path, report_binding.get("sha256"))
        if report.get("schema") != "autorole.locata_continuous_trace.v1" or report.get("complete") is not True:
            raise ValueError("incomplete trace report")
        cohort = report.get("cohort", {"start_index": 0, "count": 64, "total": TOTAL})
        if cohort != {"start_index": start, "count": count, "total": TOTAL}:
            raise ValueError("trace cohort mismatch")
        if report.get("provenance_before") != report.get("provenance_after"):
            raise ValueError("trace provenance changed during chunk")
        if first_report is None:
            first_report = report
        _same_identity(first_report, report)
        if previous is not None:
            bound = report.get("previous_binding", {})
            if (bound.get("sha256") != previous["report"]["sha256"]
                    or bound.get("npz_artifact") != previous["npz_artifact"]):
                raise ValueError("trace predecessor chain mismatch")
        if report.get("npz_artifact") != npz_binding:
            raise ValueError("report/manifest NPZ binding mismatch")
        npz_path = _artifact(npz_binding.get("path", ""), npz_binding)
        with np.load(npz_path, allow_pickle=False) as archive:
            if not set(REQUIRED_MEMBERS).issubset(archive.files) or "features" not in archive.files:
                raise ValueError("trace members mismatch")
            # Deliberately do not access the retained feature member.
            arrays = {name: archive[name] for name in REQUIRED_MEMBERS}
        expected_cuts = 12000 + STRIDE * np.arange(start, start + count, dtype=np.int64)
        if (arrays["cuts"].shape != (count,) or not np.array_equal(arrays["cuts"], expected_cuts)
                or arrays["labels"].shape != (count,) or arrays["labels"].dtype != np.uint8
                or np.any(arrays["labels"] >= CLASSES)):
            raise ValueError("trace cuts or labels mismatch")
        for head in ("energy", "mlp"):
            p, q = arrays[f"{head}_posterior"], arrays[f"{head}_predictions"]
            if (p.shape != (count, NODES, CLASSES) or p.dtype != np.float32 or not np.isfinite(p).all()
                    or np.any(p < 0) or np.any(p > 1)
                    or not np.allclose(p.astype(np.float64).sum(axis=-1), 1., rtol=0, atol=1e-6)
                    or q.shape != (count, NODES) or q.dtype != np.uint8
                    or not np.array_equal(q, p.argmax(axis=-1).astype(np.uint8))):
                raise ValueError("trace posterior mismatch")
        for name, value in arrays.items():
            collected[name].append(value)
        previous = chunk
    result = {name: np.concatenate(values) for name, values in collected.items()}
    if result["cuts"].shape != (TOTAL,) or not np.array_equal(result["cuts"], 12000 + STRIDE * np.arange(TOTAL)):
        raise ValueError("full trace length mismatch")
    return result, {"manifest": str(manifest_path), "sha256": manifest_sha,
                    "chunks": chunks, "identity": {key: first_report[key] for key in
                    ("input", "source_verification", "model_bindings", "semantic_bindings")}}


def _metrics(labels, prediction):
    detail = pilot.metrics(labels, prediction)
    detail.update(errors=int(np.count_nonzero(labels != prediction)),
                  class_counts=np.bincount(labels, minlength=CLASSES).astype(int).tolist())
    return detail


def simulate(posteriors, actions, emits, labels=None, compiled=False):
    """Common causal stage order: action, paid age, readiness, optional report, hold."""
    posteriors = np.asarray(posteriors)
    actions, emits = np.asarray(actions, dtype=np.uint8), np.asarray(emits, dtype=bool)
    if (posteriors.ndim != 3 or posteriors.shape[1:] != (NODES, CLASSES)
            or not len(actions) or actions.shape != (len(posteriors),) or emits.shape != actions.shape
            or np.any(actions >= NODES)):
        raise ValueError("invalid simulation inputs")
    if not emits[0]:
        raise ValueError("first report must be ready and emitted")
    total = len(actions); age = np.empty(total, np.uint8); ready = np.empty(total, bool)
    delivered = np.empty(total, bool); output = np.empty(total, np.uint8); staleness = np.empty(total, np.int16)
    active, prior_age, held, stale = int(actions[0]), HISTORY, None, 0
    switches = 0
    for t in range(total):
        node = int(actions[t])
        if t:
            if node == active:
                prior_age = min(HISTORY, prior_age + 1)
            else:
                switches += 1; active, prior_age = node, 1
        age[t], ready[t] = prior_age, prior_age >= HISTORY
        delivered[t] = bool(ready[t] and emits[t])
        if delivered[t]:
            held = int(np.argmax(posteriors[t, node]))  # selected, paid and current only.
            stale = 0
        else:
            stale += 1
        if held is None:
            raise ValueError("first report must be ready and emitted")
        output[t], staleness[t] = held, stale
    calls = int(delivered.sum())
    costs = {"sample_values": INITIAL_SAMPLES + STRIDE * (total - 1),
             "frontend_calls": calls, "classifier_calls": calls,
             "posterior_bytes": POSTERIOR_BYTES * calls,
             "activation_events": switches + 1, "switches": switches,
             "control_bytes": ACTIVATION_BYTES if compiled else ACTIVATION_BYTES * (switches + 1),
             "total_declared_payload_bytes": POSTERIOR_BYTES * calls + (ACTIVATION_BYTES if compiled else ACTIVATION_BYTES * (switches + 1)),
             "cold_steps": int((~ready).sum()), "max_staleness_steps": int(staleness.max()),
             "total_staleness_steps": int(staleness.sum())}
    result = {"active_node": actions, "run_age": age, "ready": ready, "emits": delivered,
              "output_prediction": output, "staleness": staleness, "costs": costs}
    if labels is not None:
        result["metrics"] = _metrics(np.asarray(labels, dtype=np.uint8), output)
    return result


def static_actions(node, total):
    return np.full(total, node, np.uint8)


def periodic_actions(total, block):
    return ((np.arange(total) // block) % NODES).astype(np.uint8)


def direct_actions(posteriors):
    """Legal own-past confidence controller; it reads no labels or inactive posteriors."""
    total = len(posteriors); actions = np.empty(total, np.uint8); emits = np.ones(total, bool)
    active, age, low, reports = 0, HISTORY, 0, 0
    for t in range(total):
        actions[t] = active
        ready = age >= HISTORY
        if ready:
            confidence = float(np.max(posteriors[t, active]))
            reports += 1
            low = low + 1 if confidence <= .55 else (0 if confidence >= .80 else low)
            if low >= 3 and reports >= 10:
                active = (active + 1) % NODES; age = 0; low = reports = 0
        age = min(HISTORY, age + 1)
    return actions, emits


def _oracle(head_predictions, labels):
    if locata_k1_oracle is None:
        raise RuntimeError("locata_k1_oracle helper unavailable")
    fixed = []
    for node in range(NODES):
        raw = locata_k1_oracle.solve(head_predictions[:, node:node + 1], labels, history=HISTORY)
        raw["nodes"] = np.full(len(labels), node, np.uint8)
        fixed.append(raw)
    return fixed, locata_k1_oracle.solve(head_predictions, labels, history=HISTORY)


def _policy_rows(posteriors, predictions, labels):
    rows = []
    for node in range(NODES):
        action = static_actions(node, len(labels))
        rows.append((f"static_everyready_n{node}", "static_everyready", action, np.ones(len(labels), bool), True, None))
        emit = np.arange(len(labels)) % 10 == 0; emit[0] = True
        rows.append((f"static_report10_n{node}", "static_report10", action, emit, True, None))
    for block in (10, 50):
        rows.append((f"periodic_L{block}", "periodic", periodic_actions(len(labels), block), np.ones(len(labels), bool), True, None))
    action, emit = direct_actions(posteriors)
    rows.append(("causal_confidence", "causal_confidence", action, emit, False, None))
    fixed, joint = _oracle(predictions, labels)
    for node, raw in enumerate(fixed):
        rows.append((f"fixed_report_oracle_n{node}", "fixed_report_oracle", raw["nodes"], raw["emits"], False, raw["objective"]))
    rows.append(("joint_report_oracle", "joint_report_oracle", joint["nodes"], joint["emits"], False, joint["objective"]))
    return rows


def _assert_k1_caps(summaries, total):
    sample_cap = INITIAL_SAMPLES + STRIDE * (total - 1)
    for row in summaries:
        mac_cap = total * (12 if row["head"] == "energy" else 23264)
        if (row["sample_values"] != sample_cap or row["frontend_calls"] > total
                or row["classifier_calls"] > total or row["classifier_macs"] > mac_cap
                or row["total_declared_payload_bytes"] > POSTERIOR_BYTES * total + ACTIVATION_BYTES):
            raise ValueError("K1 accounting cap violation")


def _best_static(arm):
    rows = (row for row in arm if row["family"] == "static_everyready")
    return max(rows, key=lambda row: (row["macro_f1"], row["accuracy"],
                                      -int(row["policy"].rsplit("n", 1)[1])))


def _mark_legal_flags(arm):
    """Mark the frozen descriptive gate; it neither calibrates nor generalizes."""
    best, report10 = _best_static(arm), [row for row in arm if row["family"] == "static_report10"]
    for row in arm:
        qualifies = row["family"] in {"periodic", "causal_confidence"} and row["macro_f1"] > best["macro_f1"] + .01
        qualifies &= row["accuracy"] >= best["accuracy"] and row["per_class_f1"][1] >= best["per_class_f1"][1]
        dominated = any(other["macro_f1"] >= row["macro_f1"] and other["accuracy"] >= row["accuracy"]
                        and other["per_class_f1"][1] >= row["per_class_f1"][1]
                        and other["frontend_calls"] <= row["frontend_calls"]
                        and other["total_declared_payload_bytes"] <= row["total_declared_payload_bytes"]
                        for other in report10)
        row["legal_utility_flag"] = bool(qualifies and not dominated)


def analysis_per_head(summaries):
    result = {}
    for head in ("energy", "mlp"):
        arm = [row for row in summaries if row["head"] == head]
        static = min(row["errors"] for row in arm if row["family"] == "static_everyready")
        fixed = min(row["errors"] for row in arm if row["family"] == "fixed_report_oracle")
        joint = next(row["errors"] for row in arm if row["family"] == "joint_report_oracle")
        if fixed > static or joint > fixed:
            raise ValueError("oracle family error ordering mismatch")
        result[head] = {"min_static_errors": static, "min_fixed_reporting_oracle_errors": fixed,
                        "joint_oracle_errors": joint, "reporting_only_error_gain": static - fixed,
                        "incremental_node_error_gain": fixed - joint,
                        "macro_f1_is_descriptive_not_bound": True}
    return result


def evaluate(trace):
    labels = trace["labels"]; saved, summaries = {}, []
    for head in ("energy", "mlp"):
        for name, family, actions, emits, compiled, objective in _policy_rows(trace[f"{head}_posterior"], trace[f"{head}_predictions"], labels):
            run = simulate(trace[f"{head}_posterior"], actions, emits, labels, compiled)
            if objective is not None and objective != {"errors": run["metrics"]["errors"],
                                                        "tx_bytes": run["costs"]["total_declared_payload_bytes"],
                                                        "switches": run["costs"]["switches"]}:
                raise ValueError("oracle objective/replay mismatch")
            key = f"{head}__{name}"; saved[key + "__active"] = run["active_node"]
            saved[key + "__age"] = run["run_age"]; saved[key + "__ready"] = run["ready"]
            saved[key + "__emit"] = run["emits"]; saved[key + "__prediction"] = run["output_prediction"]
            saved[key + "__staleness"] = run["staleness"]
            macs = 12 if head == "energy" else 23264
            summaries.append({"head": head, "policy": name, "family": family, **run["metrics"], **run["costs"],
                              "classifier_macs": run["costs"]["classifier_calls"] * macs})
    if len(summaries) != 98:
        raise ValueError("unexpected policy row count")
    _assert_k1_caps(summaries, len(labels))
    for head in ("energy", "mlp"):
        arm = [row for row in summaries if row["head"] == head]
        _mark_legal_flags(arm)
    return saved, summaries


def _module_hashes():
    modules = {"pilot": pilot, "fusion": fusion, "source": source}
    if locata_k1_oracle is not None:
        modules["oracle"] = locata_k1_oracle
    return {"runner": _sha_path(__file__), **{name: _sha_path(module.__file__) for name, module in modules.items()}}


def _write_csv(fd, summaries):
    fields = ("head", "policy", "family", "accuracy", "macro_f1", "per_class_f1", "confusion", "errors",
              "class_counts", "sample_values", "frontend_calls", "classifier_calls", "posterior_bytes",
              "activation_events", "switches", "control_bytes", "total_declared_payload_bytes", "cold_steps",
              "max_staleness_steps", "total_staleness_steps", "classifier_macs", "legal_utility_flag")
    with os.fdopen(fd, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(summaries)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actual", action="store_true"); parser.add_argument("--manifest")
    parser.add_argument("--manifest-sha256"); parser.add_argument("--output-json")
    parser.add_argument("--output-npz"); parser.add_argument("--output-csv")
    command = list(sys.argv[1:] if argv is None else argv); args = parser.parse_args(command)
    if not args.actual:
        print(json.dumps({"mode": "dry_run", "source_pcm_opened": False, "writes_output": False,
                          "required_members": list(REQUIRED_MEMBERS), "rows": 98}))
        return 0
    if (not all((args.manifest, args.manifest_sha256, args.output_json, args.output_npz, args.output_csv))
            or args.manifest_sha256 != MANIFEST_SHA):
        parser.error("actual requires frozen manifest pin and all exclusive outputs")
    paths = [Path(value).resolve() for value in (args.output_json, args.output_npz, args.output_csv)]
    if len(set(paths)) != 3 or any(ROOT not in path.parents for path in paths) or any(path.exists() for path in paths):
        raise ValueError("outputs must be distinct absent repository paths")
    report_fd = fusion.exclusive(paths[0]); started = time.monotonic()
    result = {"schema": SCHEMA, "complete": False, "argv": command, "source_pcm_opened": False,
              "recording2_opened": False, "recording3_opened": False, "model_training": False,
              "scope": "R1-only in-fit frozen-base exploratory paid K1 opportunity screen; no role, physical, or confirmation claim"}
    try:
        result["resource_gate"] = source._resources(paths[0].parent, 8 * 1024 * 1024)
        before, hashes = pilot.provenance(), _module_hashes()
        result.update(provenance_before=before, module_sha256_before=hashes)
        trace, binding = load_full_trace(args.manifest, args.manifest_sha256)
        saved, summaries = evaluate(trace)
        npz_fd, csv_fd = fusion.exclusive(paths[1]), fusion.exclusive(paths[2])
        with os.fdopen(npz_fd, "wb") as stream:
            np.savez_compressed(stream, cuts=trace["cuts"], labels=trace["labels"], **saved)
        _write_csv(csv_fd, summaries)
        result.update(input=binding, policy_contract={"action_before_current_outcome": True,
                      "inactive_buffers_discarded": True, "history_intervals": HISTORY,
                      "initial_samples": INITIAL_SAMPLES, "posterior_bytes": POSTERIOR_BYTES,
                      "activation_control_bytes": ACTIVATION_BYTES, "compute_only_ready_and_emit": True,
                      "staleness_is_reporting_cadence_not_physical_delay": True,
                      "calibrated_heads_or_all_stateful_controls_compared": False,
                      "oracle_is_hindsight_diagnostic_not_legal_controller": True},
                      summaries=summaries, analysis_per_head=analysis_per_head(summaries),
                      npz_artifact={"path": str(paths[1]), "sha256": _sha_path(paths[1]), "size_bytes": paths[1].stat().st_size},
                      csv_artifact={"path": str(paths[2]), "sha256": _sha_path(paths[2]), "size_bytes": paths[2].stat().st_size})
        after, after_hashes = pilot.provenance(), _module_hashes()
        result.update(provenance_after=after, module_sha256_after=after_hashes)
        if before != after or hashes != after_hashes:
            raise ValueError("provenance or instrument changed")
        result["complete"] = True
    except Exception as exc:
        result["terminal_error"] = f"{type(exc).__name__}: {exc}"
    result["elapsed_seconds"] = time.monotonic() - started
    result["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    raw = (json.dumps(result, sort_keys=True, allow_nan=False) + "\n").encode()
    if result["complete"] and sum(path.stat().st_size for path in paths[1:]) + len(raw) > 8 * 1024 * 1024:
        result.update(complete=False, terminal_error="output size cap exceeded")
        raw = (json.dumps(result, sort_keys=True, allow_nan=False) + "\n").encode()
    with os.fdopen(report_fd, "wb") as stream:
        stream.write(raw)
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
