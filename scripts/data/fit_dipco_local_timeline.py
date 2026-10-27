#!/usr/bin/env python3
"""Conditional node-local timeline revision; not a joint-model or clock claim."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import scipy
import yaml

from autorole.data.activity_diagnostics import occupancy_diagnostics
from autorole.models.convex_activity import predict_proba
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/tasks/dipco_local_timeline_v1.yaml"
BASE = ROOT / "outputs/p1r_activity/dipco_local_timeline_v1"
NODES = ("U01", "U02", "U03")
MODULES = ("scripts/data/fit_dipco_local_timeline.py", "scripts/data/audit_dipco_acoustic_proxy.py",
           "scripts/data/fit_dipco_extended.py", "src/autorole/data/activity_diagnostics.py",
           "src/autorole/models/convex_activity.py")


def require(value, message):
    if not value:
        raise ValueError(message)


def _stable(value):
    return {key: item for key, item in value.items() if key not in ("argv", "git_status")}


def own_node_targets(raw, *, session, speakers, seconds):
    """Build only node-local occupancy labels from provider node timestamps."""
    rows = json.loads(raw)
    require(isinstance(rows, list), "annotation rows")
    normalized = {node: [] for node in NODES}
    for record in rows:
        require(isinstance(record, dict) and record.get("session_id") == session, "source session")
        speaker = record.get("speaker_id")
        require(speaker in speakers and isinstance(record.get("start_time"), dict) and isinstance(record.get("end_time"), dict), "allowed speaker/timestamps")
        for node in NODES:
            start, end = record["start_time"].get(node), record["end_time"].get(node)
            require(start is not None and end is not None, "missing own-node timestamp")
            normalized[node].append({"speaker": speaker, "start": start, "end": end})
    diagnostics = {node: occupancy_diagnostics(value, speakers=tuple(speakers), seconds=seconds) for node, value in normalized.items()}
    counts = np.column_stack([diagnostics[node]["reference_counts"] for node in NODES]).astype(np.int16)
    targets = np.column_stack([diagnostics[node]["target_ids"] for node in NODES]).astype(np.int16)
    return counts, targets, {node: {key: diagnostics[node][key] for key in ("class_counts", "changing_window_count")} for node in NODES}


def assert_reference_equal(counts, targets, reference_counts, reference_targets, name):
    counts, targets = np.asarray(counts), np.asarray(targets)
    reference_counts, reference_targets = np.asarray(reference_counts), np.asarray(reference_targets)
    require(counts.ndim == 2 and counts.shape[1] == 3 and targets.shape == counts.shape, f"{name} own label shape")
    require(reference_counts.shape == (len(counts),) and reference_targets.shape == (len(counts),), f"{name} reference shape")
    if not (np.array_equal(counts, np.broadcast_to(reference_counts[:, None], counts.shape)) and
            np.array_equal(targets, np.broadcast_to(reference_targets[:, None], targets.shape))):
        raise ValueError(f"{name} own-node labels differ from frozen reference")


def _artifact(report, name):
    matches = {Path(item["path"]).resolve() for item in report.get("artifacts", []) + report.get("input_bindings", []) if Path(item["path"]).name == name}
    require(len(matches) == 1, f"one {name} artifact")
    return next(iter(matches))


def _stage_report(stage, provenance, bindings):
    folder = BASE / stage; path = folder / "result.json"
    require(path.is_file() and not path.is_symlink(), f"{stage} result")
    value = json.loads(path.read_bytes())
    require(value.get("complete") and _stable(value["provenance"]) == _stable(provenance), f"{stage} provenance")
    for item in value.get("artifacts", []):
        artifact = Path(item["path"])
        require(artifact.is_file() and not artifact.is_symlink() and artifact.resolve().parent == folder.resolve(), f"{stage} artifact path")
        require(artifact.stat().st_size == item["size_bytes"] and hashlib.sha256(artifact.read_bytes()).hexdigest() == item["sha256"], f"{stage} artifact digest")
    bindings.extend([file_evidence(path, purpose=f"local_timeline_{stage}_report"), *value.get("artifacts", [])])
    return value


def load():
    import audit_dipco_acoustic_proxy as proxy
    import fit_dipco_extended as oldfit

    head, dirty = repository_state(ROOT); raw = committed_bytes(CONFIG, ROOT, head); cfg = yaml.safe_load(raw)
    require(cfg["schema"] == "autorole.dipco.local-timeline.v1" and cfg["status"] == "frozen_posthoc_local_qualification_revision", "frozen local timeline config")
    require(scipy.__version__ == "1.16.2", "frozen SciPy")
    require(cfg.get("qualification", {}).get("local_only") is True and cfg["qualification"].get("original_joint_gate_satisfied") is False, "local-only qualification")
    require(cfg.get("analysis", {}).get("no_fusion_or_joint_policy") is True, "no fusion or joint policy")
    reports, bindings = proxy.authenticate_reports(cfg["source"]["reports"])
    require(set(reports) == {"prefix_audit", "tail_audit", "coverage", "old_fit", "old_DEV", "old_DEV_replay", "error_audit"}, "parent report roster")
    for key in ("prefix_audit", "tail_audit"):
        gate = reports[key]["gate"]
        require(reports[key].get("complete") and gate["amplitude_eligible"] and gate["distinct_channels"], "source amplitude/distinctness")
    require(reports["tail_audit"]["gate"]["coarse_source_consistency_eligible"] is False, "old joint RMS gate remains false")
    provenance = {"commit": head, "git_status": dirty.splitlines(), "config": str(CONFIG.relative_to(ROOT)),
                  "config_sha256": hashlib.sha256(raw).hexdigest(), "argv": sys.argv, "python": sys.version,
                  "numpy": np.__version__, "scipy": scipy.__version__, "module_sha256": {
                      path: hashlib.sha256(committed_bytes(ROOT / path, ROOT, head)).hexdigest() for path in (*MODULES, *oldfit.MODULES)}}
    return cfg, reports, bindings, provenance


def _annotation(entry):
    path = ROOT / entry["path"]
    require(path.is_file() and not path.is_symlink(), "annotation file")
    raw = path.read_bytes(); require(len(raw) == entry["size_bytes"], "annotation size")
    blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    require(blob == entry["git_blob_SHA1"], "annotation Git blob")
    return raw


def prepare(cfg, reports, bindings, out, report):
    annotations = cfg["source"]["annotations"]
    s02 = _annotation(annotations["S02"]); s04 = _annotation(annotations["S04"])
    s02_counts, s02_targets, s02_meta = own_node_targets(s02, session="S02", speakers=("P05", "P06", "P07", "P08"), seconds=360)
    s04_counts, s04_targets, s04_meta = own_node_targets(s04, session="S04", speakers=("P13", "P14", "P15", "P16"), seconds=180)
    coverage = reports["coverage"]; old_dev = reports["old_DEV"]
    with np.load(_artifact(coverage, "reference360_private.npz"), allow_pickle=False) as data:
        assert_reference_equal(s02_counts, s02_targets, data["reference_count"], data["target_ids"], "S02")
    with np.load(_artifact(old_dev, "reference.npz"), allow_pickle=False) as data:
        assert_reference_equal(s04_counts, s04_targets, data["reference_count"], data["target_ids"], "S04")
    np.savez_compressed(out / "own_targets_private.npz", S02_counts=s02_counts, S02_targets=s02_targets, S04_counts=s04_counts, S04_targets=s04_targets)
    report.update(complete=True, own_metadata={"S02": s02_meta, "S04": s04_meta}, numerical_targets_unchanged=True,
                  conditional_scope="provided-file node-local timestamps only; no clock validation, joint CTDE, fusion, roles, latency, or physical claim")


def _prepared(report, provenance):
    require(report.get("complete") and _stable(report["provenance"]) == _stable(provenance), "prepared local labels")
    return _artifact(report, "own_targets_private.npz")


def fit(cfg, reports, bindings, provenance, out, report):
    import fit_dipco_extended as oldfit

    prepared = _prepared(_stage_report("prepare", provenance, bindings), provenance)
    with np.load(prepared, allow_pickle=False) as data:
        require(np.array_equal(data["S02_targets"], np.broadcast_to(data["S02_targets"][:, :1], (360, 3))), "own match before fit")
    oldfit.fit(cfg, out, report, reports, reports["coverage"])
    report.update(conditional_scope="same convex controls conditional on verified node-local labels; no joint model admission")


def _recall(quality):
    confusion = np.asarray(quality["confusion"])
    return float(confusion[2, 2] / confusion[2].sum()) if confusion[2].sum() else 0.0


def evaluate(cfg, reports, bindings, provenance, out, report):
    import evaluate_dipco_convex_check as old_eval
    import run_dipco_base_pilot as quality_parent

    prepared = _prepared(_stage_report("prepare", provenance, bindings), provenance)
    fit_report = _stage_report("fit", provenance, bindings)
    require(fit_report.get("complete") and fit_report.get("all_optimization_certified"), "adequate local models")
    roster = {(item["profile"], item["basis"]) for item in fit_report["models"]}
    require(roster == {("band_linear", "linear"), ("cheap_rbf", "rbf")}, "two fixed model profiles")
    model_paths = {}
    for item in fit_report["models"]:
        artifact = item["artifact"]; path = Path(artifact["path"])
        require(path.is_file() and not path.is_symlink() and path.resolve().parent == (BASE / "fit").resolve(), "frozen local model path")
        require(path.stat().st_size == artifact["size_bytes"] and hashlib.sha256(path.read_bytes()).hexdigest() == artifact["sha256"], "frozen local model")
        model_paths[item["profile"]] = path
    with np.load(prepared, allow_pickle=False) as data:
        y = data["S04_targets"]
        require(np.array_equal(y, np.broadcast_to(y[:, :1], (180, 3))), "own S04 match before evaluation")
        y = y[:, 0].copy()
    dev = ROOT / "outputs/p1r_activity/dipco_convex_check_v1"
    band, cheap = old_eval._features(dev / "audit" / "diagnostic.npz", [dev / node / "prefix.wav" for node in NODES])
    rows, arrays = {}, {}
    for item in fit_report["models"]:
        path = model_paths[item["profile"]]
        model = old_eval._frozen_model(path, item["basis"]); features = band if item["profile"] == "band_linear" else cheap
        posterior = predict_proba(model, features.reshape(540, -1)).astype(np.float32).reshape(180, 3, 3)
        quality = [quality_parent.quality(y, posterior[:, node].argmax(1)) for node in range(3)]
        rows[item["profile"]] = {"per_node_quality": quality, "mean_node_macroF1": float(np.mean([q["macroF1"] for q in quality])),
                                 "per_node_class2_recall": [_recall(q) for q in quality], "mean_node_class2_recall": float(np.mean([_recall(q) for q in quality])),
                                 "old_saved_mean_node_macroF1": reports["old_DEV"]["models"][item["profile"]]["mean_node_macroF1"],
                                 "difference_new_minus_old_mean_node_macroF1": float(np.mean([q["macroF1"] for q in quality])) - reports["old_DEV"]["models"][item["profile"]]["mean_node_macroF1"],
                                 "cost_from_fit_diagnostic": item["diagnostic"].get("cost")}
        arrays[item["profile"] + "_posteriors_float32"] = posterior; arrays[item["profile"] + "_predictions"] = posterior.argmax(2).astype(np.uint8)
    band, cheap = rows["band_linear"]["mean_node_macroF1"], rows["cheap_rbf"]["mean_node_macroF1"]
    gain = cfg["analysis"]["minimum_gain"]
    np.savez_compressed(out / "predictions_private.npz", **arrays)
    report.update(complete=True, models=rows, global_primary_band_gain=rows["band_linear"]["difference_new_minus_old_mean_node_macroF1"], band_minus_cheap=band - cheap,
                  development_progress_flag=bool(band >= rows["band_linear"]["old_saved_mean_node_macroF1"] + gain and band >= cheap + gain),
                  original_599_joint_RMS_gate_passed=False, joint_CTDE_fusion_roles_admitted=False,
                  interpretation="Descriptive conditional development pilot on already consumed S04; no independent confirmation, CI, population, clock, latency, or physical claim.")


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("stage", choices=("prepare", "fit", "evaluate")); args = parser.parse_args()
    cfg, reports, bindings, provenance = load(); out = ROOT / "outputs/p1r_activity/dipco_local_timeline_v1" / args.stage
    import audit_dipco_acoustic_proxy as proxy
    out = proxy.headers.metadata.output_guard(out); out.mkdir(parents=True, exist_ok=False); start = time.monotonic()
    report = {"schema": "autorole.dipco.local-timeline-result.v1", "stage": args.stage, "complete": False, "provenance": provenance, "input_bindings": bindings,
              "old_599_joint_RMS_gate_passed": False, "new_joint_CTDE_or_fusion_admitted": False, "fresh_S04_or_other_values_opened": False}
    try:
        proxy.headers.metadata.archive.establish_resources(); report["resources"] = proxy.headers.metadata.archive.resource_gate()
        if args.stage == "prepare": prepare(cfg, reports, bindings, out, report)
        elif args.stage == "fit": fit(cfg, reports, bindings, provenance, out, report)
        else: evaluate(cfg, reports, bindings, provenance, out, report)
    except Exception as error:
        report["terminal_error"] = f"{type(error).__name__}: {error}"
    report.update(elapsed_seconds=time.monotonic() - start, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, external_process_timeout_seconds=25,
                  artifacts=[file_evidence(path, purpose="local_timeline_private") for path in sorted(out.iterdir()) if path.is_file()])
    if report["elapsed_seconds"] > 25: report.update(complete=False, terminal_error="StageBudgetExceeded")
    encoded = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode(); require(len(encoded) + sum(path.stat().st_size for path in out.iterdir() if path.is_file()) <= 8 << 20, "output cap")
    proxy.headers.metadata.archive.exclusive(out / "result.json", encoded); print(json.dumps({key: report.get(key) for key in ("stage", "complete", "terminal_error")}))
    return 0 if report["complete"] else 1


if __name__ == "__main__": raise SystemExit(main())
