#!/usr/bin/env python3
"""Evaluate the two certified convex FIT controls on the frozen S04 prefix once."""
from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

import collect_dipco_convex_check as collector
import run_dipco_base_pilot as quality_parent
from autorole.models.convex_activity import predict_proba
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state


ROOT = collector.ROOT
BASE = collector.BASE / "evaluation"
NODES = collector.NODES
EVALUATION_MODULES = (*collector.MODULES, "scripts/data/evaluate_dipco_convex_check.py",
                      "src/autorole/models/convex_activity.py", "scripts/data/run_dipco_base_pilot.py")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _stable(value):
    return {key: item for key, item in value.items() if key not in ("argv", "git_status")}


def _verify(path, evidence, purpose):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), f"{purpose} file")
    require(path.stat().st_size == evidence["size_bytes"], f"{purpose} size")
    require(collector.headers.metadata.sha(path.read_bytes()) == evidence["sha256"], f"{purpose} digest")
    return path


def _verify_all(evidence, purpose):
    return [_verify(item["path"], item, purpose) for item in evidence]


def load():
    cfg, collection_provenance, bindings = collector.load()
    check = cfg.get("check", {})
    require(check.get("primary_gain_min") == .03 and check.get("majority_gain_min") == .05, "frozen screen thresholds")
    head, dirty = repository_state(ROOT)
    raw = committed_bytes(collector.CONFIG, ROOT, head)
    provenance = {
        "commit": head, "git_status": dirty.splitlines(), "config": str(collector.CONFIG.relative_to(ROOT)),
        "config_sha256": collector.headers.metadata.sha(raw), "argv": sys.argv, "python": sys.version,
        "numpy": np.__version__, "module_sha256": {
            path: collector.headers.metadata.sha(committed_bytes(ROOT / path, ROOT, head)) for path in EVALUATION_MODULES},
    }
    return cfg, collection_provenance, provenance, bindings


def _authenticated_stages(cfg, collection_provenance):
    audit_path = collector.BASE / "audit" / "result.json"
    reference_path = collector.BASE / "reference" / "result.json"
    audit = json.loads(audit_path.read_bytes())
    reference = json.loads(reference_path.read_bytes())
    require(audit.get("complete") and audit.get("stage") == "audit", "complete audit")
    require(reference.get("complete") and reference.get("stage") == "reference", "complete reference")
    require(_stable(audit["provenance"]) == _stable(collection_provenance), "audit provenance")
    require(_stable(reference["provenance"]) == _stable(collection_provenance), "reference provenance")
    require(audit["gate"]["coarse_source_consistency_eligible"], "coarse audit gate")
    require(reference["reference"]["max_abs_node_delta_seconds"] <= .2, "reference clock gate")
    require(reference.get("P13_noise_rows_excluded") is False, "no P13 exclusions")
    _verify_all(audit.get("input_bindings", []), "audit input")
    _verify_all(audit.get("artifacts", []), "audit artifact")
    _verify_all(reference.get("input_bindings", []), "reference input")
    _verify_all(reference.get("artifacts", []), "reference artifact")
    raw_paths = []
    for node in NODES:
        stage_path = collector.BASE / node / "result.json"
        stage = json.loads(stage_path.read_bytes())
        require(stage.get("complete") and stage.get("stage") == node, "complete prefix stage")
        require(_stable(stage["provenance"]) == _stable(collection_provenance), "prefix provenance")
        _verify_all(stage.get("input_bindings", []), "prefix input")
        _verify_all(stage.get("artifacts", []), "prefix artifact")
        waveform = collector.BASE / node / "prefix.wav"
        request = stage["request"]
        _verify(waveform, {"size_bytes": request["size_bytes"], "sha256": request["sha256"]}, "prefix waveform")
        raw_paths.append(waveform)
    diagnostic = collector.BASE / "audit" / "diagnostic.npz"
    target = collector.BASE / "reference" / "reference.npz"
    for path,record in ((diagnostic,audit),(target,reference)):
        matching=[item for item in record['artifacts'] if Path(item['path'])==path]
        require(len(matching)==1,'expected numeric artifact bound before decode')
        _verify(path,matching[0],'numeric source')
    return audit, reference, diagnostic, target, raw_paths


def _frozen_model(path, basis):
    with np.load(path, allow_pickle=False) as archive:
        required = {"theta", "mean", "std", "class_weights"}
        require(required <= set(archive.files), "model arrays")
        model = {key: archive[key].copy() for key in required}
        if basis == "rbf":
            require({"centers", "width"} <= set(archive.files), "rbf arrays")
            model["centers"] = archive["centers"].copy()
            model["width"] = float(archive["width"])
    model["basis"] = basis
    return model


def _features(diagnostic, raw_paths):
    with np.load(diagnostic, allow_pickle=False) as archive:
        require(set(archive.files) >= {"features"}, "diagnostic features")
        band = archive["features"].copy()
    require(band.shape == (180, 3, 32) and np.isfinite(band).all(), "band feature shape")
    cheap = np.empty((180, 3, 2), dtype=np.float64)
    for node, path in enumerate(raw_paths):
        pcm = np.fromfile(path, dtype="<i2", offset=44).reshape(180, 16000)
        samples = pcm.astype(np.float64)
        cheap[:, node, 0] = np.log1p(np.sqrt(np.mean(samples * samples, axis=1)))
        cheap[:, node, 1] = np.mean(np.signbit(pcm[:, :-1]) != np.signbit(pcm[:, 1:]), axis=1)
    return band, cheap


def _selected_node(fit_row):
    quality = fit_row["FIT_resubstitution_quality_only"]
    require(len(quality) == 3, "FIT node quality")
    return int(np.argmax([item["macroF1"] for item in quality]))


def evaluate(cfg, collection_provenance, bindings, out, report):
    audit, reference, diagnostic, target, raw_paths = _authenticated_stages(cfg, collection_provenance)
    bindings.extend(audit['input_bindings']+audit['artifacts']+reference['input_bindings']+reference['artifacts'])
    bindings.extend(file_evidence(collector.BASE/stage/'result.json',purpose='authenticated_S04_source_stage') for stage in (*NODES,'audit','reference'))
    report['S04_opened']=True
    # Every cached source, audit, and reference item above is authenticated before this first array read.
    with np.load(target, allow_pickle=False) as archive:
        y = archive["target_ids"].copy()
    require(y.shape == (180,) and y.dtype.kind in "iu" and np.all((y >= 0) & (y <= 2)), "fixed S04 labels")
    require(reference.get("no_minimum5_S04_class_gate") is True, "no S04 class-count gate")
    models = {item["profile"]: item for item in json.loads((ROOT / cfg["source"]["convex_fit_result"]).read_bytes())["models"]}
    require(set(models) == {"band_linear", "cheap_rbf"}, "two frozen profiles")
    artifacts = {item["profile"]: item["artifact"] for item in models.values()}
    paths = {profile: _verify(item["path"], item, "frozen model") for profile, item in artifacts.items()}
    band, cheap = _features(diagnostic, raw_paths)
    profile_data = (("band_linear", band, "linear"), ("cheap_rbf", cheap, "rbf"))
    predictions, posteriors, summaries = {}, {}, {}
    for profile, features, basis in profile_data:
        model = _frozen_model(paths[profile], basis)
        posterior = predict_proba(model, features.reshape(540, -1)).astype(np.float32).reshape(180, 3, 3)
        prediction = posterior.argmax(axis=2).astype(np.uint8)
        node_quality = [quality_parent.quality(y, prediction[:, node]) for node in range(3)]
        posteriors[profile], predictions[profile] = posterior, prediction
        summaries[profile] = {"per_node_quality": node_quality,
                              "mean_node_macroF1": float(np.mean([item["macroF1"] for item in node_quality])),
                              "FIT_selected_static_node": _selected_node(models[profile]),
                              "S04_selected_static_node_quality": node_quality[_selected_node(models[profile])],
                              "cost_declaration_from_fit": models[profile]["diagnostic"].get("cost")}
    majority = 1
    majority_quality = quality_parent.quality(y, np.full(180, majority, dtype=np.int64))
    primary = summaries["band_linear"]["mean_node_macroF1"] - summaries["cheap_rbf"]["mean_node_macroF1"]
    screen = bool(primary >= cfg["check"]["primary_gain_min"] and summaries["band_linear"]["mean_node_macroF1"] >= majority_quality["macroF1"] + cfg["check"]["majority_gain_min"])
    np.savez_compressed(out / "predictions.npz", **{f"{name}_predictions": value for name, value in predictions.items()},
                        **{f"{name}_posteriors_float32_paid3payloads": value for name, value in posteriors.items()})
    np.savez_compressed(out / "labels_private.npz", labels=y)
    bindings.extend([file_evidence(diagnostic, purpose="authenticated_S04_band_features"), file_evidence(target, purpose="authenticated_S04_private_labels")])
    report.update(complete=True, models=summaries, primary_mean3nodeMacroF1_bandlinear_minuscheaprbf=primary,
                  majority_constant_class=majority, majority_quality=majority_quality, exploratory_screen=screen,
                  screen_thresholds={"primary_gain_min": cfg["check"]["primary_gain_min"], "majority_gain_min": cfg["check"]["majority_gain_min"]},
                  posterior_fusion={"method": "arithmetic_mean_all_three_nodes", "per_model": {name: quality_parent.quality(y, value.mean(axis=1).argmax(axis=1)) for name, value in posteriors.items()}, "cost": "paid3payloads_not_free"},
                  effective_units={"fresh_recordings": 1, "participant_groups": 1, "fixed_room": True, "confidence_intervals_or_pvalues": False},
                  input_bindings=bindings, first_180_ticks_only=True, P13_noise_rows_excluded=False)


def main():
    cfg, collection_provenance, provenance, bindings = load()
    out = collector.headers.metadata.output_guard(BASE); out.mkdir(parents=True, exist_ok=False); start = time.monotonic()
    report = {"schema": "autorole.dipco.convex-evaluation-result.v1", "stage": "evaluation", "complete": False,
              "provenance": provenance, "input_bindings": bindings, "S04_opened": False, "other_data_opened": False,
              "old_eighteen_models_evaluated": False, "models_retrained": False}
    try:
        collector.headers.metadata.archive.establish_resources(); report["resources"] = collector.headers.metadata.archive.resource_gate()
        evaluate(cfg, collection_provenance, bindings, out, report); report["S04_opened"] = True
    except Exception as error:
        report["terminal_error"] = f"{type(error).__name__}: {error}"
    report.update(elapsed_seconds=time.monotonic() - start, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  external_process_timeout_seconds=25, artifacts=[file_evidence(path, purpose="private_S04_evaluation") for path in sorted(out.iterdir()) if path.is_file()])
    if report["elapsed_seconds"] > 25:
        report.update(complete=False, terminal_error="StageBudgetExceeded")
    raw = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    require(len(raw) + sum(path.stat().st_size for path in out.iterdir() if path.is_file()) <= 8 << 20, "output cap")
    collector.headers.metadata.archive.exclusive(out / "result.json", raw)
    print(json.dumps({key: report.get(key) for key in ("complete", "terminal_error")}))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
