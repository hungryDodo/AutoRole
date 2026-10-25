"""Purged offline R1 local-error forecasts from already paid frozen posteriors."""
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
import locata_reliability_forecast as forecast
import run_locata_paid_k1 as paid

SCHEMA = "autorole.locata_reliability_forecast.v1"
TOTAL, NODES = 2975, 15
ARMS = ("prior", "confidence", "current_poly", "history")
CAP = 8 * 1024 * 1024


def _public(model):
    return {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in model.items()}


def evaluate(trace):
    cuts, labels = trace["cuts"], trace["labels"]
    if (cuts.shape != (TOTAL,) or labels.shape != (TOTAL,) or labels.dtype != np.uint8
            or not np.array_equal(cuts, 12000 + 960 * np.arange(TOTAL))):
        raise ValueError("trace cohort mismatch")
    centers = forecast.eligible_centers(TOTAL); splits = forecast.folds(centers)
    fold_id = np.full(len(centers), -1, np.int8)
    train_masks = np.stack([np.isin(centers, split["train"]) for split in splits])
    held_masks = np.stack([np.isin(centers, split["held"]) for split in splits])
    if not np.all(held_masks.sum(axis=0) == 1):
        raise ValueError("fold coverage mismatch")
    folds = []
    for i, split in enumerate(splits):
        fold_id[held_masks[i]] = i
        folds.append({"index": i, "held_center_bounds": list(split["bounds"]),
                      "held_support": list(split["held_support"]), "train_centers": int(train_masks[i].sum()),
                      "held_centers": int(held_masks[i].sum()), "purged_centers": len(split["purged"])})
    saved = {"centers": centers, "cuts": cuts[centers], "labels": labels, "fold_id": fold_id,
             "train_masks": train_masks, "held_masks": held_masks}
    summaries, models, gates = [], [], {}
    for head in ("energy", "mlp"):
        p, q = trace[head + "_posterior"], trace[head + "_predictions"]
        target = np.stack([forecast.future_targets(q, labels, node, centers) for node in range(NODES)], axis=1)
        features = {"current_poly": np.stack([forecast.current_features(p, node, centers) for node in range(NODES)], axis=1),
                    "history": np.stack([forecast.history_features(p, node, centers) for node in range(NODES)], axis=1)}
        predictions = {arm: np.full(target.shape, np.nan, np.float64) for arm in ARMS}
        raw_predictions = {arm: np.full(target.shape, np.nan, np.float64) for arm in ARMS}
        for i in range(4):
            train, held = train_masks[i], held_masks[i]
            prior = float(target[train].mean())
            raw_predictions["prior"][held] = prior; predictions["prior"][held] = prior
            confidence = 1. - p[centers[held]].astype(np.float64).max(axis=-1)
            raw_predictions["confidence"][held] = confidence; predictions["confidence"][held] = confidence
            for arm in ("current_poly", "history"):
                model = forecast.fit_ridge(features[arm][train].reshape(-1, 9), target[train].ravel())
                raw, clipped = forecast.predict(model, features[arm][held].reshape(-1, 9))
                raw_predictions[arm][held] = raw.reshape(-1, NODES)
                predictions[arm][held] = clipped.reshape(-1, NODES)
                models.append({"head": head, "arm": arm, "fold": i,
                               "train_observations": int(target[train].size), "model": _public(model)})
            for arm in ARMS:
                summaries.append({"head": head, "arm": arm, "fold": i, "observations": int(target[held].size),
                                  **forecast.metrics(target[held], raw_predictions[arm][held], predictions[arm][held])})
        saved[head + "__target"] = target
        for arm in ARMS:
            saved[head + "__" + arm + "__raw"] = raw_predictions[arm]
            saved[head + "__" + arm + "__prediction"] = predictions[arm]
            summaries.append({"head": head, "arm": arm, "fold": "pooled", "observations": int(target.size),
                              **forecast.metrics(target, raw_predictions[arm], predictions[arm])})
        pooled = {row["arm"]: row for row in summaries if row["head"] == head and row["fold"] == "pooled"}
        fold_mse = lambda arm: [next(row["mse"] for row in summaries if row["head"] == head and row["arm"] == arm and row["fold"] == i) for i in range(4)]
        gates[head] = forecast.gate(pooled["history"], pooled["prior"], pooled["confidence"], pooled["current_poly"],
                                    fold_mse("history"), fold_mse("current_poly"))
    accounting = {"sample_values_per_reference_node": 12000 + 960 * (TOTAL - 1),
                  "frontend_and_classifier_calls_per_reference_node": TOTAL, "forecast_calls_per_node": len(centers),
                  "classifier_macs_per_node": {"energy": TOTAL * 12, "mlp": TOTAL * 23264},
                  "current_feature_multiplications_per_forecast": 7,
                  "history_feature_ops_per_forecast": {"additions": 20, "subtractions": 12, "multiplications": 15, "divisions": 5},
                  "ridge_ops_per_forecast": {"normalization_subtractions": 9, "normalization_divisions": 9, "dot_macs": 9, "clip_comparisons": 2},
                  "logical_model_parameter_bytes_float64": 224, "logical_history_ring_state_bytes": 45,
                  "history_ring_float32_writes_per_reference_node": 2 * TOTAL,
                  "counts_are_component_proxies_not_python_rss_or_measured_mcu_cost": True,
                  "all15_reference_inputs_not_free_actor_observations": True, "no_actor_or_new_transmission_tested": True}
    return saved, summaries, models, folds, gates, accounting


def _hashes():
    return {"runner": paid._sha_path(__file__), "forecast": paid._sha_path(forecast.__file__),
            **{"paid_" + key: value for key, value in paid._module_hashes().items()}}


def _write_csv(fd, summaries):
    fields = ("head", "arm", "fold", "observations", "mse", "mae", "mean_bias", "clipfraction", "calibration", "weighted_abs_bin_bias")
    with os.fdopen(fd, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for row in summaries:
            writer.writerow({**row, "calibration": json.dumps(row["calibration"], separators=(",", ":"), allow_nan=False)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actual", action="store_true"); parser.add_argument("--manifest"); parser.add_argument("--manifest-sha256")
    parser.add_argument("--output-json"); parser.add_argument("--output-npz"); parser.add_argument("--output-csv")
    command = list(sys.argv[1:] if argv is None else argv); args = parser.parse_args(command)
    if not args.actual:
        print(json.dumps({"mode": "dry_run", "writes_output": False, "source_pcm_opened": False, "forecast_training": False}))
        return 0
    if not all((args.manifest, args.manifest_sha256, args.output_json, args.output_npz, args.output_csv)) or args.manifest_sha256 != paid.MANIFEST_SHA:
        parser.error("actual requires frozen manifest pin and exclusive output paths")
    paths = [Path(value).resolve() for value in (args.output_json, args.output_npz, args.output_csv)]
    if len(set(paths)) != 3 or any(ROOT not in path.parents or path.exists() for path in paths):
        raise ValueError("outputs must be distinct absent repository paths")
    fd = paid.fusion.exclusive(paths[0]); started = time.monotonic()
    report = {"schema": SCHEMA, "complete": False, "argv": command, "source_pcm_opened": False,
              "recording2_opened": False, "recording3_opened": False, "frozen_base_training": False,
              "forecast_training": False, "actor_training": False,
              "scope": "offline purged blocked R1 in-fit-base forecast-family screen; not prospective, fully OOF, role or confirmation evidence"}
    try:
        report["resource_gate"] = paid.source._resources(paths[0].parent, CAP)
        before, hashes = paid.pilot.provenance(), _hashes()
        report.update(provenance_before=before, module_sha256_before=hashes)
        trace, binding = paid.load_full_trace(args.manifest, args.manifest_sha256)
        report["forecast_training"] = True
        saved, summaries, models, folds, gates, accounting = evaluate(trace)
        npz_fd, csv_fd = paid.fusion.exclusive(paths[1]), paid.fusion.exclusive(paths[2])
        with os.fdopen(npz_fd, "wb") as stream:
            np.savez_compressed(stream, **saved)
        _write_csv(csv_fd, summaries)
        report.update(input=binding, summaries=summaries, models=models, folds=folds, gates=gates,
                      primary_mlp_gate=gates["mlp"], accounting=accounting,
                      forecast_contract={"past_steps": 5, "future_steps": 10, "future_teacher_offline_only": True,
                      "preclip_smoother_df": 5, "coeff_count": 10, "different_nonnested_feature_families": True,
                      "capacity_match_does_not_identify_temporal_information_causally": True,
                      "base_models_are_infit_R1_not_fully_outoffit": True, "blocked_not_rolling_origin": True,
                      "history_acoustic_support_ms": 280, "target_horizon_ms": 200, "all_nodes_share_time_folds": True,
                      "no_inactive_quality_or_handover_benefit_inferred": True},
                      npz_artifact={"path": str(paths[1]), "size_bytes": paths[1].stat().st_size, "sha256": paid._sha_path(paths[1])},
                      csv_artifact={"path": str(paths[2]), "size_bytes": paths[2].stat().st_size, "sha256": paid._sha_path(paths[2])})
        after, after_hashes = paid.pilot.provenance(), _hashes()
        report.update(provenance_after=after, module_sha256_after=after_hashes)
        if before != after or hashes != after_hashes:
            raise ValueError("provenance or instrument changed")
        report["complete"] = True
    except Exception as exc:
        report["terminal_error"] = f"{type(exc).__name__}: {exc}"
    report.update(elapsed_seconds=time.monotonic() - started, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    raw = (json.dumps(report, sort_keys=True, allow_nan=False) + "\n").encode()
    if report["complete"] and len(raw) + sum(path.stat().st_size for path in paths[1:]) > CAP:
        report.update(complete=False, terminal_error="output cap exceeded")
        raw = (json.dumps(report, sort_keys=True, allow_nan=False) + "\n").encode()
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
