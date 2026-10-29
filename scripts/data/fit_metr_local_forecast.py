#!/usr/bin/env python3
"""Prospective shared local forecasting baseline; no reserved values or peer data."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import audit_sensorscope_metadata as caps
for thread_variable in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[thread_variable] = "1"
assert all(os.environ.get(key) == "1" for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"])
import numpy as np
import yaml
from qualify_pems_trace import _bind_opaque_source, _strict_ids, ID_LIST, ID_LIST_SHA256
from autorole.data.pems_hdf import inspect_metadata, guard_decode_footprint
from autorole.models import local_forecast as kernel
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state, write_exclusive_json
from autorole.utils.q7 import round_half_away_from_zero

CONFIG = "configs/tasks/metr_local_forecast_v1.yaml"
MODULES = ["scripts/data/fit_metr_local_forecast.py", "src/autorole/models/local_forecast.py",
           "src/autorole/data/pems_hdf.py", "src/autorole/utils/q7.py",
           "src/autorole/utils/provenance.py", "scripts/data/qualify_pems_trace.py",
           "scripts/data/audit_sensorscope_metadata.py"]
PARENT_SHA = "1b87dcb43633a4b5839716f684ae666a8b41e355cf9b037ad223b678857db56e"
SOURCE_SHA = "64784b76d6fb8ec9bff4b6decafb354da2bb37840468fdccee5044e511277c05"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def anchors(start, stop):
    return np.arange(start + 11, stop - 3, dtype=np.int64)


def metrics(predictions, target, eligible, target_rows):
    rows = {}
    for name, prediction in predictions.items():
        error = np.asarray(prediction, dtype=np.float64) - target
        def summarize(selection):
            mask = eligible & selection
            values = error[mask]
            return {"eligible_cells": int(values.size), "mae_rawunits": None if not values.size else float(np.mean(np.abs(values))),
                    "rmse_rawunits": None if not values.size else float(np.sqrt(np.mean(values * values)))}
        rows[name] = {"pooled": summarize(np.ones((len(target_rows), 1), dtype=bool)),
                      "weeks": [summarize(((target_rows < 10080) if week == 0 else (target_rows >= 10080))[:, None]) for week in range(2)],
                      "days": [{"index_day": day, **summarize((target_rows // 288 == day)[:, None])} for day in range(28, 42)],
                      "nodes": [{"node_column": node, **summarize((np.arange(207) == node)[None, :])} for node in range(207)]}
    return rows


def execute(out):
    start_time = time.monotonic()
    gate = caps.resource_gate()
    head, dirty = repository_state(ROOT)
    raw = committed_bytes(ROOT / CONFIG, ROOT, head)
    config = yaml.safe_load(raw)
    module_sha = {path: sha(committed_bytes(ROOT / path, ROOT, head)) for path in MODULES}
    assert config["schema"] == "autorole.metr-local-forecast.v1"
    assert [config["partitions"][name] for name in ["FIT", "DEV", "RESERVED"]] == [[0, 8064], [8064, 12096], [12096, 34272]]
    assert config["models"]["ridge_lambda"] == .001 and config["task"]["history_ticks"] == 12 and config["task"]["horizon_ticks"] == 3
    parent = ROOT / config["parent"]["result"]
    assert sha(parent.read_bytes()) == PARENT_SHA and json.loads(parent.read_text())["complete"] is True
    assert sha(ID_LIST.read_bytes()) == ID_LIST_SHA256
    ids = _strict_ids(ID_LIST.read_bytes())
    source = ROOT / config["source"]["path"]
    source_evidence = _bind_opaque_source(source, ROOT / config["source"]["assembly"])
    assert source_evidence["sha256"] == SOURCE_SHA and source_evidence["size_bytes"] == 57038056
    metadata = inspect_metadata(source, ids)
    assert metadata["rows"] == 34272 and metadata["stations"] == 207 and metadata["expected_to_hdf_permutation"] == list(range(207))
    assert all(metadata["index"][key] == 0 for key in ["duplicate_count", "nonpositive_increment_count", "increments_not_300000000000_count"])
    layout = metadata["datasets"]["block0_values"]
    assert layout["chunks"] is None and layout["dtype"] == "<f8" and layout["filters"] == []
    for lo, hi in [(0, 8064), (8064, 12096)]:
        assert guard_decode_footprint(layout["shape"], layout["chunks"], lo, hi) == (lo, hi)
    import h5py
    assert h5py.__version__ == "3.16.0"
    write_exclusive_json(out / "exposure.json", {"value_decode_attempted": True, "authorized_rows": {"FIT": [0, 8064], "DEV": [8064, 12096]},
                         "reserved_unopened": [12096, 34272], "commit": head, "config_sha256": sha(raw), "module_sha256": module_sha,
                         "command": sys.argv, "versions": {"numpy": np.__version__, "h5py": h5py.__version__, "python": sys.version}})
    with h5py.File(source, "r") as handle:
        fit_raw = handle["df/block0_values"][0:8064, :]
        dev_raw = handle["df/block0_values"][8064:12096, :]
    fit_q, fit_valid, fit_counts = kernel.quantize_signal(fit_raw)
    dev_q, dev_valid, dev_counts = kernel.quantize_signal(dev_raw)
    diagnostics = {"FIT": fit_counts, "DEV": dev_counts}
    write_exclusive_json(out / "diagnostics.json", diagnostics)
    for count in diagnostics.values():
        assert count["finite_negative"] == 0, "negative processed values; stop before fit"
        assert count["finite_nonzero"] > 0, "empty partition eligibility; stop before fit"
        assert count["above127"] <= .01 * count["finite_nonzero"], "fixed frontend saturation gate failed; stop before fit"
    assert np.any(fit_valid)
    fallback = int(round_half_away_from_zero(np.mean(fit_q[fit_valid])))
    fit_anchors = anchors(0, 8064)
    gram, cross, count = np.zeros((25, 25)), np.zeros(25), 0
    for offset in range(0, len(fit_anchors), 288):
        selected = fit_anchors[offset:offset + 288]
        features = kernel.causal_features(fit_q, fit_valid, selected).reshape(-1, 24)
        eligible = fit_valid[selected + 3, :].reshape(-1)
        design = np.column_stack((np.ones(int(eligible.sum())), features[eligible].astype(np.float64) / 127))
        target = fit_q[selected + 3, :].reshape(-1)[eligible].astype(np.float64) / 127
        gram += design.T @ design; cross += design.T @ target; count += len(target)
    theta = kernel.fit_ridge_from_stats(gram, cross, count, ridge=.001)
    model = kernel.quantize_model(theta)
    dev_anchors = anchors(0, 4032)
    target_rows = dev_anchors + 8064 + 3
    target = dev_raw[dev_anchors + 3, :]
    eligible = dev_valid[dev_anchors + 3, :]
    predictions = {"constant": np.full(target.shape, fallback, dtype=np.int8), "hold": np.empty(target.shape, dtype=np.int8),
                   "float_linear": np.empty(target.shape, dtype=np.float32), "integer_linear": np.empty(target.shape, dtype=np.int8)}
    for offset in range(0, len(dev_anchors), 288):
        selected = dev_anchors[offset:offset + 288]
        features = kernel.causal_features(dev_q, dev_valid, selected).reshape(-1, 24)
        shape = (len(selected), 207); section = slice(offset, offset + len(selected))
        predictions["hold"][section] = kernel.hold(features, fallback).reshape(shape)
        predictions["float_linear"][section] = kernel.predict_float(features, theta).reshape(shape).astype(np.float32)
        predictions["integer_linear"][section] = kernel.predict_int(features, model).reshape(shape)
    scores = metrics(predictions, target, eligible, target_rows)
    assert all(score["pooled"]["eligible_cells"] > 0 and all(week["eligible_cells"] > 0 for week in score["weeks"]) for score in scores.values()), "empty pooled or week cohort"
    delta = scores["integer_linear"]["pooled"]["mae_rawunits"] - scores["float_linear"]["pooled"]["mae_rawunits"]
    gates = {"integer_minus_float_MAE_le_0point25": delta <= .25,
             "integer_beats_hold_both_weeks": all(scores["integer_linear"]["weeks"][i]["mae_rawunits"] < scores["hold"]["weeks"][i]["mae_rawunits"] for i in range(2)),
             "integer_beats_constant_both_weeks": all(scores["integer_linear"]["weeks"][i]["mae_rawunits"] < scores["constant"]["weeks"][i]["mae_rawunits"] for i in range(2))}
    with (out / "model.npz").open("xb") as stream:
        np.savez_compressed(stream, theta=theta, W=model["weights"], bias=np.int32(model["bias"]), shift=np.uint8(model["shift"]),
                            fallback=np.int8(fallback), gram=gram, cross=cross, count=np.int64(count))
    with (out / "predictions.npz").open("xb") as stream:
        np.savez_compressed(stream, target=target, eligible=eligible, target_rows=target_rows, **predictions)
    result = {"schema": "autorole.metr-local-forecast-result.v1", "complete": True, "resources": gate,
              "provenance": {"commit": head, "git_status": dirty.splitlines(), "config": CONFIG, "config_sha256": sha(raw), "module_sha256": module_sha},
              "input_bindings": [source_evidence, file_evidence(parent, purpose="qualified_source_parent"), file_evidence(ID_LIST, purpose="ordered_station_ids")],
              "value_exposure_rows": {"FIT": [0, 8064], "DEV": [8064, 12096]}, "reserved_unopened": [12096, 34272],
              "diagnostics": diagnostics, "fit_eligible_targets": count, "fit_anchors": len(fit_anchors), "dev_anchors": len(dev_anchors),
              "model": {"dimension": 24, "weight_shift": model["shift"], "fallback": fallback, "weights_shared_across207_nodes": True},
              "metrics": scores, "integer_minus_float_MAE_rawunits": delta, "gates": gates, "primary_gate": all(gates.values()),
              "costs": {"history_bytes_per_node": 24, "model_payload_bytes_per_node": 30, "anchor_counter_bytes_per_node": 4,
                        "arms": {"constant": {"resident_model_bytes": 1, "linear_MAC_per_prediction": 0, "minimal_history_bytes": 0},
                                 "hold": {"resident_model_bytes": 1, "linear_MAC_per_prediction": 0, "history_bytes": 24, "maximum_mask_tests_per_prediction": 12},
                                 "float_linear": {"resident_float64_model_and_fallback_bytes": 201, "history_bytes": 24, "float64_MAC_per_prediction": 24},
                                 "integer_linear": {"resident_model_bytes": 30, "history_bytes": 24, "int32_MAC_per_prediction": 24}},
                        "linear_logical_working_fields_bytes_per_node": 37, "working_fields_detail": "24byte materialized feature input +4byte accumulator +8byte widened requant field +1byte output; not a peak scratch/RAM claim; host array temporaries excluded",
                        "linear_MAC_per_prediction": 24, "DEV_inference_calls": len(dev_anchors) * 207,
                        "DEV_linear_MAC": len(dev_anchors) * 207 * 24, "DEV_sensing_values": 4032 * 207,
                        "DEV_history_value_and_mask_writes": 4032 * 207 * 2, "DEV_frontend_checks": 4032 * 207,
                        "TX_bytes": 0, "RX_bytes": 0, "allnodes_always_sense": True,
                        "excluded": "host Python/NumPy/HDF buffers, allocator alignment, deployed MCU overhead, physical frontend energy/time unmeasured"},
              "claim_boundary": "processed logical signal baseline only; no peer opportunity, role, novelty, native causality, independent-unit confirmation, MCU energy/latency or radio claim",
              "elapsed_seconds": time.monotonic() - start_time, "versions": {"numpy": np.__version__, "h5py": h5py.__version__, "python": sys.version}, "command": sys.argv,
              "output_artifacts": [file_evidence(out / p, purpose="local_baseline_output") for p in ["exposure.json", "diagnostics.json", "model.npz", "predictions.npz"]]}
    assert sum(p.stat().st_size for p in out.iterdir()) + len(json.dumps(result)) <= 8 << 20
    write_exclusive_json(out / "result.json", result)
    return {"complete": True, "primary_gate": result["primary_gate"], "metrics": {name: score["pooled"] for name, score in scores.items()}, "gates": gates, "elapsed_seconds": result["elapsed_seconds"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    caps.establish_resources()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        print(json.dumps(execute(args.output), sort_keys=True))
    except Exception as error:
        write_exclusive_json(args.output / "failure.json", {"complete": False, "error": type(error).__name__ + ": " + str(error), "partial_artifacts_preserved": True,
                             "value_decode_attempted": (args.output / "exposure.json").exists(), "command": sys.argv})
        raise


if __name__ == "__main__":
    main()
