#!/usr/bin/env python3
"""Independent, bounded replay of the frozen local METR-LA forecast result."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
for _thread in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread] = "1"
import audit_sensorscope_metadata as caps
import numpy as np
import yaml

from autorole.data.pems_hdf import inspect_metadata
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state, verify_file_evidence, write_exclusive_json


SOURCE_SHA = "64784b76d6fb8ec9bff4b6decafb354da2bb37840468fdccee5044e511277c05"
PARENT_SHA = "1b87dcb43633a4b5839716f684ae666a8b41e355cf9b037ad223b678857db56e"
ROWS, NODES, DECODE_STOP = 34272, 207, 12096
CONFIG = "configs/tasks/metr_local_forecast_v1.yaml"
ID_LIST_SHA = "3ba026caa2e6263ab0ea54b0fa1b125dbfa7216544cd05313b555e826292b990"
CURRENT_INPUTS = ("scripts/data/replay_metr_local_forecast.py", "src/autorole/data/pems_hdf.py", "scripts/data/audit_sensorscope_metadata.py", "src/autorole/utils/provenance.py", "src/autorole/utils/q7.py", CONFIG)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _historical(commit: str, path: str) -> bytes:
    return subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT)


def _round(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.copysign(np.floor(np.abs(x) + 0.5), x)


def _quantize(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    finite = np.isfinite(raw)
    valid = finite & (raw != 0.0)
    rounded = _round(np.where(finite, raw, 0.0))
    q = np.where(valid, np.clip(rounded, 0, 127), 0).astype(np.int8)
    return q, valid, {
        "finite_nonzero": int(valid.sum()), "invalid_zero": int((finite & (raw == 0)).sum()),
        "invalid_nonfinite": int((~finite).sum()), "finite_negative": int((finite & (raw < 0)).sum()),
        "above127": int((valid & (raw > 127)).sum()), "clipped_low": int((valid & (rounded < 0)).sum()),
        "clipped_high": int((valid & (rounded > 127)).sum()),
    }


def _anchors(start: int, stop: int) -> np.ndarray:
    return np.arange(start + 11, stop - 3, dtype=np.int64)


def _features(q: np.ndarray, valid: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    if q.dtype != np.int8 or valid.dtype != np.bool_ or q.shape != valid.shape or q.ndim != 2:
        raise ValueError("invalid local signal arrays")
    if anchors.ndim != 1 or np.any(anchors < 11) or np.any(anchors >= q.shape[0]):
        raise ValueError("non-causal anchor")
    # This replay intentionally uses a different construction from the production helper.
    windows = np.lib.stride_tricks.sliding_window_view(q, 12, axis=0)
    masks = np.lib.stride_tricks.sliding_window_view(valid, 12, axis=0)
    selected = anchors - 11
    values = windows[selected, :, ::-1]
    encoded_masks = np.where(masks[selected, :, ::-1], 127, 0).astype(np.int8)
    return np.concatenate((values, encoded_masks), axis=2)


def _hold(features: np.ndarray, fallback: int) -> np.ndarray:
    values, masks = features[..., :12], features[..., 12:]
    eligible = masks == 127
    first = eligible.argmax(axis=-1)
    chosen = np.take_along_axis(values, first[..., None], axis=-1)[..., 0]
    return np.where(eligible.any(axis=-1), chosen, fallback).astype(np.int8)


def _quantized_model(theta: np.ndarray) -> tuple[np.ndarray, np.int32, int]:
    for shift in range(14, -1, -1):
        weights = _round(theta[1:] * (1 << shift))
        bias = _round(np.asarray(127.0 * theta[0] * (1 << shift))).item()
        if np.any(np.abs(weights) > 127) or not np.iinfo(np.int32).min <= bias <= np.iinfo(np.int32).max:
            continue
        bound = abs(int(bias)) + int(np.sum(np.abs(weights.astype(np.int64)) * 127))
        if bound <= np.iinfo(np.int32).max:
            return weights.astype(np.int8), np.int32(bias), shift
    raise ValueError("unrepresentable model")


def _predict_int(features: np.ndarray, weights: np.ndarray, bias: np.int32, shift: int) -> np.ndarray:
    accumulator = features.astype(np.int64) @ weights.astype(np.int64) + int(bias)
    divisor = 1 << shift
    rounded = np.sign(accumulator) * ((np.abs(accumulator) + divisor // 2) // divisor)
    return np.clip(rounded, 0, 127).astype(np.int8)


def _metrics(predictions: dict[str, np.ndarray], target: np.ndarray, eligible: np.ndarray, rows: np.ndarray) -> dict:
    result = {}
    def summary(error: np.ndarray, selection: np.ndarray) -> dict:
        values = error[eligible & selection]
        return {"eligible_cells": int(values.size), "mae_rawunits": None if not values.size else float(np.mean(np.abs(values))),
                "rmse_rawunits": None if not values.size else float(np.sqrt(np.mean(values * values)))}
    for name, prediction in predictions.items():
        error = np.asarray(prediction, dtype=np.float64) - target
        result[name] = {
            "pooled": summary(error, np.ones((len(rows), 1), dtype=bool)),
            "weeks": [summary(error, ((rows < 10080) if week == 0 else (rows >= 10080))[:, None]) for week in range(2)],
            "days": [{"index_day": day, **summary(error, (rows // 288 == day)[:, None])} for day in range(28, 42)],
            "nodes": [{"node_column": node, **summary(error, (np.arange(NODES) == node)[None, :])} for node in range(NODES)],
        }
    return result


def _max_difference(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)))) if left.size else 0.0


def _metric_max_difference(left: object, right: object) -> float:
    """Compare every retained scalar in a nested metric report."""
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            return float("inf")
        return max((_metric_max_difference(left[key], right[key]) for key in left), default=0.0)
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return float("inf")
        return max((_metric_max_difference(a, b) for a, b in zip(left, right, strict=True)), default=0.0)
    if left is None or right is None:
        return 0.0 if left is right else float("inf")
    if isinstance(left, bool) or isinstance(right, bool):
        return 0.0 if left == right else float("inf")
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right))
    return 0.0 if left == right else float("inf")


def _read_authorized_values(source: Path, metadata: dict) -> np.ndarray:
    layout = metadata["datasets"]["block0_values"]
    if layout["shape"] != [ROWS, NODES] or layout["dtype"] != "<f8" or layout["chunks"] is not None or layout["filters"] != []:
        raise ValueError("values layout is not contiguous little-endian float64")
    import h5py
    with h5py.File(source, "r") as handle:
        dataset = handle["df/block0_values"]
        offset = dataset.id.get_offset()
        if not isinstance(offset, int) or offset <= 0 or dataset.shape != (ROWS, NODES) or dataset.dtype.str != "<f8":
            raise ValueError("values dataset has no usable raw offset")
    expected = DECODE_STOP * NODES
    with source.open("rb") as stream:
        stream.seek(offset)
        values = np.fromfile(stream, dtype="<f8", count=expected)
    if values.size != expected:
        raise ValueError("short authorized raw read")
    return values.reshape(DECODE_STOP, NODES)


def _artifact(production: Path, result: dict, name: str) -> Path:
    records = result.get("output_artifacts")
    if not isinstance(records, list):
        raise ValueError("production result lacks artifact evidence")
    wanted = (production / name).resolve()
    for record in records:
        if isinstance(record, dict) and Path(str(record.get("path", ""))).resolve() == wanted:
            return verify_file_evidence(record)
    raise ValueError(f"production result does not bind {name}")


def execute(production: Path, output: Path) -> dict:
    started = time.monotonic()
    gate = caps.resource_gate()
    production = production.resolve()
    primary_path = production / "result.json"
    primary_raw = primary_path.read_bytes()
    primary = json.loads(primary_raw)
    if primary.get("schema") != "autorole.metr-local-forecast-result.v1" or primary.get("complete") is not True:
        raise ValueError("production result is incomplete or has the wrong schema")
    provenance = primary.get("provenance")
    if not isinstance(provenance, dict) or not isinstance(provenance.get("commit"), str):
        raise ValueError("production provenance is incomplete")
    commit = provenance["commit"]
    head, dirty = repository_state(ROOT)
    current_inventory = {path: _sha(committed_bytes(ROOT / path, ROOT, head)) for path in CURRENT_INPUTS}
    config_raw = _historical(commit, CONFIG)
    if _sha(config_raw) != provenance.get("config_sha256"):
        raise ValueError("historical config hash differs from production provenance")
    modules = provenance.get("module_sha256")
    if not isinstance(modules, dict) or not modules or any(not isinstance(path, str) or _sha(_historical(commit, path)) != expected for path, expected in modules.items()):
        raise ValueError("historical production code hash differs from provenance")
    config = yaml.safe_load(config_raw)
    partitions = config.get("partitions", {})
    if (config.get("schema"), {name: partitions.get(name) for name in ("FIT", "DEV", "RESERVED")}, config["task"]["history_ticks"], config["task"]["horizon_ticks"], config["models"]["ridge_lambda"], config["source"].get("sha256"), config["source"].get("bytes")) != (
        "autorole.metr-local-forecast.v1", {"FIT": [0, 8064], "DEV": [8064, 12096], "RESERVED": [12096, 34272]}, 12, 3, .001, SOURCE_SHA, 57038056):
        raise ValueError("frozen task boundaries differ")
    if primary.get("value_exposure_rows") != {"FIT": [0, 8064], "DEV": [8064, 12096]} or primary.get("reserved_unopened") != [12096, 34272]:
        raise ValueError("production exposure declaration differs")
    bindings = primary.get("input_bindings")
    if not isinstance(bindings, list):
        raise ValueError("production source bindings missing")
    for binding in bindings:
        verify_file_evidence(binding)
    artifacts = primary.get("output_artifacts")
    if not isinstance(artifacts, list):
        raise ValueError("production output bindings missing")
    for artifact in artifacts:
        verify_file_evidence(artifact)
    source = (ROOT / config["source"]["path"]).resolve()
    source_binding = next((item for item in bindings if isinstance(item, dict) and item.get("sha256") == SOURCE_SHA), None)
    if source_binding is None or Path(str(source_binding.get("path", ""))).resolve() != source:
        raise ValueError("pinned source binding differs")
    verify_file_evidence(source_binding)
    if source.stat().st_size != 57038056:
        raise ValueError("source size differs")
    parent = (ROOT / config["parent"]["result"]).resolve()
    if _sha(parent.read_bytes()) != PARENT_SHA or json.loads(parent.read_text()).get("complete") is not True:
        raise ValueError("qualified parent pin differs")
    ids_path = ROOT / "outputs/p1r_activity/pems_metadata_qualification_v1/explicit_v3/source/graph_sensor_ids.txt"
    ids_raw = ids_path.read_bytes()
    if _sha(ids_raw) != ID_LIST_SHA:
        raise ValueError("station roster SHA differs")
    ids = [item for item in ids_raw.decode("ascii").replace(",", " ").split()]
    if len(ids) != NODES or len(set(ids)) != NODES:
        raise ValueError("station roster differs")
    metadata = inspect_metadata(source, ids)
    if metadata["expected_to_hdf_permutation"] != list(range(NODES)) or metadata["rows"] != ROWS or metadata["stations"] != NODES:
        raise ValueError("metadata identity differs")
    write_exclusive_json(output / "exposure.json", {"authorized_rows": {"FIT": [0, 8064], "DEV": [8064, 12096]}, "reserved_unopened": [12096, 34272], "raw_read": "seek+fromfile contiguous prefix only"})
    raw = _read_authorized_values(source, metadata)
    fit_raw, dev_raw = raw[:8064], raw[8064:]
    fit_q, fit_valid, fit_counts = _quantize(fit_raw)
    dev_q, dev_valid, dev_counts = _quantize(dev_raw)
    diagnostics = {"FIT": fit_counts, "DEV": dev_counts}
    if any(item["finite_negative"] or not item["finite_nonzero"] or item["above127"] > .01 * item["finite_nonzero"] for item in diagnostics.values()):
        raise ValueError("frozen input gate failed")
    fallback = int(_round(np.asarray(np.mean(fit_q[fit_valid]))).item())
    gram, cross, count = np.zeros((25, 25)), np.zeros(25), 0
    fit_anchors = _anchors(0, 8064)
    for offset in range(0, len(fit_anchors), 576):
        selected = fit_anchors[offset:offset + 576]
        feat = _features(fit_q, fit_valid, selected).reshape(-1, 24)
        eligible = fit_valid[selected + 3].reshape(-1)
        x = np.column_stack((np.ones(int(eligible.sum())), feat[eligible].astype(np.float64) / 127.0))
        y = fit_q[selected + 3].reshape(-1)[eligible].astype(np.float64) / 127.0
        gram += x.T @ x; cross += x.T @ y; count += len(y)
    penalty = np.diag([0.0] + [count * .001] * 24)
    theta, residuals, rank, singular = np.linalg.lstsq(gram + penalty, cross, rcond=None)
    if rank != 25 or not np.isfinite(theta).all():
        raise ValueError("independent ridge solve failed")
    model_file = _artifact(production, primary, "model.npz")
    predictions_file = _artifact(production, primary, "predictions.npz")
    with np.load(model_file, allow_pickle=False) as saved:
        saved_model = {name: saved[name] for name in saved.files}
    required_model = {"theta", "W", "bias", "shift", "fallback", "gram", "cross", "count"}
    if set(saved_model) != required_model:
        raise ValueError("production model artifact fields differ")
    W, bias, shift = _quantized_model(theta)
    model_proofs = {
        "theta_max_abs_diff": _max_difference(theta, saved_model["theta"]),
        "gram_max_abs_diff": _max_difference(gram, saved_model["gram"]),
        "cross_max_abs_diff": _max_difference(cross, saved_model["cross"]),
        "count_exact": bool(count == int(saved_model["count"])), "fallback_exact": bool(fallback == int(saved_model["fallback"])),
        "weights_exact": bool(np.array_equal(W, saved_model["W"])), "bias_exact": bool(bias == saved_model["bias"]), "shift_exact": bool(shift == int(saved_model["shift"])),
        "diagnostics_exact": diagnostics == primary.get("diagnostics"), "fit_target_count_exact": bool(count == primary.get("fit_eligible_targets")),
        "fit_anchor_count_exact": bool(len(fit_anchors) == primary.get("fit_anchors")),
    }
    model_proofs["statistics_within_tolerance"] = model_proofs["theta_max_abs_diff"] <= 1e-9 and model_proofs["gram_max_abs_diff"] <= 1e-7 and model_proofs["cross_max_abs_diff"] <= 1e-7
    dev_anchors = _anchors(0, 4032)
    feature = _features(dev_q, dev_valid, dev_anchors)
    target_rows = dev_anchors + 8064 + 3
    target, eligible = dev_raw[dev_anchors + 3], dev_valid[dev_anchors + 3]
    predictions = {
        "constant": np.full(target.shape, fallback, dtype=np.int8), "hold": _hold(feature, fallback),
        "float_linear": np.clip(127.0 * theta[0] + feature.astype(np.float64) @ theta[1:], 0, 127).astype(np.float32),
        "integer_linear": _predict_int(feature, W, bias, shift),
    }
    with np.load(predictions_file, allow_pickle=False) as saved:
        saved_predictions = {name: saved[name] for name in saved.files}
    required_predictions = {"target", "eligible", "target_rows", "constant", "hold", "float_linear", "integer_linear"}
    if set(saved_predictions) != required_predictions:
        raise ValueError("production predictions artifact fields differ")
    array_proofs = {
        "target_rawbits_exact": bool(np.array_equal(target.view(np.uint64), saved_predictions["target"].view(np.uint64))),
        "eligible_exact": bool(np.array_equal(eligible, saved_predictions["eligible"])), "target_rows_exact": bool(np.array_equal(target_rows, saved_predictions["target_rows"])),
        "constant_exact": bool(np.array_equal(predictions["constant"], saved_predictions["constant"])), "hold_exact": bool(np.array_equal(predictions["hold"], saved_predictions["hold"])),
        "integer_linear_exact": bool(np.array_equal(predictions["integer_linear"], saved_predictions["integer_linear"])),
        "float_linear_max_abs_diff": _max_difference(predictions["float_linear"], saved_predictions["float_linear"]),
    }
    array_proofs["float_linear_within_explicit_float32_limit"] = array_proofs["float_linear_max_abs_diff"] <= 1e-5
    # The retained float32 values, not the independently recomputed float64
    # precursor, were the frozen metric input in the production result.
    retained_metric_predictions = dict(predictions)
    retained_metric_predictions["float_linear"] = saved_predictions["float_linear"]
    scores = _metrics(retained_metric_predictions, target, eligible, target_rows)
    metric_diff = _metric_max_difference(scores, primary.get("metrics"))
    delta = scores["integer_linear"]["pooled"]["mae_rawunits"] - scores["float_linear"]["pooled"]["mae_rawunits"]
    gates = {"integer_minus_float_MAE_le_0point25": delta <= .25, "integer_beats_hold_both_weeks": all(scores["integer_linear"]["weeks"][i]["mae_rawunits"] < scores["hold"]["weeks"][i]["mae_rawunits"] for i in range(2)), "integer_beats_constant_both_weeks": all(scores["integer_linear"]["weeks"][i]["mae_rawunits"] < scores["constant"]["weeks"][i]["mae_rawunits"] for i in range(2))}
    costs = primary.get("costs")
    cost_proof = isinstance(costs, dict) and all(costs.get(key) == value for key, value in {"history_bytes_per_node": 24, "model_payload_bytes_per_node": 30, "anchor_counter_bytes_per_node": 4, "linear_MAC_per_prediction": 24, "DEV_inference_calls": len(dev_anchors) * NODES, "DEV_linear_MAC": len(dev_anchors) * NODES * 24, "TX_bytes": 0, "RX_bytes": 0}.items())
    proofs = {**model_proofs, **array_proofs, "dev_anchor_count_exact": bool(len(dev_anchors) == primary.get("dev_anchors")), "all_metric_max_abs_diff": metric_diff, "metrics_within_tolerance": metric_diff <= 1e-10, "cost_fields_exact": cost_proof, "gates_exact": gates == primary.get("gates"), "primary_gate_exact": bool(all(gates.values()) == primary.get("primary_gate")), "no_reserved_reads": True}
    result = {"schema": "autorole.metr-local-forecast-replay.v1", "complete": bool(all(value for value in proofs.values() if isinstance(value, bool))), "resources": gate, "production": file_evidence(primary_path, purpose="frozen_production_result"), "historical_commit": commit, "historical_config_sha256": _sha(config_raw), "replay_provenance": {"commit": head, "git_status": dirty.splitlines(), "committed_input_sha256": current_inventory}, "source": file_evidence(source, purpose="pinned_METR_LA_source"), "input_bindings": bindings, "value_exposure_rows": {"FIT": [0, 8064], "DEV": [8064, 12096]}, "reserved_unopened": [12096, 34272], "diagnostics": diagnostics, "proofs": proofs, "metrics": scores, "integer_minus_float_MAE_rawunits": delta, "gates": gates, "elapsed_seconds": time.monotonic() - started, "versions": {"numpy": np.__version__, "python": sys.version}, "output_artifacts": [file_evidence(output / "exposure.json", purpose="replay_exposure_declaration")]}
    if sum(path.stat().st_size for path in output.iterdir()) + len(json.dumps(result, allow_nan=False)) > 8 << 20:
        raise ValueError("replay output exceeds 8MiB")
    write_exclusive_json(output / "result.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    caps.establish_resources()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        result = execute(args.production, args.output)
        print(json.dumps({"complete": result["complete"], "proofs": result["proofs"]}, sort_keys=True))
        return 0 if result["complete"] else 1
    except Exception as error:
        write_exclusive_json(args.output / "failure.json", {"complete": False, "error": f"{type(error).__name__}: {error}", "partial_artifacts_preserved": True, "command": sys.argv})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
