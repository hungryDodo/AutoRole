"""Independent reference primitives for the bounded Freiburg FIT forecast.

This deliberately imports neither the campaign producer nor its source reader.
It is retained as a separately-authored cross-check, to be called by the serial
campaign driver after implementation is committed and before interpretation.
"""
from __future__ import annotations

import csv
import io
from datetime import datetime, timedelta, timezone
from typing import BinaryIO, Sequence

import numpy as np


FEATURES = 5
ARMS = ("OWN5", "CURRENT_PEER", "DELAYED_PEER")
I32_MAX = (1 << 31) - 1
I64_MAX = (1 << 63) - 1
Q30 = 1 << 30


def _hour(text: str) -> datetime:
    parsed = datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")
    if len(text) != 20 or parsed.strftime("%Y-%m-%dT%H:%M:%SZ") != text or parsed.minute or parsed.second:
        raise ValueError("reference boundary must be an exact UTC hour")
    return parsed.replace(tzinfo=timezone.utc)


def _hours(start: str, stop: str) -> list[str]:
    left, right = _hour(start), _hour(stop)
    if not (_hour("2022-09-01T00:00:00Z") <= left < right <= _hour("2023-01-01T00:00:00Z")):
        raise ValueError("reference interval must stay inside September-December")
    result = []
    while left < right:
        result.append(left.strftime("%Y-%m-%dT%H:%M:%SZ"))
        left += timedelta(hours=1)
    return result


def read_period(stream: BinaryIO, node_ids: Sequence[str], start: str, stop: str) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Read only requested Ta rows, leaving imputed values undecoded."""

    nodes = list(node_ids)
    if not nodes or len(nodes) != len(set(nodes)) or "FRTECH" in nodes:
        raise ValueError("invalid reference node roster")
    names = _hours(start, stop)
    row_for, col_for = {v: i for i, v in enumerate(names)}, {v: i for i, v in enumerate(nodes)}
    values = np.full((len(names), len(nodes)), np.nan, dtype=np.float64)
    observed = np.zeros(values.shape, dtype=bool)
    seen = np.zeros(values.shape, dtype=bool)
    header = next(csv.reader([stream.readline().decode("utf-8-sig").rstrip("\r\n")]))
    if header != ["datetime_UTC", "station_id", "variable,value", "data_type"]:
        raise ValueError("unexpected Freiburg header")
    start_b, stop_b = start.encode("ascii"), stop.encode("ascii")
    observed_cells = imputed_cells = 0
    for raw in stream:
        if not (start_b <= raw[:20] < stop_b):
            continue
        row = next(csv.reader([raw.decode("utf-8").rstrip("\r\n")]))
        if len(row) != 5:
            raise ValueError("unexpected Freiburg row")
        timestamp, station, variable, raw_value, kind = row
        if timestamp not in row_for or station == "FRTECH" or station not in col_for or variable != "Ta_deg_C":
            continue
        cell = row_for[timestamp], col_for[station]
        if seen[cell] or kind not in {"observed", "imputed"}:
            raise ValueError("duplicate or invalid Ta cell")
        seen[cell] = True
        if kind == "imputed":
            imputed_cells += 1
        else:
            value = float(raw_value)
            if not np.isfinite(value):
                raise ValueError("nonfinite observed Ta")
            values[cell], observed[cell] = value, True
            observed_cells += 1
    if not seen.all():
        raise ValueError("requested Ta period is incomplete")
    return values, observed, {"hours": len(names), "nodes": len(nodes), "ta_cells": int(seen.size), "observed_cells": observed_cells, "imputed_cells": imputed_cells}


def read_metadata(stream: BinaryIO) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Independently parse the active roster and nearest nonself route."""

    rows = list(csv.DictReader(io.StringIO(stream.read().decode("utf-8-sig"))))
    need = {"station_id", "station_lat", "station_lon", "station_elevation"}
    if len(rows) != 42 or any(not need <= set(row) for row in rows) or len({row["station_id"] for row in rows}) != 42:
        raise ValueError("unexpected Freiburg metadata")
    rows = [row for row in rows if row["station_id"] != "FRTECH"]
    if len(rows) != 41:
        raise ValueError("unexpected active roster")
    node_ids = [row["station_id"] for row in rows]
    lat = np.asarray([float(row["station_lat"]) for row in rows]); lon = np.asarray([float(row["station_lon"]) for row in rows])
    elevation = np.asarray([float(row["station_elevation"]) for row in rows])
    if not np.isfinite(lat).all() or not np.isfinite(lon).all() or not np.isfinite(elevation).all():
        raise ValueError("nonfinite metadata coordinates")
    lat0 = float(lat.mean())
    coordinates = np.column_stack(((lon - lon.mean()) * (111_320.0 * np.cos(np.deg2rad(lat0))), (lat - lat0) * 110_540.0))
    route = np.empty(41, dtype=np.int64)
    for i in range(41):
        d2 = ((coordinates - coordinates[i]) ** 2).sum(axis=1)
        route[i] = min((j for j in range(41) if j != i), key=lambda j: (d2[j], node_ids[j]))
    return node_ids, coordinates, route


def div_even(numerator: int, denominator: int) -> int:
    if denominator <= 0:
        raise ValueError("nonpositive divisor")
    sign = -1 if numerator < 0 else 1
    quotient, remainder = divmod(abs(int(numerator)), denominator)
    return sign * (quotient + int(2 * remainder > denominator or (2 * remainder == denominator and quotient & 1)))


def code_residual(millic: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scalar specified signed nearest-even 0.1-C encoder, with clip flags."""

    flat = np.asarray(millic, dtype=np.int64).reshape(-1)
    raw = np.asarray([div_even(int(value), 100) for value in flat], dtype=np.int64).reshape(np.shape(millic))
    return np.clip(raw, -127, 127).astype(np.int8), (raw < -127) | (raw > 127)


def reference_curve(values: np.ndarray, observed: np.ndarray, start_hour: int = 0) -> dict[str, object]:
    values, observed = np.asarray(values, dtype=np.float64), np.asarray(observed, dtype=bool)
    if values.ndim != 2 or observed.shape != values.shape:
        raise ValueError("invalid curve arrays")
    curve, support = [], []
    for hour in range(24):
        chosen = ((np.arange(values.shape[0] - 1) + start_hour) % 24 == hour)[:, None] & observed[:-1] & observed[1:]
        counts = chosen.sum(axis=0)
        if not np.any(counts):
            raise ValueError("unsupported clock hour")
        means = np.divide(np.where(chosen, values[1:] - values[:-1], 0.0).sum(axis=0), counts, out=np.zeros(values.shape[1]), where=counts != 0)
        curve.append(float(means[counts != 0].mean())); support.append(counts.astype(int).tolist())
    floats = np.asarray(curve)
    raw = np.rint(floats * 100.0).astype(np.int64)
    return {"float": floats.tolist(), "codes": np.clip(raw, -127, 127).astype(int).tolist(), "clipped": int(np.count_nonzero(np.abs(raw) > 127)), "support": support}


def reference_features(values: np.ndarray, observed: np.ndarray, route: np.ndarray, curve: dict[str, object], start_hour: int = 0) -> dict[str, np.ndarray]:
    """Build only causal model features and common t+1 support, independently."""

    values, observed, route = np.asarray(values, dtype=np.float64), np.asarray(observed, dtype=bool), np.asarray(route, dtype=np.int64)
    ticks, nodes = values.shape
    if observed.shape != values.shape or route.shape != (nodes,) or np.any(route == np.arange(nodes)):
        raise ValueError("invalid reference replay inputs")
    qcurve, fcurve = np.asarray(curve["codes"], dtype=np.int64), np.asarray(curve["float"], dtype=np.float64)
    codes = np.zeros((ticks, nodes, 3, FEATURES), dtype=np.int8); features = np.zeros((ticks, nodes, 3, FEATURES)); ready = np.zeros((ticks, nodes), dtype=bool)
    peer = np.zeros((ticks, nodes, 2), dtype=bool); sender = np.zeros((ticks, nodes), dtype=np.int8); sender_valid = np.zeros((ticks, nodes), dtype=bool)
    milli = np.rint(np.where(observed, values, 0.0) * 1000.0).astype(np.int64)
    for t in range(ticks):
        hour = (start_hour + t - 1) % 24
        if t:
            sender_valid[t] = observed[t] & observed[t - 1]
            sender[t], _ = code_residual(milli[t] - milli[t - 1] - 10 * qcurve[hour])
        peer[t, :, 0] = sender_valid[t, route]
        if t:
            peer[t, :, 1] = sender_valid[t - 1, route]
        if t < 5 or not np.any(observed[t - 5:t + 1].all(axis=0)):
            continue
        ids = np.flatnonzero(observed[t - 5:t + 1].all(axis=0)); ready[t, ids] = True
        own_milli = np.diff(milli[t - 5:t + 1, ids], axis=0) - 10 * qcurve[(start_hour + np.arange(t - 5, t)) % 24, None]
        own_float = np.diff(values[t - 5:t + 1, ids], axis=0) - fcurve[(start_hour + np.arange(t - 5, t)) % 24, None]
        own_code, _ = code_residual(own_milli)
        codes[t, ids, 0] = own_code.T; features[t, ids, 0] = own_float.T
        for arm in (1, 2):
            codes[t, ids, arm, :4] = own_code[1:].T; features[t, ids, arm, :4] = own_float[1:].T
        codes[t, ids, 1, 4] = np.where(peer[t, ids, 0], sender[t, route[ids]], 0)
        codes[t, ids, 2, 4] = np.where(peer[t, ids, 1], sender[t - 1, route[ids]] if t else 0, 0)
        features[t, ids, 1:, 4] = codes[t, ids, 1:, 4] * 0.1
    future = np.zeros_like(observed); future[:-1] = observed[1:]
    return {"codes": codes, "features": features, "ready": ready, "peer_valid": peer, "common": ready & future & peer.all(axis=2)}


def _ridge_centered(x: np.ndarray, y: np.ndarray, row_weight: np.ndarray) -> tuple[np.ndarray, float, float]:
    total = float(row_weight.sum())
    mean_x = (x * row_weight[:, None]).sum(axis=0) / total; mean_y = float((y * row_weight).sum() / total)
    centered = x - mean_x; response = y - mean_y
    normal = centered.T @ (centered * row_weight[:, None]) + 0.001 * np.eye(FEATURES)
    rhs = centered.T @ (row_weight * response)
    weights = np.linalg.solve(normal, rhs); bias = mean_y - float(mean_x @ weights)
    residual = float(np.max(np.abs(normal @ weights - rhs)))
    return weights, bias, residual


def _quantize_reference(weights: np.ndarray, bias: float) -> dict[str, object]:
    maximum = float(np.abs(weights).max())
    scale = maximum / 127.0 if maximum else 1.0 / 127.0
    qweights = np.rint(weights / scale).astype(np.int64)
    qbias = int(np.rint(bias / (0.1 * scale)))
    multiplier = int(np.rint(100.0 * scale * Q30))
    bound = abs(qbias) + 127 * int(np.abs(qweights).sum())
    if (not np.isfinite(scale) or np.any(qweights < -127) or np.any(qweights > 127)
            or not -(1 << 31) <= qbias <= I32_MAX or multiplier < 0
            or bound > I32_MAX or bound * multiplier >= I64_MAX):
        raise ValueError("reference integer export is unsafe")
    return {"weights": qweights.astype(int).tolist(), "bias": qbias, "scale": scale,
            "multiplier": multiplier, "accumulator_bound": bound,
            "product_bound": bound * multiplier}


def _fit_models(values: np.ndarray, observed: np.ndarray, trace: dict[str, np.ndarray], curve: dict[str, object]) -> tuple[dict[str, dict[str, object]], list[int]]:
    """Fit all three shared ridges with equal node mass and centered features."""

    common = trace["common"]; counts = common.sum(axis=0).astype(np.int64)
    if np.any(counts < 128):
        raise ValueError("insufficient common training support")
    tick, node = np.nonzero(common); target = values[tick + 1, node] - values[tick, node] - np.asarray(curve["float"])[tick % 24]
    weights = 1.0 / (values.shape[1] * counts[node])
    models: dict[str, dict[str, object]] = {}
    for arm, name in enumerate(ARMS):
        coefficient, bias, normal_error = _ridge_centered(trace["features"][tick, node, arm], target, weights)
        models[name] = {"weights": coefficient.tolist(), "bias": bias,
                        "integer": _quantize_reference(coefficient, bias),
                        "normal_equation_max_abs_residual": normal_error}
    return models, counts.astype(int).tolist()


def fit_reference(values: np.ndarray, observed: np.ndarray, route: np.ndarray) -> dict[str, object]:
    """Independently derive the train-only curve and three shared models."""

    curve = reference_curve(values, observed)
    trace = reference_features(values, observed, route, curve)
    models, counts = _fit_models(values, observed, trace, curve)
    return {"curve": curve, "models": models, "common_train_counts": counts}


def integer_forward_scalar(code: Sequence[int], integer: dict[str, object]) -> int:
    """Big-int scalar version of the native affine operation for parity checks."""

    weights = [int(value) for value in integer["weights"]]; bias = int(integer["bias"]); multiplier = int(integer["multiplier"])
    if len(code) != FEATURES or len(weights) != FEATURES or any(value < -127 or value > 127 for value in list(code) + weights):
        raise ValueError("invalid signed affine codes")
    bound = abs(bias) + 127 * sum(abs(value) for value in weights)
    if bound > I32_MAX or multiplier < 0 or bound * multiplier >= I64_MAX:
        raise ValueError("unsafe integer affine parameters")
    return div_even(bias * multiplier + sum(int(a) * int(b) * multiplier for a, b in zip(code, weights, strict=True)), Q30)


def replay_reference(values: np.ndarray, observed: np.ndarray, route: np.ndarray,
                     curve: dict[str, object], models: dict[str, dict[str, object]]) -> dict[str, np.ndarray]:
    """Replay model-ready rows and exact integer/FP residual predictions.

    This reference intentionally stops at causal prediction values.  It does
    not claim to independently reproduce packet byte serialization, deployment
    state snapshots, or operation-ledger accounting.
    """

    trace = reference_features(values, observed, route, curve)
    ticks, nodes = values.shape
    predictions = np.full((ticks, nodes, 3), np.nan, dtype=np.float64)
    shadow = predictions.copy(); residual = np.zeros((ticks, nodes, 3), dtype=np.int64)
    curve_codes = np.asarray(curve["codes"], dtype=np.int64); curve_float = np.asarray(curve["float"], dtype=np.float64)
    ready = trace["ready"]
    canonical = np.rint(np.where(observed, values, 0.0) * 1000.0).astype(np.int64)
    for tick, node in zip(*np.nonzero(ready), strict=True):
        for arm, name in enumerate(ARMS):
            model = models[name]
            residual[tick, node, arm] = integer_forward_scalar(trace["codes"][tick, node, arm].tolist(), model["integer"])
            predictions[tick, node, arm] = (canonical[tick, node] + 10 * curve_codes[tick % 24] + residual[tick, node, arm]) / 1000.0
            shadow[tick, node, arm] = (values[tick, node] + curve_float[tick % 24]
                                       + float(trace["features"][tick, node, arm] @ np.asarray(model["weights"], dtype=np.float64)) + float(model["bias"]))
    trace.update(predictions=predictions, shadow=shadow, residual_predictions=residual)
    return trace


def metrics_reference(values: np.ndarray, observed: np.ndarray, trace: dict[str, np.ndarray]) -> dict[str, object]:
    """Compute exact-hour common-support errors for the three fitted arms."""

    target = np.full_like(values, np.nan); target[:-1] = values[1:]
    common = trace["common"]
    report: dict[str, object] = {"common_support": common.sum(axis=0).astype(int).tolist(), "arms": {}}
    for arm, name in enumerate(ARMS):
        error = trace["predictions"][:, :, arm] - target
        nodes = []
        for node in range(values.shape[1]):
            selected = error[common[:, node], node]
            nodes.append({"count": len(selected), "RMSE_degC": float(np.sqrt(np.mean(selected ** 2))) if len(selected) else None,
                          "MAE_degC": float(np.mean(np.abs(selected))) if len(selected) else None,
                          "bias_degC": float(np.mean(selected)) if len(selected) else None})
        report["arms"][name] = {"nodes": nodes, "equal_node_RMSE_degC": float(np.mean([node["RMSE_degC"] for node in nodes])) if all(node["count"] for node in nodes) else None}
    return report
