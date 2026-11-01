"""Frozen integer features and scalar ridge-gate export for the gas pilot.

Runtime consumes current cheap INT32 accumulators, UINT8 belief codes, age,
node identity, and precompiled integer metadata. The controller must establish
that belief is from the past; the numeric codec alone cannot prove its origin.
"""
from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import Any

import numpy as np

from .int8_affine import round_div_even
from .gas_policy_accounting import add as _count

FEATURES, LOGITS = 30, 10
_I32, _I64 = np.iinfo(np.int32), np.iinfo(np.int64)


def _integer(value: object, name: str, lo: int, hi: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if not lo <= value <= hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}]")
    return value


def _vector(value: object, name: str, length: int, lo: int, hi: int, *, _validation=None) -> np.ndarray:
    if _validation is not None:
        v = _validation
        a = v.asarray('weights_raw', value)
        if (a.ndim != 1 or a.shape != (length,) or a.dtype.kind not in 'iu'
                or v.call('weights_low_any','any',v.call('weights_low','less',a,lo))
                or v.call('weights_high_any','any',v.call('weights_high','greater',a,hi))):
            raise ValueError(f"{name} must be an integer [{length}] vector in [{lo}, {hi}]")
        return v.call('weights_i64','astype',a,dtype=np.int64,copy=False)
    a = np.asarray(value)
    if a.ndim != 1 or a.shape != (length,) or a.dtype.kind not in "iu" or np.any(a < lo) or np.any(a > hi):
        raise ValueError(f"{name} must be an integer [{length}] vector in [{lo}, {hi}]")
    return a.astype(np.int64, copy=False)


def quantize_probabilities(probabilities: object, *, buffer_observer=None) -> np.ndarray:
    """Independently nearest-even encode ten probabilities as UINT8.

    ``buffer_observer(op, component, bytes)`` is a private optional logical
    dataflow hook.  It does not alter validation, rounding, or legacy output.
    """
    from .gas_validation_payloads import validation_scope
    with validation_scope('receiver_probability_validation') as v:
        p = v.asarray('probabilities', probabilities, dtype=np.float64)
        if (p.shape != (LOGITS,) or not v.call('finite_all','all',v.call('finite','isfinite',p))
                or v.call('range_any','any',v.call('range_or','logical_or',v.call('range_low','less',p,0),v.call('range_high','greater',p,1)))):
            raise ValueError("probabilities must be ten finite values in [0, 1]")
    if buffer_observer is not None:
        buffer_observer("read", "probabilities_f64", int(p.nbytes))
    scaled = 255.0 * p
    if buffer_observer is not None:
        buffer_observer("allocate", "prob_scaled_f64", int(scaled.nbytes))
        buffer_observer("write", "prob_scaled_f64", int(scaled.nbytes))
        buffer_observer("read", "prob_scaled_f64", int(scaled.nbytes))
    rounded = np.rint(scaled)
    if buffer_observer is not None:
        buffer_observer("allocate", "prob_rounded_f64", int(rounded.nbytes))
        buffer_observer("write", "prob_rounded_f64", int(rounded.nbytes))
        buffer_observer("release", "prob_scaled_f64", int(scaled.nbytes))
        buffer_observer("read", "prob_rounded_f64", int(rounded.nbytes))
    del scaled
    codes = rounded.astype(np.uint8)
    if buffer_observer is not None:
        buffer_observer("allocate", "codes_u8", int(codes.nbytes))
        buffer_observer("write", "codes_u8", int(codes.nbytes))
        buffer_observer("release", "prob_rounded_f64", int(rounded.nbytes))
    del rounded
    return codes


def probability_feature_codes(probability_codes: object, *, counters: MutableMapping[str, int] | None = None) -> np.ndarray:
    p = _vector(probability_codes, "probability_codes", LOGITS, 0, 255)
    _count(counters, gate_feature_probability_multiplications=LOGITS,
           gate_feature_probability_divisions=LOGITS, gate_feature_probability_roundings=LOGITS,
           gate_feature_probability_adds=LOGITS)
    return np.asarray([round_div_even(int(value) * 254, 255) - 127 for value in p], dtype=np.int8)


def age_feature_code(age: object, *, counters: MutableMapping[str, int] | None = None) -> np.int8:
    age = min(8, _integer(age, "age", 0, 0xffffffff))
    _count(counters, gate_feature_age_multiplications=1, gate_feature_age_divisions=1,
           gate_feature_age_roundings=1, gate_feature_age_clamp_comparisons=1)
    return np.int8(round_div_even(age * 127, 8))


def initial_probability_codes() -> np.ndarray:
    return np.full(LOGITS, 26, dtype=np.uint8)


def encode_features(cheap_accumulators: object, probability_codes: object, age: object,
                    node_id: object, fit_logit_max_abs_accumulator: object, *,
                    counters: MutableMapping[str, int] | None = None) -> np.ndarray:
    """Build frozen 10+10+1+9 INT8 features with exact FIT-scale rationals.

    A shared cheap output scale cancels in ``127 * accumulator / FIT_max``;
    retaining the positive FIT maximum as metadata therefore avoids a Q30
    approximation while preserving the specified common-max-absolute scale.
    """
    scores = _vector(cheap_accumulators, "cheap_accumulators", LOGITS, _I32.min, _I32.max)
    maximum = _integer(fit_logit_max_abs_accumulator, "fit_logit_max_abs_accumulator", 1, _I32.max)
    node = _integer(node_id, "node_id", 0, 8)
    _count(counters, gate_feature_logit_multiplications=LOGITS, gate_feature_logit_divisions=LOGITS,
           gate_feature_logit_roundings=LOGITS, gate_feature_logit_clamp_comparisons=2 * LOGITS,
           gate_feature_identity_comparisons=9, gate_feature_identity_writes=9)
    logits = []
    for score in scores:
        value = int(score)
        if abs(value) > _I64.max // 127:
            raise ValueError("logit feature product overflow")
        logits.append(min(127, max(-127, round_div_even(127 * value, maximum))))
    identity = np.zeros(9, dtype=np.int8); identity[node] = 127
    return np.concatenate((np.asarray(logits, dtype=np.int8), probability_feature_codes(probability_codes, counters=counters),
                           np.asarray([age_feature_code(age, counters=counters)], dtype=np.int8), identity))


def fit_ridge_gate(features: object, gains_nats: object, *, ridge: float = 0.001) -> dict[str, Any]:
    """FIT-only ridge; standardization is folded into raw-code weights/bias."""
    x, y = np.asarray(features), np.asarray(gains_nats, dtype=np.float64)
    if (x.ndim != 2 or x.shape[1] != FEATURES or x.shape[0] < 2 or x.dtype != np.int8 or np.any(x == -128)
            or y.shape != (x.shape[0],) or not np.isfinite(y).all() or not np.isfinite(ridge) or ridge <= 0):
        raise ValueError("invalid FIT gate fixture")
    raw = x.astype(np.float64) / 127.0
    mean = raw.mean(axis=0); scale = raw.std(axis=0); scale[scale == 0] = 1.0
    z = (raw - mean) / scale; design = np.column_stack((z, np.ones(x.shape[0])))
    penalty = np.diag(np.r_[np.full(FEATURES, ridge), 0.0])
    try:
        solution = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    except np.linalg.LinAlgError as exc:
        raise ValueError("ridge system is singular") from exc
    weights = solution[:FEATURES] / scale; bias = float(solution[-1] - mean @ weights)
    if not np.isfinite(weights).all() or not np.isfinite(bias):
        raise ValueError("nonfinite ridge fit")
    return {"weights": weights, "bias": bias, "standardization_mean": mean,
            "standardization_scale": scale, "ridge": float(ridge)}


def _model(model: Mapping[str, object]) -> tuple[np.ndarray, int, float, int]:
    if not isinstance(model, Mapping): raise ValueError("gate model must be a mapping")
    from .gas_validation_payloads import validation_scope
    with validation_scope('gate_model_validation') as v:
        try:
            w = v.call('weights_i8','astype',_vector(model["weights"], "weights", FEATURES, -127, 127,_validation=v),dtype=np.int8)
            b = _integer(model["bias"], "bias", _I32.min, _I32.max)
            scale = float(model["output_scale"])
            maximum = _integer(model["fit_logit_max_abs_accumulator"], "fit_logit_max_abs_accumulator", 1, _I32.max)
        except (KeyError, TypeError, ValueError, OverflowError) as exc: raise ValueError("invalid gate model") from exc
        if v.call('weights_any','any',v.call('weights_minus128','equal',w,-128)) or not np.isfinite(scale) or scale <= 0: raise ValueError("invalid gate model")
        bound = abs(b) + 127 * int(v.call('weights_sum','sum',v.call('weights_abs','absolute',v.call('bound_weights_i64','astype',w,dtype=np.int64))))
        if bound > _I32.max: raise ValueError("int32 accumulator bound exceeded")
        if "accumulator_bound" in model and _integer(model["accumulator_bound"], "accumulator_bound", 0, _I32.max) != bound:
            raise ValueError("accumulator_bound disagrees with model")
    return w, b, scale, maximum


def export_gate(fitted: Mapping[str, object], *, fit_logit_max_abs_accumulator: object) -> dict[str, Any]:
    """Per-tensor INT8 scalar affine export with frozen rational-feature metadata."""
    try: w, b = np.asarray(fitted["weights"], dtype=np.float64), float(fitted["bias"])
    except (KeyError, TypeError, ValueError) as exc: raise ValueError("fitted gate requires weights and bias") from exc
    maximum = _integer(fit_logit_max_abs_accumulator, "fit_logit_max_abs_accumulator", 1, _I32.max)
    if w.shape != (FEATURES,) or not np.isfinite(w).all() or not np.isfinite(b): raise ValueError("invalid fitted gate")
    weight_scale = float(np.abs(w).max()) / 127.0 or 1.0 / 127.0; output_scale = weight_scale / 127.0
    qw, qb = np.rint(w / weight_scale), np.rint(b / output_scale)
    if np.any(qw < -127) or np.any(qw > 127) or not _I32.min <= qb <= _I32.max: raise ValueError("gate parameters cannot be represented")
    ridge = fitted.get("ridge", 0.001)
    if not isinstance(ridge, (int, float, np.number)) or not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("fitted ridge metadata is invalid")
    model: dict[str, Any] = {"schema": "autorole.gas-gate.v1", "feature_count": FEATURES,
        "weights": [int(v) for v in qw], "bias": int(qb), "input_scale": 1 / 127,
        "weight_scale": weight_scale, "output_scale": output_scale,
        "fit_logit_max_abs_accumulator": maximum,
        "logit_feature_formula": "clip(round_even(127*accumulator/FIT_max_abs_accumulator),-127,127)",
        "probability_feature_formula": "round_even(p_u8*254/255)-127",
        "age_feature_formula": "round_even(age*127/8)", "ridge": float(ridge)}
    for name in ("standardization_mean", "standardization_scale"):
        if name in fitted:
            values = np.asarray(fitted[name], dtype=np.float64)
            if values.shape != (FEATURES,) or not np.isfinite(values).all():
                raise ValueError(f"{name} metadata is invalid")
            model[name] = values.tolist()
    checked = _model(model); model["accumulator_bound"] = abs(checked[1]) + 127 * int(np.abs(checked[0].astype(np.int64)).sum())
    return model


def accumulate_gate(model: Mapping[str, object], feature_codes: object, *,
                    counters: MutableMapping[str, int] | None = None) -> np.int32:
    w, b, _, _ = _model(model); x = _vector(feature_codes, "feature_codes", FEATURES, -127, 127)
    _count(counters, gate_macs=FEATURES, gate_bias_adds=1)
    total = b + sum(int(a) * int(v) for a, v in zip(x, w, strict=True))
    if not _I32.min <= total <= _I32.max: raise ValueError("int32 accumulator overflow")
    return np.int32(total)


def threshold_accumulator(model: Mapping[str, object], threshold_nats: object) -> np.int32:
    _, _, scale, _ = _model(model)
    if isinstance(threshold_nats, (bool, np.bool_)) or not isinstance(threshold_nats, (int, float, np.number)):
        raise ValueError("threshold_nats must be finite")
    nats = float(threshold_nats)
    if not np.isfinite(nats):
        raise ValueError("threshold_nats must be finite")
    if nats >= (int(_I32.max) + .5) * scale:
        return np.int32(_I32.max)
    if nats <= (int(_I32.min) - .5) * scale:
        return np.int32(_I32.min)
    value = int(np.rint(nats / scale))
    # Outside the reachable accumulator range this is an exact constant action,
    # represented by the nearest int32 endpoint rather than a changed threshold.
    return np.int32(min(_I32.max, max(_I32.min, value)))


def gate_action(model: Mapping[str, object], feature_codes: object, threshold: object, *,
                counters: MutableMapping[str, int] | None = None) -> tuple[np.int32, bool]:
    accumulator = accumulate_gate(model, feature_codes, counters=counters)
    _count(counters, gate_strict_threshold_comparisons=1)
    return accumulator, bool(int(accumulator) > _integer(threshold, "threshold", _I32.min, _I32.max))


__all__ = ["FEATURES", "LOGITS", "accumulate_gate", "age_feature_code", "encode_features", "export_gate", "fit_ridge_gate", "gate_action", "initial_probability_codes", "probability_feature_codes", "quantize_probabilities", "threshold_accumulator"]
