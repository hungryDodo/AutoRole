"""Independent scalar reference for the frozen paid-report frontier.

It intentionally imports neither the reporting producer nor any 699 inference
module.  All affine arithmetic below uses Python integers before conversion.
"""
from __future__ import annotations

import struct
from fractions import Fraction
from typing import Mapping

import numpy as np


ARMS = ("STATIC0", "STATIC1", "STATIC2", "STATIC3", "DIRECT_CURRENT", "DIRECT_HISTORY",
        "EPOCH_PRIORITY", "COMPILED_EPOCH", "PAID_ZERO", "ALL_REPORT", "LOCAL_MATCHED", "LOCAL_ECONOMICAL")
STATIC0, STATIC1, STATIC2, STATIC3, DIRECT_CURRENT, DIRECT_HISTORY, EPOCH_PRIORITY, COMPILED_EPOCH, PAID_ZERO, ALL_REPORT, LOCAL_MATCHED, LOCAL_ECONOMICAL = range(12)
COSTS = ("sensing_attempts", "canonical_rounds", "ownhistorywrites", "qhistwrites", "encoder_subtractions", "encoder_round_divisions", "encoder_clip_comparisons", "score_reads", "absolute_adds", "comparisons", "priority_evaluations", "priority_writes", "priority_changes", "token_writes", "schedule_checks", "listen_slots", "publications", "edge_deliveries", "payload_bytes_published", "payload_bytes_delivered", "packet_encodes", "cache_writes", "validity_checks", "feature_reads", "integer_MACs", "rescale_products", "rescale_round_divisions", "output_additions", "mode_switches", "prediction_writes", "snapshot_audit_bytes", "clock_reads", "feature_writes", "schedule_writes", "mode_writes")
_COST = {name: index for index, name in enumerate(COSTS)}


def _div_even(n: int, d: int) -> int:
    if d <= 0:
        raise ValueError("nonpositive divisor")
    sign = -1 if n < 0 else 1
    q, r = divmod(abs(int(n)), int(d))
    return sign * (q + int(2 * r > d or (2 * r == d and q & 1)))


def _code(value: int) -> tuple[int, bool]:
    raw = _div_even(value, 100)
    return min(127, max(-127, raw)), raw < -127 or raw > 127


def _quantile(per_node: list[list[int]]) -> int:
    if any(len(scores) < 128 for scores in per_node):
        raise ValueError("threshold calibration requires 128 scores per node")
    ordered = [sorted(scores) for scores in per_node]
    low, high = min(row[0] for row in ordered), max(row[-1] for row in ordered)
    target = Fraction(3, 4)
    while low < high:
        middle = (low + high) // 2
        cdf = sum(Fraction(int(np.searchsorted(row, middle, side="right")), len(row)) for row in ordered) / len(ordered)
        if cdf >= target:
            high = middle
        else:
            low = middle + 1
    return int(low)


def _sender_codes(v: np.ndarray, obs: np.ndarray, curve: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, n = v.shape
    milli = np.rint(np.where(obs, v, 0.0) * 1000.0).astype(np.int64)
    codes = np.zeros((h, n), dtype=np.int8); valid = np.zeros((h, n), dtype=bool); clips = np.zeros((h, n), dtype=bool)
    for tick in range(1, h):
        valid[tick] = obs[tick] & obs[tick - 1]
        for node in np.flatnonzero(valid[tick]):
            codes[tick, node], clips[tick, node] = _code(int(milli[tick, node] - milli[tick - 1, node] - 10 * curve[(tick - 1) % 24]))
    return milli, codes, valid, clips


def calibrate_reference(v: np.ndarray, obs: np.ndarray, curve: Mapping[str, object]) -> dict[str, object]:
    """Freeze the two equal-node weighted 75th-percentile integer thresholds."""
    v, obs = np.asarray(v, dtype=np.float64), np.asarray(obs, dtype=bool)
    qcurve = np.asarray(curve["codes"], dtype=np.int64)
    if v.ndim != 2 or obs.shape != v.shape or qcurve.shape != (24,) or not np.isfinite(v[obs]).all():
        raise ValueError("invalid calibration arrays")
    _, code, valid, _ = _sender_codes(v, obs, qcurve)
    current = [[] for _ in range(v.shape[1])]; history = [[] for _ in range(v.shape[1])]
    for tick in range(v.shape[0]):
        for node in range(v.shape[1]):
            if valid[tick, node]:
                current[node].append(abs(int(code[tick, node])))
            if tick >= 4 and valid[tick - 3:tick + 1, node].all():
                history[node].append(sum(abs(int(value)) for value in code[tick - 3:tick + 1, node]))
    return {"current_threshold": _quantile(current), "history_threshold": _quantile(history),
            "current_counts": [len(row) for row in current], "history_counts": [len(row) for row in history]}


def _integer(code: np.ndarray, head: Mapping[str, object]) -> tuple[int, int]:
    integer = head["integer"]
    weights = [int(x) for x in integer["weights"]]; bias = int(integer["bias"]); multiplier = int(integer["multiplier"])
    accumulator = bias + sum(int(x) * y for x, y in zip(code.tolist(), weights, strict=True))
    if len(weights) != 5 or abs(accumulator) > (1 << 31):
        raise ValueError("unsafe frozen integer head")
    return _div_even(accumulator * multiplier, 1 << 30), accumulator


def _features(milli: np.ndarray, values: np.ndarray, tick: int, node: int, curve: np.ndarray, fcurve: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    q = np.zeros(5, dtype=np.int8); fp = np.zeros(5, dtype=np.float64); clips = 0
    for index, origin in enumerate(range(tick - 5, tick)):
        raw = int(milli[origin + 1, node] - milli[origin, node] - 10 * curve[origin % 24])
        q[index], clipped = _code(raw); clips += int(clipped)
        fp[index] = values[origin + 1, node] - values[origin, node] - fcurve[origin % 24]
    return q, fp, clips


def _packet(sender: int, tick: int, code: int, valid: bool) -> np.ndarray:
    return np.frombuffer(struct.pack("<HIbB", sender, tick, code if valid else 0, int(valid)), dtype=np.uint8)


def replay_reference(v: np.ndarray, obs: np.ndarray, route: np.ndarray, curve: Mapping[str, object],
                     models: Mapping[str, Mapping[str, object]], thresholds: Mapping[str, object]) -> dict[str, np.ndarray]:
    """Scalar causal replay of all frozen reporting arms, including audit state."""
    values, observed, route = np.asarray(v, dtype=np.float64), np.asarray(obs, dtype=bool), np.asarray(route, dtype=np.int64)
    qcurve, fcurve = np.asarray(curve["codes"], dtype=np.int64), np.asarray(curve["float"], dtype=np.float64)
    h, n = values.shape; a = len(ARMS)
    if (values.ndim != 2 or observed.shape != values.shape or route.shape != (n,) or np.any(route < 0) or np.any(route >= n)
            or np.any(route == np.arange(n)) or qcurve.shape != (24,) or fcurve.shape != (24,)):
        raise ValueError("invalid replay inputs")
    for name in ("OWN5", "CURRENT_PEER"):
        if name not in models:
            raise ValueError("missing frozen head")
    current_threshold, history_threshold = int(thresholds["current_threshold"]), int(thresholds["history_threshold"])
    milli, sender_codes, sender_valid, sender_clips = _sender_codes(values, observed, qcurve)
    actions = np.zeros((h, n, a), dtype=bool); packets = np.zeros((h, n, a, 8), dtype=np.uint8)
    received = np.zeros_like(packets); presence = np.zeros((h, n, a), dtype=bool); state = np.zeros((h, n, a, 70), dtype=np.uint8)
    codes = np.zeros((h, n, a, 5), dtype=np.int8); head = np.full((h, n, a), -1, dtype=np.int8)
    predictions = np.full((h, n, a), np.nan); shadow = predictions.copy(); residual = np.zeros((h, n, a), dtype=np.int64); accum = residual.copy()
    ready = np.zeros((h, n), dtype=bool); costs = np.zeros((h, n, a, len(COSTS)), dtype=np.int64); feature_clips = np.zeros((h, n, a), dtype=np.int64)
    last = np.zeros(n, dtype=np.int64); last_fp = np.zeros(n); has = np.zeros(n, dtype=bool)
    qhist = np.zeros((4, n), dtype=np.int8); qvalid = np.zeros((4, n), dtype=bool)
    frames = np.zeros((n, a, 2, 8), dtype=np.uint8); frame_present = np.zeros((n, a, 2), dtype=bool)
    token = np.zeros((n, a), dtype=bool); priority = np.zeros((n, a), dtype=bool); mode = np.full((n, a), -1, dtype=np.int8)
    selected_slot = np.full((n, a), 255, dtype=np.uint8)
    for static in range(4):
        selected_slot[:, static] = static
    for tick in range(h):
        slot = tick % 4; pointer = tick % 6; qpointer = tick % 4
        valid = observed[tick]; last[valid] = milli[tick, valid]; last_fp[valid] = values[tick, valid]; has |= valid
        ready[tick] = tick >= 5
        if tick >= 5:
            ready[tick] &= observed[tick - 5:tick + 1].all(axis=0)
        qhist[qpointer] = sender_codes[tick]; qvalid[qpointer] = sender_valid[tick]
        for arm in range(a):
            c = costs[tick, :, arm]
            c[:, _COST["sensing_attempts"]] += 1; c[:, _COST["canonical_rounds"]] += valid
            c[:, _COST["ownhistorywrites"]] += 4 + 2 * valid; c[:, _COST["validity_checks"]] += 6; c[:, _COST["clock_reads"]] += 1
            matched = arm != LOCAL_ECONOMICAL
            reporting = arm not in (LOCAL_MATCHED, LOCAL_ECONOMICAL)
            if matched:
                c[:, _COST["qhistwrites"]] += 2; c[:, _COST["snapshot_audit_bytes"]] += 70
                c[:, _COST["encoder_subtractions"]] += 2 * sender_valid[tick]; c[:, _COST["encoder_round_divisions"]] += sender_valid[tick]; c[:, _COST["encoder_clip_comparisons"]] += 2 * sender_valid[tick]
            else:
                c[:, _COST["snapshot_audit_bytes"]] += 40
            if reporting:
                c[:, _COST["listen_slots"]] += 1; c[:, _COST["schedule_checks"]] += 1; c[:, _COST["cache_writes"]] += 4
            for node in range(n):
                if slot == 0:
                    token[node, arm] = False
                    if arm in (DIRECT_CURRENT, DIRECT_HISTORY, ALL_REPORT, LOCAL_MATCHED, LOCAL_ECONOMICAL):
                        selected_slot[node, arm] = 255
                        c[node, _COST["schedule_writes"]] += int(arm in (DIRECT_CURRENT, DIRECT_HISTORY))
                    if arm not in (LOCAL_MATCHED, LOCAL_ECONOMICAL): c[node, _COST["token_writes"]] += 1
                    if arm in (EPOCH_PRIORITY, COMPILED_EPOCH, PAID_ZERO):
                        old_priority = priority[node, arm]
                        score_valid = tick >= 4 and qvalid[:, node].all()
                        c[node, _COST["validity_checks"]] += 4
                        if score_valid:
                            c[node, _COST["score_reads"]] += 4; c[node, _COST["absolute_adds"]] += 7; c[node, _COST["comparisons"]] += 1
                        score_ok = score_valid and sum(abs(int(x)) for x in qhist[:, node]) >= history_threshold
                        priority[node, arm] = score_ok; c[node, _COST["priority_evaluations"]] += 1; c[node, _COST["priority_writes"]] += 1; c[node, _COST["priority_changes"]] += int(old_priority != score_ok)
                        selected_slot[node, arm] = 0 if score_ok else 3; c[node, _COST["schedule_writes"]] += 1
                send = False
                if arm in (STATIC0, STATIC1, STATIC2, STATIC3): send = slot == arm
                elif arm == ALL_REPORT: send = True
                elif arm in (DIRECT_CURRENT, DIRECT_HISTORY):
                    score = abs(int(sender_codes[tick, node])) if arm == DIRECT_CURRENT else sum(abs(int(x)) for x in qhist[:, node])
                    score_valid = sender_valid[tick, node] if arm == DIRECT_CURRENT else (tick >= 4 and qvalid[:, node].all())
                    if not token[node, arm]:
                        width = 1 if arm == DIRECT_CURRENT else 4
                        c[node, _COST["priority_evaluations"]] += 1; c[node, _COST["validity_checks"]] += width
                        if score_valid:
                            c[node, _COST["score_reads"]] += width; c[node, _COST["absolute_adds"]] += 1 if arm == DIRECT_CURRENT else 7; c[node, _COST["comparisons"]] += 1
                    if not token[node, arm] and ((score_valid and score >= (current_threshold if arm == DIRECT_CURRENT else history_threshold)) or slot == 3):
                        send = True; token[node, arm] = True; c[node, _COST["token_writes"]] += 1; c[node, _COST["schedule_writes"]] += 1
                elif arm in (EPOCH_PRIORITY, COMPILED_EPOCH, PAID_ZERO): send = (slot == 0 and priority[node, arm]) or (slot == 3 and not priority[node, arm])
                actions[tick, node, arm] = send
                if send:
                    token[node, arm] = True
                    if arm != ALL_REPORT: selected_slot[node, arm] = slot
                    packet = _packet(node, tick, int(sender_codes[tick, node]), bool(sender_valid[tick, node])); packets[tick, node, arm] = packet
                    c[node, _COST["publications"]] += 1; c[node, _COST["payload_bytes_published"]] += 8; c[node, _COST["packet_encodes"]] += 1
                    if arm not in (DIRECT_CURRENT, DIRECT_HISTORY): c[node, _COST["token_writes"]] += 1
            if reporting:
                for receiver in range(n):
                    source = int(route[receiver])
                    frames[receiver, arm, 1] = frames[receiver, arm, 0]; frame_present[receiver, arm, 1] = frame_present[receiver, arm, 0]
                    frames[receiver, arm, 0] = 0; frame_present[receiver, arm, 0] = False
                    if actions[tick, source, arm]:
                        received[tick, receiver, arm] = packets[tick, source, arm]; presence[tick, receiver, arm] = True
                        frames[receiver, arm, 0] = packets[tick, source, arm]; frame_present[receiver, arm, 0] = True
                        c[receiver, _COST["edge_deliveries"]] += 1; c[receiver, _COST["payload_bytes_delivered"]] += 8; c[receiver, _COST["validity_checks"]] += 1
        for node in range(n):
            own = ready[tick, node]
            qown, fpown, clipped = _features(milli, values, tick, node, qcurve, fcurve) if own else (np.zeros(5, np.int8), np.zeros(5), 0)
            for arm in range(a):
                reporting = arm not in (LOCAL_MATCHED, LOCAL_ECONOMICAL)
                paid_valid = reporting and presence[tick, node, arm] and bool(received[tick, node, arm][7])
                selected = 2 if own and paid_valid else (1 if own else (-1 if not has[node] else 0))
                if arm in (LOCAL_MATCHED, LOCAL_ECONOMICAL): selected = 1 if own else (-1 if not has[node] else 0)
                head[tick, node, arm] = selected
                c = costs[tick, node, arm]
                if selected < 0:
                    c[_COST["prediction_writes"]] += 1; c[_COST["mode_switches"]] += int(mode[node, arm] != selected); c[_COST["mode_writes"]] += int(arm != LOCAL_ECONOMICAL); mode[node, arm] = selected
                    continue
                if selected == 0:
                    predictions[tick, node, arm] = last[node] / 1000.0; shadow[tick, node, arm] = last_fp[node]
                else:
                    feature = qown.copy(); fp = fpown.copy()
                    if selected == 2:
                        feature[:4] = qown[1:]; fp[:4] = fpown[1:]
                        feature[4] = 0 if arm == PAID_ZERO else np.int8(received[tick, node, arm][6]); fp[4] = float(feature[4]) * .1
                    codes[tick, node, arm] = feature
                    if selected == 2:
                        feature_clips[tick, node, arm] = sum(_code(int(milli[j+1,node]-milli[j,node]-10*qcurve[j%24]))[1] for j in range(tick-4,tick))
                    else:feature_clips[tick, node, arm] = clipped
                    selected_head = models["CURRENT_PEER"] if selected == 2 else models["OWN5"]
                    residual[tick, node, arm], accum[tick, node, arm] = _integer(feature, selected_head)
                    predictions[tick, node, arm] = (milli[tick, node] + 10 * qcurve[tick % 24] + residual[tick, node, arm]) / 1000.0
                    shadow[tick, node, arm] = values[tick, node] + fcurve[tick % 24] + float(fp @ np.asarray(selected_head["weights"], dtype=float)) + float(selected_head["bias"])
                    own_features = 4 if selected == 2 else 5
                    c[_COST["encoder_subtractions"]] += 2 * own_features; c[_COST["encoder_round_divisions"]] += own_features; c[_COST["encoder_clip_comparisons"]] += 2 * own_features; c[_COST["feature_reads"]] += 5; c[_COST["feature_writes"]] += 5; c[_COST["integer_MACs"]] += 5; c[_COST["rescale_products"]] += 1; c[_COST["rescale_round_divisions"]] += 1; c[_COST["output_additions"]] += 2
                c[_COST["prediction_writes"]] += 1; c[_COST["mode_switches"]] += int(mode[node, arm] != selected); c[_COST["mode_writes"]] += int(arm != LOCAL_ECONOMICAL); mode[node, arm] = selected
        for node in range(n):
            own_bytes = b"".join(struct.pack("<iB", int(milli[tick - ((tick - slot_index) % 6), node]) if tick >= slot_index else 0, int(observed[tick - ((tick - slot_index) % 6), node]) if tick >= slot_index else 0) for slot_index in range(6))
            own_bytes += struct.pack("<iBBI", int(last[node]), int(has[node]), pointer, tick)
            for arm in range(a):
                if arm == LOCAL_ECONOMICAL:
                    packed = own_bytes
                else:
                    peer_bytes = bytes(18) if arm == LOCAL_MATCHED else frames[node, arm].tobytes() + frame_present[node, arm].tobytes()
                    packed = own_bytes + qhist[:, node].tobytes() + qvalid[:, node].tobytes() + peer_bytes
                    packed += bytes((int(priority[node, arm]), int(token[node, arm]), int(selected_slot[node, arm]), int(mode[node, arm]) & 255))
                state[tick, node, arm] = np.frombuffer(packed[:70].ljust(70, b"\0"), dtype=np.uint8)
    return {"actions": actions, "packets": packets, "received": received, "presence": presence, "state": state, "codes": codes, "head": head, "predictions": predictions, "shadow": shadow, "residual_predictions": residual, "accumulators": accum, "ready": ready, "sender_codes": sender_codes, "sender_valid": sender_valid, "costs": costs, "sender_clips": sender_clips, "feature_clips": feature_clips}


def evaluate_reference(v: np.ndarray, obs: np.ndarray, route: np.ndarray, trace: Mapping[str, np.ndarray]) -> dict[str, object]:
    """Evaluate fixed 699 common pairs and own-ready fidelity without actor masks."""
    values, observed, peers = np.asarray(v, dtype=np.float64), np.asarray(obs, dtype=bool), np.asarray(route, dtype=np.int64)
    prediction, shadow, ready = np.asarray(trace["predictions"], dtype=np.float64), np.asarray(trace["shadow"], dtype=np.float64), np.asarray(trace["ready"], dtype=bool)
    if values.shape != observed.shape or peers.shape != (values.shape[1],) or prediction.shape[:2] != values.shape or shadow.shape[:2] != values.shape or ready.shape != values.shape:
        raise ValueError("invalid evaluation arrays")
    future = np.zeros_like(observed); future[:-1] = observed[1:]
    current = np.zeros_like(observed); current[1:] = observed[1:, peers] & observed[:-1, peers]
    previous = np.zeros_like(observed); previous[2:] = observed[1:-1, peers] & observed[:-2, peers]
    common, own = ready & future & current & previous, ready & future
    target = np.full_like(values, np.nan); target[:-1] = values[1:]
    arms: dict[str, object] = {}
    fidelity: dict[str, object] = {}
    for arm, name in enumerate(ARMS):
        rows = []
        for node in range(values.shape[1]):
            error = (prediction[:, node, arm] - target[:, node])[common[:, node]]
            rows.append({"count": int(len(error)), "sum_squared_error_degC2": float(np.sum(error ** 2)), "sum_absolute_error_degC": float(np.sum(np.abs(error))), "sum_error_degC": float(np.sum(error)), "RMSE_degC": float(np.sqrt(np.mean(error ** 2))) if len(error) else None, "MAE_degC": float(np.mean(np.abs(error))) if len(error) else None, "bias_degC": float(np.mean(error)) if len(error) else None})
        arms[name] = {"nodes": rows}
        maximum = float(np.max(np.abs(prediction[:, :, arm][ready] - shadow[:, :, arm][ready]))) if ready.any() else None
        qerror, ferror = prediction[:, :, arm][own] - target[own], shadow[:, :, arm][own] - target[own]
        fidelity[name] = {"own_ready_origins": int(ready.sum()), "own_supported_exact_targets": int(own.sum()), "max_abs_prediction_difference_degC": maximum, "RMSE_increase_degC": float(np.sqrt(np.mean(qerror ** 2)) - np.sqrt(np.mean(ferror ** 2))) if len(qerror) else None}
    return {"common_counts": common.sum(axis=0).astype(int).tolist(), "own_counts": own.sum(axis=0).astype(int).tolist(), "arms": arms, "fidelity": fidelity}


__all__ = ["ARMS", "COSTS", "calibrate_reference", "replay_reference", "evaluate_reference"]
