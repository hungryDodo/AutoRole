"""Independent scalar reference for frozen WEAR joint-objective reporting.

This module deliberately does not import the model, pooling, or result producer.
It is a small audit oracle for the fixed four-view, 19-class protocol.
"""
from __future__ import annotations

import math

import numpy as np


_CLASSES = 19
_VIEWS = 4


def sourcefree_argmax_fixture() -> tuple[np.ndarray, np.ndarray]:
    """Minimal nonzero-class fixture for an external scalar-oracle check."""
    logits = np.zeros((2, _CLASSES), dtype=np.float64)
    logits[0, 7] = 2.0
    logits[1, 18] = 3.0
    return logits, np.asarray((7, 18), dtype=np.int64)


def _scores(value: object) -> np.ndarray:
    scores = np.asarray(value)
    if (scores.ndim != 3 or scores.shape[1] != _VIEWS or scores.shape[2] <= 0
            or scores.dtype not in (np.dtype(np.int32), np.dtype(np.float64))):
        raise ValueError("scores must be int32 or float64[T, 4, C]")
    if scores.dtype == np.float64 and not np.isfinite(scores).all():
        raise ValueError("float scores must be finite")
    return scores


def metrics(logits: object, y: object) -> dict[str, object]:
    """Return fixed-19 macro-F1, NLL (nats), Brier sum, and confusion counts.

    The scalar softmax and first-index tie policy intentionally make this an
    implementation-independent reference rather than a producer convenience.
    """
    logits = np.asarray(logits)
    labels = np.asarray(y)
    if (logits.dtype != np.float64 or logits.ndim != 2 or logits.shape[1] != _CLASSES
            or logits.shape[0] == 0 or not np.isfinite(logits).all()):
        raise ValueError("logits must be finite nonempty float64[N, 19]")
    if (labels.ndim != 1 or labels.shape[0] != logits.shape[0]
            or labels.dtype.kind not in "iu" or labels.dtype == np.bool_
            or np.any(labels < 0) or np.any(labels >= _CLASSES)):
        raise ValueError("y must be integer[N] in [0, 19)")
    confusion = np.zeros((_CLASSES, _CLASSES), dtype=np.int64)
    counts = np.zeros(_CLASSES, dtype=np.int64)
    nll = brier = 0.0
    correct = 0
    for row in range(logits.shape[0]):
        target = int(labels[row])
        maximum = float(logits[row, 0])
        for klass in range(1, _CLASSES):
            maximum = max(maximum, float(logits[row, klass]))
        total = 0.0
        probability = [0.0] * _CLASSES
        for klass in range(_CLASSES):
            probability[klass] = math.exp(float(logits[row, klass]) - maximum)
            total += probability[klass]
        picked = 0
        best = float(logits[row, 0])
        for klass in range(_CLASSES):
            probability[klass] /= total
            expected = 1.0 if klass == target else 0.0
            brier += (probability[klass] - expected) ** 2
            if float(logits[row, klass]) > best:  # unreduced-logit argmax, first exact tie
                picked, best = klass, float(logits[row, klass])
        nll -= math.log(max(probability[target], 1e-12))
        confusion[target, picked] += 1
        counts[target] += 1
        correct += int(picked == target)
    macro_f1 = 0.0
    for klass in range(_CLASSES):
        true_positive = int(confusion[klass, klass])
        false_positive = int(confusion[:, klass].sum()) - true_positive
        false_negative = int(confusion[klass, :].sum()) - true_positive
        denominator = 2 * true_positive + false_positive + false_negative
        macro_f1 += 0.0 if denominator == 0 else (2.0 * true_positive / denominator)
    observations = logits.shape[0]
    return {
        "fixed19_macro_f1": macro_f1 / _CLASSES,
        "nll_nats": nll / observations,
        "brier_sum19": brier / observations,
        "accuracy": correct / observations,
        "confusion": confusion,
        "counts": counts,
    }


def cases(scores: object, blockids: object) -> dict[str, np.ndarray]:
    """Make reset-safe current, age-aligned, and age-mixed raw-score sums.

    Startup donors are canonical zero.  Validity records which individual
    source entries existed; the returned case tensors are always sums of four
    entries and are *not* divided by four (softmax callers do that explicitly).
    """
    scores = _scores(scores)
    blockids = np.asarray(blockids)
    if (blockids.ndim != 1 or blockids.shape != (scores.shape[0],)
            or blockids.dtype.kind not in "iu" or blockids.dtype == np.bool_):
        raise ValueError("blockids must be integer[T]")
    count, _, classes = scores.shape
    dtype = np.dtype(np.int64) if scores.dtype == np.int32 else np.dtype(np.float64)
    aligned = np.zeros((count, _VIEWS, classes), dtype=dtype)
    mixed = np.zeros_like(aligned)
    own = np.zeros((count, _VIEWS, classes), dtype=dtype)
    aligned_valid = np.zeros((count, _VIEWS, _VIEWS), dtype=np.bool_)
    mixed_valid = np.zeros_like(aligned_valid)
    start = 0
    for tick in range(count):
        if tick and blockids[tick] != blockids[tick - 1]:
            start = tick
        for node in range(_VIEWS):
            for klass in range(classes):
                value = int(scores[tick, node, klass]) if scores.dtype == np.int32 else float(scores[tick, node, klass])
                own[tick, node, klass] = 4 * value
        for age in range(_VIEWS):
            donor = tick - age
            if donor >= start:
                for node in range(_VIEWS):
                    aligned_valid[tick, age, node] = True
                    for klass in range(classes):
                        aligned[tick, age, klass] += scores[donor, node, klass]
            for node in range(_VIEWS):
                donor = tick - ((age + node) % _VIEWS)
                if donor >= start:
                    mixed_valid[tick, age, node] = True
                    for klass in range(classes):
                        mixed[tick, age, klass] += scores[donor, node, klass]
    return {
        "aligned": aligned,
        "mixed": mixed,
        "own": own,
        "aligned_valid": aligned_valid,
        "mixed_valid": mixed_valid,
    }


def decode_score_packet(packet: object) -> tuple[np.ndarray, int, bool]:
    """Decode the canonical 81-byte score packet without producer helpers."""
    if not isinstance(packet, (bytes, bytearray, memoryview)) or len(packet) != 81:
        raise ValueError("score packet must be exactly 81 bytes")
    raw = bytes(packet)
    valid_byte = raw[80]
    if valid_byte not in (0, 1):
        raise ValueError("score packet validity must be zero or one")
    values = np.zeros(_CLASSES, dtype=np.int32)
    for klass in range(_CLASSES):
        offset = 4 * klass
        values[klass] = int.from_bytes(raw[offset:offset + 4], "little", signed=True)
    if not valid_byte and np.any(values):
        raise ValueError("invalid score packet must carry canonical zero scores")
    return values, int.from_bytes(raw[76:80], "little"), bool(valid_byte)


def decode_hidden_packet(packet: object) -> tuple[np.ndarray, int, bool]:
    """Decode the canonical 37-byte nonnegative hidden-code packet."""
    if not isinstance(packet, (bytes, bytearray, memoryview)) or len(packet) != 37:
        raise ValueError("hidden packet must be exactly 37 bytes")
    raw = bytes(packet)
    valid_byte = raw[36]
    if valid_byte not in (0, 1):
        raise ValueError("hidden packet validity must be zero or one")
    hidden = np.zeros(32, dtype=np.int8)
    for index in range(32):
        byte = raw[index]
        hidden[index] = byte if byte < 128 else byte - 256
    if np.any(hidden < 0) or (not valid_byte and np.any(hidden)):
        raise ValueError("hidden packet is noncanonical or outside [0, 127]")
    return hidden, int.from_bytes(raw[32:36], "little"), bool(valid_byte)


def hidden_compiled(hidden: object, valid: object, w2: object, b2: object) -> np.ndarray:
    """Apply the commuting final affine map to four valid hidden vectors."""
    hidden = np.asarray(hidden)
    valid = np.asarray(valid)
    w2 = np.asarray(w2)
    b2 = np.asarray(b2)
    if hidden.dtype != np.int8 or hidden.ndim < 2 or hidden.shape[-2:] != (_VIEWS, 32):
        raise ValueError("hidden must be int8[..., 4, 32]")
    if valid.dtype != np.bool_ or valid.shape != hidden.shape[:-1]:
        raise ValueError("valid must be bool[..., 4]")
    if w2.dtype != np.int8 or w2.shape != (32, _CLASSES) or b2.dtype != np.int32 or b2.shape != (_CLASSES,):
        raise ValueError("w2/b2 must be int8[32, 19]/int32[19]")
    if np.any(hidden < 0) or np.any(hidden[~valid]):
        raise ValueError("hidden codes must be nonnegative and invalid entries zero")
    output = np.zeros(hidden.shape[:-2] + (_CLASSES,), dtype=np.int64)
    for prefix in np.ndindex(hidden.shape[:-2]):
        entries = 0
        for node in range(_VIEWS):
            if valid[prefix + (node,)]:
                entries += 1
                for width in range(32):
                    code = int(hidden[prefix + (node, width)])
                    for klass in range(_CLASSES):
                        output[prefix + (klass,)] += code * int(w2[width, klass])
        for klass in range(_CLASSES):
            output[prefix + (klass,)] += entries * int(b2[klass])
    return output


def logical_pool_costs(groups: int) -> dict[str, int]:
    """Return logical arithmetic/storage constants; this is not an energy model."""
    if not isinstance(groups, (int, np.integer)) or isinstance(groups, (bool, np.bool_)) or groups < 0:
        raise ValueError("groups must be a nonnegative integer")
    groups = int(groups)
    return {
        "logical_groups": groups,
        "baseline_MAC_per_four_view_group": 4736,
        "compiled_MAC_per_four_view_group": 2912,
        "baseline_MAC": 4736 * groups,
        "compiled_MAC": 2912 * groups,
        "score_report_bytes_each_node": 81,
        "hidden_report_bytes_each_node": 37,
        "gateway_W2_bias_bytes": 684,
        "score_ring_bytes_four_nodes": 1216,
        "hidden_ring_bytes_four_nodes": 512,
        "score_pool_additions_per_group": 57,
        "hidden_pool_additions_per_group": 96,
        "bias_multiplications_per_group": 19,
        "bias_additions_per_group": 19,
        "source_hidden_requantizations_per_group": 128,
    }


__all__ = ["metrics", "cases", "decode_score_packet", "decode_hidden_packet", "hidden_compiled",
           "logical_pool_costs", "sourcefree_argmax_fixture"]
