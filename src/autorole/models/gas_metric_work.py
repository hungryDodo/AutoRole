"""Executed evaluator work, separate from online sensing and inference.

Counts are scalar mathematical operations in trial_metrics, including its
compound NumPy reductions. They are not Python instructions or device costs.
"""
from copy import deepcopy
import hashlib
from numbers import Integral

import numpy as np


def prediction_digest(logits):
    x = np.asarray(logits, dtype=np.float64)
    if x.shape != (60, 10) or not np.isfinite(x).all():
        raise ValueError("metric work requires finite [60,10] logits")
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()


def _counts():
    return {"max_comparisons": 60*9, "shift_subtracts": 60*10,
            "exp_calls": 60*10, "exp_sum_adds": 60*9, "log_calls": 60,
            "label_nll_subtracts": 60, "nll_mean_adds": 59, "nll_mean_divisions": 1,
            "argmax_calls": 60, "argmax_comparisons": 60*9,
            "accuracy_comparisons": 60, "accuracy_mean_adds": 59,
            "accuracy_mean_divisions": 1, "confusion_increment_adds": 60}


def metric_work_record(logits, label):
    """Called only after the metric calculation succeeds on these inputs."""
    if isinstance(label, (bool, np.bool_)) or not isinstance(label, Integral) or not 0 <= label < 10:
        raise ValueError("invalid metric work label")
    return {"schema": "autorole.gas-metric-work.v1", "shape": [60, 10],
            "input_logits_sha256": prediction_digest(logits), "label": int(label),
            "counters": _counts(), "domain": "offline_evaluator",
            "scope": "executed trial_metrics scalar mathematical schedule; excludes validation, interpreter, NumPy internals and physical costs"}


def validate_metric_work(record, expected_prediction_digest):
    if not isinstance(record, dict) or set(record) != {"schema", "shape", "input_logits_sha256", "label", "counters", "domain", "scope"}:
        raise ValueError("invalid metric work record schema")
    label = record["label"]
    if isinstance(label, (bool, np.bool_)) or not isinstance(label, Integral) or not 0 <= label < 10:
        raise ValueError("invalid metric work label")
    counters = record["counters"]
    if (not isinstance(counters, dict) or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) for v in counters.values())
            or counters != _counts()):
        raise ValueError("metric work counters differ from executed shape")
    if (record["schema"] != "autorole.gas-metric-work.v1" or record["shape"] != [60, 10]
            or record["input_logits_sha256"] != expected_prediction_digest or record["domain"] != "offline_evaluator"
            or record["scope"] != "executed trial_metrics scalar mathematical schedule; excludes validation, interpreter, NumPy internals and physical costs"):
        raise ValueError("metric work prediction binding or scope differs")
    return deepcopy(record)
