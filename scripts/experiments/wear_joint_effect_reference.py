"""Independent frozen WEAR recording-contrast oracle.

The module consumes result-shaped records after evaluation.  It deliberately
uses only confusion matrices, never producer-provided macro-F1 summaries.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from fractions import Fraction

import numpy as np


_CLASSES = 19


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _confusion_macro_f1(value: object) -> Fraction:
    """Calculate the fixed-19 zero-division macro-F1 exactly."""
    confusion = np.asarray(value)
    if (confusion.shape != (_CLASSES, _CLASSES) or confusion.dtype.kind not in "iu"
            or confusion.dtype == np.bool_ or np.any(confusion < 0)):
        raise ValueError("confusion must be nonnegative integer[19, 19]")
    score = Fraction(0, 1)
    for klass in range(_CLASSES):
        true_positive = int(confusion[klass, klass])
        false_positive = sum(int(confusion[row, klass]) for row in range(_CLASSES)) - true_positive
        false_negative = sum(int(confusion[klass, column]) for column in range(_CLASSES)) - true_positive
        denominator = 2 * true_positive + false_positive + false_negative
        if denominator:
            score += Fraction(2 * true_positive, denominator)
    return score / _CLASSES


def _record_cases(record: Mapping[str, object], precision: str) -> dict[tuple[int, str, int], Fraction]:
    items = record.get("metrics")
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)) or len(items) != 24:
        raise ValueError("each record must contain exactly 24 metric cases")
    expected = {(mode, kind, age) for mode in range(2) for kind in ("A", "M", "O") for age in range(4)}
    found: dict[tuple[int, str, int], Fraction] = {}
    for item in items:
        if not isinstance(item, Mapping):
            raise ValueError("metric cases must be mappings")
        mode, kind, age = item.get("mode"), item.get("kind"), item.get("g")
        if (not isinstance(mode, (int, np.integer)) or isinstance(mode, (bool, np.bool_))
                or not isinstance(age, (int, np.integer)) or isinstance(age, (bool, np.bool_))
                or kind not in ("A", "M", "O")):
            raise ValueError("case requires mode 0/1, kind A/M/O, and g 0..3")
        key = (int(mode), str(kind), int(age))
        payload = item.get(precision)
        if key not in expected or key in found or not isinstance(payload, Mapping) or "confusion" not in payload:
            raise ValueError("metric cases are incomplete, duplicated, or lack requested confusion")
        found[key] = _confusion_macro_f1(payload["confusion"])
    if set(found) != expected:
        raise ValueError("metric cases must cover both modes, A/M/O, and g 0..3 exactly once")
    return found


def _linear_percentile(values: Sequence[float], percent: float) -> float:
    """Use explicit sorted linear interpolation, never ``numpy.percentile``."""
    if not values:
        raise ValueError("percentile needs values")
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * percent / 100.0
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def effects(records: object, order=[17, 2, 15, 11, 16, 14, 10, 6], seeds=[17, 29, 43],
            precision: str = "INT") -> dict[str, object]:
    """Return recording contrasts, frozen gates, and shared-recording bootstrap.

    ``FP`` may be selected for descriptive reporting, but creates no fidelity
    or qualification gate.  Every contrast is derived from the supplied 19 by
    19 confusion matrices with :class:`fractions.Fraction` arithmetic.
    """
    if precision not in ("INT", "FP"):
        raise ValueError("precision must be INT or FP")
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)) or len(records) != 48:
        raise ValueError("records must be the 48 held/seed/objective mappings")
    if (not isinstance(order, Sequence) or isinstance(order, (str, bytes)) or len(order) != 8
            or len(set(order)) != 8 or not isinstance(seeds, Sequence) or isinstance(seeds, (str, bytes))
            or len(seeds) != 3 or len(set(seeds)) != 3):
        raise ValueError("order must name eight recordings and seeds three distinct seeds")
    indexed: dict[tuple[object, object, str], dict[tuple[int, str, int], Fraction]] = {}
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("records must be mappings")
        held, seed, objective = record.get("held"), record.get("seed"), record.get("objective")
        key = (held, seed, objective)
        if held not in order or seed not in seeds or objective not in ("INDEPENDENT", "JOINT") or key in indexed:
            raise ValueError("record held/seed/objective is invalid or duplicated")
        indexed[key] = _record_cases(record, precision)
    expected = {(held, seed, objective) for held in order for seed in seeds
                for objective in ("INDEPENDENT", "JOINT")}
    if set(indexed) != expected:
        raise ValueError("records must cover every held recording, seed, and objective exactly once")

    by_record: list[dict[str, object]] = []
    contrast_values: dict[str, list[Fraction]] = {"primary": [], "ownonly": [], "grouping": []}
    for held in order:
        per_case: dict[str, list[Fraction]] = {name: [] for name in contrast_values}
        for seed in seeds:
            independent = indexed[(held, seed, "INDEPENDENT")]
            joint = indexed[(held, seed, "JOINT")]
            for mode in range(2):
                per_case["primary"].append(joint[(mode, "A", 0)] - independent[(mode, "A", 0)])
                own_best = max(independent[(mode, "O", age)] for age in range(4))
                own_best = max(own_best, max(joint[(mode, "O", age)] for age in range(4)))
                per_case["ownonly"].append(joint[(mode, "A", 0)] - own_best)
                aligned = sum((joint[(mode, "A", age)] for age in range(4)), Fraction(0, 1)) / 4
                mixed = sum((joint[(mode, "M", age)] for age in range(4)), Fraction(0, 1)) / 4
                per_case["grouping"].append(aligned - mixed)
        result: dict[str, object] = {"held": held}
        for name, values in per_case.items():
            average = sum(values, Fraction(0, 1)) / len(values)
            contrast_values[name].append(average)
            result[name] = float(average)
            result[f"{name}_exact"] = _fraction_text(average)
        by_record.append(result)

    thresholds = {"primary": Fraction(1, 50), "ownonly": Fraction(1, 50), "grouping": Fraction(1, 100)}
    summary: dict[str, dict[str, object]] = {}
    for name, values in contrast_values.items():
        average = sum(values, Fraction(0, 1)) / len(values)
        positive = sum(value > 0 for value in values)
        summary[name] = {
            "mean": float(average), "mean_exact": _fraction_text(average),
            "strictly_positive_records": positive,
            "gate": bool(average >= thresholds[name] and positive >= 6),
        }

    draws = np.random.Generator(np.random.PCG64(70817)).integers(0, 8, size=(2000, 8))
    bootstrap: dict[str, dict[str, object]] = {}
    for name, values in contrast_values.items():
        samples: list[float] = []
        for draw in draws:
            sample = sum((values[int(index)] for index in draw), Fraction(0, 1)) / 8
            samples.append(float(sample))
        bootstrap[name] = {
            "seed": 70817, "draws": 2000, "lower_2_5": _linear_percentile(samples, 2.5),
            "upper_97_5": _linear_percentile(samples, 97.5),
        }
    return {"precision": precision, "per_record": by_record, "summary": summary, "bootstrap": bootstrap}


__all__ = ["effects"]
