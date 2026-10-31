"""Frozen DEVELOPMENT summaries and paired calendar-day sensitivity analysis.

No native source is admitted by these helpers. The fixed candidate is supplied
before resampling; DEVELOPMENT selection uncertainty is not estimated here.
"""
import numpy as np

from .gas_evaluation import SEEDS, _index

BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261031


def _f1(confusion):
    denominator = confusion.sum(axis=-1) + confusion.sum(axis=-2)
    return np.divide(2 * np.diagonal(confusion, axis1=-2, axis2=-1), denominator,
                     out=np.zeros_like(denominator), where=denominator != 0).mean(axis=-1)


def _groups(rows):
    groups = _index(rows, require_costs=False)
    reference = groups["FULL"]
    for group in groups.values():
        for key, row in group.items():
            confusion = np.asarray(row["confusion"])
            if (confusion.shape != (10, 10) or confusion.dtype.kind not in "iu"
                    or np.any(confusion < 0) or sum(map(int, confusion.flat)) != 60
                    or np.any(confusion[np.arange(10) != row["label"]])):
                raise ValueError("confusion must contain60 integer readouts in the true label row")
            if abs(float(confusion.trace()) / 60 - row["accuracy"]) > 1e-12:
                raise ValueError("confusion and reported accuracy disagree")
            conditions = row.get("conditions", {})
            if not isinstance(conditions, dict) or any(
                not isinstance(k, str) or not k or isinstance(v, (bool, np.bool_))
                or not isinstance(v, (str, int, float))
                or isinstance(v, (int, float)) and not np.isfinite(v) for k, v in conditions.items()
            ):
                raise ValueError("conditions must be finite scalar metadata")
            baseline = reference[(SEEDS[0], key[1])]
            identity = lambda value: sorted((k, type(v).__name__, v) for k, v in value.items())
            if identity(conditions) != identity(baseline.get("conditions", {})):
                raise ValueError("paired condition metadata differs across arms or seeds")
    for label in range(10):
        days = {r["day"] for (seed, _), r in reference.items() if seed == SEEDS[0] and r["label"] == label}
        if len(days) < 2:
            raise ValueError("each gas requires at least2 selected calendar days")
    return groups


def _metrics(rows):
    rows = list(rows)
    seeds = sorted({row["seed"] for row in rows})
    labels = sorted({row["label"] for row in rows})
    nll, accuracy, f1, confusions = [], [], [], {}
    for seed in seeds:
        gas_nll, gas_accuracy = [], []
        confusion = np.zeros((10, 10), dtype=np.float64)
        for label in labels:
            trial_rows = [row for row in rows if row["seed"] == seed and row["label"] == label]
            gas_nll.append(np.mean([row["nll_nats"] for row in trial_rows]))
            gas_accuracy.append(np.mean([row["accuracy"] for row in trial_rows]))
            confusion += np.mean([np.asarray(row["confusion"], dtype=np.float64) / 60 for row in trial_rows], axis=0) / len(labels)
        # Subset breakdowns report F1 over their evaluated true classes only.
        denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
        class_f1 = np.divide(2 * confusion.diagonal(), denominator, out=np.zeros(10), where=denominator != 0)
        nll.append(np.mean(gas_nll)); accuracy.append(np.mean(gas_accuracy)); f1.append(class_f1[labels].mean())
        confusions[seed] = confusion.tolist()
    return {"nll_nats": float(np.mean(nll)), "accuracy": float(np.mean(accuracy)),
            "macro_f1": float(np.mean(f1)), "evaluated_classes": labels,
            "class_scope": "fixed10" if labels == list(range(10)) else "present_true_classes_subset",
            "seeds": seeds, "trial_count_per_seed": {seed: sum(row["seed"] == seed for row in rows) for seed in seeds},
            "class_balanced_confusions_by_seed": confusions}


def summarize_trials(rows):
    """Retain every arm and supplied condition; no favorable window selection."""
    groups = _groups(rows)
    output = {}
    for arm, group in sorted(groups.items()):
        data = list(group.values())
        conditions = sorted({key for row in data for key in row.get("conditions", {})})
        condition_rows = {}
        for condition in conditions:
            values = sorted({(type(row.get("conditions", {}).get(condition)).__name__,
                              repr(row.get("conditions", {}).get(condition))) for row in data})
            condition_rows[condition] = [
                {"value_type": kind, "value": value, "metrics": _metrics(
                    row for row in data if (type(row.get("conditions", {}).get(condition)).__name__,
                                            repr(row.get("conditions", {}).get(condition))) == (kind, value))}
                for kind, value in values]
        output[arm] = {"overall": _metrics(data),
                       "by_seed": {seed: _metrics(row for row in data if row["seed"] == seed) for seed in SEEDS},
                       "by_gas": {label: _metrics(row for row in data if row["label"] == label) for label in range(10)},
                       "by_day": {day: _metrics(row for row in data if row["day"] == day) for day in sorted({row["day"] for row in data})},
                       "by_condition": condition_rows,
                       "condition_metadata_supplied": bool(conditions)}
    return {"arms": output, "scope": "DEVELOPMENT_exploratory", "readouts_per_trial": 60,
            "population_confirmation": False}


def paired_day_bootstrap(rows, candidate, reference="FULL"):
    """Exactly2000 complete-day draws; missing-class draws stay unavailable."""
    groups = _groups(rows)
    if candidate not in groups or reference not in groups:
        raise ValueError("candidate and reference must be present before resampling")
    days = sorted({row["day"] for row in groups[reference].values()})
    day_index = {day: index for index, day in enumerate(days)}
    counts = np.zeros((len(days), 10), dtype=np.int64)
    for (seed, _), row in groups[reference].items():
        if seed == SEEDS[0]: counts[day_index[row["day"]], row["label"]] += 1
    draw_indices = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED)).integers(
        0, len(days), size=(BOOTSTRAP_DRAWS, len(days)))
    multiplicities = np.zeros((BOOTSTRAP_DRAWS, len(days)), dtype=np.int64)
    np.add.at(multiplicities, (np.arange(BOOTSTRAP_DRAWS)[:, None], draw_indices), 1)
    class_counts = multiplicities @ counts
    masks = class_counts > 0
    usable = masks.all(axis=1)
    # Include an unresampled row for the original fixed-ten-class point estimate.
    weights = np.vstack((np.ones((1, len(days)), dtype=np.int64), multiplicities))
    denominators = weights @ counts
    safe = np.where(denominators > 0, denominators, 1)
    arm_statistics = {}
    for arm in (candidate, reference):
        sums = np.zeros((len(days), 3, 10, 2), dtype=np.float64)
        confusion = np.zeros((len(days), 3, 10, 10), dtype=np.float64)
        for (seed, _), row in sorted(groups[arm].items()):
            d, label = day_index[row["day"]], row["label"]
            sums[d, seed, label] += (row["nll_nats"], row["accuracy"])
            confusion[d, seed, label] += np.asarray(row["confusion"], dtype=np.float64)[label] / 60
        quality = np.einsum('bd,dscm->bscm', weights, sums) / safe[:, None, :, None]
        balanced = np.einsum('bd,dscp->bscp', weights, confusion) / safe[:, None, :, None] / 10
        arm_statistics[arm] = np.column_stack((quality.mean(axis=(1, 2)), _f1(balanced).mean(axis=1)))
    deltas = arm_statistics[candidate] - arm_statistics[reference]
    fields = ("delta_nll_nats", "delta_accuracy", "delta_macro_f1")
    result = {}
    for index, field in enumerate(fields):
        values = deltas[1:, index]
        quantiles = np.quantile(values[usable], [.025, .975], method="linear").tolist() if usable.any() else None
        result[field] = {"point": float(deltas[0, index]),
                         "direction": "lower_better" if index == 0 else "higher_better",
                         "draw_values": [float(value) if valid else None for value, valid in zip(values, usable)],
                         "complete_coverage_descriptive_quantiles": quantiles,
                         "quantile_scope": "all_draws_exploratory" if usable.all() else "conditional_on_all10classes_descriptive_only",
                         "fixed_target_exploratory_interval": quantiles if usable.all() else None}
    return {"candidate": candidate, "reference": reference, "metrics": result, "days": days,
            "rng": "numpy.Generator(PCG64)", "seed": BOOTSTRAP_SEED, "draws": BOOTSTRAP_DRAWS,
            "draw_day_indices": draw_indices.tolist(), "class_presence_masks": masks.tolist(),
            "complete_class_draws": int(usable.sum()), "unavailable_draws": int((~usable).sum()),
            "missing_draws_per_class": (~masks).sum(axis=0).tolist(),
            "independent_resampling_unit": "calendar_day_all_trials_seeds_arms_paired",
            "DEVELOPMENT_selection_uncertainty_accounted": False,
            "scope": "DEVELOPMENT_exploratory_not_population_confirmation", "population_confirmation": False}


__all__ = ["BOOTSTRAP_DRAWS", "BOOTSTRAP_SEED", "paired_day_bootstrap", "summarize_trials"]
