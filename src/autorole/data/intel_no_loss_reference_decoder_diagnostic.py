"""Pure no-loss selector/decoder diagnostic for caller-supplied Intel-like arrays.

This module deliberately has no file, dataset, registry, or experiment-index access.  It
freezes causal action tapes before replaying decoder and event-silence factors.  Consumed
silence is an information-only diagnostic: listener/status work is not represented, so it
is never eligible to support a system-level gain claim.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Mapping, Sequence

import numpy as np


SELECTORS = ("periodic_k4", "event_r20", "age_k4")
DECODERS = ("diagonal", "full")
HORIZONS = ("five_minute", "fifteen_minute")


@dataclass(frozen=True)
class HorizonInput:
    """One already-binned horizon with disjoint train/validation/evaluation rows."""

    values: np.ndarray
    observed: np.ndarray
    model_fit_indices: Sequence[int]
    event_validation_indices: Sequence[int]
    evaluation_indices: Sequence[int]


@dataclass(frozen=True)
class NoLossModel:
    mean: np.ndarray
    alpha: np.ndarray
    initial_covariance: np.ndarray
    process_covariance: np.ndarray
    measurement_variance: np.ndarray
    residual_variance: np.ndarray

    @property
    def node_count(self) -> int:
        return int(len(self.mean))


@dataclass(frozen=True)
class FrozenActionStep:
    current_index: int
    target_index: int
    selected: tuple[int, ...]
    silent: tuple[int, ...]
    silence_centers: tuple[float, ...]
    silence_variances: tuple[float, ...]


@dataclass(frozen=True)
class FrozenActionTape:
    selector: str
    steps: tuple[FrozenActionStep, ...]
    action_sha256: str
    reports: int
    steady_reports: int
    steady_available: int
    event_threshold: float | None


@dataclass(frozen=True)
class DecodedArm:
    selector: str
    decoder: str
    silence_mode: str
    target_indices: np.ndarray
    predictions: np.ndarray
    selected: np.ndarray
    target_observed: np.ndarray
    summary: Mapping[str, object]


def _indices(indices: Sequence[int], row_count: int, name: str) -> np.ndarray:
    result = np.asarray(tuple(indices), dtype=np.int64)
    if (
        result.ndim != 1
        or len(result) < 3
        or np.any(result < 0)
        or np.any(result >= row_count)
        or np.any(result[1:] != result[:-1] + 1)
    ):
        raise ValueError(f"{name} must be a contiguous in-range sequence")
    return result


def _validate_input(spec: HorizonInput) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(spec.values, dtype=np.float64)
    observed = np.asarray(spec.observed, dtype=bool)
    if values.ndim != 2 or observed.shape != values.shape or values.shape[1] < 4:
        raise ValueError("values/observed must be matching two-dimensional arrays with >=4 nodes")
    if np.any(observed & ~np.isfinite(values)):
        raise ValueError("observed cells must be finite")
    fit = _indices(spec.model_fit_indices, len(values), "model_fit_indices")
    validation = _indices(spec.event_validation_indices, len(values), "event_validation_indices")
    evaluation = _indices(spec.evaluation_indices, len(values), "evaluation_indices")
    sets = tuple(set(map(int, item)) for item in (fit, validation, evaluation))
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise ValueError("fit, validation, and evaluation rows must be disjoint")
    return values, observed, fit, validation, evaluation


def _psd(matrix: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    symmetric = (matrix + matrix.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    return (eigenvectors * np.maximum(eigenvalues, floor)) @ eigenvectors.T


def _pairwise_covariance(samples: np.ndarray, valid: np.ndarray, *, shrinkage: float = 0.1) -> np.ndarray:
    nodes = samples.shape[1]
    result = np.zeros((nodes, nodes), dtype=np.float64)
    for left in range(nodes):
        for right in range(left, nodes):
            mask = valid[:, left] & valid[:, right]
            if int(mask.sum()) >= 3:
                x, y = samples[mask, left], samples[mask, right]
                value = float(np.dot(x - x.mean(), y - y.mean()) / max(1, len(x) - 1))
            else:
                value = 0.0
            result[left, right] = result[right, left] = value
    diagonal = np.maximum(np.diag(result), 1e-5)
    result[np.diag_indices(nodes)] = diagonal
    result = (1.0 - shrinkage) * result + shrinkage * np.diag(diagonal)
    return _psd(result)


def fit_no_loss_model(
    values: np.ndarray, observed: np.ndarray, fit_indices: Sequence[int]
) -> NoLossModel:
    """Fit a small per-node AR(1) state model using only declared model-fit rows."""

    values = np.asarray(values, dtype=np.float64)
    observed = np.asarray(observed, dtype=bool)
    fit = _indices(fit_indices, len(values), "fit_indices")
    subset, mask = values[fit], observed[fit]
    counts = mask.sum(axis=0)
    if np.any(counts < 8):
        raise ValueError("each node needs at least eight model-fit observations")
    mean = np.sum(np.where(mask, subset, 0.0), axis=0) / counts
    alpha = np.empty(values.shape[1], dtype=np.float64)
    residuals = np.zeros((len(fit) - 1, values.shape[1]), dtype=np.float64)
    residual_valid = np.zeros_like(residuals, dtype=bool)
    for node in range(values.shape[1]):
        pair = mask[:-1, node] & mask[1:, node]
        x = subset[:-1, node][pair] - mean[node]
        y = subset[1:, node][pair] - mean[node]
        denominator = float(np.dot(x, x))
        alpha[node] = np.clip(float(np.dot(x, y)) / denominator, -0.98, 0.98) if denominator else 0.0
        residual_valid[:, node] = pair
        residuals[pair, node] = y - alpha[node] * x
    centered = np.where(mask, subset - mean, 0.0)
    initial = _pairwise_covariance(centered, mask)
    process = _pairwise_covariance(residuals, residual_valid)
    residual_variance = np.maximum(np.diag(process), 1e-5)
    measurement = np.maximum(0.05 * residual_variance, 1e-6)
    return NoLossModel(mean, alpha, initial, process, measurement, residual_variance)


def _predict(model: NoLossModel, state: np.ndarray, covariance: np.ndarray, decoder: str) -> tuple[np.ndarray, np.ndarray]:
    state = model.mean + model.alpha * (state - model.mean)
    transition = np.diag(model.alpha)
    process = model.process_covariance if decoder == "full" else np.diag(np.diag(model.process_covariance))
    covariance = transition @ covariance @ transition + process
    if decoder == "diagonal":
        covariance = np.diag(np.diag(covariance))
    return state, _psd(covariance)


def _update(
    state: np.ndarray,
    covariance: np.ndarray,
    nodes: Sequence[int],
    measurements: Sequence[float],
    variances: Sequence[float],
    decoder: str,
) -> tuple[np.ndarray, np.ndarray]:
    if not nodes:
        return state, covariance
    nodes_array = np.asarray(nodes, dtype=np.int64)
    innovation = np.asarray(measurements, dtype=np.float64) - state[nodes_array]
    cross = covariance[:, nodes_array]
    system = covariance[np.ix_(nodes_array, nodes_array)] + np.diag(np.asarray(variances))
    gain = np.linalg.solve(system, cross.T).T
    state = state + gain @ innovation
    covariance = covariance - gain @ cross.T
    covariance = _psd(covariance)
    if decoder == "diagonal":
        covariance = np.diag(np.diag(covariance))
    return state, covariance


def _event_rate(
    values: np.ndarray,
    observed: np.ndarray,
    indices: np.ndarray,
    model: NoLossModel,
    threshold: float,
) -> float:
    cache = np.full(model.node_count, np.nan)
    age = np.ones(model.node_count, dtype=np.int64)
    reports = available = 0
    for ordinal, current in enumerate(indices[:-1]):
        current_mask = observed[current]
        if ordinal == 0:
            selected = np.flatnonzero(current_mask)
        else:
            known = current_mask & np.isfinite(cache)
            center = model.mean + np.power(model.alpha, age) * (cache - model.mean)
            score = np.full(model.node_count, np.inf)
            score[known] = np.square(values[current, known] - center[known]) / model.residual_variance[known]
            selected = np.flatnonzero(current_mask & ((~known) | (score >= threshold)))
            reports += len(selected)
            available += int(current_mask.sum())
        age += 1
        cache[selected] = values[current, selected]
        age[selected] = 0
    return reports / available if available else 0.0


def fit_event_r20_threshold(
    values: np.ndarray,
    observed: np.ndarray,
    validation_indices: Sequence[int],
    model: NoLossModel,
) -> float:
    """Freeze one threshold on validation; evaluation rows are never consulted."""

    indices = _indices(validation_indices, len(values), "validation_indices")
    low, high = 0.0, 1.0
    while _event_rate(values, observed, indices, model, high) > 0.2 and high < 1e9:
        high *= 2.0
    for _ in range(48):
        middle = (low + high) / 2.0
        if _event_rate(values, observed, indices, model, middle) > 0.2:
            low = middle
        else:
            high = middle
    return float(high)


def freeze_action_tape(
    values: np.ndarray,
    observed: np.ndarray,
    evaluation_indices: Sequence[int],
    model: NoLossModel,
    selector: str,
    *,
    event_threshold: float | None = None,
    budget: int = 4,
) -> FrozenActionTape:
    """Choose actions from current/past values only, before any decoder replay."""

    if selector not in SELECTORS or budget != 4 or model.node_count < budget:
        raise ValueError("unsupported selector or budget")
    if selector == "event_r20" and (event_threshold is None or not math.isfinite(event_threshold)):
        raise ValueError("event_r20 requires a finite validation-frozen threshold")
    indices = _indices(evaluation_indices, len(values), "evaluation_indices")
    cache = np.full(model.node_count, np.nan)
    age = np.full(model.node_count, model.node_count + 1, dtype=np.int64)
    cursor = 0
    steps: list[FrozenActionStep] = []
    steady_reports = steady_available = 0
    for ordinal, (current, target) in enumerate(zip(indices[:-1], indices[1:])):
        current_mask = observed[current]
        eligible = np.flatnonzero(current_mask)
        silent = np.empty(0, dtype=np.int64)
        centers = variances = np.empty(0, dtype=np.float64)
        if ordinal == 0:
            selected = eligible
        elif selector == "periodic_k4":
            order = (np.arange(model.node_count) + cursor) % model.node_count
            selected = order[current_mask[order]][:budget]
            cursor = (cursor + budget) % model.node_count
        elif selector == "age_k4":
            selected = np.asarray(sorted(eligible, key=lambda node: (-age[node], node))[:budget])
        else:
            known = current_mask & np.isfinite(cache)
            center = model.mean + np.power(model.alpha, age) * (cache - model.mean)
            score = np.full(model.node_count, np.inf)
            score[known] = np.square(values[current, known] - center[known]) / model.residual_variance[known]
            selected = np.flatnonzero(current_mask & ((~known) | (score >= float(event_threshold))))
            silent = np.flatnonzero(known & (score < float(event_threshold)))
            centers = center[silent]
            variances = model.measurement_variance[silent] + float(event_threshold) * model.residual_variance[silent] / 3.0
        if ordinal:
            steady_reports += len(selected)
            steady_available += len(eligible)
        age += 1
        cache[selected] = values[current, selected]
        age[selected] = 0
        steps.append(
            FrozenActionStep(
                int(current), int(target), tuple(map(int, selected)), tuple(map(int, silent)),
                tuple(map(float, centers)), tuple(map(float, variances)),
            )
        )
    payload = [
        [step.current_index, step.target_index, list(step.selected), list(step.silent)]
        for step in steps
    ]
    digest = hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
    return FrozenActionTape(
        selector, tuple(steps), digest, sum(len(step.selected) for step in steps),
        steady_reports, steady_available, event_threshold if selector == "event_r20" else None,
    )


def decode_frozen_tape(
    values: np.ndarray,
    observed: np.ndarray,
    model: NoLossModel,
    tape: FrozenActionTape,
    decoder: str,
    silence_mode: str,
) -> DecodedArm:
    """Replay a frozen tape; consumed silence is explicitly non-system evidence."""

    if decoder not in DECODERS:
        raise ValueError("decoder must be diagonal or full")
    legal = ("ignored", "consumed") if tape.selector == "event_r20" else ("not_applicable",)
    if silence_mode not in legal:
        raise ValueError("silence mode is not legal for this selector")
    covariance = model.initial_covariance.copy()
    if decoder == "diagonal":
        covariance = np.diag(np.diag(covariance))
    state = model.mean.copy()
    predictions = np.empty((len(tape.steps), model.node_count), dtype=np.float64)
    target_observed = np.empty_like(predictions, dtype=bool)
    selected_matrix = np.zeros_like(predictions, dtype=bool)
    silence_consumed = 0
    for ordinal, step in enumerate(tape.steps):
        if ordinal:
            state, covariance = _predict(model, state, covariance, decoder)
        selected = list(step.selected)
        state, covariance = _update(
            state, covariance, selected, values[step.current_index, selected],
            model.measurement_variance[selected], decoder,
        )
        if silence_mode == "consumed" and step.silent:
            state, covariance = _update(
                state, covariance, step.silent, step.silence_centers,
                step.silence_variances, decoder,
            )
            silence_consumed += len(step.silent)
        predictions[ordinal] = model.mean + model.alpha * (state - model.mean)
        target_observed[ordinal] = observed[step.target_index]
        selected_matrix[ordinal, selected] = True
    targets = np.asarray([step.target_index for step in tape.steps], dtype=np.int64)
    error = np.square(predictions - values[targets])
    full_n = int(target_observed.sum())
    if not full_n:
        raise ValueError("evaluation has no observed target cells")
    full_sse = float(error[target_observed].sum())
    unreported = target_observed & ~selected_matrix
    summary = {
        "selector": tape.selector,
        "decoder": decoder,
        "silence_mode": silence_mode,
        "action_sha256": tape.action_sha256,
        "full_sse": full_sse,
        "full_n": full_n,
        "full_mse": full_sse / full_n,
        "unreported_sse": float(error[unreported].sum()),
        "unreported_n": int(unreported.sum()),
        "reports": tape.reports,
        "steady_report_rate": tape.steady_reports / tape.steady_available,
        "silent_opportunities": sum(len(step.silent) for step in tape.steps),
        "silence_nodes_consumed": silence_consumed,
        "no_loss": True,
        "system_benefit_eligible": False,
        "free_silence_information": silence_mode == "consumed",
        "listener_work_accounted": False,
    }
    return DecodedArm(
        tape.selector, decoder, silence_mode, targets, predictions, selected_matrix,
        target_observed, summary,
    )


def common_mask_comparison(left: DecodedArm, right: DecodedArm, values: np.ndarray) -> dict[str, object]:
    """Compare two arms on identical full and intersection-unreported cells."""

    if not np.array_equal(left.target_indices, right.target_indices):
        raise ValueError("arms do not share target rows")
    if not np.array_equal(left.target_observed, right.target_observed):
        raise ValueError("arms do not share the observed target mask")
    mask = left.target_observed & ~left.selected & ~right.selected
    target = values[left.target_indices]
    left_error = np.square(left.predictions - target)
    right_error = np.square(right.predictions - target)
    count = int(mask.sum())
    if not count:
        raise ValueError("common unreported mask is empty")
    left_mse, right_mse = float(left_error[mask].mean()), float(right_error[mask].mean())
    return {
        "left": f"{left.selector}|{left.decoder}|{left.silence_mode}",
        "right": f"{right.selector}|{right.decoder}|{right.silence_mode}",
        "common_unreported_n": count,
        "left_common_mse": left_mse,
        "right_common_mse": right_mse,
        "left_relative_gain": 1.0 - left_mse / right_mse,
        "full_n": int(left.target_observed.sum()),
    }


def _key(selector: str, decoder: str, silence: str) -> str:
    return f"{selector}|{decoder}|{silence}"


def _effect(numerator: float, denominator: float) -> dict[str, float]:
    if numerator <= 0 or denominator <= 0:
        raise ValueError("factor effects require positive MSE")
    ratio = numerator / denominator
    return {"log_mse_ratio": math.log(ratio), "relative_gain": 1.0 - ratio}


def _factor_effects(rows: Mapping[str, DecodedArm]) -> dict[str, object]:
    mse = {key: float(arm.summary["full_mse"]) for key, arm in rows.items()}
    base = lambda selector, decoder: mse[_key(selector, decoder, "ignored" if selector == "event_r20" else "not_applicable")]
    decoder_by_selector = {
        selector: _effect(base(selector, "full"), base(selector, "diagonal"))
        for selector in SELECTORS
    }
    selector_effects: dict[str, object] = {}
    selector_decoder: dict[str, object] = {}
    for selector in ("event_r20", "age_k4"):
        by_decoder = {
            decoder: _effect(base(selector, decoder), base("periodic_k4", decoder))
            for decoder in DECODERS
        }
        mean_log = float(np.mean([value["log_mse_ratio"] for value in by_decoder.values()]))
        selector_effects[selector] = {
            "vs": "periodic_k4", "by_decoder": by_decoder,
            "balanced_log_mse_ratio": mean_log,
            "balanced_relative_gain": 1.0 - math.exp(mean_log),
        }
        selector_decoder[selector] = {
            "difference_in_log_ratios": (
                decoder_by_selector[selector]["log_mse_ratio"]
                - decoder_by_selector["periodic_k4"]["log_mse_ratio"]
            )
        }
    decoder_mean = float(np.mean([item["log_mse_ratio"] for item in decoder_by_selector.values()]))
    silence_by_decoder = {
        decoder: _effect(
            mse[_key("event_r20", decoder, "consumed")],
            mse[_key("event_r20", decoder, "ignored")],
        )
        for decoder in DECODERS
    }
    silence_mean = float(np.mean([item["log_mse_ratio"] for item in silence_by_decoder.values()]))
    return {
        "response": "full_mse",
        "effect_scale": "log(numerator_mse/denominator_mse); negative favors numerator",
        "selector_main_effects": selector_effects,
        "decoder_main_effect": {
            "contrast": "full_vs_diagonal", "by_selector": decoder_by_selector,
            "balanced_log_mse_ratio": decoder_mean,
            "balanced_relative_gain": 1.0 - math.exp(decoder_mean),
        },
        "silence_main_effect": {
            "contrast": "event_consumed_vs_ignored", "by_decoder": silence_by_decoder,
            "balanced_log_mse_ratio": silence_mean,
            "balanced_relative_gain": 1.0 - math.exp(silence_mean),
            "diagnostic_only": True,
        },
        "interactions": {
            "selector_by_decoder": selector_decoder,
            "event_decoder_by_silence": {
                "difference_in_log_ratios": (
                    silence_by_decoder["full"]["log_mse_ratio"]
                    - silence_by_decoder["diagonal"]["log_mse_ratio"]
                )
            },
            "selector_by_silence": {
                "estimable": False,
                "reason": "silence is event-only; no fictitious reference silence arm is created",
            },
        },
    }


def run_no_loss_reference_decoder_factorial(
    horizons: Mapping[str, HorizonInput], *, budget: int = 4
) -> dict[str, object]:
    """Run the frozen 3-selector x 2-decoder diagnostic for 5/15-minute inputs."""

    if set(horizons) != set(HORIZONS):
        raise ValueError(f"horizons must be exactly {HORIZONS}")
    results: dict[str, object] = {}
    for horizon in HORIZONS:
        values, observed, fit, validation, evaluation = _validate_input(horizons[horizon])
        model = fit_no_loss_model(values, observed, fit)
        threshold = fit_event_r20_threshold(values, observed, validation, model)
        tapes = {
            selector: freeze_action_tape(
                values, observed, evaluation, model, selector,
                event_threshold=threshold if selector == "event_r20" else None, budget=budget,
            )
            for selector in SELECTORS
        }
        arms: dict[str, DecodedArm] = {}
        for selector in SELECTORS:
            modes = ("ignored", "consumed") if selector == "event_r20" else ("not_applicable",)
            for decoder in DECODERS:
                for mode in modes:
                    arm = decode_frozen_tape(values, observed, model, tapes[selector], decoder, mode)
                    arms[_key(selector, decoder, mode)] = arm
        full_counts = {int(arm.summary["full_n"]) for arm in arms.values()}
        if len(full_counts) != 1:
            raise AssertionError("full-field denominator changed across factorial arms")
        comparisons = []
        for decoder in DECODERS:
            periodic = arms[_key("periodic_k4", decoder, "not_applicable")]
            age = arms[_key("age_k4", decoder, "not_applicable")]
            comparisons.append(common_mask_comparison(age, periodic, values))
            for mode in ("ignored", "consumed"):
                event = arms[_key("event_r20", decoder, mode)]
                comparisons.append(common_mask_comparison(event, periodic, values))
                comparisons.append(common_mask_comparison(event, age, values))
        results[horizon] = {
            "event_r20_validation_threshold": threshold,
            "tapes": {
                selector: {
                    "action_sha256": tape.action_sha256,
                    "reports": tape.reports,
                    "steady_report_rate": tape.steady_reports / tape.steady_available,
                }
                for selector, tape in tapes.items()
            },
            "arms": {key: dict(arm.summary) for key, arm in arms.items()},
            "common_mask_comparisons": comparisons,
            "effects": _factor_effects(arms),
        }
    return {
        "schema": "autorole.intel_no_loss_reference_decoder_diagnostic",
        "schema_version": 1,
        "boundaries": {
            "caller_supplied_arrays_only": True,
            "filesystem_or_dataset_loader_access": False,
            "held_or_fresh_data_opened": False,
            "no_loss": True,
            "actions_frozen_before_decoder_and_silence_replay": True,
            "event_threshold_fit_on_validation_only": True,
            "consumed_silence_is_free_information_diagnostic": True,
            "consumed_silence_system_benefit_eligible": False,
            "listener_status_work_accounted": False,
        },
        "horizons": results,
    }
