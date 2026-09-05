"""Fixed-action selector/decoder factorial for ChirpBox link monitoring."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Literal

import numpy as np

from autorole.data.chirpbox import ChirpBoxTrace, NODE_COUNT
from autorole.data.chirpbox_active_monitoring import (
    LinkDynamics,
    _action_hash,
    _f1,
    _off_diagonal,
    _predict,
    _route_regret,
    fit_link_dynamics,
)


ActionName = Literal[
    "fit_static",
    "cyclic",
    "oldest",
    "uncertainty",
    "innovation_age",
    "innovation_sqrt_age",
    "route_voi",
    "oracle_mse",
    "oracle_route",
]
DecoderName = Literal["hold", "ar1", "spatial_ar"]


@dataclass(frozen=True)
class AgeExponentCalibration:
    train_steps: int
    validation_steps: int
    candidates: tuple[float, ...]
    selected: float
    validation_mse: dict[str, dict[str, float]]


@dataclass(frozen=True)
class SpatialDecoderCalibration:
    dynamics: LinkDynamics
    covariance: np.ndarray
    shrinkage: float
    candidates: tuple[float, ...]
    validation_mse: dict[str, float]

    def __post_init__(self) -> None:
        links = NODE_COUNT * (NODE_COUNT - 1)
        if self.covariance.shape != (links, links):
            raise ValueError("spatial covariance shape mismatch")


@dataclass(frozen=True)
class ActiveActionTrace:
    selector: ActionName
    selected_columns: tuple[tuple[int, ...], ...]
    action_sha256: str
    budget: int
    selection_decoder: str
    admission_eligible: bool
    parameters: dict[str, object]

    def __post_init__(self) -> None:
        if self.budget <= 0 or any(
            len(row) != self.budget or len(set(row)) != self.budget
            or min(row) < 0 or max(row) >= NODE_COUNT
            for row in self.selected_columns
        ):
            raise ValueError("invalid fixed action trace")
        if _action_hash(self.selected_columns) != self.action_sha256:
            raise ValueError("action trace digest mismatch")


@dataclass(frozen=True)
class FactorialMonitoringRun:
    selector: ActionName
    decoder: DecoderName
    action_sha256: str
    mse_by_step: np.ndarray
    connectivity_f1_by_step: np.ndarray
    route_regret_by_step: np.ndarray
    summary: dict[str, object]
    admission_eligible: bool

    def __post_init__(self) -> None:
        steps = len(self.mse_by_step)
        if self.connectivity_f1_by_step.shape != (steps,) or self.route_regret_by_step.shape != (steps,):
            raise ValueError("factorial metric shape mismatch")


def _slice(trace: ChirpBoxTrace, start: int, stop: int, phase: str) -> ChirpBoxTrace:
    return ChirpBoxTrace(
        timestamps_utc=trace.timestamps_utc[start:stop],
        local_times=trace.local_times[start:stop],
        phases=(phase,) * (stop - start),
        temperatures_c=trace.temperatures_c[start:stop],
        prr_receiver_by_transmitter=trace.prr_receiver_by_transmitter[start:stop],
        metadata=trace.metadata,
    )


def _fast_route_regret(truth: np.ndarray, prediction: np.ndarray) -> float:
    result = 0.0
    nodes = np.arange(NODE_COUNT)
    for source in range(NODE_COUNT):
        via_truth = truth * truth[:, source][None, :]
        via_prediction = prediction * prediction[:, source][None, :]
        via_truth[nodes, nodes] = -1.0
        via_prediction[nodes, nodes] = -1.0
        via_truth[:, source] = -1.0
        via_prediction[:, source] = -1.0
        truth_options = np.column_stack((truth[:, source], via_truth))
        prediction_options = np.column_stack((prediction[:, source], via_prediction))
        choice = np.argmax(prediction_options, axis=1)
        realized = truth_options[nodes, choice]
        keep = nodes != source
        result += np.maximum(np.max(truth_options, axis=1)[keep] - realized[keep], 0.0).sum()
    return float(result / (NODE_COUNT * (NODE_COUNT - 1)))


def _batch_route_regret(truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    samples = len(truth)
    result = np.zeros(samples, dtype=np.float64)
    nodes = np.arange(NODE_COUNT)
    for source in range(NODE_COUNT):
        via_truth = truth * truth[:, :, source][:, None, :]
        via_prediction = prediction * prediction[:, :, source][:, None, :]
        via_truth[:, nodes, nodes] = -1.0
        via_prediction[:, nodes, nodes] = -1.0
        via_truth[:, :, source] = -1.0
        via_prediction[:, :, source] = -1.0
        truth_options = np.concatenate((truth[:, :, source, None], via_truth), axis=2)
        prediction_options = np.concatenate(
            (prediction[:, :, source, None], via_prediction), axis=2
        )
        choice = np.argmax(prediction_options, axis=2)
        realized = np.take_along_axis(truth_options, choice[:, :, None], axis=2)[:, :, 0]
        keep = nodes != source
        result += np.maximum(np.max(truth_options, axis=2)[:, keep] - realized[:, keep], 0.0).sum(axis=1)
    return result / (NODE_COUNT * (NODE_COUNT - 1))


def _greedy_oracle(truth: np.ndarray, prediction: np.ndarray, budget: int, objective: str) -> tuple[int, ...]:
    selected: list[int] = []
    posterior = prediction.copy()
    mask = _off_diagonal()
    for _ in range(budget):
        candidates: list[tuple[float, int, int]] = []
        for node in range(NODE_COUNT):
            if node in selected:
                continue
            trial = posterior.copy()
            trial[:, node] = truth[:, node]
            score = (
                -_fast_route_regret(truth, trial)
                if objective == "route"
                else -float(np.mean((truth[mask] - trial[mask]) ** 2))
            )
            candidates.append((score, -node, node))
        node = max(candidates)[2]
        selected.append(node)
        posterior[:, node] = truth[:, node]
    return tuple(sorted(selected))


def _route_voi_columns(
    prediction: np.ndarray,
    variance: np.ndarray,
    *,
    budget: int,
    samples: int,
    seed: int,
    ordinal: int,
) -> tuple[int, ...]:
    if samples < 2 or samples % 2:
        raise ValueError("route-VoI samples must be a positive even number")
    generator = np.random.default_rng(np.random.SeedSequence((seed, ordinal)))
    noise = generator.standard_normal((samples // 2, NODE_COUNT, NODE_COUNT))
    noise = np.concatenate((noise, -noise), axis=0)
    possible = np.clip(prediction[None, :, :] + noise * np.sqrt(variance)[None, :, :], 0.0, 1.0)
    possible[:, np.arange(NODE_COUNT), np.arange(NODE_COUNT)] = 1.0
    estimates = np.repeat(prediction[None, :, :], samples, axis=0)
    current = float(np.mean(_batch_route_regret(possible, estimates)))
    selected: list[int] = []
    for _ in range(budget):
        candidates: list[tuple[float, int, int, float]] = []
        for node in range(NODE_COUNT):
            if node in selected:
                continue
            trial = estimates.copy()
            trial[:, :, node] = possible[:, :, node]
            after = float(np.mean(_batch_route_regret(possible, trial)))
            candidates.append((current - after, -node, node, after))
        _, _, node, current = max(candidates)
        selected.append(node)
        estimates[:, :, node] = possible[:, :, node]
    return tuple(sorted(selected))


def build_action_trace(
    trace: ChirpBoxTrace,
    dynamics: LinkDynamics,
    *,
    selector: ActionName,
    initial_matrix: np.ndarray,
    selection_decoder: Literal["hold", "ar1"] = "hold",
    budget: int = 4,
    age_exponent: float = 0.5,
    route_samples: int = 32,
    route_seed: int = 2_026_090_501,
) -> ActiveActionTrace:
    if trace.steps == 0 or set(trace.phases) != {"mechanism_select"}:
        raise ValueError("action builder requires a mechanism-select-only trace")
    if initial_matrix.shape != (NODE_COUNT, NODE_COUNT) or not np.all(np.isfinite(initial_matrix)):
        raise ValueError("invalid initial matrix")
    state = initial_matrix.copy()
    variance = np.zeros_like(state)
    age = np.zeros(NODE_COUNT, dtype=np.int64)
    innovation = np.sum(dynamics.process_variance, axis=0)
    selected_rows: list[tuple[int, ...]] = []
    mask = _off_diagonal()
    for ordinal, truth in enumerate(trace.prr_receiver_by_transmitter):
        prediction = _predict(state, selection_decoder, dynamics.alpha, dynamics.bias)
        variance = (
            dynamics.alpha * dynamics.alpha * variance + dynamics.process_variance
            if selection_decoder == "ar1"
            else variance + dynamics.process_variance
        )
        age += 1
        if selector == "fit_static":
            selected = dynamics.static_columns
        elif selector == "cyclic":
            selected = tuple(sorted((ordinal * budget + offset) % NODE_COUNT for offset in range(budget)))
        elif selector == "oldest":
            selected = tuple(sorted(sorted(range(NODE_COUNT), key=lambda node: (-age[node], node))[:budget]))
        elif selector == "uncertainty":
            risk = np.sum(variance, axis=0)
            selected = tuple(sorted(sorted(range(NODE_COUNT), key=lambda node: (-risk[node], -age[node], node))[:budget]))
        elif selector in ("innovation_age", "innovation_sqrt_age"):
            exponent = 1.0 if selector == "innovation_age" else age_exponent
            score = innovation * np.power(np.maximum(age, 1), exponent)
            selected = tuple(sorted(np.argsort(-score, kind="stable")[:budget].tolist()))
        elif selector == "route_voi":
            selected = _route_voi_columns(
                prediction, variance, budget=budget, samples=route_samples,
                seed=route_seed, ordinal=ordinal,
            )
        elif selector == "oracle_mse":
            selected = _greedy_oracle(truth, prediction, budget, "mse")
        elif selector == "oracle_route":
            selected = _greedy_oracle(truth, prediction, budget, "route")
        else:
            raise ValueError(f"unknown action selector: {selector}")
        posterior = prediction.copy()
        for node in selected:
            delta = truth[:, node] - prediction[:, node]
            innovation[node] = 0.8 * innovation[node] + 0.2 * float(
                np.sum(delta[mask[:, node]] ** 2)
            )
            posterior[:, node] = truth[:, node]
            variance[:, node] = 0.0
            age[node] = 0
        state = posterior
        selected_rows.append(selected)
    rows = tuple(selected_rows)
    return ActiveActionTrace(
        selector=selector,
        selected_columns=rows,
        action_sha256=_action_hash(rows),
        budget=budget,
        selection_decoder=selection_decoder,
        admission_eligible=not selector.startswith("oracle"),
        parameters={
            "age_exponent": age_exponent if selector == "innovation_sqrt_age" else None,
            "route_samples": route_samples if selector == "route_voi" else None,
            "route_seed": route_seed if selector == "route_voi" else None,
        },
    )


def _decode_arrays(
    trace: ChirpBoxTrace,
    dynamics: LinkDynamics,
    selected: tuple[tuple[int, ...], ...],
    *,
    decoder: DecoderName,
    initial_matrix: np.ndarray,
    covariance: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    state = initial_matrix.copy()
    mse: list[float] = []
    f1: list[float] = []
    regret: list[float] = []
    mask = _off_diagonal()
    flat = np.flatnonzero(mask.ravel())
    lookup = -np.ones(NODE_COUNT * NODE_COUNT, dtype=np.int64)
    lookup[flat] = np.arange(len(flat))
    gain_cache: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}
    for truth, columns in zip(trace.prr_receiver_by_transmitter, selected, strict=True):
        posterior = state.copy() if decoder == "hold" else _predict(
            state, "ar1", dynamics.alpha, dynamics.bias
        )
        if decoder == "spatial_ar":
            if covariance is None:
                raise ValueError("spatial decoder requires fitted covariance")
            if columns not in gain_cache:
                observed = np.asarray([
                    lookup[receiver * NODE_COUNT + transmitter]
                    for transmitter in columns for receiver in range(NODE_COUNT)
                    if receiver != transmitter
                ])
                cross = covariance[:, observed]
                gain = np.linalg.solve(
                    covariance[np.ix_(observed, observed)] + np.eye(len(observed)) * 1.0e-6,
                    cross.T,
                ).T
                gain_cache[columns] = observed, gain
            observed, gain = gain_cache[columns]
            estimate = posterior.ravel()[flat]
            target = truth.ravel()[flat]
            estimate += gain @ (target[observed] - estimate[observed])
            posterior.ravel()[flat] = np.clip(estimate, 0.0, 1.0)
        posterior[:, list(columns)] = truth[:, list(columns)]
        state = posterior
        mse.append(float(np.mean((truth[mask] - posterior[mask]) ** 2)))
        f1.append(_f1(truth, posterior, 0.5))
        regret.append(_route_regret(truth, posterior))
    return np.asarray(mse), np.asarray(f1), np.asarray(regret)


def decode_action_trace(
    trace: ChirpBoxTrace,
    dynamics: LinkDynamics,
    action: ActiveActionTrace,
    *,
    decoder: DecoderName,
    initial_matrix: np.ndarray,
    spatial: SpatialDecoderCalibration | None = None,
    block_steps: int = 24,
) -> FactorialMonitoringRun:
    if len(action.selected_columns) != trace.steps:
        raise ValueError("action and evaluation lengths disagree")
    if decoder == "spatial_ar" and (spatial is None or spatial.dynamics is not dynamics):
        raise ValueError("spatial decoder calibration identity mismatch")
    mse, f1, regret = _decode_arrays(
        trace, dynamics, action.selected_columns, decoder=decoder,
        initial_matrix=initial_matrix,
        covariance=None if spatial is None else spatial.covariance,
    )
    blocks = tuple({
        "start": start,
        "stop": min(start + block_steps, trace.steps),
        "mse": float(np.mean(mse[start:start + block_steps])),
        "connectivity_f1": float(np.mean(f1[start:start + block_steps])),
        "route_regret": float(np.mean(regret[start:start + block_steps])),
    } for start in range(0, trace.steps, block_steps))
    return FactorialMonitoringRun(
        selector=action.selector,
        decoder=decoder,
        action_sha256=action.action_sha256,
        mse_by_step=mse,
        connectivity_f1_by_step=f1,
        route_regret_by_step=regret,
        summary={
            "steps": trace.steps,
            "full_directed_prr_mse": float(np.mean(mse)),
            "full_directed_prr_rmse": float(np.sqrt(np.mean(mse))),
            "connectivity_f1": float(np.mean(f1)),
            "route_reliability_regret": float(np.mean(regret)),
            "selected_probe_columns": trace.steps * action.budget,
            "probe_packet_transmissions": trace.steps * action.budget * 20,
            "receiver_windows": trace.steps * action.budget * 20 * 20,
            "blocks": blocks,
        },
        admission_eligible=action.admission_eligible,
    )


def _fit_residual_covariance(trace: ChirpBoxTrace, dynamics: LinkDynamics, shrinkage: float) -> np.ndarray:
    mask = _off_diagonal()
    rows = np.stack([
        (current - _predict(previous, "ar1", dynamics.alpha, dynamics.bias))[mask]
        for previous, current in zip(
            trace.prr_receiver_by_transmitter[:-1], trace.prr_receiver_by_transmitter[1:], strict=True
        )
    ])
    covariance = np.cov(rows, rowvar=False, bias=True)
    diagonal = np.diag(np.diag(covariance))
    return (1.0 - shrinkage) * covariance + shrinkage * diagonal + np.eye(len(diagonal)) * 1.0e-8


def fit_spatial_decoder(
    fit: ChirpBoxTrace,
    *,
    budget: int = 4,
    train_fraction: float = 0.7,
    shrinkages: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0),
) -> SpatialDecoderCalibration:
    split = int(np.floor(fit.steps * train_fraction))
    if split < 3 or fit.steps - split < 2 or any(value < 0 or value > 1 for value in shrinkages):
        raise ValueError("invalid spatial decoder fit split")
    train = _slice(fit, 0, split, "fit")
    validation = _slice(fit, split, fit.steps, "mechanism_select")
    dynamics = fit_link_dynamics(train, decoder="ar1", budget=budget)
    action = build_action_trace(
        validation, dynamics, selector="cyclic",
        initial_matrix=train.prr_receiver_by_transmitter[-1], budget=budget,
    )
    scores: dict[str, float] = {}
    for shrinkage in shrinkages:
        covariance = _fit_residual_covariance(train, dynamics, shrinkage)
        mse, _, _ = _decode_arrays(
            validation, dynamics, action.selected_columns, decoder="spatial_ar",
            initial_matrix=train.prr_receiver_by_transmitter[-1], covariance=covariance,
        )
        scores[f"{shrinkage:g}"] = float(np.mean(mse))
    selected = min(shrinkages, key=lambda value: (scores[f"{value:g}"], -value))
    final_dynamics = fit_link_dynamics(fit, decoder="ar1", budget=budget)
    return SpatialDecoderCalibration(
        dynamics=final_dynamics,
        covariance=_fit_residual_covariance(fit, final_dynamics, selected),
        shrinkage=selected,
        candidates=shrinkages,
        validation_mse=scores,
    )


def fit_age_exponent(
    fit: ChirpBoxTrace,
    *,
    budget: int = 4,
    train_fraction: float = 0.7,
    candidates: tuple[float, ...] = (0.0, 0.5, 1.0),
) -> AgeExponentCalibration:
    split = int(np.floor(fit.steps * train_fraction))
    if split < 3 or fit.steps - split < 2 or any(value < 0 for value in candidates):
        raise ValueError("invalid age-exponent fit split")
    train = _slice(fit, 0, split, "fit")
    validation = _slice(fit, split, fit.steps, "mechanism_select")
    selector_dynamics = fit_link_dynamics(train, decoder="hold", budget=budget)
    decoder_dynamics = fit_link_dynamics(train, decoder="ar1", budget=budget)
    scores: dict[str, dict[str, float]] = {}
    for exponent in candidates:
        action = build_action_trace(
            validation, selector_dynamics, selector="innovation_sqrt_age",
            initial_matrix=train.prr_receiver_by_transmitter[-1], budget=budget,
            age_exponent=exponent,
        )
        row: dict[str, float] = {}
        for decoder in ("hold", "ar1"):
            mse, _, _ = _decode_arrays(
                validation, decoder_dynamics, action.selected_columns, decoder=decoder,
                initial_matrix=train.prr_receiver_by_transmitter[-1],
            )
            row[decoder] = float(np.mean(mse))
        scores[f"{exponent:g}"] = row
    selected = min(candidates, key=lambda value: (
        np.mean(tuple(scores[f"{value:g}"].values())), value
    ))
    return AgeExponentCalibration(
        train_steps=split,
        validation_steps=fit.steps - split,
        candidates=candidates,
        selected=selected,
        validation_mse=scores,
    )


def factorial_identity(runs: tuple[FactorialMonitoringRun, ...]) -> str:
    document = [{
        "selector": row.selector,
        "decoder": row.decoder,
        "action_sha256": row.action_sha256,
        "summary": row.summary,
    } for row in runs]
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


__all__ = [
    "ActionName", "ActiveActionTrace", "AgeExponentCalibration", "DecoderName",
    "FactorialMonitoringRun", "SpatialDecoderCalibration", "build_action_trace",
    "decode_action_trace", "factorial_identity", "fit_age_exponent", "fit_spatial_decoder",
]
