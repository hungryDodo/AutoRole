"""Bounded ChirpBox state, coverage, and sequential-sampling rework."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping

import numpy as np

from autorole.data.chirpbox import ChirpBoxTrace, NODE_COUNT
from autorole.data.chirpbox_active_factorial import (
    ActiveActionTrace,
    _batch_route_regret,
    _decode_arrays,
    _fast_route_regret,
    _slice,
    build_action_trace,
    fit_age_exponent,
)
from autorole.data.chirpbox_active_monitoring import (
    LinkDynamics,
    _action_hash,
    _f1,
    _off_diagonal,
    _predict,
    fit_link_dynamics,
)


@dataclass(frozen=True)
class LowRankCalibration:
    dynamics: LinkDynamics
    rank: int
    observation_noise_multiplier: float
    basis: np.ndarray
    specific_variance: np.ndarray
    validation_mse: Mapping[str, float]

    def __post_init__(self) -> None:
        links = NODE_COUNT * (NODE_COUNT - 1)
        if self.basis.shape != (links, self.rank) or self.specific_variance.shape != (links,):
            raise ValueError("low-rank calibration shape mismatch")


@dataclass(frozen=True)
class SequentialAnalogCalibration:
    prior_neighbors: int
    posterior_neighbors: int
    validation_mse: Mapping[str, float]


@dataclass(frozen=True)
class ReworkSeries:
    label: str
    action_sha256: str
    mse: np.ndarray
    connectivity_f1: np.ndarray
    route_regret: np.ndarray
    selected_columns: tuple[tuple[int, ...], ...]
    admission_eligible: bool

    def __post_init__(self) -> None:
        steps = len(self.selected_columns)
        if any(row.shape != (steps,) for row in (self.mse, self.connectivity_f1, self.route_regret)):
            raise ValueError("rework metric shape mismatch")
        if _action_hash(self.selected_columns) != self.action_sha256:
            raise ValueError("rework action digest mismatch")


def _residual_rows(trace: ChirpBoxTrace, dynamics: LinkDynamics) -> np.ndarray:
    mask = _off_diagonal()
    return np.stack([
        (current - _predict(previous, "ar1", dynamics.alpha, dynamics.bias))[mask]
        for previous, current in zip(
            trace.prr_receiver_by_transmitter[:-1],
            trace.prr_receiver_by_transmitter[1:],
            strict=True,
        )
    ])


def _factor_parameters(
    trace: ChirpBoxTrace, dynamics: LinkDynamics, rank: int,
) -> tuple[np.ndarray, np.ndarray]:
    rows = _residual_rows(trace, dynamics)
    if rank <= 0 or rank > min(rows.shape):
        raise ValueError("low-rank candidate exceeds fitted residual support")
    _, singular, vectors = np.linalg.svd(rows, full_matrices=False)
    eigenvalues = singular[:rank] ** 2 / len(rows)
    basis = vectors[:rank].T * np.sqrt(eigenvalues)[None, :]
    diagonal = np.mean(rows * rows, axis=0)
    floor = max(float(np.median(diagonal)) * 0.02, 1.0e-8)
    specific = np.maximum(diagonal - np.sum(basis * basis, axis=1), floor)
    return basis, specific


def _decode_low_rank(
    trace: ChirpBoxTrace,
    dynamics: LinkDynamics,
    selected: tuple[tuple[int, ...], ...],
    initial_matrix: np.ndarray,
    basis: np.ndarray,
    specific_variance: np.ndarray,
    noise_multiplier: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if noise_multiplier <= 0:
        raise ValueError("low-rank observation noise must be positive")
    mask = _off_diagonal()
    flat = np.flatnonzero(mask.ravel())
    lookup = -np.ones(NODE_COUNT * NODE_COUNT, dtype=np.int64)
    lookup[flat] = np.arange(len(flat))
    state = initial_matrix.copy()
    mse: list[float] = []
    f1: list[float] = []
    route: list[float] = []
    for truth, columns in zip(trace.prr_receiver_by_transmitter, selected, strict=True):
        prior = _predict(state, "ar1", dynamics.alpha, dynamics.bias)
        observed = np.asarray([
            lookup[receiver * NODE_COUNT + transmitter]
            for transmitter in columns for receiver in range(NODE_COUNT)
            if receiver != transmitter
        ])
        local_basis = basis[observed]
        precision = 1.0 / (specific_variance[observed] * noise_multiplier)
        coefficients = np.linalg.solve(
            np.eye(basis.shape[1]) + (local_basis.T * precision) @ local_basis,
            (local_basis.T * precision)
            @ (truth.ravel()[flat][observed] - prior.ravel()[flat][observed]),
        )
        estimate = prior.ravel()[flat] + basis @ coefficients
        posterior = prior.copy()
        posterior.ravel()[flat] = np.clip(estimate, 0.0, 1.0)
        posterior[:, list(columns)] = truth[:, list(columns)]
        state = posterior
        mse.append(float(np.mean((truth[mask] - posterior[mask]) ** 2)))
        f1.append(_f1(truth, posterior, 0.5))
        route.append(_fast_route_regret(truth, posterior))
    return np.asarray(mse), np.asarray(f1), np.asarray(route)


def fit_low_rank_decoder(
    fit: ChirpBoxTrace,
    *,
    budget: int,
    train_fraction: float,
    ranks: tuple[int, ...],
    noise_multipliers: tuple[float, ...],
) -> LowRankCalibration:
    split = int(np.floor(fit.steps * train_fraction))
    train = _slice(fit, 0, split, "fit")
    validation = _slice(fit, split, fit.steps, "mechanism_select")
    dynamics = fit_link_dynamics(train, decoder="ar1", budget=budget)
    action = build_action_trace(
        validation, dynamics, selector="cyclic",
        initial_matrix=train.prr_receiver_by_transmitter[-1], budget=budget,
    )
    scores: dict[str, float] = {}
    parameters: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for rank in ranks:
        parameters[rank] = _factor_parameters(train, dynamics, rank)
        for noise in noise_multipliers:
            mse, _, _ = _decode_low_rank(
                validation, dynamics, action.selected_columns,
                train.prr_receiver_by_transmitter[-1], *parameters[rank], noise,
            )
            scores[f"rank={rank},noise={noise:g}"] = float(np.mean(mse))
    rank, noise = min(
        ((rank, noise) for rank in ranks for noise in noise_multipliers),
        key=lambda item: (scores[f"rank={item[0]},noise={item[1]:g}"], item),
    )
    final_dynamics = fit_link_dynamics(fit, decoder="ar1", budget=budget)
    basis, specific = _factor_parameters(fit, final_dynamics, rank)
    return LowRankCalibration(final_dynamics, rank, noise, basis, specific, scores)


def build_route_coverage_trace(
    trace: ChirpBoxTrace,
    dynamics: LinkDynamics,
    *,
    initial_matrix: np.ndarray,
    reserved_oldest: int,
    budget: int,
    samples: int,
    seed: int,
) -> ActiveActionTrace:
    if not 0 <= reserved_oldest <= budget or samples < 2 or samples % 2:
        raise ValueError("invalid route-coverage mechanism")
    state = initial_matrix.copy()
    variance = np.zeros_like(state)
    age = np.zeros(NODE_COUNT, dtype=np.int64)
    rows: list[tuple[int, ...]] = []
    for ordinal, truth in enumerate(trace.prr_receiver_by_transmitter):
        prediction = _predict(state, "ar1", dynamics.alpha, dynamics.bias)
        variance = dynamics.alpha * dynamics.alpha * variance + dynamics.process_variance
        age += 1
        chosen = sorted(range(NODE_COUNT), key=lambda node: (-age[node], node))[:reserved_oldest]
        generator = np.random.default_rng(np.random.SeedSequence((seed, ordinal)))
        noise = generator.standard_normal((samples // 2, NODE_COUNT, NODE_COUNT))
        noise = np.concatenate((noise, -noise), axis=0)
        possible = np.clip(prediction[None] + noise * np.sqrt(variance)[None], 0.0, 1.0)
        possible[:, np.arange(NODE_COUNT), np.arange(NODE_COUNT)] = 1.0
        estimates = np.repeat(prediction[None], samples, axis=0)
        if chosen:
            estimates[:, :, chosen] = possible[:, :, chosen]
        current = float(np.mean(_batch_route_regret(possible, estimates)))
        while len(chosen) < budget:
            candidates: list[tuple[float, int, int, float]] = []
            for node in range(NODE_COUNT):
                if node in chosen:
                    continue
                trial = estimates.copy()
                trial[:, :, node] = possible[:, :, node]
                after = float(np.mean(_batch_route_regret(possible, trial)))
                candidates.append((current - after, -node, node, after))
            _, _, node, current = max(candidates)
            chosen.append(node)
            estimates[:, :, node] = possible[:, :, node]
        selected = tuple(sorted(chosen))
        posterior = prediction.copy()
        posterior[:, list(selected)] = truth[:, list(selected)]
        state = posterior
        variance[:, list(selected)] = 0.0
        age[list(selected)] = 0
        rows.append(selected)
    frozen = tuple(rows)
    return ActiveActionTrace(
        selector="route_voi", selected_columns=frozen, action_sha256=_action_hash(frozen),
        budget=budget, selection_decoder="ar1", admission_eligible=True,
        parameters={"reserved_oldest": reserved_oldest, "samples": samples, "seed": seed},
    )


def _analog_rollout(
    trace: ChirpBoxTrace,
    fit: ChirpBoxTrace,
    *,
    initial_matrix: np.ndarray,
    prior_neighbors: int,
    posterior_neighbors: int,
    mode: Literal["combined", "decoder_only_cyclic", "action_only_ar"],
    budget: int,
) -> ReworkSeries:
    mask = _off_diagonal()
    flat = np.flatnonzero(mask.ravel())
    lookup = -np.ones(NODE_COUNT * NODE_COUNT, dtype=np.int64)
    lookup[flat] = np.arange(len(flat))
    library_previous = fit.prr_receiver_by_transmitter[:-1].reshape(fit.steps - 1, -1)[:, flat]
    library_current = fit.prr_receiver_by_transmitter[1:].reshape(fit.steps - 1, -1)[:, flat]
    if not 1 <= posterior_neighbors <= prior_neighbors <= len(library_previous):
        raise ValueError("analog neighborhood exceeds fit support")
    dynamics = fit_link_dynamics(fit, decoder="ar1", budget=budget)
    cyclic = build_action_trace(
        trace, dynamics, selector="cyclic", initial_matrix=initial_matrix, budget=budget,
    )
    state = initial_matrix.copy()
    selections: list[tuple[int, ...]] = []
    mse: list[float] = []
    f1: list[float] = []
    route: list[float] = []
    for ordinal, truth in enumerate(trace.prr_receiver_by_transmitter):
        state_flat = state.ravel()[flat]
        prior_distance = np.mean((library_previous - state_flat[None]) ** 2, axis=1)
        prior_indices = np.argsort(prior_distance, kind="stable")[:prior_neighbors]
        candidates = library_current[prior_indices]
        chosen: list[int] = []
        for slot in range(budget):
            if chosen:
                observed = np.asarray([
                    lookup[receiver * NODE_COUNT + node]
                    for node in chosen for receiver in range(NODE_COUNT) if receiver != node
                ])
                distance = np.mean(
                    (candidates[:, observed] - truth.ravel()[flat][observed][None]) ** 2,
                    axis=1,
                )
                active = np.argsort(distance, kind="stable")[:posterior_neighbors]
            else:
                active = np.arange(len(candidates))
            if mode == "decoder_only_cyclic":
                node = cyclic.selected_columns[ordinal][slot]
            else:
                variance = np.var(candidates[active], axis=0)
                node = max(
                    (float(np.sum(variance[[lookup[r * NODE_COUNT + candidate]
                                                for r in range(NODE_COUNT) if r != candidate]])),
                     -candidate, candidate)
                    for candidate in range(NODE_COUNT) if candidate not in chosen
                )[2]
            chosen.append(node)
        observed = np.asarray([
            lookup[receiver * NODE_COUNT + node]
            for node in chosen for receiver in range(NODE_COUNT) if receiver != node
        ])
        distance = np.mean(
            (candidates[:, observed] - truth.ravel()[flat][observed][None]) ** 2, axis=1,
        )
        active = np.argsort(distance, kind="stable")[:posterior_neighbors]
        if mode == "action_only_ar":
            posterior = _predict(state, "ar1", dynamics.alpha, dynamics.bias)
        else:
            posterior = np.ones((NODE_COUNT, NODE_COUNT), dtype=np.float64)
            posterior.ravel()[flat] = np.clip(np.mean(candidates[active], axis=0), 0.0, 1.0)
        posterior[:, chosen] = truth[:, chosen]
        state = posterior
        selected = tuple(sorted(chosen))
        selections.append(selected)
        mse.append(float(np.mean((truth[mask] - posterior[mask]) ** 2)))
        f1.append(_f1(truth, posterior, 0.5))
        route.append(_fast_route_regret(truth, posterior))
    frozen = tuple(selections)
    return ReworkSeries(
        label=f"sequential_analog_{mode}", action_sha256=_action_hash(frozen),
        mse=np.asarray(mse), connectivity_f1=np.asarray(f1), route_regret=np.asarray(route),
        selected_columns=frozen, admission_eligible=False,
    )


def fit_sequential_analog(
    fit: ChirpBoxTrace,
    *,
    budget: int,
    train_fraction: float,
    prior_candidates: tuple[int, ...],
    posterior_candidates: tuple[int, ...],
) -> SequentialAnalogCalibration:
    split = int(np.floor(fit.steps * train_fraction))
    train = _slice(fit, 0, split, "fit")
    validation = _slice(fit, split, fit.steps, "mechanism_select")
    scores: dict[str, float] = {}
    for prior in prior_candidates:
        for posterior in posterior_candidates:
            if posterior > prior:
                continue
            run = _analog_rollout(
                validation, train, initial_matrix=train.prr_receiver_by_transmitter[-1],
                prior_neighbors=prior, posterior_neighbors=posterior,
                mode="combined", budget=budget,
            )
            scores[f"prior={prior},posterior={posterior}"] = float(np.mean(run.mse))
    prior, posterior = min(
        ((prior, posterior) for prior in prior_candidates for posterior in posterior_candidates
         if posterior <= prior),
        key=lambda item: (scores[f"prior={item[0]},posterior={item[1]}"], item),
    )
    return SequentialAnalogCalibration(prior, posterior, scores)


def _series_from_arrays(
    label: str,
    action: ActiveActionTrace,
    arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    admission_eligible: bool | None = None,
) -> ReworkSeries:
    return ReworkSeries(
        label=label, action_sha256=action.action_sha256, mse=arrays[0],
        connectivity_f1=arrays[1], route_regret=arrays[2],
        selected_columns=action.selected_columns,
        admission_eligible=action.admission_eligible if admission_eligible is None else admission_eligible,
    )


__all__ = [
    "LowRankCalibration", "ReworkSeries", "SequentialAnalogCalibration",
    "build_route_coverage_trace", "fit_low_rank_decoder", "fit_sequential_analog",
]
