"""Paid K4 common-mode sensor-fault signals and causal schedules."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
from typing import Any, Mapping, Sequence

import numpy as np

from autorole.data.battledim import BattLeDIMData
from autorole.data.battledim_common_mode_config import MECHANISMS
from autorole.data.battledim_joint_fault_metrics import FaultCase, SignalTrace
from autorole.data.battledim_joint_fault_signal import (
    FaultModels,
    _target_score_rows,
    fit_fault_models,
)


@dataclass(frozen=True)
class CommonModeModels:
    spatial: FaultModels
    common_intercept: np.ndarray
    common_slope: np.ndarray
    confirmation_trigger: float
    model_sha256: str


@dataclass(frozen=True)
class ScheduledTrace:
    trace: SignalTrace
    target_switches: int
    mean_target_dwell_steps: float
    maximum_target_dwell_steps: int
    maximum_target_age_steps: int
    minimum_target_samples: int
    maximum_target_samples: int


def _spatial_fit_config(config: Mapping[str, Any]) -> dict[str, Any]:
    base = config["development"]["base_spatial_fit"]
    return {
        "split": {
            "clean_model_fit_start_step": int(base["start_step"]),
            "clean_model_fit_stop_step": int(base["stop_step"]),
        },
        "fault_tapes": {
            "season_steps": int(config["fault_tapes"]["season_steps"]),
            "minimum_scale_m": float(config["fault_tapes"]["minimum_scale_m"]),
        },
        "mechanisms": {
            "hydraulic_neighbors_per_target": int(
                config["mechanisms"]["hydraulic_neighbors_per_target"]
            )
        },
    }


def score_matrices(
    pressure: np.ndarray,
    spatial: FaultModels,
    *,
    start: int,
    stop: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return target residual and paid-peer common residual for each node-step."""

    values = np.asarray(pressure, dtype=np.float64)
    rows = np.arange(start, stop, dtype=np.int64)
    nodes = values.shape[1]
    target_scores = np.empty((len(rows), nodes), dtype=np.float64)
    peer_common = np.empty_like(target_scores)
    for target in range(nodes):
        peers = spatial.hydraulic_peers[target]
        target_scores[:, target] = _target_score_rows(
            values, rows, target, peers, spatial
        )
        peer_scores = []
        for peer in peers:
            other_paid_peers = peers[peers != peer]
            if len(other_paid_peers) != len(peers) - 1:
                raise ValueError("BattLeDIM common-mode paid peer roster changed")
            peer_scores.append(
                _target_score_rows(
                    values,
                    rows,
                    int(peer),
                    other_paid_peers,
                    spatial,
                )
            )
        peer_common[:, target] = np.median(np.stack(peer_scores, axis=1), axis=1)
    if not np.all(np.isfinite(target_scores)) or not np.all(np.isfinite(peer_common)):
        raise ValueError("BattLeDIM common-mode residuals are non-finite")
    return target_scores, peer_common


def adjusted_scores(
    target_scores: np.ndarray,
    peer_common: np.ndarray,
    models: CommonModeModels,
) -> np.ndarray:
    values = np.maximum(
        0.0,
        np.asarray(target_scores, dtype=np.float64)
        - models.common_intercept[None, :]
        - models.common_slope[None, :] * np.asarray(peer_common, dtype=np.float64),
    )
    if not np.all(np.isfinite(values)):
        raise ValueError("BattLeDIM common-mode adjusted score is non-finite")
    return values


def _model_digest(models: FaultModels, intercept: np.ndarray, slope: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(b"autorole.battledim-common-mode-model.v1")
    digest.update(np.asarray([models.season_steps], dtype="<i8").tobytes())
    for array in (
        models.local_center,
        models.local_scale,
        models.pairwise_center,
        models.pairwise_scale,
        models.pairwise_intercept,
        models.pairwise_slope,
        models.hydraulic_peers,
        intercept,
        slope,
    ):
        canonical = np.ascontiguousarray(array)
        digest.update(str(canonical.dtype).encode())
        digest.update(np.asarray(canonical.shape, dtype="<i8").tobytes())
        digest.update(canonical.tobytes())
    return digest.hexdigest()


def fit_common_mode_models(
    development: BattLeDIMData,
    config: Mapping[str, Any],
) -> CommonModeModels:
    """Fit only on uncorrupted, fully consumed 2018 source values."""

    spatial = fit_fault_models(development, _spatial_fit_config(config))
    pressure = np.asarray(development.sensors.x[:, :, 0], dtype=np.float64)
    common_fit = config["development"]["common_mode_fit"]
    start, stop = int(common_fit["start_step"]), int(common_fit["stop_step"])
    target, common = score_matrices(pressure, spatial, start=start, stop=stop)
    nodes = pressure.shape[1]
    intercept = np.empty(nodes, dtype=np.float64)
    slope = np.empty(nodes, dtype=np.float64)
    for node in range(nodes):
        design = np.column_stack([np.ones(len(common)), common[:, node]])
        coefficients = np.linalg.lstsq(design, target[:, node], rcond=None)[0]
        intercept[node], slope[node] = coefficients
    provisional = CommonModeModels(spatial, intercept, slope, 0.0, "")
    corrected = adjusted_scores(target, common, provisional)
    trigger = float(
        np.quantile(
            corrected,
            float(config["mechanisms"]["sparse_confirmation"]["trigger_healthy_quantile"]),
            method="higher",
        )
    )
    digest = _model_digest(spatial, intercept, slope)
    for array in (intercept, slope):
        array.setflags(write=False)
    return CommonModeModels(spatial, intercept, slope, trigger, digest)


def _summary(
    trace: SignalTrace,
    targets: Sequence[int],
    maximum_age: int,
) -> ScheduledTrace:
    selected = np.asarray(targets, dtype=np.int64)
    if not len(selected):
        return ScheduledTrace(trace, 0, 0.0, 0, maximum_age, 0, 0)
    changes = np.flatnonzero(np.r_[True, selected[1:] != selected[:-1], True])
    dwell = np.diff(changes)
    counts = np.bincount(selected, minlength=trace.scores.shape[1])
    return ScheduledTrace(
        trace,
        int(np.sum(selected[1:] != selected[:-1])),
        float(np.mean(dwell)),
        int(np.max(dwell)),
        int(maximum_age),
        int(np.min(counts)),
        int(np.max(counts)),
    )


def mechanism_trace(
    case: FaultCase,
    models: CommonModeModels,
    mechanism: str,
    target_scores: np.ndarray,
    peer_common: np.ndarray,
    config: Mapping[str, Any],
) -> ScheduledTrace:
    if mechanism not in MECHANISMS:
        raise ValueError(f"unsupported BattLeDIM common-mode mechanism: {mechanism}")
    labels = case.labels
    steps, nodes = labels.shape
    if target_scores.shape != labels.shape or peer_common.shape != labels.shape:
        raise ValueError("BattLeDIM common-mode score shape changed")
    if mechanism == "exact_current_fault_label":
        return _summary(
            SignalTrace(labels.astype(np.float64), np.ones_like(labels), 0, 0),
            (),
            0,
        )
    corrected = adjusted_scores(target_scores, peer_common, models)
    if mechanism == "all_node_common_ols_ewma_current":
        weight = float(config["mechanisms"]["ewma_current_weight"])
        state = np.zeros(nodes, dtype=np.float64)
        scores = np.empty_like(corrected)
        for step in range(steps):
            state = weight * corrected[step] + (1.0 - weight) * state
            scores[step] = state
        return _summary(
            SignalTrace(scores, np.ones_like(labels), steps * nodes, steps * nodes * 3),
            (),
            0,
        )
    use_common = mechanism.startswith("common_ols")
    use_ewma = "ewma" in mechanism
    values = corrected if use_common else target_scores
    scores = np.zeros_like(values)
    observed = np.zeros_like(labels)
    state = np.zeros(nodes, dtype=np.float64)
    ages = np.full(nodes, nodes, dtype=np.int64)
    targets: list[int] = []
    pending: deque[int] = deque()
    pending_set: set[int] = set()
    base_target = 0
    exploit_run = 0
    maximum_age = 0
    mechanism_config = config["mechanisms"]
    confirm = mechanism_config["sparse_confirmation"]
    belief = mechanism_config["age_belief"]
    for step in range(steps):
        ages += 1
        if (
            mechanism == "common_ols_ewma_sparse_confirm"
            and pending
            and step % int(confirm["one_slot_every_steps"])
            == int(confirm["one_slot_every_steps"]) - 1
        ):
            target = pending.popleft()
            pending_set.remove(target)
        elif mechanism == "common_ols_ewma_age_belief":
            overdue = np.flatnonzero(
                ages >= int(belief["forced_exploration_max_age_steps"])
            )
            elevated = np.flatnonzero(state >= models.confirmation_trigger)
            if len(overdue):
                target = int(overdue[np.argmax(ages[overdue])])
                exploit_run = 0
            elif len(elevated) and exploit_run < int(
                belief["maximum_consecutive_exploit_steps"]
            ) - 1:
                target = int(elevated[np.argmax(state[elevated])])
                exploit_run += 1
            else:
                target = int(np.argmax(ages))
                exploit_run = 0
        else:
            target = base_target % nodes
            base_target += 1
        maximum_age = max(maximum_age, int(np.max(ages)))
        score = float(values[step, target])
        ages[target] = 0
        observed[step, target] = True
        if use_ewma:
            weight = float(mechanism_config["ewma_current_weight"])
            state[target] = weight * score + (1.0 - weight) * state[target]
        else:
            state[target] = score
        if (
            mechanism == "common_ols_ewma_sparse_confirm"
            and score >= models.confirmation_trigger
            and target not in pending_set
        ):
            pending.append(target)
            pending_set.add(target)
        scores[step] = state
        targets.append(target)
    trace = SignalTrace(scores, observed, steps * 4, steps * 3)
    return _summary(trace, targets, maximum_age)


__all__ = [
    "CommonModeModels",
    "ScheduledTrace",
    "adjusted_scores",
    "fit_common_mode_models",
    "mechanism_trace",
    "score_matrices",
]
