"""Local current-information traces with explicit abstract access work.

The fixed active roster is chosen before current samples. Every active node
reads only its own current value; a report becomes visible to the sink only if
the selected access primitive delivers it. Minislots and frame endpoints remain
abstract work units, not radio time or energy.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from types import MappingProxyType
from typing import Mapping

import numpy as np

from autorole.data.indoor_spatial_patterns_active_roles import (
    ActiveRoleModel,
    ActiveRoleSpec,
)
from autorole.data.indoor_spatial_patterns_current_voi import (
    _kalman_update,
    _periodic_active,
)
from autorole.data.indoor_spatial_patterns_low_overhead_access import (
    AccessAccounting,
    bucketed_hash_access,
    threshold_w8_access,
    tiered_threshold_access,
    timer4_single_close_access,
)
from autorole.data.indoor_spatial_patterns_priority_access import (
    PriorityCodec,
    fit_priority_codec,
    select_priority_timer,
)


PRIORITY_FORMULAS = ("gain_norm", "uniform", "sqrt_gain", "standardized")
INFORMATION_CUTS = ("current", "lagged")
ACCESS_MODES = (
    "ideal_order",
    "timer4_grants",
    "timer4_single_close",
    "tiered_threshold_q675",
    "threshold_w8_q50",
    "bucketed_hash_w2",
    "bucketed_hash_w4",
    "bucketed_hash_w8",
)
DECODERS = ("full", "diagonal")
DATA_FRAME_BYTES = 11
GRANT_FRAME_BYTES = 10
WORK_FIELDS = tuple(AccessAccounting.__dataclass_fields__)


@dataclass(frozen=True)
class FittedPriorityFormula:
    name: str
    weights: np.ndarray
    codec: PriorityCodec
    threshold_q50: float
    threshold_q675: float

    def __post_init__(self) -> None:
        if (
            self.name not in PRIORITY_FORMULAS
            or self.weights.ndim != 1
            or len(self.weights) < 2
            or not np.all(np.isfinite(self.weights))
            or np.any(self.weights <= 0)
            or not isinstance(self.codec, PriorityCodec)
            or not math.isfinite(self.threshold_q50)
            or not math.isfinite(self.threshold_q675)
            or not 0 <= self.threshold_q50 <= self.threshold_q675
        ):
            raise ValueError("Indoor fitted priority formula is invalid")
        self.weights.setflags(write=False)


@dataclass(frozen=True)
class InformationAccessTrace:
    formula: str
    information_cut: str
    access_mode: str
    actions: np.ndarray
    active: np.ndarray
    sync_mask: np.ndarray
    q7_saturations: int
    role_replacements: int
    priority_saturations: int
    underfill_bins: int
    access_work: Mapping[str, int]
    trace_sha256: str

    def __post_init__(self) -> None:
        arrays = (self.actions, self.active, self.sync_mask)
        work = dict(self.access_work)
        if (
            self.formula not in PRIORITY_FORMULAS
            or self.information_cut not in INFORMATION_CUTS
            or self.access_mode not in ACCESS_MODES
            or any(array.ndim != 2 or array.dtype != np.bool_ for array in arrays)
            or any(array.shape != self.actions.shape for array in arrays)
            or not np.all(self.actions[0])
            or not np.all(self.active[0])
            or np.any(self.actions[1:] & ~self.active[1:])
            or np.any(self.sync_mask & ~self.active)
            or set(work) != set(WORK_FIELDS)
            or any(isinstance(value, bool) or not isinstance(value, int) or value < 0
                   for value in work.values())
            or min(
                self.q7_saturations,
                self.role_replacements,
                self.priority_saturations,
                self.underfill_bins,
            ) < 0
        ):
            raise ValueError("Indoor information-access trace is invalid")
        expected = _trace_sha(
            self.formula,
            self.information_cut,
            self.access_mode,
            arrays,
            work,
            (
                self.q7_saturations,
                self.role_replacements,
                self.priority_saturations,
                self.underfill_bins,
            ),
        )
        if self.trace_sha256 != expected:
            raise ValueError("Indoor information-access trace digest changed")
        for array in arrays:
            array.setflags(write=False)
        object.__setattr__(self, "access_work", MappingProxyType(work))


@dataclass(frozen=True)
class InformationAccessDecode:
    summary: Mapping[str, object]
    pre_squared_error: np.ndarray
    post_squared_error: np.ndarray

    def __post_init__(self) -> None:
        if (
            self.pre_squared_error.ndim != 2
            or self.post_squared_error.shape != self.pre_squared_error.shape
            or not np.all(np.isfinite(self.pre_squared_error))
            or not np.all(np.isfinite(self.post_squared_error))
        ):
            raise ValueError("Indoor information-access decode is invalid")
        self.pre_squared_error.setflags(write=False)
        self.post_squared_error.setflags(write=False)
        object.__setattr__(self, "summary", MappingProxyType(dict(self.summary)))


def _formula_weights(model: ActiveRoleModel, name: str) -> np.ndarray:
    if name == "gain_norm":
        weights = model.priority_weight
    elif name == "uniform":
        weights = np.ones(model.field.node_count, dtype=np.float64)
    elif name == "sqrt_gain":
        weights = np.sqrt(model.priority_weight)
    elif name == "standardized":
        weights = 1.0 / np.maximum(np.diag(model.field.process_covariance), 1.0e-12)
    else:
        raise ValueError("Indoor priority formula name is invalid")
    return np.asarray(weights, dtype=np.float64)


def fit_priority_formulas(
    fit_values: np.ndarray,
    model: ActiveRoleModel,
) -> dict[str, FittedPriorityFormula]:
    source = np.asarray(fit_values, dtype=np.float64)
    if (
        source.ndim != 2
        or source.shape[0] < 100
        or source.shape[1] != model.field.node_count
        or not np.all(np.isfinite(source))
    ):
        raise ValueError("Indoor priority formula fit input is invalid")
    predicted = model.field.mean + model.field.alpha * (source[:-1] - model.field.mean)
    base = (source[1:] - predicted) ** 2
    fitted: dict[str, FittedPriorityFormula] = {}
    for name in PRIORITY_FORMULAS:
        weights = _formula_weights(model, name)
        scores = base * weights
        fitted[name] = FittedPriorityFormula(
            name,
            weights.copy(),
            fit_priority_codec(scores),
            float(np.quantile(scores, 0.5)),
            float(np.quantile(scores, 0.675)),
        )
    return fitted


def _empty_work() -> dict[str, int]:
    return {name: 0 for name in WORK_FIELDS}


def _add_work(total: dict[str, int], row: Mapping[str, int]) -> None:
    if set(row) != set(WORK_FIELDS):
        raise ValueError("Indoor access work field roster changed")
    for name in WORK_FIELDS:
        total[name] += int(row[name])


def _grant_work(selection, participants: int) -> dict[str, int]:
    count = len(selection.chosen)
    peer_rx = count * participants - count * (count + 1) // 2
    work = _empty_work()
    work.update(
        elapsed_minislots=selection.elapsed_minislots,
        sensor_listener_node_minislots=selection.listening_node_minislots,
        gateway_listener_minislots=selection.elapsed_minislots,
        empty_minislots=selection.elapsed_minislots - count,
        data_tx_frames=count,
        data_tx_bytes=count * DATA_FRAME_BYTES,
        delivered_frames=count,
        gateway_data_rx_frames=count,
        gateway_data_rx_bytes=count * DATA_FRAME_BYTES,
        peer_data_rx_frames=peer_rx,
        peer_data_rx_bytes=peer_rx * DATA_FRAME_BYTES,
        control_tx_frames=count,
        control_tx_bytes=count * GRANT_FRAME_BYTES,
        control_rx_frames=selection.grant_receptions,
        control_rx_bytes=selection.grant_receptions * GRANT_FRAME_BYTES,
    )
    return work


def _trace_sha(
    formula: str,
    information_cut: str,
    access_mode: str,
    arrays: tuple[np.ndarray, ...],
    work: Mapping[str, int],
    counters: tuple[int, ...],
) -> str:
    digest = hashlib.sha256(
        f"{formula}\0{information_cut}\0{access_mode}".encode("ascii")
    )
    for array in arrays:
        digest.update(np.packbits(array, axis=None).tobytes())
    digest.update(json.dumps(dict(work), sort_keys=True).encode("ascii"))
    for value in counters:
        digest.update(int(value).to_bytes(8, "big"))
    return digest.hexdigest()


def build_information_access_trace(
    actor_values: np.ndarray,
    model: ActiveRoleModel,
    spec: ActiveRoleSpec,
    priority: FittedPriorityFormula,
    *,
    information_cut: str,
    access_mode: str,
    semantic_prefix: tuple[str, ...],
) -> InformationAccessTrace:
    source = np.asanyarray(actor_values)
    if (
        source.ndim != 2
        or source.shape[0] < 3
        or source.shape[1] != spec.node_count
        or model.field.node_count != spec.node_count
        or len(priority.weights) != spec.node_count
        or information_cut not in INFORMATION_CUTS
        or access_mode not in ACCESS_MODES
        or not semantic_prefix
        or any(not isinstance(part, str) or not part for part in semantic_prefix)
        or not np.all(np.isfinite(source[0]))
    ):
        raise ValueError("Indoor information-access actor input is invalid")
    actions = np.zeros(source.shape, dtype=np.bool_)
    active_mask = np.zeros(source.shape, dtype=np.bool_)
    sync_mask = np.zeros(source.shape, dtype=np.bool_)
    actions[0] = True
    active_mask[0] = True
    state = np.asarray(source[0], dtype=np.float64).copy()
    local = state.copy()
    covariance = model.field.initial_covariance.copy()
    lagged = np.zeros(spec.node_count, dtype=np.float64)
    work = _empty_work()
    prior_active: np.ndarray | None = None
    q7_saturations = replacements = priority_saturations = underfill_bins = 0

    for step in range(1, len(source)):
        state = model.field.predict_mean(state)
        covariance = model.field.predict_covariance(covariance, diagonal=False)
        local = model.field.predict_mean(local)
        if (step - 1) % spec.epoch_steps == 0:
            active = _periodic_active((step - 1) // spec.epoch_steps, spec)
            if prior_active is not None:
                replacements += len(set(prior_active) ^ set(active)) // 2
            prior_active = active.copy()
            lagged[active] = 0.0
            sync_mask[step, active] = True
            raw = (state[active] - model.field.mean[active]) / model.q7_scale[active]
            q7_saturations += int(np.sum(np.abs(raw) > 127.0))
            local[active] = model.field.mean[active] + (
                np.clip(np.rint(raw), -127, 127) * model.q7_scale[active]
            )
        active_mask[step, active] = True
        current = np.asarray(source[step, active], dtype=np.float64)
        if not np.all(np.isfinite(current)):
            raise ValueError("active node exposed a nonfinite current value")
        current_scores = (current - local[active]) ** 2 * priority.weights[active]
        scores = current_scores if information_cut == "current" else lagged[active]
        count = spec.reports_at(step)
        access = None
        if access_mode == "ideal_order":
            chosen = active[np.lexsort((active, -scores))[:count]]
        elif access_mode == "timer4_grants":
            selection = select_priority_timer(
                active, scores, count, priority.codec, bits=4,
                node_count=spec.node_count,
            )
            chosen = selection.chosen
            priority_saturations += selection.saturated_nodes
            _add_work(work, _grant_work(selection, len(active)))
        else:
            key = (*semantic_prefix, step)
            if access_mode == "timer4_single_close":
                access = timer4_single_close_access(
                    active, scores, count, priority.codec, semantic_key=key
                )
            elif access_mode == "tiered_threshold_q675":
                access = tiered_threshold_access(
                    active, scores, count, priority.threshold_q675,
                    semantic_key=key,
                )
            elif access_mode == "threshold_w8_q50":
                access = threshold_w8_access(
                    active, scores, count, priority.threshold_q50,
                    semantic_key=key,
                )
            else:
                width = int(access_mode.rsplit("w", 1)[1])
                access = bucketed_hash_access(
                    active, scores, count, priority.codec, width,
                    semantic_key=key,
                )
                priority_saturations += int(np.sum(scores > priority.codec.upper_scale))
            chosen = access.delivered_nodes
            underfill_bins += access.accounting.underfill > 0
            _add_work(work, access.accounting.__dict__)
        actions[step, chosen] = True
        if len(chosen):
            state, covariance = _kalman_update(
                state, covariance, chosen, source[step, chosen], model.field
            )
            local[chosen] = source[step, chosen]
        lagged[active] = current_scores

    counters = (q7_saturations, replacements, priority_saturations, underfill_bins)
    arrays = (actions, active_mask, sync_mask)
    return InformationAccessTrace(
        priority.name,
        information_cut,
        access_mode,
        actions,
        active_mask,
        sync_mask,
        *counters,
        work,
        _trace_sha(priority.name, information_cut, access_mode, arrays, work, counters),
    )


def _blocks(squared: np.ndarray, block_steps: int) -> list[dict[str, float | int]]:
    return [
        {
            "sse": float(squared[start : start + block_steps].sum()),
            "n": int(squared[start : start + block_steps].size),
        }
        for start in range(0, len(squared), block_steps)
    ]


def decode_information_access_trace(
    truth: np.ndarray,
    model: ActiveRoleModel,
    spec: ActiveRoleSpec,
    trace: InformationAccessTrace,
    *,
    decoder: str,
    block_steps: int,
) -> InformationAccessDecode:
    source = np.asarray(truth, dtype=np.float64)
    if (
        source.shape != trace.actions.shape
        or decoder not in DECODERS
        or block_steps < 1
        or not np.all(np.isfinite(source))
        or np.any(trace.active[1:].sum(axis=1) != spec.active_count)
    ):
        raise ValueError("Indoor information-access decode input is invalid")
    diagonal = decoder == "diagonal"
    state = source[0].copy()
    covariance = model.field.initial_covariance.copy()
    if diagonal:
        covariance = np.diag(np.diag(covariance))
    pre = np.empty((len(source) - 1, spec.node_count), dtype=np.float64)
    post = np.empty_like(pre)
    for step in range(1, len(source)):
        state = model.field.predict_mean(state)
        covariance = model.field.predict_covariance(covariance, diagonal=diagonal)
        pre[step - 1] = (state - source[step]) ** 2
        nodes = np.flatnonzero(trace.actions[step])
        if len(nodes):
            state, covariance = _kalman_update(
                state, covariance, nodes, source[step, nodes], model.field
            )
        post[step - 1] = (state - source[step]) ** 2
    summary: dict[str, object] = {
        "formula": trace.formula,
        "information_cut": trace.information_cut,
        "access_mode": trace.access_mode,
        "trace_sha256": trace.trace_sha256,
        "decoder": decoder,
        "post_sse": float(post.sum()),
        "post_n": int(post.size),
        "post_mse": float(post.mean()),
        "post_rmse": float(math.sqrt(post.mean())),
        "pre_sse": float(pre.sum()),
        "pre_n": int(pre.size),
        "pre_mse": float(pre.mean()),
        "pre_rmse": float(math.sqrt(pre.mean())),
        "reports": int(trace.actions[1:].sum()),
        "requested_report_opportunities": int(
            sum(spec.reports_at(step) for step in range(1, len(source)))
        ),
        "minimum_sensing_node_bins": int(trace.active[1:].sum()),
        "priority_evaluations": int(trace.active[1:].sum()),
        "q7_sync_values": int(trace.sync_mask.sum()),
        "q7_saturations": trace.q7_saturations,
        "role_replacements": trace.role_replacements,
        "priority_saturations": trace.priority_saturations,
        "underfill_bins": trace.underfill_bins,
        "access_work": dict(trace.access_work),
        "post_node_sse": post.sum(axis=0).tolist(),
        "pre_node_sse": pre.sum(axis=0).tolist(),
        "post_blocks": _blocks(post, block_steps),
        "pre_blocks": _blocks(pre, block_steps),
    }
    return InformationAccessDecode(summary, pre, post)


__all__ = [
    "ACCESS_MODES",
    "DECODERS",
    "FittedPriorityFormula",
    "INFORMATION_CUTS",
    "InformationAccessDecode",
    "InformationAccessTrace",
    "PRIORITY_FORMULAS",
    "WORK_FIELDS",
    "build_information_access_trace",
    "decode_information_access_trace",
    "fit_priority_formulas",
]
