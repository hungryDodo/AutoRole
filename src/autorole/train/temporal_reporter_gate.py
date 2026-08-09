"""Validation-only upper bound for causal-view reporter scheduling."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from autorole.data.types import SensorGraphData
from autorole.sim.data_replay import build_replay_segments
from autorole.train.temporal_reporter_model import (
    fit_local_ridge,
    fit_shared_masked_ridge,
    lag_values,
    macro_rmse,
    model_components,
    selected_prediction,
)


PHASES = ("normal", "onset", "interior", "recovery")
PASS_ACTION = "allow_one_local_observation_selector_feasibility_gate"
FAIL_ACTION = "stop_without_lag_k_window_ridge_phase_or_threshold_tuning"


@dataclass(frozen=True)
class TemporalReporterGateConfig:
    label_name: str = "event"
    expected_label_provenance: str = (
        "uci_dataset_791_published_company_failure_report_intervals"
    )
    local_lag: int = 1
    reporter_lags: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8)
    reporter_count: int = 2
    fit_segment_count: int = 27
    fit_windows: int = 64
    rank_windows: int = 32
    validation_windows_per_phase: int = 16
    selection_window_steps: int = 32
    ridge: float = 1e-3
    gap_factor: float = 1.5
    static_relative_gain_min: float = 0.05
    oracle_relative_gain_min: float = 0.10
    oracle_phase_relative_gain_min: float = 0.05
    oracle_phase_wins_min: int = 3
    schedule_change_fraction_min: float = 0.20
    oracle_distinct_subsets_min: int = 3

    def validate(self, channels: int) -> None:
        integers = (
            self.local_lag,
            self.reporter_count,
            self.fit_segment_count,
            self.fit_windows,
            self.rank_windows,
            self.validation_windows_per_phase,
            self.selection_window_steps,
            self.oracle_phase_wins_min,
            self.oracle_distinct_subsets_min,
        )
        if channels <= 0 or min(integers) <= 0:
            raise ValueError("temporal reporter integer budgets must be positive")
        if len(self.reporter_lags) < 2:
            raise ValueError("temporal reporter gate requires at least two reporter lags")
        if len(set(self.reporter_lags)) != len(self.reporter_lags):
            raise ValueError("temporal reporter lags must be unique")
        if any(lag <= self.local_lag for lag in self.reporter_lags):
            raise ValueError("reporter lags must be strictly later than the local lag")
        if self.reporter_count > len(self.reporter_lags):
            raise ValueError("reporter budget exceeds available reporter capacity")
        if self.ridge < 0 or not np.isfinite(self.ridge):
            raise ValueError("temporal reporter ridge must be finite and non-negative")
        rates = (
            self.static_relative_gain_min,
            self.oracle_relative_gain_min,
            self.oracle_phase_relative_gain_min,
            self.schedule_change_fraction_min,
        )
        if any(not np.isfinite(value) or not 0 <= value <= 1 for value in rates):
            raise ValueError("temporal reporter thresholds must be in [0, 1]")
        if self.oracle_phase_wins_min > len(PHASES):
            raise ValueError("invalid temporal reporter phase-win threshold")
        candidate_count = len(tuple(combinations(self.reporter_lags, self.reporter_count)))
        if self.oracle_distinct_subsets_min > candidate_count:
            raise ValueError("distinct-subset threshold exceeds candidate count")


def _event(data: SensorGraphData, cfg: TemporalReporterGateConfig) -> np.ndarray:
    if cfg.label_name not in data.labels:
        raise ValueError(f"temporal reporter label {cfg.label_name!r} is absent")
    raw = np.asarray(data.labels[cfg.label_name])
    if raw.ndim == 2 and raw.shape == data.x.shape[:2]:
        raw = raw[:, 0]
    if raw.ndim != 1 or len(raw) != len(data.x):
        raise ValueError("temporal reporter label must have shape [time] or [time,1]")
    return raw


def _segment_lookup(data: SensorGraphData, cfg: TemporalReporterGateConfig) -> list[tuple[int, int]]:
    return [
        (segment.indices[0], segment.indices[-1] + 1)
        for segment in build_replay_segments(
            data, split="val", gap_factor=cfg.gap_factor
        )
    ]


def _eligible(
    start: int,
    cfg: TemporalReporterGateConfig,
    segments: list[tuple[int, int]],
) -> bool:
    maximum_lag = max((cfg.local_lag, *cfg.reporter_lags))
    stop = start + cfg.selection_window_steps
    return any(left + maximum_lag <= start and stop <= right for left, right in segments)


def _greedy_forward(
    start: int,
    stop_limit: int,
    count: int,
    cfg: TemporalReporterGateConfig,
    segments: list[tuple[int, int]],
    validation_indices: np.ndarray,
    validation_event: np.ndarray,
    required_event: bool,
) -> list[tuple[int, int]]:
    output = []
    cursor = start
    width = cfg.selection_window_steps
    while cursor + width <= stop_limit and len(output) < count:
        window = _indexed_slice(
            validation_indices, validation_event, cursor, cursor + width
        )
        if _eligible(cursor, cfg, segments) and bool(np.all(window == required_event)):
            output.append((cursor, cursor + width))
            cursor += width
        else:
            cursor += 1
    if len(output) != count:
        raise ValueError("event phase has too few reset-safe temporal reporter windows")
    return output


def _indexed_slice(
    indices: np.ndarray, values: np.ndarray, start: int, stop: int
) -> np.ndarray:
    requested = np.arange(start, stop, dtype=np.int64)
    offsets = np.searchsorted(indices, requested)
    if np.any(offsets >= len(indices)) or np.any(indices[offsets] != requested):
        raise ValueError("temporal reporter phase escaped validation indices")
    return values[offsets]


def _phase_windows(
    data: SensorGraphData,
    cfg: TemporalReporterGateConfig,
) -> dict[str, list[tuple[int, int]]]:
    assert data.split is not None
    event = _event(data, cfg)
    train = np.asarray(data.split.train, dtype=np.int64)
    val = np.asarray(data.split.val, dtype=np.int64)
    train_event = np.asarray(event[train])
    val_event = np.asarray(event[val])
    allowed_event = np.concatenate((train_event, val_event))
    if not np.isfinite(allowed_event).all() or not np.isin(allowed_event, (0, 1)).all():
        raise ValueError("temporal reporter train/validation label must be finite binary 0/1")
    train_event = train_event.astype(bool, copy=False)
    val_event = val_event.astype(bool, copy=False)
    if np.any(train_event):
        raise ValueError("temporal reporter gate requires event-free train data")
    transitions_on = np.flatnonzero(val_event & ~np.r_[False, val_event[:-1]])
    transitions_off = np.flatnonzero(~val_event & np.r_[False, val_event[:-1]])
    if len(transitions_on) != 1 or len(transitions_off) != 1:
        raise ValueError("temporal reporter gate requires exactly one validation event")
    onset = int(val[transitions_on[0]])
    recovery = int(val[transitions_off[0]])
    if recovery <= onset:
        raise ValueError("temporal reporter event recovery precedes onset")
    segments = _segment_lookup(data, cfg)
    width = cfg.selection_window_steps
    count = cfg.validation_windows_per_phase
    normal = [
        (onset - width * offset, onset - width * (offset - 1))
        for offset in range(count, 0, -1)
    ]

    def event_slice(start: int, stop: int) -> np.ndarray:
        return _indexed_slice(val, val_event, start, stop)

    if any(
        not _eligible(start, cfg, segments) or np.any(event_slice(start, stop))
        for start, stop in normal
    ):
        raise ValueError("normal phase lacks reset-safe pre-onset windows")
    onset_windows = _greedy_forward(
        onset, recovery, count, cfg, segments, val, val_event, True
    )
    recovery_windows = _greedy_forward(
        recovery, int(val[-1]) + 1, count, cfg, segments, val, val_event, False
    )
    used = {*onset_windows, *recovery_windows}
    midpoint = (onset + recovery) / 2.0
    candidates = [
        (start, start + width)
        for start in range(onset, recovery - width + 1)
        if _eligible(start, cfg, segments)
        and bool(np.all(event_slice(start, start + width)))
        and (start, start + width) not in used
    ]
    candidates.sort(key=lambda row: (abs((row[0] + row[1]) / 2 - midpoint), row))
    interior = []
    for candidate in candidates:
        if all(candidate[1] <= left or right <= candidate[0] for left, right in interior):
            interior.append(candidate)
            if len(interior) == count:
                break
    if len(interior) != count:
        raise ValueError("event interior has too few reset-safe non-overlapping windows")
    interior.sort()
    phases = {
        "normal": normal,
        "onset": onset_windows,
        "interior": interior,
        "recovery": recovery_windows,
    }
    flattened = [row for phase in PHASES for row in phases[phase]]
    for index, left in enumerate(flattened):
        if any(not (left[1] <= right[0] or right[1] <= left[0]) for right in flattened[index + 1 :]):
            raise ValueError("temporal reporter validation phases overlap")
    return phases


def _windows_from_segments(
    segments: list[tuple[int, int]],
    cfg: TemporalReporterGateConfig,
    count: int,
) -> list[tuple[int, int]]:
    maximum_lag = max((cfg.local_lag, *cfg.reporter_lags))
    candidates = []
    for start, stop in segments:
        cursor = start + maximum_lag
        while cursor + cfg.selection_window_steps <= stop:
            candidates.append((cursor, cursor + cfg.selection_window_steps))
            cursor += cfg.selection_window_steps
    if len(candidates) < count:
        raise ValueError("train partition has too few reset-safe reporter windows")
    offsets = (np.arange(count, dtype=np.int64) * len(candidates)) // count
    return [candidates[int(offset)] for offset in offsets]


def _training_windows(
    data: SensorGraphData, cfg: TemporalReporterGateConfig
) -> dict[str, list[tuple[int, int]]]:
    segments = [
        (segment.indices[0], segment.indices[-1] + 1)
        for segment in build_replay_segments(
            data, split="train", gap_factor=cfg.gap_factor
        )
    ]
    if len(segments) <= cfg.fit_segment_count:
        raise ValueError("train split has too few segments for disjoint fit/rank partitions")
    return {
        "fit": _windows_from_segments(segments[: cfg.fit_segment_count], cfg, cfg.fit_windows),
        "rank": _windows_from_segments(segments[cfg.fit_segment_count :], cfg, cfg.rank_windows),
    }


def _window_indices(windows: list[tuple[int, int]]) -> np.ndarray:
    return np.concatenate(
        [np.arange(start, stop, dtype=np.int64) for start, stop in windows]
    )


def describe_temporal_reporter_gate(
    data: SensorGraphData, cfg: TemporalReporterGateConfig
) -> dict:
    if data.split is None or data.x.ndim != 3 or data.mask.shape != data.x.shape:
        raise ValueError("temporal reporter gate requires split [time,node,channel] data")
    if data.x.shape[1] != 1:
        raise ValueError("temporal reporter gate requires one physical source node")
    if data.metadata.get("label_provenance") != cfg.expected_label_provenance:
        raise ValueError("temporal reporter label provenance differs")
    cfg.validate(data.x.shape[2])
    phases = _phase_windows(data, cfg)
    training = _training_windows(data, cfg)
    return {
        "source_shape": list(data.x.shape),
        "channels": list(data.channel_names),
        "local_lag": cfg.local_lag,
        "reporter_lags": list(cfg.reporter_lags),
        "reporter_count": cfg.reporter_count,
        "maximum_lag": max((cfg.local_lag, *cfg.reporter_lags)),
        "training_windows": {
            name: [list(row) for row in training[name]] for name in ("fit", "rank")
        },
        "fit_target_count": int(cfg.fit_windows * cfg.selection_window_steps),
        "rank_target_count": int(cfg.rank_windows * cfg.selection_window_steps),
        "validation_phase_windows": {
            name: [list(row) for row in phases[name]] for name in PHASES
        },
        "test_consulted": False,
        "task_contract": "independent_one_step_current_value_masking_not_burst_recovery",
        "claim_scope": "target_aware_shared_model_reporter_upper_bound_not_deployable",
    }


def _gain(reference: float, candidate: float) -> float:
    return float((reference - candidate) / max(abs(reference), 1e-12))


def run_temporal_reporter_gate(data: SensorGraphData, cfg: TemporalReporterGateConfig) -> dict:
    """Compare one train-static reporter subset with a target-aware window oracle."""

    description = describe_temporal_reporter_gate(data, cfg)
    fit = _window_indices(
        [tuple(row) for row in description["training_windows"]["fit"]]
    )
    rank = _window_indices(
        [tuple(row) for row in description["training_windows"]["rank"]]
    )
    candidates = tuple(combinations(range(len(cfg.reporter_lags)), cfg.reporter_count))
    shared_weights = fit_shared_masked_ridge(
        data,
        fit,
        local_lag=cfg.local_lag,
        reporter_lags=cfg.reporter_lags,
        reporter_count=cfg.reporter_count,
        ridge=cfg.ridge,
    )
    local_weights = fit_local_ridge(
        data, fit, local_lag=cfg.local_lag, ridge=cfg.ridge
    )
    train_target = np.asarray(data.x[rank, 0], dtype=np.float64)
    train_valid = np.asarray(data.mask[rank, 0] > 0)
    train_base, train_components = model_components(
        data,
        rank,
        local_lag=cfg.local_lag,
        reporter_lags=cfg.reporter_lags,
        weights=shared_weights,
    )
    ranking = tuple(
        candidate
        for _, candidate in sorted(
            (
                macro_rmse(
                    train_target,
                    train_valid,
                    selected_prediction(train_base, train_components, candidate),
                )["rmse"],
                candidate,
            )
            for candidate in candidates
        )
    )
    static = ranking[0]
    windows = [
        (phase, start, stop)
        for phase in PHASES
        for start, stop in description["validation_phase_windows"][phase]
    ]
    indices = np.concatenate([np.arange(start, stop, dtype=np.int64) for _, start, stop in windows])
    target = np.asarray(data.x[indices, 0], dtype=np.float64)
    valid = np.asarray(data.mask[indices, 0] > 0)
    base, components = model_components(
        data,
        indices,
        local_lag=cfg.local_lag,
        reporter_lags=cfg.reporter_lags,
        weights=shared_weights,
    )
    local_design = np.concatenate(
        (np.ones((len(indices), 1)), lag_values(data, indices, cfg.local_lag)),
        axis=1,
    )
    local_prediction = local_design @ local_weights
    candidate_predictions = {
        candidate: selected_prediction(base, components, candidate)
        for candidate in candidates
    }
    static_prediction = candidate_predictions[static]
    oracle_prediction = np.empty_like(target)
    rows = []
    offset = 0
    for phase, start, stop in windows:
        width = stop - start
        selected = slice(offset, offset + width)
        oracle = min(
            candidates,
            key=lambda candidate: (
                macro_rmse(
                    target[selected],
                    valid[selected],
                    candidate_predictions[candidate][selected],
                )["rmse"],
                candidate,
            ),
        )
        oracle_prediction[selected] = candidate_predictions[oracle][selected]
        rows.append(
            {
                "phase": phase,
                "source_start": start,
                "source_stop": stop,
                "train_static_reporters": [cfg.reporter_lags[index] for index in static],
                "target_oracle_reporters": [cfg.reporter_lags[index] for index in oracle],
            }
        )
        offset += width
    arms = {
        "local_lag_only": macro_rmse(target, valid, local_prediction),
        "train_static": macro_rmse(target, valid, static_prediction),
        "target_aware_oracle": macro_rmse(target, valid, oracle_prediction),
    }
    phase_rows = []
    for phase in PHASES:
        selected_windows = [index for index, row in enumerate(rows) if row["phase"] == phase]
        element_indices = np.concatenate(
            [
                np.arange(
                    index * cfg.selection_window_steps,
                    (index + 1) * cfg.selection_window_steps,
                )
                for index in selected_windows
            ]
        )
        static_metric = macro_rmse(
            target[element_indices], valid[element_indices], static_prediction[element_indices]
        )
        oracle_metric = macro_rmse(
            target[element_indices], valid[element_indices], oracle_prediction[element_indices]
        )
        phase_rows.append(
            {
                "phase": phase,
                "train_static_rmse": static_metric["rmse"],
                "target_aware_oracle_rmse": oracle_metric["rmse"],
                "oracle_relative_gain": _gain(static_metric["rmse"], oracle_metric["rmse"]),
            }
        )
    comparisons = 0
    changes = 0
    for left, right in zip(rows, rows[1:]):
        if left["phase"] == right["phase"] and left["source_stop"] == right["source_start"]:
            comparisons += 1
            changes += left["target_oracle_reporters"] != right["target_oracle_reporters"]
    distinct = len({tuple(row["target_oracle_reporters"]) for row in rows})
    schedule_fraction = float(changes / max(comparisons, 1))
    static_gain = _gain(arms["local_lag_only"]["rmse"], arms["train_static"]["rmse"])
    oracle_gain = _gain(arms["train_static"]["rmse"], arms["target_aware_oracle"]["rmse"])
    phase_wins = sum(row["oracle_relative_gain"] >= cfg.oracle_phase_relative_gain_min for row in phase_rows)
    passed = (
        static_gain >= cfg.static_relative_gain_min
        and oracle_gain >= cfg.oracle_relative_gain_min
        and phase_wins >= cfg.oracle_phase_wins_min
        and schedule_fraction >= cfg.schedule_change_fraction_min
        and distinct >= cfg.oracle_distinct_subsets_min
    )
    return {
        "schema": "autorole.temporal-reporter-gate-result.v1",
        **description,
        "candidate_count": len(candidates),
        "shared_masked_model": True,
        "subset_conditioned_heads": False,
        "train_static_ranking": [[cfg.reporter_lags[index] for index in row] for row in ranking],
        "arms": arms,
        "static_relative_gain": static_gain,
        "oracle_relative_gain": oracle_gain,
        "oracle_phase_wins": phase_wins,
        "oracle_distinct_subsets": distinct,
        "schedule_changes": changes,
        "schedule_change_comparisons": comparisons,
        "schedule_change_fraction": schedule_fraction,
        "validation_phases": phase_rows,
        "windows": rows,
        "passed": bool(passed),
        "decision": (
            PASS_ACTION
            if passed
            else FAIL_ACTION
        ),
        "uses_validation_target": True,
        "deployable": False,
        "switch_cost_charged": False,
        "graph_used_in_scoring": False,
        "test_consulted": False,
    }


__all__ = [
    "FAIL_ACTION",
    "PASS_ACTION",
    "TemporalReporterGateConfig",
    "describe_temporal_reporter_gate",
    "run_temporal_reporter_gate",
]
