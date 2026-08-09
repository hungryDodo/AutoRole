"""Task-information gate for rotating sensor outages on a fixed real graph."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
from math import comb

import numpy as np

from autorole.data.types import SensorGraphData


_SPLIT_CODE = {"train": 0x74726169, "val": 0x76616C}


@dataclass(frozen=True)
class RotatingOutageOracleConfig:
    channel: int = 0
    horizon: int = 16
    outage_fraction: float = 0.25
    reporter_count: int = 2
    seed: int = 71
    train_windows: int = 96
    validation_blocks: int = 3
    validation_windows_per_block: int = 32
    static_relative_gain_min: float = 0.05
    oracle_relative_gain_min: float = 0.10
    oracle_block_wins_min: int = 2
    oracle_block_relative_gain_min: float = 0.05
    schedule_change_fraction_min: float = 0.20

    def validate(self, *, nodes: int, channels: int) -> None:
        if self.channel < 0 or self.channel >= channels:
            raise ValueError("rotating-outage channel is out of range")
        if min(
            self.horizon,
            self.reporter_count,
            self.train_windows,
            self.validation_blocks,
            self.validation_windows_per_block,
        ) <= 0:
            raise ValueError("rotating-outage integer budgets must be positive")
        if not 0.0 < self.outage_fraction < 1.0:
            raise ValueError("rotating-outage fraction must be in (0, 1)")
        outage_count = max(1, int(round(nodes * self.outage_fraction)))
        if self.reporter_count > nodes - outage_count:
            raise ValueError("reporter count exceeds non-outage node capacity")
        if comb(nodes, self.reporter_count) > 100_000:
            raise ValueError("exact reporter search exceeds the bounded combination budget")
        rates = (
            self.static_relative_gain_min,
            self.oracle_relative_gain_min,
            self.oracle_block_relative_gain_min,
            self.schedule_change_fraction_min,
        )
        if any(not 0.0 <= value <= 1.0 for value in rates):
            raise ValueError("rotating-outage thresholds must be in [0, 1]")
        if not 0 < self.oracle_block_wins_min <= self.validation_blocks:
            raise ValueError("invalid rotating-outage block-win threshold")


@dataclass(frozen=True)
class _Window:
    source_start: int
    source_stop: int
    block: int
    outage_nodes: tuple[int, ...]
    target: np.ndarray
    target_valid: np.ndarray
    fallback: np.ndarray
    reporter_value: np.ndarray
    reporter_valid: np.ndarray

    def score(self, reporters: tuple[int, ...]) -> tuple[float, int]:
        if reporters:
            selected = np.asarray(reporters, dtype=np.int64)
            valid = self.reporter_valid[selected]
            count = valid.sum(axis=0)
            total = np.where(valid, self.reporter_value[selected], 0.0).sum(axis=0)
            prediction = np.divide(
                total,
                count,
                out=self.fallback.copy(),
                where=count > 0,
            )
        else:
            prediction = self.fallback
        residual = prediction[self.target_valid] - self.target[self.target_valid]
        if not residual.size:
            raise ValueError("rotating-outage window has no naturally observed targets")
        return float(np.square(residual, dtype=np.float64).sum()), int(residual.size)


def _incoming(data: SensorGraphData) -> list[set[int]]:
    if data.edge_index is None or not np.asarray(data.edge_index).size:
        raise ValueError("rotating-outage oracle requires a non-empty graph")
    incoming = [set() for _ in data.node_ids]
    for source, destination in np.asarray(data.edge_index, dtype=np.int64).T:
        incoming[int(destination)].add(int(source))
    if any(not values for values in incoming):
        raise ValueError("every outage target must have an incoming graph neighbor")
    return incoming


def _starts(indices: np.ndarray, *, horizon: int, count: int) -> np.ndarray:
    values = np.asarray(indices, dtype=np.int64)
    if values.ndim != 1 or not values.size or np.any(np.diff(values) != 1):
        raise ValueError("rotating-outage probe requires one contiguous split block")
    maximum = int(values[-1]) - horizon + 1
    if maximum < int(values[0]):
        raise ValueError("rotating-outage horizon exceeds the split block")
    available = maximum - int(values[0]) + 1
    if count > available:
        raise ValueError("requested more rotating-outage windows than available")
    return np.rint(np.linspace(int(values[0]), maximum, count)).astype(np.int64)


def _node_means(data: SensorGraphData, channel: int) -> np.ndarray:
    assert data.split is not None
    indices = np.asarray(data.split.train, dtype=np.int64)
    values = np.asarray(data.x[indices, :, channel], dtype=np.float64)
    valid = np.asarray(data.mask[indices, :, channel] > 0)
    global_mean = float(values[valid].mean())
    return np.divide(
        np.where(valid, values, 0.0).sum(axis=0),
        valid.sum(axis=0),
        out=np.full(values.shape[1], global_mean, dtype=np.float64),
        where=valid.sum(axis=0) > 0,
    ).astype(np.float32)


def _window(
    data: SensorGraphData,
    cfg: RotatingOutageOracleConfig,
    incoming: list[set[int]],
    node_means: np.ndarray,
    *,
    split: str,
    start: int,
    ordinal: int,
    block: int,
) -> _Window:
    stop = start + cfg.horizon
    nodes = len(data.node_ids)
    outage_count = max(1, int(round(nodes * cfg.outage_fraction)))
    rng = np.random.default_rng(
        np.random.SeedSequence([cfg.seed, _SPLIT_CODE[split], ordinal])
    )
    outage = np.sort(rng.choice(nodes, outage_count, replace=False))
    values = np.asarray(data.x[start:stop, :, cfg.channel], dtype=np.float32)
    observed = np.asarray(data.mask[start:stop, :, cfg.channel] > 0)
    target = values[:, outage]
    target_valid = observed[:, outage]
    previous = start - 1
    fallback_node = node_means.copy()
    if previous >= 0:
        previous_valid = np.asarray(data.mask[previous, :, cfg.channel] > 0)
        previous_value = np.asarray(data.x[previous, :, cfg.channel], dtype=np.float32)
        fallback_node[previous_valid] = previous_value[previous_valid]
    fallback = np.broadcast_to(
        fallback_node[outage][None, :], target.shape
    ).copy()
    reporter_value = np.zeros((nodes, *target.shape), dtype=np.float32)
    reporter_valid = np.zeros((nodes, *target.shape), dtype=bool)
    outage_set = set(outage.tolist())
    for reporter in range(nodes):
        if reporter in outage_set:
            continue
        connected = np.asarray(
            [reporter in incoming[int(destination)] for destination in outage],
            dtype=bool,
        )
        reporter_value[reporter] = values[:, reporter, None]
        reporter_valid[reporter] = observed[:, reporter, None] & connected[None, :]
    return _Window(
        source_start=int(start),
        source_stop=int(stop),
        block=int(block),
        outage_nodes=tuple(int(value) for value in outage),
        target=target,
        target_valid=target_valid,
        fallback=fallback,
        reporter_value=reporter_value,
        reporter_valid=reporter_valid,
    )


def _available_priority(
    priority: tuple[int, ...], window: _Window, *, count: int
) -> tuple[int, ...]:
    outage = set(window.outage_nodes)
    selected = tuple(node for node in priority if node not in outage)[:count]
    if len(selected) != count:
        raise ValueError("fixed priority cannot supply the active reporter budget")
    return tuple(sorted(selected))


def _optimal_window(window: _Window, *, nodes: int, count: int) -> tuple[int, ...]:
    outage = set(window.outage_nodes)
    candidates = (
        (window.score(reporters)[0], reporters)
        for reporters in combinations(
            (node for node in range(nodes) if node not in outage), count
        )
    )
    return min(candidates)[1]


def _static_priority(
    windows: list[_Window], *, nodes: int, count: int
) -> tuple[int, ...]:
    single_ranking = tuple(
        node
        for _, node in sorted(
            (
                sum(window.score((node,))[0] for window in windows),
                node,
            )
            for node in range(nodes)
        )
    )
    candidates = []
    for primary in combinations(range(nodes), count):
        priority = tuple((*primary, *(node for node in single_ranking if node not in primary)))
        sse = sum(
            window.score(
                _available_priority(priority, window, count=count)
            )[0]
            for window in windows
        )
        candidates.append((sse, primary))
    primary = min(candidates)[1]
    return tuple((*primary, *(node for node in single_ranking if node not in primary)))


def _aggregate(windows: list[_Window], reporters: list[tuple[int, ...]]) -> dict:
    rows = [window.score(selected) for window, selected in zip(windows, reporters)]
    sse = sum(row[0] for row in rows)
    elements = sum(row[1] for row in rows)
    return {"rmse": float(np.sqrt(sse / elements)), "target_elements": int(elements)}


def _relative_gain(reference: float, candidate: float) -> float:
    return float((reference - candidate) / max(abs(reference), 1e-12))


def run_rotating_outage_oracle(
    data: SensorGraphData, cfg: RotatingOutageOracleConfig
) -> dict:
    """Run train-static versus validation-target-oracle reporter selection."""

    if data.split is None:
        raise ValueError("rotating-outage oracle requires train/val/test splits")
    cfg.validate(nodes=len(data.node_ids), channels=data.x.shape[2])
    incoming = _incoming(data)
    means = _node_means(data, cfg.channel)
    train_starts = _starts(
        data.split.train, horizon=cfg.horizon, count=cfg.train_windows
    )
    train = [
        _window(
            data,
            cfg,
            incoming,
            means,
            split="train",
            start=int(start),
            ordinal=index,
            block=-1,
        )
        for index, start in enumerate(train_starts)
    ]
    static_priority = _static_priority(
        train, nodes=len(data.node_ids), count=cfg.reporter_count
    )
    validation: list[_Window] = []
    ordinal = 0
    for block, indices in enumerate(np.array_split(data.split.val, cfg.validation_blocks)):
        for start in _starts(
            indices,
            horizon=cfg.horizon,
            count=cfg.validation_windows_per_block,
        ):
            validation.append(
                _window(
                    data,
                    cfg,
                    incoming,
                    means,
                    split="val",
                    start=int(start),
                    ordinal=ordinal,
                    block=block,
                )
            )
            ordinal += 1
    oracle = [
        _optimal_window(window, nodes=len(data.node_ids), count=cfg.reporter_count)
        for window in validation
    ]
    static_rows = [
        _available_priority(static_priority, window, count=cfg.reporter_count)
        for window in validation
    ]
    local_rows = [tuple()] * len(validation)
    arms = {
        "local_only": _aggregate(validation, local_rows),
        "train_static": _aggregate(validation, static_rows),
        "exact_dynamic_oracle": _aggregate(validation, oracle),
    }
    blocks = []
    for block in range(cfg.validation_blocks):
        selected = [index for index, window in enumerate(validation) if window.block == block]
        static_metric = _aggregate(
            [validation[index] for index in selected],
            [static_rows[index] for index in selected],
        )
        oracle_metric = _aggregate(
            [validation[index] for index in selected], [oracle[index] for index in selected]
        )
        blocks.append(
            {
                "block": block,
                "train_static_rmse": static_metric["rmse"],
                "exact_dynamic_oracle_rmse": oracle_metric["rmse"],
                "oracle_relative_gain": _relative_gain(
                    static_metric["rmse"], oracle_metric["rmse"]
                ),
            }
        )
    changes = sum(left != right for left, right in zip(oracle, oracle[1:]))
    change_fraction = float(changes / max(len(oracle) - 1, 1))
    static_gain = _relative_gain(arms["local_only"]["rmse"], arms["train_static"]["rmse"])
    oracle_gain = _relative_gain(
        arms["train_static"]["rmse"], arms["exact_dynamic_oracle"]["rmse"]
    )
    block_wins = sum(
        row["oracle_relative_gain"] >= cfg.oracle_block_relative_gain_min
        for row in blocks
    )
    passed = (
        static_gain >= cfg.static_relative_gain_min
        and oracle_gain >= cfg.oracle_relative_gain_min
        and block_wins >= cfg.oracle_block_wins_min
        and change_fraction >= cfg.schedule_change_fraction_min
    )
    windows = [
        {
            "source_start": window.source_start,
            "source_stop": window.source_stop,
            "block": window.block,
            "outage_nodes": list(window.outage_nodes),
            "train_static_reporters": list(static_reporters),
            "oracle_reporters": list(reporters),
            "local_only_rmse": float(
                np.sqrt(window.score(tuple())[0] / window.score(tuple())[1])
            ),
            "train_static_rmse": float(
                np.sqrt(
                    window.score(static_reporters)[0]
                    / window.score(static_reporters)[1]
                )
            ),
            "exact_dynamic_oracle_rmse": float(
                np.sqrt(window.score(reporters)[0] / window.score(reporters)[1])
            ),
        }
        for window, static_reporters, reporters in zip(
            validation, static_rows, oracle
        )
    ]
    schedule_sha = hashlib.sha256(
        json.dumps(
            [
                {
                    "source_start": row["source_start"],
                    "source_stop": row["source_stop"],
                    "block": row["block"],
                    "outage_nodes": row["outage_nodes"],
                }
                for row in windows
            ],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return {
        "schema": "autorole.rotating-outage-oracle-result.v1",
        "split": "val",
        "held_out_test_consulted": False,
        "channel": cfg.channel,
        "channel_name": str(data.channel_names[cfg.channel]),
        "validation_windows": len(validation),
        "schedule_sha256": schedule_sha,
        "train_static_priority": list(static_priority),
        "arms": arms,
        "validation_blocks": blocks,
        "windows": windows,
        "decision": {
            "passed": bool(passed),
            "disposition": (
                "implement_train_fitted_local_observation_selector_gate"
                if passed
                else "stop_intel_dynamic_role_route_and_try_indoor_fire_propagation"
            ),
            "static_relative_rmse_gain_over_local": static_gain,
            "oracle_relative_rmse_gain_over_static": oracle_gain,
            "oracle_block_wins": int(block_wins),
            "dynamic_schedule_change_fraction": change_fraction,
        },
    }


__all__ = ["RotatingOutageOracleConfig", "run_rotating_outage_oracle"]
