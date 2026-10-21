"""July-frozen selected-route feedback evaluated on the October FlockLab trace."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
import math
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import yaml

from autorole.data.flocklab_sky_trace import (
    FlockLabSkyTrace,
    JULY_OCTOBER_COMMON_NODE_IDS,
)


@dataclass(frozen=True)
class CrossMonthConfig:
    evaluation_month: str = "2019-10"
    evaluation_tests: int = 130
    fit_tests: int = 74
    tune_tests: int = 74
    development_tests: int = 75
    candidate_pool_size: int = 3
    round_robin_pool_size: int = 3
    ema_alpha: float = 0.25
    stale_bonus: float = 0.05
    stale_cap_decisions: int = 12
    direct_prr_max: float = 0.5
    static_two_hop_prr_min: float = 0.5
    packets_per_source_test: int = 100
    block_ack_link_hops_per_source_test: int = 2
    route_command_link_hops_per_source_test: int = 2
    evaluation_cases: int = 6
    min_reference_improvement: float = 0.15
    min_positive_cases: int = 5
    min_test_win_fraction: float = 0.80
    min_shuffle_improvement: float = 0.10
    min_schedule_change: float = 0.15
    require_paired_interval_low_above_zero: bool = True
    require_equal_modeled_work: bool = True
    enforce_snapshot_win_gate: bool = True

    def validate(self) -> None:
        if (self.fit_tests, self.tune_tests, self.development_tests) != (74, 74, 75):
            raise ValueError("FlockLab July split must remain 74/74/75")
        if (self.candidate_pool_size, self.round_robin_pool_size) != (3, 3):
            raise ValueError("FlockLab relay pools must preserve the indexed July recipe")
        if not math.isclose(self.ema_alpha, 0.25) or not math.isclose(self.stale_bonus, 0.05):
            raise ValueError("FlockLab feedback parameters must preserve the indexed July recipe")
        if self.stale_cap_decisions != 12 or self.packets_per_source_test != 100:
            raise ValueError("FlockLab age/task semantics changed")
        if (
            self.block_ack_link_hops_per_source_test != 2
            or self.route_command_link_hops_per_source_test != 2
        ):
            raise ValueError("FlockLab modeled control work changed")
        fractions = (
            self.direct_prr_max, self.static_two_hop_prr_min,
            self.min_reference_improvement, self.min_test_win_fraction,
            self.min_shuffle_improvement, self.min_schedule_change,
        )
        if any(not 0 <= value <= 1 for value in fractions):
            raise ValueError("FlockLab thresholds must lie in [0,1]")
        if self.evaluation_cases != 6 or not 0 <= self.min_positive_cases <= 6:
            raise ValueError("FlockLab case gate changed")
        if (self.evaluation_month, self.evaluation_tests) not in {
            ("2019-10", 130), ("2019-11", 108), ("2019-12", 100)
        }:
            raise ValueError("FlockLab evaluation source denominator changed")
        if not isinstance(self.enforce_snapshot_win_gate, bool):
            raise ValueError("FlockLab snapshot-win gate must be boolean")


@dataclass(frozen=True)
class FrozenRecipe:
    sink: int
    sources: tuple[int, ...]
    static_relays: tuple[tuple[int, int], ...]
    candidate_pools: tuple[tuple[int, tuple[int, ...]], ...]
    initial_estimates: tuple[tuple[int, tuple[float, ...]], ...]
    round_robin_pools: tuple[tuple[int, tuple[int, ...]], ...]
    reference_name: str


@dataclass(frozen=True)
class ArmRollout:
    name: str
    losses: tuple[float, ...]
    relays: tuple[tuple[int, ...], ...]
    success: tuple[tuple[float, ...], ...]

    @property
    def mean_loss(self) -> float:
        return float(np.mean(self.losses))


@dataclass(frozen=True)
class CrossMonthResult:
    decision: str
    recipe: dict[str, object]
    development: dict[str, object]
    evaluation: dict[str, object]
    gate: dict[str, object]
    per_test_rows: tuple[dict[str, object], ...]
    per_source_rows: tuple[dict[str, object], ...]
    case_rows: tuple[dict[str, object], ...]
    audit: dict[str, object]


def load_cross_month_config(path: str | Path) -> CrossMonthConfig:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != "autorole.flocklab_cross_month_task":
        raise ValueError("invalid FlockLab cross-month task schema")
    if document.get("schema_version") != 1:
        raise ValueError("invalid FlockLab cross-month task version")
    source = document.get("source")
    if not isinstance(source, dict) or source.get("development_month") != "2019-07" or source.get("platform") != "sky":
        raise ValueError("FlockLab source boundary changed")
    evaluation_month = source.get("evaluation_month")
    evaluation_tests = source.get(
        "evaluation_retained_tests",
        source.get("october_retained_tests") if evaluation_month == "2019-10" else None,
    )
    if source.get("july_retained_tests") != 223 or (
        evaluation_month, evaluation_tests
    ) not in {("2019-10", 130), ("2019-11", 108)}:
        raise ValueError("FlockLab retained source denominator changed")
    if tuple(source.get("common_node_ids", ())) != JULY_OCTOBER_COMMON_NODE_IDS:
        raise ValueError("FlockLab common-node roster changed")
    recipe = document.get("recipe")
    evaluation = document.get("evaluation")
    if not isinstance(recipe, dict) or not isinstance(evaluation, dict):
        raise ValueError("FlockLab task recipe/evaluation is missing")
    config = CrossMonthConfig(
        **recipe,
        evaluation_month=evaluation_month,
        evaluation_tests=evaluation_tests,
        evaluation_cases=evaluation["cases"],
        min_reference_improvement=evaluation["min_reference_improvement"],
        min_positive_cases=evaluation["min_positive_cases"],
        min_test_win_fraction=evaluation["min_test_win_fraction"],
        min_shuffle_improvement=evaluation["min_shuffle_improvement"],
        min_schedule_change=evaluation["min_schedule_change"],
        require_paired_interval_low_above_zero=evaluation[
            "require_paired_interval_low_above_zero"
        ],
        require_equal_modeled_work=evaluation["require_equal_modeled_work"],
        enforce_snapshot_win_gate=evaluation.get("enforce_snapshot_win_gate", True),
    )
    config.validate()
    return config


def _path_success(matrix: np.ndarray, source: int, relay: int, sink: int) -> float:
    value = float(matrix[source, relay] * matrix[relay, sink])
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("invalid FlockLab path success")
    return value


def _relay_candidates(node_count: int, source: int, sink: int) -> tuple[int, ...]:
    return tuple(node for node in range(node_count) if node not in (source, sink))


def _mean_success(prr: np.ndarray, source: int, relay: int, sink: int) -> float:
    values = prr[:, source, relay] * prr[:, relay, sink]
    if not np.all(np.isfinite(values)):
        raise ValueError("nonfinite FlockLab fit values")
    return float(np.mean(values))


def _fit_sink_sources(
    fit: np.ndarray, config: CrossMonthConfig
) -> tuple[int, tuple[int, ...], dict[int, int]]:
    choices = []
    for sink in range(fit.shape[1]):
        sources: list[int] = []
        static: dict[int, int] = {}
        aggregate_gain = 0.0
        for source in range(fit.shape[1]):
            if source == sink:
                continue
            direct = float(np.mean(fit[:, source, sink]))
            relay = min(
                _relay_candidates(fit.shape[1], source, sink),
                key=lambda candidate: (-_mean_success(fit, source, candidate, sink), candidate),
            )
            two_hop = _mean_success(fit, source, relay, sink)
            if direct <= config.direct_prr_max and two_hop >= config.static_two_hop_prr_min:
                sources.append(source)
                static[source] = relay
                aggregate_gain += two_hop - direct
        choices.append((len(sources), aggregate_gain, -sink, tuple(sources), static))
    count, _, negative_sink, sources, static = max(choices, key=lambda row: row[:3])
    if count == 0:
        raise ValueError("no FlockLab fit-only source roster")
    return -negative_sink, sources, static


def _fit_pools(
    fit: np.ndarray, sources: tuple[int, ...], sink: int, size: int
) -> tuple[dict[int, tuple[int, ...]], dict[int, tuple[float, ...]]]:
    pools: dict[int, tuple[int, ...]] = {}
    initial: dict[int, tuple[float, ...]] = {}
    for source in sources:
        ranked = sorted(
            (
                (_mean_success(fit, source, relay, sink), relay)
                for relay in _relay_candidates(fit.shape[1], source, sink)
            ),
            key=lambda row: (-row[0], row[1]),
        )[:size]
        if len(ranked) != size:
            raise ValueError("incomplete FlockLab candidate pool")
        pools[source] = tuple(relay for _, relay in ranked)
        initial[source] = tuple(float(mean) for mean, _ in ranked)
    return pools, initial


def _roll_fixed(
    name: str, prr: np.ndarray, sources: tuple[int, ...], sink: int,
    relays_by_source: Mapping[int, int],
) -> ArmRollout:
    rows = tuple(tuple(relays_by_source[source] for source in sources) for _ in range(len(prr)))
    return _score_relays(name, prr, sources, sink, rows)


def _roll_round_robin(
    prr: np.ndarray, sources: tuple[int, ...], sink: int,
    pools: Mapping[int, tuple[int, ...]], *, offset_start: int = 0,
) -> ArmRollout:
    rows = tuple(
        tuple(
            pools[source][(offset_start + time + position) % len(pools[source])]
            for position, source in enumerate(sources)
        )
        for time in range(len(prr))
    )
    return _score_relays("round_robin", prr, sources, sink, rows)


def _score_relays(
    name: str, prr: np.ndarray, sources: tuple[int, ...], sink: int,
    relay_rows: tuple[tuple[int, ...], ...],
) -> ArmRollout:
    successes = tuple(
        tuple(
            _path_success(prr[time], source, relay, sink)
            for source, relay in zip(sources, relays)
        )
        for time, relays in enumerate(relay_rows)
    )
    losses = tuple(1.0 - float(np.mean(row)) for row in successes)
    return ArmRollout(name, losses, relay_rows, successes)


def roll_local_feedback(
    prr: np.ndarray, sources: tuple[int, ...], sink: int,
    pools: Mapping[int, tuple[int, ...]], initial: Mapping[int, tuple[float, ...]],
    config: CrossMonthConfig, *, shuffle_update_identity: bool = False,
) -> ArmRollout:
    estimates = {source: np.asarray(initial[source], dtype=np.float64).copy() for source in sources}
    ages = {source: np.zeros(len(pools[source]), dtype=np.int64) for source in sources}
    relay_rows: list[tuple[int, ...]] = []
    success_rows: list[tuple[float, ...]] = []
    for time in range(len(prr)):
        selected: list[int] = []
        relays: list[int] = []
        for source in sources:
            scores = estimates[source] + config.stale_bonus * np.minimum(
                ages[source], config.stale_cap_decisions
            ) / config.stale_cap_decisions
            index = min(
                range(len(pools[source])),
                key=lambda item: (-float(scores[item]), pools[source][item]),
            )
            selected.append(index)
            relays.append(pools[source][index])
        rewards = tuple(
            _path_success(prr[time], source, relay, sink)
            for source, relay in zip(sources, relays)
        )
        relay_rows.append(tuple(relays))
        success_rows.append(rewards)
        for source, selected_index, reward in zip(sources, selected, rewards):
            ages[source] += 1
            update = (
                (selected_index + 1) % len(pools[source])
                if shuffle_update_identity else selected_index
            )
            estimates[source][update] = (
                (1 - config.ema_alpha) * estimates[source][update]
                + config.ema_alpha * reward
            )
            ages[source][update] = 0
    name = "feedback_identity_shuffle" if shuffle_update_identity else "local_feedback"
    losses = tuple(1.0 - float(np.mean(row)) for row in success_rows)
    return ArmRollout(name, losses, tuple(relay_rows), tuple(success_rows))


def _roll_privileged(
    name: str, prr: np.ndarray, sources: tuple[int, ...], sink: int,
    initial_matrix: np.ndarray, *, current: bool,
) -> ArmRollout:
    relay_rows = []
    for time in range(len(prr)):
        matrix = prr[time] if current else (initial_matrix if time == 0 else prr[time - 1])
        relay_rows.append(tuple(
            min(
                _relay_candidates(prr.shape[1], source, sink),
                key=lambda relay: (-_path_success(matrix, source, relay, sink), relay),
            )
            for source in sources
        ))
    return _score_relays(name, prr, sources, sink, tuple(relay_rows))


def fit_frozen_recipe(
    july: FlockLabSkyTrace, config: CrossMonthConfig
) -> tuple[FrozenRecipe, dict[str, object]]:
    total = config.fit_tests + config.tune_tests + config.development_tests
    if len(july.prr) != total:
        raise ValueError("FlockLab July denominator changed")
    fit = july.prr[:config.fit_tests]
    sink, sources, static = _fit_sink_sources(fit, config)
    pools, initial = _fit_pools(fit, sources, sink, config.candidate_pool_size)
    round_pools, _ = _fit_pools(fit, sources, sink, config.round_robin_pool_size)
    tune_start = config.fit_tests
    tune_stop = tune_start + config.tune_tests
    tune = july.prr[tune_start:tune_stop]
    static_tune = _roll_fixed("static", tune, sources, sink, static)
    round_tune = _roll_round_robin(tune, sources, sink, round_pools)
    reference_name = min(
        ("static", "round_robin"),
        key=lambda name: (
            static_tune.mean_loss if name == "static" else round_tune.mean_loss,
            name,
        ),
    )
    recipe = FrozenRecipe(
        sink=sink,
        sources=sources,
        static_relays=tuple(sorted(static.items())),
        candidate_pools=tuple(sorted(pools.items())),
        initial_estimates=tuple(sorted(initial.items())),
        round_robin_pools=tuple(sorted(round_pools.items())),
        reference_name=reference_name,
    )
    development_all = july.prr[tune_start:]
    local_all = roll_local_feedback(development_all, sources, sink, pools, initial, config)
    development_slice = slice(config.tune_tests, None)
    development = {
        "reference_name": reference_name,
        "tune_static_loss": static_tune.mean_loss,
        "tune_round_robin_loss": round_tune.mean_loss,
        "development_local_feedback_loss": float(np.mean(local_all.losses[development_slice])),
        "development_static_loss": _roll_fixed(
            "static", july.prr[tune_stop:], sources, sink, static
        ).mean_loss,
        "source_count": len(sources),
    }
    return recipe, development


def _case_slices(length: int, count: int) -> tuple[tuple[int, int], ...]:
    quotient, remainder = divmod(length, count)
    rows = []
    start = 0
    for case in range(count):
        stop = start + quotient + int(case < remainder)
        rows.append((start, stop))
        start = stop
    if start != length or any(start == stop for start, stop in rows):
        raise ValueError("invalid FlockLab case partition")
    return tuple(rows)


def _improvement(reference: float, candidate: float) -> float:
    if not math.isfinite(reference) or not math.isfinite(candidate) or reference <= 0:
        raise ValueError("invalid FlockLab improvement denominator")
    return (reference - candidate) / reference


def _case_gains(reference, candidate, cases: int) -> list[float]:
    return [
        _improvement(
            float(reference.per_test_loss[start:stop].mean()),
            float(candidate.per_test_loss[start:stop].mean()),
        )
        for start, stop in _case_slices(reference.losses.shape[1], cases)
    ]


def _block_interval(reference: np.ndarray, candidate: np.ndarray, cases: tuple[tuple[int, int], ...]) -> tuple[float, float]:
    case_sums = tuple(
        (float(reference[start:stop].sum()), float(candidate[start:stop].sum()), stop - start)
        for start, stop in cases
    )
    gains = []
    for selection in product(range(len(cases)), repeat=len(cases)):
        ref_sum = sum(case_sums[index][0] for index in selection)
        got_sum = sum(case_sums[index][1] for index in selection)
        count = sum(case_sums[index][2] for index in selection)
        gains.append(_improvement(ref_sum / count, got_sum / count))
    low, high = np.quantile(np.asarray(gains), (0.025, 0.975))
    return float(low), float(high)


def _work(source_count: int, tests: int, config: CrossMonthConfig) -> dict[str, int]:
    task = source_count * tests * config.packets_per_source_test * 2
    block_ack = source_count * tests * config.block_ack_link_hops_per_source_test
    command = source_count * tests * config.route_command_link_hops_per_source_test
    return {
        "task_packet_link_attempts": task,
        "block_ack_link_transmissions": block_ack,
        "route_command_link_transmissions": command,
        "total_modeled_link_transmissions": task + block_ack + command,
    }


def _recipe_dict(recipe: FrozenRecipe, trace: FlockLabSkyTrace) -> dict[str, object]:
    node = {index: node_id for index, node_id in enumerate(trace.node_ids)}
    return {
        "sink_index": recipe.sink,
        "sink_node_id": node[recipe.sink],
        "source_indices": list(recipe.sources),
        "source_node_ids": [node[index] for index in recipe.sources],
        "static_relay_node_ids": {str(node[source]): node[relay] for source, relay in recipe.static_relays},
        "candidate_pool_node_ids": {
            str(node[source]): [node[relay] for relay in pool]
            for source, pool in recipe.candidate_pools
        },
        "initial_estimates": {str(node[source]): list(values) for source, values in recipe.initial_estimates},
        "reference_name": recipe.reference_name,
    }


def run_cross_month_evaluation(
    july: FlockLabSkyTrace, evaluation_trace: FlockLabSkyTrace, config: CrossMonthConfig
) -> CrossMonthResult:
    config.validate()
    if (
        july.node_ids != evaluation_trace.node_ids
        or len(evaluation_trace.prr) != config.evaluation_tests
        or evaluation_trace.audit.get("month") not in {None, config.evaluation_month}
    ):
        raise ValueError("FlockLab cross-month roster or denominator changed")
    recipe, development = fit_frozen_recipe(july, config)
    static = dict(recipe.static_relays)
    pools = dict(recipe.candidate_pools)
    initial = dict(recipe.initial_estimates)
    round_pools = dict(recipe.round_robin_pools)
    arms = {
        "static": _roll_fixed("static", evaluation_trace.prr, recipe.sources, recipe.sink, static),
        "round_robin": _roll_round_robin(
            evaluation_trace.prr, recipe.sources, recipe.sink, round_pools
        ),
        "local_feedback": roll_local_feedback(
            evaluation_trace.prr, recipe.sources, recipe.sink, pools, initial, config
        ),
        "feedback_identity_shuffle": roll_local_feedback(
            evaluation_trace.prr, recipe.sources, recipe.sink, pools, initial, config,
            shuffle_update_identity=True,
        ),
        "privileged_previous_full_matrix": _roll_privileged(
            "privileged_previous_full_matrix", evaluation_trace.prr, recipe.sources, recipe.sink,
            np.mean(july.prr[:config.fit_tests], axis=0), current=False,
        ),
        "privileged_current_full_matrix": _roll_privileged(
            "privileged_current_full_matrix", evaluation_trace.prr, recipe.sources, recipe.sink,
            np.mean(july.prr[:config.fit_tests], axis=0), current=True,
        ),
    }
    reference = arms[recipe.reference_name]
    candidate = arms["local_feedback"]
    shuffled = arms["feedback_identity_shuffle"]
    cases = _case_slices(len(evaluation_trace.prr), config.evaluation_cases)
    case_rows = []
    for case, (start, stop) in enumerate(cases):
        ref = float(np.mean(reference.losses[start:stop]))
        got = float(np.mean(candidate.losses[start:stop]))
        case_rows.append({
            "case": case, "start": start, "stop": stop, "tests": stop - start,
            "reference_loss": ref, "candidate_loss": got,
            "relative_improvement": _improvement(ref, got), "strict_win": got < ref,
        })
    reference_losses = np.asarray(reference.losses)
    candidate_losses = np.asarray(candidate.losses)
    ci_low, ci_high = _block_interval(reference_losses, candidate_losses, cases)
    reference_gain = _improvement(reference.mean_loss, candidate.mean_loss)
    shuffle_gain = _improvement(shuffled.mean_loss, candidate.mean_loss)
    test_wins = int(np.sum(candidate_losses < reference_losses))
    schedule_change = float(np.mean(np.asarray(candidate.relays) != np.asarray(reference.relays)))
    action_change = float(np.mean(
        np.asarray(candidate.relays)[1:] != np.asarray(candidate.relays)[:-1]
    ))
    work = _work(len(recipe.sources), len(evaluation_trace.prr), config)
    work_rows = {name: dict(work) for name in ("static", "round_robin", "local_feedback", "feedback_identity_shuffle")}
    checks = {
        "reference_improvement": reference_gain >= config.min_reference_improvement,
        "paired_interval_low_above_zero": (
            ci_low > 0 if config.require_paired_interval_low_above_zero else True
        ),
        "positive_cases": sum(bool(row["strict_win"]) for row in case_rows) >= config.min_positive_cases,
        "test_wins": (
            test_wins >= math.ceil(config.min_test_win_fraction * len(evaluation_trace.prr))
            if config.enforce_snapshot_win_gate else True
        ),
        "shuffle_improvement": shuffle_gain >= config.min_shuffle_improvement,
        "schedule_change": schedule_change >= config.min_schedule_change,
        "equal_modeled_work": len({tuple(row.values()) for row in work_rows.values()}) == 1,
    }
    passed = all(checks.values())
    per_test_rows = tuple(
        {
            "test_offset": time,
            "test_id": evaluation_trace.test_ids[time],
            "timestamp": evaluation_trace.timestamps[time].isoformat(),
            **{f"{name}_loss": arm.losses[time] for name, arm in arms.items()},
        }
        for time in range(len(evaluation_trace.prr))
    )
    per_source_rows = tuple(
        {
            "source_node_id": evaluation_trace.node_ids[source],
            **{
                f"{name}_mean_loss": 1 - float(np.mean(np.asarray(arm.success)[:, position]))
                for name, arm in arms.items()
            },
        }
        for position, source in enumerate(recipe.sources)
    )
    evaluation = {
        name: {
            "mean_loss": arm.mean_loss,
            "losses_by_test": list(arm.losses),
            "relay_node_ids_by_test": [
                [evaluation_trace.node_ids[relay] for relay in row] for row in arm.relays
            ],
            "admission_eligible": name in work_rows,
            "modeled_work": work_rows.get(name),
        }
        for name, arm in arms.items()
    }
    gate = {
        "pass": passed,
        "checks": checks,
        "metrics": {
            "reference_name": recipe.reference_name,
            "reference_improvement": reference_gain,
            "paired_block_95_low": ci_low,
            "paired_block_95_high": ci_high,
            "positive_cases": sum(bool(row["strict_win"]) for row in case_rows),
            "test_wins": test_wins,
            "shuffle_improvement": shuffle_gain,
            "schedule_change_from_reference": schedule_change,
            "candidate_action_change_rate": action_change,
        },
        "thresholds": {
            "min_reference_improvement": config.min_reference_improvement,
            "min_positive_cases": config.min_positive_cases,
            "min_test_wins": math.ceil(
                config.min_test_win_fraction * len(evaluation_trace.prr)
            ),
            "snapshot_win_gate_enforced": config.enforce_snapshot_win_gate,
            "min_shuffle_improvement": config.min_shuffle_improvement,
            "min_schedule_change": config.min_schedule_change,
        },
    }
    return CrossMonthResult(
        decision=("PROMOTE_FLOCKLAB_LOCAL_FEEDBACK" if passed else "CLOSE_FLOCKLAB_LOCAL_FEEDBACK"),
        recipe=_recipe_dict(recipe, july),
        development=development,
        evaluation=evaluation,
        gate=gate,
        per_test_rows=per_test_rows,
        per_source_rows=per_source_rows,
        case_rows=tuple(case_rows),
        audit={
            "config": asdict(config),
            "july_source": july.audit,
            "evaluation_source": evaluation_trace.audit,
            "current_unselected_values_used_by_candidate": False,
            "evaluation_month_fit_or_tune": False,
            "candidate_age_semantics": "decision opportunities since relay selection",
            "matched_work_is_modeled_not_physical_energy": True,
            "privileged_diagnostics_admission_eligible": False,
        },
    )


__all__ = [
    "ArmRollout", "CrossMonthConfig", "CrossMonthResult", "FrozenRecipe",
    "fit_frozen_recipe", "load_cross_month_config", "roll_local_feedback",
    "run_cross_month_evaluation",
]
