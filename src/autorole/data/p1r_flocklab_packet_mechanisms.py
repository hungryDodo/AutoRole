"""Matched native-packet mechanisms for the FlockLab root-cause matrix."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np

from autorole.data.flocklab_packet_trace import FlockLabPacketTrace


@dataclass(frozen=True, order=True)
class TwoStageVariant:
    initial_count: int
    mode: str
    focus_width: int
    prior_strength: float


@dataclass(frozen=True, order=True)
class JointVariant:
    mode: str
    prior_strength: float


@dataclass(frozen=True)
class PacketArm:
    name: str
    losses: np.ndarray
    routes: np.ndarray
    report_visibility: float
    information_transmissions: int
    accounted: bool
    causal: bool

    def __post_init__(self) -> None:
        if self.losses.ndim != 2 or self.routes.ndim != 3:
            raise ValueError("packet arm arrays have invalid rank")
        if self.routes.shape[:2] != self.losses.shape:
            raise ValueError("packet arm loss/route arrays are not aligned")
        if not np.all(np.isfinite(self.losses)) or np.any((self.losses < 0) | (self.losses > 1)):
            raise ValueError("packet arm contains invalid losses")
        if not 0 <= self.report_visibility <= 1 or self.information_transmissions < 0:
            raise ValueError("packet arm metadata is invalid")
        self.losses.setflags(write=False)
        self.routes.setflags(write=False)

    @property
    def per_test_loss(self) -> np.ndarray:
        return self.losses.mean(axis=0)

    @property
    def mean_loss(self) -> float:
        return float(self.losses.mean())


def _phase_indices(offset: int, count: int) -> np.ndarray:
    if not 0 <= offset < 32 or not 0 <= count <= 32:
        raise ValueError("packet phase/count lies outside the causal prefix")
    return (offset + np.arange(count, dtype=int)) % 32


def _posterior(successes: int, count: int, prior: float, strength: float) -> tuple[float, float]:
    if not 0 <= successes <= count or not 0 <= prior <= 1 or strength < 0:
        raise ValueError("invalid packet posterior input")
    alpha = 0.5 + strength * prior + successes
    beta = 0.5 + strength * (1.0 - prior) + count - successes
    mean = alpha / (alpha + beta)
    variance = alpha * beta / ((alpha + beta) ** 2 * (alpha + beta + 1.0))
    return mean, variance


def _route(
    sources: tuple[int, ...],
    pools: Mapping[int, tuple[int, ...]],
    first: Mapping[tuple[int, int], float],
    second: Mapping[int, float],
) -> tuple[int, ...]:
    return tuple(min(
        pools[source],
        key=lambda relay: (-first[source, relay] * second[relay], relay),
    ) for source in sources)


def _suffix_values(
    trace: FlockLabPacketTrace,
    sources: tuple[int, ...],
    pools: Mapping[int, tuple[int, ...]],
    relays: tuple[int, ...],
    sink: int,
) -> tuple[dict[tuple[int, int], np.ndarray], dict[int, np.ndarray]]:
    first = {
        (source, relay): trace.streams[:, source, relay, 32:].mean(axis=1)
        for source in sources for relay in pools[source]
    }
    second = {
        relay: trace.streams[:, relay, sink, 32:].mean(axis=1)
        for relay in relays
    }
    return first, second


def _score_routes(
    routes: np.ndarray,
    suffix_first: Mapping[tuple[int, int], np.ndarray],
    suffix_second: Mapping[int, np.ndarray],
    sources: tuple[int, ...],
) -> np.ndarray:
    phases, tests, width = routes.shape
    if width != len(sources):
        raise ValueError("route width changed")
    losses = np.empty((phases, tests), dtype=float)
    for phase in range(phases):
        for test in range(tests):
            success = [
                suffix_first[source, int(routes[phase, test, index])][test]
                * suffix_second[int(routes[phase, test, index])][test]
                for index, source in enumerate(sources)
            ]
            losses[phase, test] = 1.0 - float(np.mean(success))
    return losses


def static_arm(
    trace: FlockLabPacketTrace,
    sources: tuple[int, ...], pools: Mapping[int, tuple[int, ...]],
    relays: tuple[int, ...], sink: int,
    prior_first: Mapping[tuple[int, int], float], prior_second: Mapping[int, float],
    phases: tuple[int, ...],
) -> PacketArm:
    selected = _route(sources, pools, prior_first, prior_second)
    routes = np.tile(np.asarray(selected, dtype=int), (len(phases), len(trace.test_ids), 1))
    suffix = _suffix_values(trace, sources, pools, relays, sink)
    return PacketArm(
        "offline_static_dummy_32", _score_routes(routes, *suffix, sources), routes,
        0.0, 32, True, True,
    )


def second_hop_uniform_arm(
    trace: FlockLabPacketTrace,
    sources: tuple[int, ...], pools: Mapping[int, tuple[int, ...]],
    relays: tuple[int, ...], sink: int,
    prior_first: Mapping[tuple[int, int], float], phases: tuple[int, ...],
) -> PacketArm:
    counts = tuple(4 if index < 2 else 3 for index in range(len(relays)))
    routes = np.empty((len(phases), len(trace.test_ids), len(sources)), dtype=int)
    for phase_index, offset in enumerate(phases):
        for test in range(len(trace.test_ids)):
            second = {}
            for relay, count in zip(relays, counts):
                successes = int(trace.streams[test, relay, sink, _phase_indices(offset, count)].sum())
                second[relay] = _posterior(successes, count, 0.5, 0.0)[0]
            routes[phase_index, test] = _route(sources, pools, prior_first, second)
    suffix = _suffix_values(trace, sources, pools, relays, sink)
    return PacketArm(
        "second_hop_uniform_32", _score_routes(routes, *suffix, sources), routes,
        0.0, 32, True, True,
    )


def _two_stage_scores(
    variant: TwoStageVariant,
    sources: tuple[int, ...], pools: Mapping[int, tuple[int, ...]],
    relays: tuple[int, ...], prior_first: Mapping[tuple[int, int], float],
    means: Mapping[int, float], variances: Mapping[int, float],
) -> dict[int, float]:
    incidence = Counter(relay for pool in pools.values() for relay in pool)
    if variant.mode == "variance_incidence":
        return {relay: variances[relay] * incidence[relay] for relay in relays}
    selected = _route(sources, pools, prior_first, means)
    if variant.mode == "selected_incidence":
        count = Counter(selected)
        return {relay: count[relay] + variances[relay] * 1e-3 for relay in relays}
    if variant.mode != "route_ambiguity":
        raise ValueError("unknown native two-stage mode")
    scores = {relay: 0.0 for relay in relays}
    for source in sources:
        values = sorted(
            ((prior_first[source, relay] * means[relay], relay) for relay in pools[source]),
            reverse=True,
        )
        top = values[0][0]
        for value, relay in values:
            scale = math.sqrt(variances[relay] * prior_first[source, relay] ** 2 + 1e-12)
            scores[relay] += 0.5 * math.erfc(abs(top - value) / (math.sqrt(2.0) * scale)) * scale
    return scores


def second_hop_two_stage_arm(
    trace: FlockLabPacketTrace,
    sources: tuple[int, ...], pools: Mapping[int, tuple[int, ...]],
    relays: tuple[int, ...], sink: int,
    prior_first: Mapping[tuple[int, int], float], prior_second: Mapping[int, float],
    phases: tuple[int, ...], variant: TwoStageVariant,
) -> PacketArm:
    routes = np.empty((len(phases), len(trace.test_ids), len(sources)), dtype=int)
    for phase_index, offset in enumerate(phases):
        for test in range(len(trace.test_ids)):
            successes = {}
            means = {}
            variances = {}
            for relay in relays:
                successes[relay] = int(trace.streams[
                    test, relay, sink, _phase_indices(offset, variant.initial_count)
                ].sum())
                means[relay], variances[relay] = _posterior(
                    successes[relay], variant.initial_count,
                    prior_second[relay], variant.prior_strength,
                )
            scores = _two_stage_scores(
                variant, sources, pools, relays, prior_first, means, variances,
            )
            extra = {relay: 0 for relay in relays}
            focused = sorted(relays, key=lambda relay: (-scores[relay], relay))[:variant.focus_width]
            remaining = 32 - variant.initial_count * len(relays)
            for packet in range(remaining):
                extra[focused[packet % len(focused)]] += 1
            for relay in relays:
                count = variant.initial_count + extra[relay]
                successes[relay] = int(trace.streams[
                    test, relay, sink, _phase_indices(offset, count)
                ].sum())
                means[relay], _ = _posterior(
                    successes[relay], count, prior_second[relay], variant.prior_strength,
                )
            routes[phase_index, test] = _route(sources, pools, prior_first, means)
    suffix = _suffix_values(trace, sources, pools, relays, sink)
    return PacketArm(
        f"second_hop_two_stage_{variant.mode}_c{variant.initial_count}_w{variant.focus_width}_p{variant.prior_strength:g}",
        _score_routes(routes, *suffix, sources), routes, 0.0, 32, True, True,
    )


def _integer_allocation(weights: Mapping[int, float], total: int) -> dict[int, int]:
    if total < 0 or not weights or any(value < 0 for value in weights.values()):
        raise ValueError("invalid report-allocation weights")
    if sum(weights.values()) <= 0:
        weights = {key: 1.0 for key in weights}
    result = {key: 0 for key in weights}
    for _ in range(total):
        key = min(
            weights,
            key=lambda item: (
                -(weights[item] / (result[item] + 1.0)), item,
            ),
        )
        result[key] += 1
    return result


def _joint_estimates(
    sources: tuple[int, ...], pools: Mapping[int, tuple[int, ...]],
    relays: tuple[int, ...], prior_first: Mapping[tuple[int, int], float],
    prior_second: Mapping[int, float], broadcast: Mapping[tuple[int, int], int],
    attempts: Mapping[int, int], successes: Mapping[int, int], visible: Mapping[int, bool],
    strength: float, *, force_visibility: bool = False,
) -> tuple[dict[tuple[int, int], float], dict[int, float]]:
    first = {}
    for source in sources:
        for relay in pools[source]:
            if visible[relay] or force_visibility:
                first[source, relay] = _posterior(
                    broadcast[source, relay], 1, prior_first[source, relay], strength,
                )[0]
            else:
                first[source, relay] = prior_first[source, relay]
    second = {
        relay: _posterior(
            successes[relay], attempts[relay], prior_second[relay], strength,
        )[0]
        for relay in relays
    }
    return first, second


def _adaptive_score(
    mode: str,
    sources: tuple[int, ...], pools: Mapping[int, tuple[int, ...]],
    relays: tuple[int, ...], first: Mapping[tuple[int, int], float],
    second: Mapping[int, float], visible: Mapping[int, bool],
) -> dict[int, float]:
    incidence = Counter(relay for pool in pools.values() for relay in pool)
    if mode == "missing_incidence":
        return {relay: float(not visible[relay]) * incidence[relay] for relay in relays}
    selected = _route(sources, pools, first, second)
    if mode == "missing_selected":
        count = Counter(selected)
        return {
            relay: float(not visible[relay]) * (1000.0 * count[relay] + incidence[relay])
            for relay in relays
        }
    if mode != "route_ambiguity":
        raise ValueError("unknown adaptive report mode")
    scores = {relay: 0.0 for relay in relays}
    for source in sources:
        values = {relay: first[source, relay] * second[relay] for relay in pools[source]}
        best = max(values.values())
        for relay, value in values.items():
            if not visible[relay]:
                scores[relay] += 1.0 / (0.01 + best - value)
    return scores


def joint_report_arm(
    trace: FlockLabPacketTrace,
    sources: tuple[int, ...], pools: Mapping[int, tuple[int, ...]],
    relays: tuple[int, ...], sink: int,
    prior_first: Mapping[tuple[int, int], float], prior_second: Mapping[int, float],
    incidence: Mapping[int, int], phases: tuple[int, ...], variant: JointVariant,
    *, force_visibility: bool = False,
    observation_trace: FlockLabPacketTrace | None = None,
    name_override: str | None = None,
) -> PacketArm:
    observed = trace if observation_trace is None else observation_trace
    if observed.streams.shape != trace.streams.shape or observed.node_ids != trace.node_ids:
        raise ValueError("joint observation and task traces are not aligned")
    routes = np.empty((len(phases), len(trace.test_ids), len(sources)), dtype=int)
    visible_count = 0
    for phase_index, offset in enumerate(phases):
        for test in range(len(trace.test_ids)):
            broadcast = {
                (source, relay): int(observed.streams[test, source, relay, offset])
                for source in sources for relay in pools[source]
            }
            attempts = {relay: 0 for relay in relays}
            successes = {relay: 0 for relay in relays}
            visible = {relay: False for relay in relays}

            def report(relay: int) -> None:
                index = int(_phase_indices(offset, attempts[relay] + 1)[-1])
                outcome = int(observed.streams[test, relay, sink, index])
                attempts[relay] += 1
                successes[relay] += outcome
                visible[relay] = visible[relay] or bool(outcome)

            if variant.mode in {"uniform", "incidence", "prior_weak"}:
                if variant.mode == "uniform":
                    weights = {relay: 1.0 for relay in relays}
                elif variant.mode == "incidence":
                    weights = {relay: float(incidence[relay]) for relay in relays}
                else:
                    weights = {
                        relay: incidence[relay] * max(1e-6, 1.0 - prior_second[relay])
                        for relay in relays
                    }
                allocation = _integer_allocation(weights, 16)
                for relay in relays:
                    for _ in range(allocation[relay]):
                        report(relay)
            else:
                for relay in relays:
                    report(relay)
                for _ in range(16 - len(relays)):
                    first, second = _joint_estimates(
                        sources, pools, relays, prior_first, prior_second, broadcast,
                        attempts, successes, visible, variant.prior_strength,
                    )
                    score = _adaptive_score(
                        variant.mode, sources, pools, relays, first, second, visible,
                    )
                    report(min(relays, key=lambda relay: (-score[relay], relay)))
            if sum(attempts.values()) != 16:
                raise ValueError("joint report allocation does not close")
            first, second = _joint_estimates(
                sources, pools, relays, prior_first, prior_second, broadcast,
                attempts, successes, visible, variant.prior_strength,
                force_visibility=force_visibility,
            )
            routes[phase_index, test] = _route(sources, pools, first, second)
            visible_count += sum(visible.values())
    suffix = _suffix_values(trace, sources, pools, relays, sink)
    name = f"joint_{variant.mode}_p{variant.prior_strength:g}"
    if force_visibility:
        name = f"diagnostic_report_free_visibility_{variant.mode}_p{variant.prior_strength:g}"
    if name_override is not None:
        name = name_override
    return PacketArm(
        name, _score_routes(routes, *suffix, sources), routes,
        visible_count / (len(phases) * len(trace.test_ids) * len(relays)),
        32, not force_visibility, True,
    )


def delayed_route_control(
    arm: PacketArm,
    trace: FlockLabPacketTrace,
    sources: tuple[int, ...], pools: Mapping[int, tuple[int, ...]],
    relays: tuple[int, ...], sink: int,
    prior_first: Mapping[tuple[int, int], float], prior_second: Mapping[int, float],
) -> PacketArm:
    initial = np.asarray(_route(sources, pools, prior_first, prior_second), dtype=int)
    routes = np.empty_like(arm.routes)
    routes[:, 0] = initial
    routes[:, 1:] = arm.routes[:, :-1]
    suffix = _suffix_values(trace, sources, pools, relays, sink)
    return PacketArm(
        "control_previous_test_routes", _score_routes(routes, *suffix, sources), routes,
        arm.report_visibility, arm.information_transmissions, arm.accounted, True,
    )


def diagnostic_arms(
    trace: FlockLabPacketTrace,
    sources: tuple[int, ...], pools: Mapping[int, tuple[int, ...]],
    relays: tuple[int, ...], sink: int,
    prior_first: Mapping[tuple[int, int], float], phases: tuple[int, ...],
) -> dict[str, PacketArm]:
    suffix_first, suffix_second = _suffix_values(trace, sources, pools, relays, sink)
    full_routes = np.empty((len(phases), len(trace.test_ids), len(sources)), dtype=int)
    second_routes = np.empty_like(full_routes)
    both_routes = np.empty_like(full_routes)
    for phase_index, _ in enumerate(phases):
        for test in range(len(trace.test_ids)):
            prefix_first = {
                (source, relay): float(trace.streams[test, source, relay, :32].mean())
                for source in sources for relay in pools[source]
            }
            prefix_second = {
                relay: float(trace.streams[test, relay, sink, :32].mean()) for relay in relays
            }
            full_routes[phase_index, test] = _route(
                sources, pools, prefix_first, prefix_second,
            )
            second_routes[phase_index, test] = _route(
                sources, pools, prior_first,
                {relay: float(suffix_second[relay][test]) for relay in relays},
            )
            both_routes[phase_index, test] = _route(
                sources, pools,
                {key: float(value[test]) for key, value in suffix_first.items()},
                {relay: float(value[test]) for relay, value in suffix_second.items()},
            )
    return {
        "diagnostic_full_prefix_both_hops": PacketArm(
            "diagnostic_full_prefix_both_hops",
            _score_routes(full_routes, suffix_first, suffix_second, sources), full_routes,
            1.0, 832, False, True,
        ),
        "oracle_exact_suffix_second_hop": PacketArm(
            "oracle_exact_suffix_second_hop",
            _score_routes(second_routes, suffix_first, suffix_second, sources), second_routes,
            0.0, 0, False, False,
        ),
        "oracle_exact_suffix_both_hops": PacketArm(
            "oracle_exact_suffix_both_hops",
            _score_routes(both_routes, suffix_first, suffix_second, sources), both_routes,
            0.0, 0, False, False,
        ),
    }


__all__ = [
    "JointVariant", "PacketArm", "TwoStageVariant", "delayed_route_control", "diagnostic_arms",
    "joint_report_arm", "second_hop_two_stage_arm", "second_hop_uniform_arm",
    "static_arm",
]
