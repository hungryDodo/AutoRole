"""Parallel native-packet/root-cause matrix on consumed FlockLab months."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from itertools import combinations
import math
from typing import Mapping

import numpy as np

from autorole.data.flocklab_packet_trace import FlockLabPacketTrace
from autorole.data.flocklab_sky_trace import FlockLabSkyTrace
from autorole.data.p1r_flocklab_cross_month import (
    CrossMonthConfig,
    _block_interval,
    _case_slices,
    _improvement,
    fit_frozen_recipe,
)
from autorole.data.p1r_flocklab_packet_mechanisms import (
    JointVariant,
    PacketArm,
    TwoStageVariant,
    delayed_route_control,
    diagnostic_arms,
    joint_report_arm,
    second_hop_two_stage_arm,
    second_hop_uniform_arm,
    static_arm,
)
from autorole.data.p1r_flocklab_packet_semantics_config import PacketSemanticsConfig
from autorole.data.p1r_flocklab_persistent_probe import PersistentProbeConfig, _recipe_inputs


def _prior(
    aggregates: tuple[FlockLabSkyTrace, ...],
    sources: tuple[int, ...], pools: Mapping[int, tuple[int, ...]],
    relays: tuple[int, ...], sink: int,
) -> tuple[dict[tuple[int, int], float], dict[int, float]]:
    if not aggregates or any(row.node_ids != aggregates[0].node_ids for row in aggregates):
        raise ValueError("packet-semantics prior aggregates are not aligned")
    values = np.concatenate(tuple(row.prr for row in aggregates), axis=0)
    first = {
        (source, relay): float(values[:, source, relay].mean())
        for source in sources for relay in pools[source]
    }
    second = {relay: float(values[:, relay, sink].mean()) for relay in relays}
    return first, second


def _two_stage_variants(config: PacketSemanticsConfig) -> tuple[TwoStageVariant, ...]:
    return tuple(
        TwoStageVariant(count, mode, width, strength)
        for count in config.two_stage_counts
        for mode in config.two_stage_modes
        for width in config.two_stage_widths
        for strength in config.two_stage_prior_strengths
    )


def _joint_variants(config: PacketSemanticsConfig) -> tuple[JointVariant, ...]:
    return tuple(
        JointVariant(mode, strength)
        for mode in config.fixed_modes + config.adaptive_modes
        for strength in config.prior_strengths
    )


def _arm_row(arm: PacketArm) -> dict[str, object]:
    return {
        "name": arm.name,
        "mean_loss": arm.mean_loss,
        "phase_mean_losses": [float(row.mean()) for row in arm.losses],
        "report_visibility": arm.report_visibility,
        "information_transmissions_per_test": arm.information_transmissions,
        "work_accounted": arm.accounted,
        "causal": arm.causal,
    }


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1)
        start = stop
    return ranks


def _correlation(left: np.ndarray, right: np.ndarray, *, ranked: bool = False) -> float:
    x = _rankdata(left) if ranked else left
    y = _rankdata(right) if ranked else right
    if np.std(x) == 0 or np.std(y) == 0:
        raise ValueError("packet-semantics correlation is undefined")
    return float(np.corrcoef(x, y)[0, 1])


def _stream_diagnostics(
    trace: FlockLabPacketTrace,
    sources: tuple[int, ...], pools: Mapping[int, tuple[int, ...]],
    relays: tuple[int, ...], sink: int,
) -> dict[str, object]:
    edges = tuple(sorted(
        {(source, relay) for source in sources for relay in pools[source]}
        | {(relay, sink) for relay in relays}
    ))
    arrays = np.asarray([trace.streams[:, source, receiver] for source, receiver in edges])
    prefix = arrays[:, :, :32].mean(axis=2).reshape(-1)
    suffix = arrays[:, :, 32:].mean(axis=2).reshape(-1)
    transitions = float(np.not_equal(arrays[:, :, 1:], arrays[:, :, :-1]).sum())
    probability = arrays.mean(axis=2)
    iid_expected = float((99.0 * 2.0 * probability * (1.0 - probability)).sum())
    return {
        "month": trace.month,
        "edges": len(edges),
        "edge_tests": len(prefix),
        "prefix_suffix_pearson": _correlation(prefix, suffix),
        "prefix_suffix_spearman": _correlation(prefix, suffix, ranked=True),
        "observed_packet_transitions": int(transitions),
        "iid_expected_packet_transitions": iid_expected,
        "transition_to_iid_ratio": transitions / iid_expected,
        "interpretation": "ratio_below_one_means_native_outcomes_are_more_bursty_than_iid_at_equal_prr",
    }


def _route_metrics(arm: PacketArm, oracle: PacketArm) -> dict[str, object]:
    if arm.routes.shape != oracle.routes.shape:
        raise ValueError("packet route diagnostic arrays are not aligned")
    change_denominator = arm.routes.shape[0] * max(0, arm.routes.shape[1] - 1) * arm.routes.shape[2]
    changes = int(np.not_equal(arm.routes[:, 1:], arm.routes[:, :-1]).sum())
    counts = Counter(int(value) for value in arm.routes.reshape(-1))
    return {
        "agreement_with_exact_both_hop_oracle": float(np.mean(arm.routes == oracle.routes)),
        "selection_change_rate": changes / change_denominator,
        "relay_selection_counts_by_index": {str(key): counts[key] for key in sorted(counts)},
    }


def _risk_metrics(
    losses: np.ndarray, thresholds: Mapping[str, float], tail_fractions: tuple[float, ...],
) -> dict[str, object]:
    values = np.asarray(losses, dtype=float)
    rows = {}
    for name, threshold in thresholds.items():
        excess = np.maximum(values - threshold, 0.0)
        rows[name] = {
            "threshold": threshold,
            "failure_count": int(np.count_nonzero(values > threshold)),
            "failure_rate": float(np.mean(values > threshold)),
            "mean_excess": float(excess.mean()),
            "conditional_mean_excess": float(excess[excess > 0].mean()) if np.any(excess > 0) else 0.0,
        }
    cvar = {}
    ordered = np.sort(values)[::-1]
    for fraction in tail_fractions:
        count = max(1, math.ceil(len(values) * fraction))
        cvar[f"top_{fraction:g}"] = float(ordered[:count].mean())
    return {"sla": rows, "empirical_tail_mean": cvar}


def _validation_row(
    arm: PacketArm, reference: PacketArm, oracle: PacketArm,
    thresholds: Mapping[str, float], config: PacketSemanticsConfig,
) -> dict[str, object]:
    per_test = arm.per_test_loss
    reference_test = reference.per_test_loss
    cases = _case_slices(len(per_test), config.cases)
    case_gains = [
        _improvement(
            float(reference_test[start:stop].mean()), float(per_test[start:stop].mean()),
        )
        for start, stop in cases
    ]
    return {
        **_arm_row(arm),
        "absolute_loss_change_vs_reference": arm.mean_loss - reference.mean_loss,
        "relative_improvement_vs_reference": _improvement(reference.mean_loss, arm.mean_loss),
        "paired_block_95_interval": list(_block_interval(reference_test, per_test, cases)),
        "case_relative_improvements": case_gains,
        "cases_at_or_above_five_percent": sum(value >= config.min_improvement for value in case_gains),
        "per_test_losses": [float(value) for value in per_test],
        "risk": _risk_metrics(per_test, thresholds, config.tail_fractions),
        "route": _route_metrics(arm, oracle),
    }


def _listener_loss(trace: FlockLabPacketTrace, sources: tuple[int, ...], listeners: tuple[int, ...], part: slice) -> np.ndarray:
    losses = np.empty(len(trace.test_ids), dtype=float)
    for test in range(len(trace.test_ids)):
        missed = []
        for source in sources:
            available = tuple(listener for listener in listeners if listener != source)
            if not available:
                missed.extend([1.0] * len(range(*part.indices(100))))
                continue
            received = np.max(trace.streams[test, source, available, part], axis=0)
            missed.extend((1 - received).tolist())
        losses[test] = float(np.mean(missed))
    return losses


def _listener_counterexample(
    selection: FlockLabPacketTrace, validation: FlockLabPacketTrace,
    sources: tuple[int, ...], ks: tuple[int, ...] = (1, 2),
) -> dict[str, object]:
    rows = {}
    # Dedicated listeners cannot listen while their own source slot transmits. Keeping
    # the listener pool disjoint from the fit-selected source roster avoids silently
    # changing the denominator for whichever listener happens to be selected.
    candidates = tuple(node for node in range(len(selection.node_ids)) if node not in sources)
    for k in ks:
        subsets = tuple(combinations(candidates, k))
        static_subset = min(
            subsets,
            key=lambda subset: (float(_listener_loss(selection, sources, subset, slice(32, 100)).mean()), subset),
        )
        static = _listener_loss(validation, sources, static_subset, slice(32, 100))
        prefix_losses = {
            subset: _listener_loss(validation, sources, subset, slice(0, 32)) for subset in subsets
        }
        suffix_losses = {
            subset: _listener_loss(validation, sources, subset, slice(32, 100)) for subset in subsets
        }
        prefix_selected = np.asarray([
            suffix_losses[min(subsets, key=lambda subset: (prefix_losses[subset][test], subset))][test]
            for test in range(len(validation.test_ids))
        ])
        suffix_oracle = np.asarray([
            min(suffix_losses[subset][test] for subset in subsets)
            for test in range(len(validation.test_ids))
        ])
        rows[f"k{k}"] = {
            "fit_selected_listener_node_ids": [selection.node_ids[index] for index in static_subset],
            "validation_static_missed_packet_rate": float(static.mean()),
            "validation_all_prefix_current_selection_missed_packet_rate": float(prefix_selected.mean()),
            "validation_suffix_oracle_missed_packet_rate": float(suffix_oracle.mean()),
            "prefix_selection_improvement": _improvement(float(static.mean()), float(prefix_selected.mean())),
            "suffix_oracle_improvement": _improvement(float(static.mean()), float(suffix_oracle.mean())),
        }
    return {
        "task": "global_listener_subset_native_packet_coverage",
        "status": "unaccounted_current_prefix_root_cause_diagnostic",
        "rows": rows,
    }


def _observation_control_trace(
    trace: FlockLabPacketTrace,
    sources: tuple[int, ...], pools: Mapping[int, tuple[int, ...]],
    relays: tuple[int, ...], sink: int, *, kind: str,
) -> FlockLabPacketTrace:
    streams = trace.streams.copy()
    if kind == "relay_identity_remap":
        mapping = {relay: relays[(index + 1) % len(relays)] for index, relay in enumerate(relays)}
        for source in sources:
            for relay in pools[source]:
                streams[:, source, relay, :] = trace.streams[:, source, mapping[relay], :]
        for relay in relays:
            streams[:, relay, sink, :] = trace.streams[:, mapping[relay], sink, :]
    elif kind == "independent_edge_prefix_rotation":
        edges = {(source, relay) for source in sources for relay in pools[source]}
        edges |= {(relay, sink) for relay in relays}
        for source, receiver in edges:
            offset = 1 + (source * 11 + receiver * 17) % 31
            streams[:, source, receiver, :32] = np.roll(
                trace.streams[:, source, receiver, :32], offset, axis=1,
            )
    else:
        raise ValueError("unknown packet observation control")
    return FlockLabPacketTrace(
        test_ids=trace.test_ids,
        node_ids=trace.node_ids,
        streams=streams,
        audit={**trace.audit, "observation_control": kind},
    )


def run_packet_semantics_matrix(
    july: FlockLabSkyTrace,
    aggregates: Mapping[str, FlockLabSkyTrace],
    packets: Mapping[str, FlockLabPacketTrace],
    base: PersistentProbeConfig,
    config: PacketSemanticsConfig,
) -> dict[str, object]:
    config.validate()
    base.validate()
    expected = dict(config.packet_months)
    if tuple(aggregates) != tuple(expected) or tuple(packets) != tuple(expected):
        raise ValueError("packet-semantics month order changed")
    for month, count in expected.items():
        if len(aggregates[month].test_ids) != count or packets[month].test_ids != aggregates[month].test_ids:
            raise ValueError("packet-semantics month denominator changed")
    recipe, development = fit_frozen_recipe(july, CrossMonthConfig())
    pools, _, _ = _recipe_inputs(july, recipe, base)
    relays = tuple(sorted({relay for pool in pools.values() for relay in pool}))
    if tuple(july.node_ids[relay] for relay in relays) != config.relay_node_ids:
        raise ValueError("packet-semantics relay identity changed")
    incidence = Counter(relay for pool in pools.values() for relay in pool)
    selection_prior = _prior(
        (july, aggregates["2019-10"]), recipe.sources, pools, relays, recipe.sink,
    )
    validation_prior = _prior(
        (july, aggregates["2019-10"], aggregates["2019-11"]),
        recipe.sources, pools, relays, recipe.sink,
    )
    phases = config.phase_offsets
    selection_trace = packets["2019-11"]
    selection_uniform = second_hop_uniform_arm(
        selection_trace, recipe.sources, pools, relays, recipe.sink,
        selection_prior[0], phases,
    )
    two_stage_rows = tuple(
        (
            second_hop_two_stage_arm(
                selection_trace, recipe.sources, pools, relays, recipe.sink,
                *selection_prior, phases, variant,
            ),
            variant,
        )
        for variant in _two_stage_variants(config)
    )
    selected_two_stage_arm, selected_two_stage = min(
        two_stage_rows, key=lambda row: (row[0].mean_loss, row[1]),
    )
    reference_name = min(
        (selection_uniform, selected_two_stage_arm), key=lambda arm: (arm.mean_loss, arm.name),
    ).name
    joint_rows = tuple(
        (
            joint_report_arm(
                selection_trace, recipe.sources, pools, relays, recipe.sink,
                *selection_prior, incidence, phases, variant,
            ),
            variant,
        )
        for variant in _joint_variants(config)
    )
    selected_joint_arm, selected_joint = min(
        joint_rows, key=lambda row: (row[0].mean_loss, row[1]),
    )

    def reference_for(month: str, prior: tuple[dict, dict]) -> PacketArm:
        trace = packets[month]
        if reference_name == "second_hop_uniform_32":
            return second_hop_uniform_arm(
                trace, recipe.sources, pools, relays, recipe.sink, prior[0], phases,
            )
        return second_hop_two_stage_arm(
            trace, recipe.sources, pools, relays, recipe.sink, *prior, phases,
            selected_two_stage,
        )

    october_prior = _prior((july,), recipe.sources, pools, relays, recipe.sink)
    fit_reference_losses = np.concatenate((
        reference_for("2019-10", october_prior).per_test_loss,
        (selection_uniform if reference_name == selection_uniform.name else selected_two_stage_arm).per_test_loss,
    ))
    thresholds = {
        f"q{int(quantile * 100)}": float(np.quantile(fit_reference_losses, quantile))
        for quantile in config.sla_quantiles
    }
    validation_trace = packets["2019-12"]
    reference = reference_for("2019-12", validation_prior)
    uniform = second_hop_uniform_arm(
        validation_trace, recipe.sources, pools, relays, recipe.sink,
        validation_prior[0], phases,
    )
    two_stage = second_hop_two_stage_arm(
        validation_trace, recipe.sources, pools, relays, recipe.sink,
        *validation_prior, phases, selected_two_stage,
    )
    candidate = joint_report_arm(
        validation_trace, recipe.sources, pools, relays, recipe.sink,
        *validation_prior, incidence, phases, selected_joint,
    )
    static = static_arm(
        validation_trace, recipe.sources, pools, relays, recipe.sink,
        *validation_prior, phases,
    )
    diagnostics = diagnostic_arms(
        validation_trace, recipe.sources, pools, relays, recipe.sink,
        validation_prior[0], phases,
    )
    report_free = joint_report_arm(
        validation_trace, recipe.sources, pools, relays, recipe.sink,
        *validation_prior, incidence, phases, selected_joint, force_visibility=True,
    )
    diagnostics[report_free.name] = report_free
    relay_remap = joint_report_arm(
        validation_trace, recipe.sources, pools, relays, recipe.sink,
        *validation_prior, incidence, phases, selected_joint,
        observation_trace=_observation_control_trace(
            validation_trace, recipe.sources, pools, relays, recipe.sink,
            kind="relay_identity_remap",
        ),
        name_override="control_relay_identity_remap",
    )
    packet_rotation = joint_report_arm(
        validation_trace, recipe.sources, pools, relays, recipe.sink,
        *validation_prior, incidence, phases, selected_joint,
        observation_trace=_observation_control_trace(
            validation_trace, recipe.sources, pools, relays, recipe.sink,
            kind="independent_edge_prefix_rotation",
        ),
        name_override="control_independent_edge_prefix_rotation",
    )
    delayed = delayed_route_control(
        candidate, validation_trace, recipe.sources, pools, relays, recipe.sink,
        *validation_prior,
    )
    diagnostics.update({
        relay_remap.name: relay_remap,
        packet_rotation.name: packet_rotation,
        delayed.name: delayed,
    })
    oracle = diagnostics["oracle_exact_suffix_both_hops"]
    selected_validation = {arm.name: arm for arm in (static, uniform, two_stage, candidate)}
    all_joint_validation = tuple(
        joint_report_arm(
            validation_trace, recipe.sources, pools, relays, recipe.sink,
            *validation_prior, incidence, phases, variant,
        )
        for variant in _joint_variants(config)
    )
    validation_rows = {
        name: _validation_row(arm, reference, oracle, thresholds, config)
        for name, arm in {**selected_validation, **diagnostics}.items()
    }
    candidate_row = validation_rows[candidate.name]
    oracle_gain = _improvement(reference.mean_loss, oracle.mean_loss)
    checks = {
        "selected_candidate_improvement": candidate_row["relative_improvement_vs_reference"] >= config.min_improvement,
        "selected_candidate_case_wins": candidate_row["cases_at_or_above_five_percent"] >= config.min_case_wins,
        "selected_candidate_positive_interval": candidate_row["paired_block_95_interval"][0] > 0,
        "exact_information_work": candidate.information_transmissions == reference.information_transmissions == 32,
        "both_hop_oracle_headroom": oracle_gain >= config.min_oracle_headroom,
    }
    if all(checks.values()):
        decision = "PROMOTE_NATIVE_PACKET_ACQUISITION"
    elif checks["both_hop_oracle_headroom"]:
        decision = "REWORK_PARTIAL_FEEDBACK_TWO_HOP_ACQUISITION"
    else:
        decision = "CLOSE_FLOCKLAB_ROUTING_TASK"
    return {
        "schema": "autorole.flocklab_native_packet_semantics_matrix_result.v1",
        "task_id": config.task_id,
        "decision": decision,
        "root_cause_question": "data_semantics_vs_task_saturation_vs_partial_feedback_vs_selector_strength",
        "selection": {
            "month": "2019-11",
            "strong_reference_name": reference_name,
            "selected_two_stage_variant": asdict(selected_two_stage),
            "selected_joint_variant": asdict(selected_joint),
            "two_stage_variants": [_arm_row(arm) for arm, _ in two_stage_rows],
            "joint_variants": [_arm_row(arm) for arm, _ in joint_rows],
        },
        "validation": {
            "month": "2019-12",
            "sla_threshold_fit_months": ["2019-10", "2019-11"],
            "sla_thresholds": thresholds,
            "reference_name": reference.name,
            "selected_candidate_name": candidate.name,
            "selected_and_diagnostic_arms": validation_rows,
            "all_joint_variant_summaries": [_arm_row(arm) for arm in all_joint_validation],
            "checks": checks,
            "decision": decision,
        },
        "root_cause_decomposition": {
            "static_to_strong_reference": _improvement(static.mean_loss, reference.mean_loss),
            "strong_reference_to_selected_joint": _improvement(reference.mean_loss, candidate.mean_loss),
            "selected_joint_to_report_free_visibility": _improvement(candidate.mean_loss, report_free.mean_loss),
            "strong_reference_to_exact_second_hop": _improvement(
                reference.mean_loss, diagnostics["oracle_exact_suffix_second_hop"].mean_loss,
            ),
            "exact_second_to_exact_both_hops": _improvement(
                diagnostics["oracle_exact_suffix_second_hop"].mean_loss, oracle.mean_loss,
            ),
            "full_prefix_to_exact_both_hops": _improvement(
                diagnostics["diagnostic_full_prefix_both_hops"].mean_loss, oracle.mean_loss,
            ),
        },
        "native_stream_diagnostics": {
            month: _stream_diagnostics(packets[month], recipe.sources, pools, relays, recipe.sink)
            for month in ("2019-11", "2019-12")
        },
        "listener_task_counterexample": _listener_counterexample(
            packets["2019-11"], packets["2019-12"], recipe.sources,
        ),
        "recipe": {
            "sink_node_id": july.node_ids[recipe.sink],
            "source_node_ids": [july.node_ids[index] for index in recipe.sources],
            "candidate_pool_node_ids": {
                str(july.node_ids[source]): [july.node_ids[relay] for relay in pools[source]]
                for source in recipe.sources
            },
            "development": development,
        },
        "work_and_boundaries": {
            "legal_arm_information_transmissions_per_test": config.information_transmissions,
            "joint_breakdown": {
                "source_broadcasts": config.source_broadcasts,
                "relay_reports": config.relay_reports,
            },
            "modeled_total_link_transmissions": config.total_modeled_transmissions,
            "full_prefix_both_hop_diagnostic_transmissions": 832,
            "listener_rx_ack_latency_and_energy_accounted": False,
            "recorded_multihop_packets": False,
            "all_data_consumed_exploratory": True,
            "january_or_later_opened": False,
            "learner_simulator_hardware_used": False,
        },
    }


__all__ = ["run_packet_semantics_matrix"]
