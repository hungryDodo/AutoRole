"""Parallel adaptive receiver-set and matched-cost pilot orchestration."""

from __future__ import annotations

from typing import Mapping

import numpy as np

from autorole.data.flocklab_packet_trace import FlockLabPacketTrace
from autorole.data.flocklab_sky_trace import FlockLabSkyTrace
from autorole.data.p1r_flocklab_adaptive_receivers_config import AdaptiveReceiverConfig
from autorole.data.p1r_flocklab_adaptive_receivers_mechanisms import (
    AdaptiveReceiverArm,
    WORK_AXES,
    activation_plan,
    block_source_mask,
    exact_gain_scores,
    expected_gain_scores,
    fit_retry_source_order,
    fit_source_order,
    ranked_block_mask,
    roll_activation,
    roll_selective_retry,
    temporal_rotation_mask,
)
from autorole.data.p1r_flocklab_cross_month import (
    CrossMonthConfig,
    _block_interval,
    _case_slices,
    _improvement,
    fit_frozen_recipe,
)
from autorole.data.p1r_flocklab_opportunistic_config import OpportunisticPilotConfig
from autorole.data.p1r_flocklab_opportunistic_mechanisms import (
    ForwardingArm,
    priority_plans,
    roll_forwarding,
    roll_static_retry,
)
from autorole.data.p1r_flocklab_packet_semantics import _prior
from autorole.data.p1r_flocklab_persistent_probe import PersistentProbeConfig, _recipe_inputs


def _case_gains(
    reference: AdaptiveReceiverArm, candidate: AdaptiveReceiverArm, cases: int,
) -> list[float]:
    return [
        _improvement(
            float(reference.per_test_loss[start:stop].mean()),
            float(candidate.per_test_loss[start:stop].mean()),
        )
        for start, stop in _case_slices(reference.losses.shape[1], cases)
    ]


def _row(
    arm: AdaptiveReceiverArm, reference: AdaptiveReceiverArm, cases: int,
) -> dict[str, object]:
    gains = _case_gains(reference, arm, cases)
    work = arm.mean_work()
    reference_work = reference.mean_work()
    return {
        "name": arm.name,
        "causal": arm.causal,
        "selectable": arm.selectable,
        "boundary": arm.boundary,
        "mean_loss": arm.mean_loss,
        "relative_improvement_vs_always_k1": _improvement(
            reference.mean_loss, arm.mean_loss
        ),
        "case_relative_improvements": gains,
        "cases_at_or_above_five_percent": sum(value >= 0.05 for value in gains),
        "paired_block_95_interval": list(_block_interval(
            reference.per_test_loss, arm.per_test_loss,
            _case_slices(reference.losses.shape[1], cases),
        )),
        "phase_mean_losses": [float(row.mean()) for row in arm.losses],
        "per_test_losses": [float(value) for value in arm.per_test_loss],
        "mean_work_per_test_phase": work,
        "work_ratio_vs_always_k1": {
            axis: work[axis] / reference_work[axis]
            for axis in WORK_AXES if reference_work[axis] > 0
        },
    }


def _legacy_row(arm: ForwardingArm) -> dict[str, object]:
    denominator = arm.losses.shape[0] * arm.losses.shape[1]
    return {
        "name": arm.name,
        "mean_loss": arm.mean_loss,
        "phase_mean_losses": [float(row.mean()) for row in arm.losses],
        "per_test_losses": [float(value) for value in arm.per_test_loss],
        "mean_work_per_test_phase": {
            name: int(values.sum()) / denominator for name, values in arm.work
        },
        "boundary": arm.boundary,
    }


def _source_rows(
    node_ids: tuple[int, ...], fit_scores: np.ndarray, pilot_scores: np.ndarray,
) -> list[dict[str, object]]:
    fit_mean = fit_scores.mean(axis=(0, 1))
    pilot_mean = pilot_scores.mean(axis=(0, 1))
    order = fit_source_order(fit_scores)
    return [
        {
            "fit_rank": rank + 1,
            "source_node_id": node_ids[index],
            "fit_absolute_loss_reduction": float(fit_mean[index]),
            "consumed_pilot_absolute_loss_reduction": float(pilot_mean[index]),
        }
        for rank, index in enumerate(order)
    ]


def _overlap(mask: np.ndarray, selected: tuple[int, ...]) -> dict[str, float]:
    block = mask[..., 0]
    target = set(selected)
    counts = []
    for row in block.reshape(-1, block.shape[-1]):
        counts.append(len(target & set(np.flatnonzero(row))))
    return {
        "mean_selected_source_overlap": float(np.mean(counts)),
        "minimum_selected_source_overlap": int(min(counts)),
        "maximum_selected_source_overlap": int(max(counts)),
    }


def _task_signal(
    reference: AdaptiveReceiverArm,
    candidate: AdaptiveReceiverArm,
    config: AdaptiveReceiverConfig,
) -> tuple[bool, float, list[float], tuple[float, float]]:
    gain = _improvement(reference.mean_loss, candidate.mean_loss)
    cases = _case_gains(reference, candidate, config.cases)
    interval = _block_interval(
        reference.per_test_loss, candidate.per_test_loss,
        _case_slices(reference.losses.shape[1], config.cases),
    )
    passed = (
        gain >= config.minimum_improvement
        and sum(value >= config.minimum_improvement for value in cases)
        >= config.minimum_case_wins
        and interval[0] > 0
    )
    return passed, gain, cases, interval


def _adaptive_signal(
    static: AdaptiveReceiverArm,
    dynamic: AdaptiveReceiverArm,
    config: AdaptiveReceiverConfig,
) -> tuple[bool, float, list[float], tuple[float, float]]:
    gain = _improvement(static.mean_loss, dynamic.mean_loss)
    cases = _case_gains(static, dynamic, config.cases)
    interval = _block_interval(
        static.per_test_loss, dynamic.per_test_loss,
        _case_slices(static.losses.shape[1], config.cases),
    )
    passed = (
        gain >= config.minimum_adaptive_improvement
        and sum(value >= config.minimum_adaptive_improvement for value in cases)
        >= config.minimum_adaptive_case_wins
        and interval[0] > 0
    )
    return passed, gain, cases, interval


def run_adaptive_receiver_pilot(
    july: FlockLabSkyTrace,
    aggregates: Mapping[str, FlockLabSkyTrace],
    packets: Mapping[str, FlockLabPacketTrace],
    base: PersistentProbeConfig,
    parent: OpportunisticPilotConfig,
    config: AdaptiveReceiverConfig,
) -> dict[str, object]:
    config.validate()
    parent.validate()
    base.validate()
    months = ("2019-10", "2019-11", "2019-12")
    if tuple(aggregates) != months or tuple(packets) != months:
        raise ValueError("adaptive receiver month order changed")
    expected = dict(config.retained_tests)
    if len(july.test_ids) != expected["2019-07"]:
        raise ValueError("adaptive receiver July denominator changed")
    for month in months:
        if (
            len(aggregates[month].test_ids) != expected[month]
            or packets[month].test_ids != aggregates[month].test_ids
        ):
            raise ValueError("adaptive receiver packet denominator changed")
    recipe, development = fit_frozen_recipe(july, CrossMonthConfig())
    if len(recipe.sources) != config.sources:
        raise ValueError("adaptive receiver source count changed")
    pools, _, _ = _recipe_inputs(july, recipe, base)
    relays = tuple(sorted({relay for pool in pools.values() for relay in pool}))
    offsets = config.offsets
    fit_prior = _prior(
        (july, aggregates["2019-10"]), recipe.sources, pools, relays, recipe.sink,
    )
    pilot_prior = _prior(
        (july, aggregates["2019-10"], aggregates["2019-11"]),
        recipe.sources, pools, relays, recipe.sink,
    )
    fit_plans = priority_plans(
        packets["2019-11"], recipe.sources, pools, relays, recipe.sink,
        *fit_prior, offsets,
    )
    pilot_plans = priority_plans(
        packets["2019-12"], recipe.sources, pools, relays, recipe.sink,
        *pilot_prior, offsets,
    )
    fit_k1 = fit_plans["selected_two_stage_32_k1"]
    fit_k2 = fit_plans["selected_two_stage_32_k2"]
    pilot_k1 = pilot_plans["selected_two_stage_32_k1"]
    pilot_k2 = pilot_plans["selected_two_stage_32_k2"]
    fit_exact = exact_gain_scores(
        packets["2019-11"], fit_k1, fit_k2, recipe.sources, recipe.sink, offsets,
    )
    pilot_exact = exact_gain_scores(
        packets["2019-12"], pilot_k1, pilot_k2, recipe.sources, recipe.sink, offsets,
    )
    static_order = fit_source_order(fit_exact)
    retry_order = fit_retry_source_order(
        packets["2019-11"], fit_k1, recipe.sources, recipe.sink, offsets,
    )
    causal_scores = expected_gain_scores(
        packets["2019-12"], recipe.sources, pools, relays, recipe.sink,
        pilot_prior[0], pilot_prior[1], offsets, pilot_k1, pilot_k2,
        current_prefix=True,
    )
    history_scores = expected_gain_scores(
        packets["2019-12"], recipe.sources, pools, relays, recipe.sink,
        pilot_prior[0], pilot_prior[1], offsets, pilot_k1, pilot_k2,
        current_prefix=False,
    )
    arms: dict[str, AdaptiveReceiverArm] = {}
    masks: dict[str, np.ndarray] = {}
    shape = pilot_k1.orders.shape[:3]
    for budget in config.budgets:
        candidates = {
            f"fit_static_m{budget}": (
                block_source_mask(shape, static_order[:budget]), True, True,
                "full_2019_11_suffix_fit_then_frozen",
            ),
            f"causal_expected_m{budget}": (
                ranked_block_mask(causal_scores, budget), True, True,
                "current_32_probe_analytic_anypath_score",
            ),
            f"history_expected_m{budget}": (
                ranked_block_mask(history_scores, budget), True, True,
                "past_month_anypath_score_with_matched_dummy_probes",
            ),
            f"temporal_rotation_m{budget}": (
                temporal_rotation_mask(shape, budget), True, True,
                "deterministic_equal_budget_temporal_control",
            ),
            f"suffix_oracle_m{budget}": (
                ranked_block_mask(pilot_exact, budget), False, False,
                "current_suffix_post_outcome_source_allocation_oracle",
            ),
        }
        for name, (mask, causal, selectable, boundary) in candidates.items():
            masks[name] = mask
            plan = activation_plan(
                name, pilot_k1, pilot_k2, mask, causal=causal,
                selectable=selectable, boundary=boundary,
            )
            arms[f"{name}_perfect_priority"] = roll_activation(
                packets["2019-12"], plan, recipe.sources, recipe.sink, offsets,
            )
        arms[f"fit_retry_m{budget}"] = roll_selective_retry(
            f"fit_retry_m{budget}", packets["2019-12"], pilot_k1,
            recipe.sources, recipe.sink, offsets, retry_order[:budget],
        )
    primary_budget = config.primary_budget
    for family in ("fit_static", "causal_expected"):
        key = f"{family}_m{primary_budget}"
        plan = activation_plan(
            key, pilot_k1, pilot_k2, masks[key], causal=True, selectable=True,
            boundary="native_suppression_sensitivity",
        )
        for suppression in ("native_link_hearing", "no_suppression_flood"):
            arms[f"{key}_{suppression}"] = roll_activation(
                packets["2019-12"], plan, recipe.sources, recipe.sink,
                offsets, suppression=suppression,
            )
    reference = arms["fit_static_m0_perfect_priority"]
    primary = arms[f"fit_static_m{primary_budget}_perfect_priority"]
    causal = arms[f"causal_expected_m{primary_budget}_perfect_priority"]
    always_k2 = arms["fit_static_m16_perfect_priority"]
    retry = arms[f"fit_retry_m{primary_budget}"]
    task_pass, task_gain, case_gains, interval = _task_signal(reference, primary, config)
    causal_pass, causal_gain, causal_cases, causal_interval = _adaptive_signal(
        primary, causal, config
    )
    oracle = arms[f"suffix_oracle_m{primary_budget}_perfect_priority"]
    oracle_pass, oracle_gain, oracle_cases, oracle_interval = _adaptive_signal(
        primary, oracle, config
    )
    extra_reduction = 1.0 - (
        primary.mean_work()["backup_listen_windows"]
        / always_k2.mean_work()["backup_listen_windows"]
    )
    if task_pass and extra_reduction >= config.extra_listen_reduction:
        if causal_pass:
            decision = "PROMOTE_CAUSAL_COST_AWARE_RECEIVER_SET_TO_COORDINATION_MODEL"
        elif not oracle_pass:
            decision = "CLOSE_BLOCK_DYNAMIC_RECEIVER_SET_RETAIN_STATIC_NETWORK_CONTROL"
        else:
            decision = "REWORK_BLOCK_DYNAMIC_RECEIVER_SET_INFORMATION_STATE"
    else:
        decision = "CLOSE_SELECTIVE_RECEIVER_SET_ON_CONSUMED_PACKET_TASK"
    legacy_k3 = roll_forwarding(
        "always_k3", packets["2019-12"],
        pilot_plans["selected_two_stage_32_k3"], recipe.sources, recipe.sink, offsets,
    )
    legacy_retry3 = roll_static_retry(
        "static_retry3", packets["2019-12"], pilot_k1,
        recipe.sources, recipe.sink, offsets, 3,
    )
    fit_mean = fit_exact.mean(axis=(0, 1))
    pilot_mean = pilot_exact.mean(axis=(0, 1))
    top = static_order[:primary_budget]
    return {
        "schema": "autorole.flocklab_native_adaptive_receiver_set_result.v1",
        "task_id": config.task_id,
        "decision": decision,
        "selection": {
            "month": "2019-11",
            "fit_source_order_node_ids": [july.node_ids[index] for index in static_order],
            "fit_retry_source_order_node_ids": [july.node_ids[index] for index in retry_order],
            "source_rows": _source_rows(
                tuple(july.node_ids[index] for index in recipe.sources), fit_exact, pilot_exact,
            ),
            "primary_budget_was_inspected_on_consumed_december": True,
        },
        "consumed_pilot": {
            "month": "2019-12",
            "reference": reference.name,
            "primary": primary.name,
            "arms": {
                name: _row(arm, reference, config.cases)
                for name, arm in sorted(arms.items())
            },
            "legacy_whole_controls": {
                "always_k3": _legacy_row(legacy_k3),
                "static_retry3": _legacy_row(legacy_retry3),
            },
            "gate": {
                "task_signal": task_pass,
                "mean_task_gain": task_gain,
                "case_gains": case_gains,
                "cases_at_or_above_threshold": sum(
                    value >= config.minimum_improvement for value in case_gains
                ),
                "paired_block_95_interval": list(interval),
                "extra_backup_listening_reduction_vs_always_k2": extra_reduction,
                "required_extra_listening_reduction": config.extra_listen_reduction,
                "task_and_listening_gate": bool(
                    task_pass and extra_reduction >= config.extra_listen_reduction
                ),
                "adaptive_over_fit_static": {
                    "minimum_improvement": config.minimum_adaptive_improvement,
                    "minimum_case_wins": config.minimum_adaptive_case_wins,
                    "causal_pass": causal_pass,
                    "causal_gain": causal_gain,
                    "causal_case_gains": causal_cases,
                    "causal_paired_block_95_interval": list(causal_interval),
                    "block_oracle_pass": oracle_pass,
                    "block_oracle_gain": oracle_gain,
                    "block_oracle_case_gains": oracle_cases,
                    "block_oracle_paired_block_95_interval": list(oracle_interval),
                },
                "whole_work_is_scalarized": False,
            },
        },
        "root_cause": {
            "top_fit_sources_share_of_december_k2_absolute_gain": float(
                pilot_mean[list(top)].sum() / pilot_mean.sum()
            ),
            "fit_to_pilot_source_gain_pearson": float(np.corrcoef(fit_mean, pilot_mean)[0, 1]),
            "causal_expected_vs_static_primary_gain": _improvement(
                primary.mean_loss, causal.mean_loss
            ),
            "temporal_rotation_vs_static_primary_gain": _improvement(
                primary.mean_loss,
                arms[f"temporal_rotation_m{primary_budget}_perfect_priority"].mean_loss,
            ),
            "suffix_oracle_vs_static_primary_gain": _improvement(
                primary.mean_loss,
                arms[f"suffix_oracle_m{primary_budget}_perfect_priority"].mean_loss,
            ),
            "selective_retry_vs_static_primary_gain": _improvement(
                primary.mean_loss, retry.mean_loss,
            ),
            "causal_static_source_overlap": _overlap(masks[
                f"causal_expected_m{primary_budget}"
            ], top),
            "perfect_vs_native_suppression_relay_tx_delta": (
                arms[f"fit_static_m{primary_budget}_native_link_hearing"].mean_work()[
                    "realized_relay_tx"
                ] - primary.mean_work()["realized_relay_tx"]
            ),
            "native_suppression_duplicate_sink_rx": arms[
                f"fit_static_m{primary_budget}_native_link_hearing"
            ].mean_work()["duplicate_sink_rx"],
        },
        "recipe": {
            "sink_node_id": july.node_ids[recipe.sink],
            "source_node_ids": [july.node_ids[index] for index in recipe.sources],
            "candidate_pool_node_ids": {
                str(july.node_ids[source]): [july.node_ids[relay] for relay in pools[source]]
                for source in recipe.sources
            },
            "development": development,
        },
        "boundaries": {
            "all_results_consumed_exploratory": True,
            "december_previously_inspected": True,
            "native_simultaneous_reception_only_on_first_hop": True,
            "second_hop_and_suppression_links_are_counterfactual_templates": True,
            "selective_retry_reuses_overlapping_suffix_bits": True,
            "joint_realized_multihop_timeline": False,
            "collision_airtime_latency_energy_measured": False,
            "january_or_later_opened": False,
            "learner_simulator_firmware_hardware_used": False,
        },
    }


__all__ = ["run_adaptive_receiver_pilot"]
