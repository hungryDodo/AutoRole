"""Parallel packet-timescale ACK/lease ceiling on consumed native traces."""

from __future__ import annotations

from typing import Mapping

import numpy as np

from autorole.data.flocklab_packet_trace import FlockLabPacketTrace
from autorole.data.flocklab_sky_trace import FlockLabSkyTrace
from autorole.data.p1r_flocklab_adaptive_receivers_config import AdaptiveReceiverConfig
from autorole.data.p1r_flocklab_adaptive_receivers_mechanisms import (
    AdaptiveReceiverArm,
    WORK_AXES,
    block_source_mask,
    exact_gain_scores,
    fit_retry_source_order,
    fit_source_order,
    roll_selective_retry,
)
from autorole.data.p1r_flocklab_burst_feedback_config import BurstFeedbackConfig
from autorole.data.p1r_flocklab_burst_feedback_mechanisms import (
    BurstFeedbackArm,
    FEEDBACK_WORK_AXES,
    causal_ack_lease_mask,
    exact_packet_oracle_mask,
    packet_delivery_bits,
    roll_burst_mask,
)
from autorole.data.p1r_flocklab_cross_month import (
    CrossMonthConfig,
    _block_interval,
    _case_slices,
    _improvement,
    fit_frozen_recipe,
)
from autorole.data.p1r_flocklab_opportunistic_config import OpportunisticPilotConfig
from autorole.data.p1r_flocklab_opportunistic_mechanisms import priority_plans
from autorole.data.p1r_flocklab_packet_semantics import _prior
from autorole.data.p1r_flocklab_persistent_probe import PersistentProbeConfig, _recipe_inputs


def _case_gains(
    reference: AdaptiveReceiverArm,
    candidate: AdaptiveReceiverArm,
    cases: int,
) -> list[float]:
    return [
        _improvement(
            float(reference.per_test_loss[start:stop].mean()),
            float(candidate.per_test_loss[start:stop].mean()),
        )
        for start, stop in _case_slices(reference.losses.shape[1], cases)
    ]


def _task_gate(
    reference: AdaptiveReceiverArm,
    candidate: AdaptiveReceiverArm,
    config: BurstFeedbackConfig,
) -> dict[str, object]:
    gain = _improvement(reference.mean_loss, candidate.mean_loss)
    cases = _case_gains(reference, candidate, config.cases)
    interval = _block_interval(
        reference.per_test_loss,
        candidate.per_test_loss,
        _case_slices(reference.losses.shape[1], config.cases),
    )
    passed = bool(
        gain >= config.minimum_gain
        and sum(value >= config.minimum_gain for value in cases)
        >= config.minimum_case_wins
        and interval[0] > 0
    )
    return {
        "pass": passed,
        "gain_over_fit_static": gain,
        "case_gains": cases,
        "cases_at_or_above_five_percent": sum(
            value >= config.minimum_gain for value in cases
        ),
        "paired_block_95_interval": list(interval),
    }


def _row(
    value: BurstFeedbackArm,
    reference: AdaptiveReceiverArm,
    config: BurstFeedbackConfig,
) -> dict[str, object]:
    arm = value.arm
    gate = _task_gate(reference, arm, config)
    return {
        "name": arm.name,
        "causal": arm.causal,
        "selectable": arm.selectable,
        "boundary": arm.boundary,
        "mean_loss": arm.mean_loss,
        **gate,
        "phase_mean_losses": [float(row.mean()) for row in arm.losses],
        "per_test_losses": [float(value) for value in arm.per_test_loss],
        "mean_work_per_test_phase": arm.mean_work(),
        "mean_feedback_work_per_test_phase": value.mean_feedback_work(),
    }


def _retry_row(
    arm: AdaptiveReceiverArm,
    reference: AdaptiveReceiverArm,
    config: BurstFeedbackConfig,
) -> dict[str, object]:
    return {
        "name": arm.name,
        "causal": arm.causal,
        "selectable": arm.selectable,
        "boundary": arm.boundary,
        "mean_loss": arm.mean_loss,
        **_task_gate(reference, arm, config),
        "phase_mean_losses": [float(row.mean()) for row in arm.losses],
        "per_test_losses": [float(value) for value in arm.per_test_loss],
        "mean_work_per_test_phase": arm.mean_work(),
        "mean_feedback_work_per_test_phase": {
            axis: 0.0 for axis in FEEDBACK_WORK_AXES
        },
    }


def _validate_sources(
    july: FlockLabSkyTrace,
    aggregates: Mapping[str, FlockLabSkyTrace],
    packets: Mapping[str, FlockLabPacketTrace],
    config: BurstFeedbackConfig,
) -> None:
    expected = dict(config.retained_tests)
    if len(july.test_ids) != expected["2019-07"]:
        raise ValueError("burst-feedback July denominator changed")
    if tuple(aggregates) != ("2019-10", "2019-11", "2019-12"):
        raise ValueError("burst-feedback aggregate month order changed")
    if tuple(packets) != tuple(aggregates):
        raise ValueError("burst-feedback packet month order changed")
    for month in aggregates:
        if (
            len(aggregates[month].test_ids) != expected[month]
            or packets[month].test_ids != aggregates[month].test_ids
        ):
            raise ValueError("burst-feedback packet denominator changed")


def run_burst_feedback_ceiling(
    july: FlockLabSkyTrace,
    aggregates: Mapping[str, FlockLabSkyTrace],
    packets: Mapping[str, FlockLabPacketTrace],
    base: PersistentProbeConfig,
    opportunistic: OpportunisticPilotConfig,
    adaptive: AdaptiveReceiverConfig,
    config: BurstFeedbackConfig,
) -> dict[str, object]:
    """Run one matched matrix; every mechanism sees the same native packet bits."""

    config.validate()
    adaptive.validate()
    opportunistic.validate()
    base.validate()
    if adaptive.task_id != "flocklab_native_adaptive_receiver_set_pilot_v1":
        raise ValueError("burst-feedback adaptive parent identity changed")
    _validate_sources(july, aggregates, packets, config)
    recipe, development = fit_frozen_recipe(july, CrossMonthConfig())
    if len(recipe.sources) != config.sources:
        raise ValueError("burst-feedback source count changed")
    pools, _, _ = _recipe_inputs(july, recipe, base)
    relays = tuple(sorted({relay for pool in pools.values() for relay in pool}))
    fit_prior = _prior(
        (july, aggregates["2019-10"]), recipe.sources, pools, relays, recipe.sink,
    )
    pilot_prior = _prior(
        (july, aggregates["2019-10"], aggregates["2019-11"]),
        recipe.sources, pools, relays, recipe.sink,
    )
    fit_plans = priority_plans(
        packets["2019-11"], recipe.sources, pools, relays, recipe.sink,
        *fit_prior, config.offsets,
    )
    pilot_plans = priority_plans(
        packets["2019-12"], recipe.sources, pools, relays, recipe.sink,
        *pilot_prior, config.offsets,
    )
    fit_k1 = fit_plans["selected_two_stage_32_k1"]
    fit_k2 = fit_plans["selected_two_stage_32_k2"]
    pilot_k1 = pilot_plans["selected_two_stage_32_k1"]
    pilot_k2 = pilot_plans["selected_two_stage_32_k2"]
    fit_scores = exact_gain_scores(
        packets["2019-11"], fit_k1, fit_k2,
        recipe.sources, recipe.sink, config.offsets,
    )
    fit_order = fit_source_order(fit_scores)
    retry_order = fit_retry_source_order(
        packets["2019-11"], fit_k1, recipe.sources, recipe.sink, config.offsets,
    )
    one, two = packet_delivery_bits(
        packets["2019-12"], pilot_k1, pilot_k2,
        recipe.sources, recipe.sink, config.offsets,
    )
    shape = pilot_k1.orders.shape[:3]
    masks: dict[str, np.ndarray] = {
        "always_k1": np.zeros((*shape, 68), dtype=bool),
        "fit_static_top6": block_source_mask(shape, fit_order[: config.budget]),
        "always_k2": np.ones((*shape, 68), dtype=bool),
        "exact_per_packet_oracle_top6": exact_packet_oracle_mask(
            one, two, config.budget, fit_order,
        ),
    }
    for lease in config.leases:
        for mode in config.budget_modes:
            name = f"ack_lease_{lease}_{mode}"
            masks[name] = causal_ack_lease_mask(
                one, two, config.budget, fit_order, lease,
                static_fill=mode == "static_fill",
            )
    arms: dict[str, BurstFeedbackArm] = {}
    for name, mask in masks.items():
        oracle = name.startswith("exact_per_packet_oracle")
        feedback = name.startswith("ack_lease_")
        boundary = {
            "always_k1": "matched_no_backup_reference",
            "fit_static_top6": "full_2019_11_suffix_fit_then_frozen",
            "always_k2": "all_sources_always_listen_control",
            "exact_per_packet_oracle_top6": "current_packet_post_outcome_action_space_ceiling",
        }.get(name, "reliable_previous_delivery_ack_optimistic_causal_ceiling")
        arms[name] = roll_burst_mask(
            name, packets["2019-12"], pilot_k1, pilot_k2,
            recipe.sources, recipe.sink, config.offsets, mask,
            causal=not oracle, selectable=not oracle,
            feedback_enabled=feedback, boundary=boundary,
            ack_payload_bytes=config.ack_payload_bytes,
            ack_link_hops=config.ack_link_hops,
        )
    reference = arms["fit_static_top6"].arm
    oracle = arms["exact_per_packet_oracle_top6"].arm
    causal_names = tuple(
        f"ack_lease_{lease}_{mode}"
        for lease in config.leases for mode in config.budget_modes
    )
    rows = {name: _row(arms[name], reference, config) for name in sorted(arms)}
    retry = roll_selective_retry(
        "fit_selective_retry_top6", packets["2019-12"], pilot_k1,
        recipe.sources, recipe.sink, config.offsets, retry_order[: config.budget],
    )
    retry_row = _retry_row(retry, reference, config)
    oracle_gate = _task_gate(reference, oracle, config)
    causal_passes = [name for name in causal_names if bool(rows[name]["pass"])]
    best_causal = min(causal_names, key=lambda name: (arms[name].arm.mean_loss, name))
    if not oracle_gate["pass"]:
        decision = "CLOSE_BURST_DYNAMIC_RECEIVER_SET_AND_PACKET_TASK"
    elif not causal_passes:
        decision = "CLOSE_ACK_LEASE_FAMILY_RETAIN_PACKET_ORACLE_GAP"
    else:
        decision = "PROMOTE_ACK_LEASE_TO_EXPLICIT_REVERSE_LINK_MODEL"
    positive = two.astype(np.int8) - one.astype(np.int8)
    oracle_mask = masks["exact_per_packet_oracle_top6"]
    static_mask = masks["fit_static_top6"]
    return {
        "schema": "autorole.flocklab_native_burst_feedback_ceiling_result.v1",
        "task_id": config.task_id,
        "decision": decision,
        "selection": {
            "fit_month": "2019-11",
            "fit_static_source_order_node_ids": [
                july.node_ids[recipe.sources[index]] for index in fit_order
            ],
            "fit_retry_source_order_node_ids": [
                july.node_ids[recipe.sources[index]] for index in retry_order
            ],
        },
        "consumed_pilot": {
            "month": "2019-12",
            "reference": "fit_static_top6",
            "arms": rows,
            "fit_selective_retry_top6": retry_row,
            "gate": {
                "minimum_gain": config.minimum_gain,
                "minimum_case_wins": config.minimum_case_wins,
                "oracle": oracle_gate,
                "passing_causal_arms": causal_passes,
                "best_causal_arm_post_outcome_diagnostic": best_causal,
                "best_causal_gate": _task_gate(
                    reference, arms[best_causal].arm, config,
                ),
                "fresh_month_authorized": False,
            },
        },
        "root_cause": {
            "realized_k2_minus_k1_source_packet_counts": {
                "positive": int((positive > 0).sum()),
                "zero": int((positive == 0).sum()),
                "negative": int((positive < 0).sum()),
            },
            "oracle_selected_positive_count": int(
                np.logical_and(oracle_mask, positive > 0).sum()
            ),
            "static_selected_positive_count": int(
                np.logical_and(static_mask, positive > 0).sum()
            ),
            "oracle_gain_over_fit_static": _improvement(
                reference.mean_loss, oracle.mean_loss,
            ),
            "best_causal_gain_over_fit_static": _improvement(
                reference.mean_loss, arms[best_causal].arm.mean_loss,
            ),
            "best_causal_arm": best_causal,
            "best_causal_feedback_work": arms[best_causal].mean_feedback_work(),
            "best_causal_radio_work": arms[best_causal].arm.mean_work(),
            "fit_static_radio_work": reference.mean_work(),
            "work_axes_are_scalarized": False,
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
            "oracle_admission_eligible": False,
            "causal_ack_is_optimistic_reliable_logical_feedback": True,
            "reverse_ack_link_outcomes_replayed": False,
            "native_simultaneous_reception_only_on_first_hop": True,
            "second_hop_streams_are_counterfactual_templates": True,
            "joint_realized_multihop_timeline": False,
            "collision_airtime_latency_energy_measured": False,
            "january_or_later_opened": False,
            "learner_simulator_firmware_hardware_used": False,
        },
    }


__all__ = ["run_burst_feedback_ceiling"]
