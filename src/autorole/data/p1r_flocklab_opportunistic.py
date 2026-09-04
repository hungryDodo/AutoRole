"""Parallel receiver-driven forwarding pilot on consumed native packet streams."""

from __future__ import annotations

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
from autorole.data.p1r_flocklab_opportunistic_config import OpportunisticPilotConfig
from autorole.data.p1r_flocklab_opportunistic_mechanisms import (
    ForwardingArm,
    PriorityPlan,
    WORK_AXES,
    anchored_fallback_plan,
    fit_fixed_orders,
    fixed_fit_plan,
    full_prefix_plans,
    priority_plans,
    roll_forwarding,
    roll_static_retry,
    rotate_receiver_suffixes,
    suffix_oracle_plans,
)
from autorole.data.p1r_flocklab_packet_semantics import _prior
from autorole.data.p1r_flocklab_packet_semantics_config import PacketSemanticsConfig
from autorole.data.p1r_flocklab_persistent_probe import PersistentProbeConfig, _recipe_inputs


def _mean_work(arm: ForwardingArm) -> dict[str, float]:
    denominator = arm.losses.shape[0] * arm.losses.shape[1]
    return {
        name: int(values.sum()) / denominator for name, values in arm.work
    }


def _case_gains(
    reference: ForwardingArm, candidate: ForwardingArm, cases: int,
) -> list[float]:
    slices = _case_slices(reference.losses.shape[1], cases)
    return [
        _improvement(
            float(reference.per_test_loss[start:stop].mean()),
            float(candidate.per_test_loss[start:stop].mean()),
        )
        for start, stop in slices
    ]


def _arm_row(
    arm: ForwardingArm,
    reference: ForwardingArm,
    cases: int,
) -> dict[str, object]:
    work = _mean_work(arm)
    reference_work = _mean_work(reference)
    ratios = {
        axis: work[axis] / reference_work[axis]
        for axis in WORK_AXES if reference_work[axis] > 0
    }
    gains = _case_gains(reference, arm, cases)
    return {
        "name": arm.name,
        "mode": arm.mode,
        "candidate_size": arm.candidate_size,
        "causal": arm.causal,
        "work_accounted": arm.accounted,
        "boundary": arm.boundary,
        "mean_loss": arm.mean_loss,
        "relative_improvement_vs_reference": _improvement(reference.mean_loss, arm.mean_loss),
        "case_relative_improvements": gains,
        "cases_at_or_above_five_percent": sum(value >= 0.05 for value in gains),
        "paired_block_95_interval": list(_block_interval(
            reference.per_test_loss,
            arm.per_test_loss,
            _case_slices(reference.losses.shape[1], cases),
        )),
        "phase_mean_losses": [float(row.mean()) for row in arm.losses],
        "per_test_losses": [float(value) for value in arm.per_test_loss],
        "mean_work_per_test_phase": work,
        "work_ratio_vs_reference": ratios,
    }


def _selection_row(arm: ForwardingArm) -> dict[str, object]:
    return {
        "name": arm.name,
        "mean_loss": arm.mean_loss,
        "phase_mean_losses": [float(row.mean()) for row in arm.losses],
        "mean_work_per_test_phase": _mean_work(arm),
    }


def _receiver_arm_name(plan_name: str) -> str:
    base, marker, size = plan_name.rpartition("_k")
    if not marker or size not in {"1", "2", "3"}:
        raise ValueError("priority plan name does not end in candidate size")
    return f"{base}_receiver_priority_k{size}"


def _receiver_dependence(
    trace: FlockLabPacketTrace,
    sources: tuple[int, ...],
    pools: Mapping[int, tuple[int, ...]],
) -> dict[str, object]:
    correlations = []
    observed_any = expected_any = 0.0
    rows = 0
    for source in sources:
        arrays = [
            trace.streams[:, source, relay, 32:].reshape(-1).astype(float)
            for relay in pools[source]
        ]
        for left in range(len(arrays)):
            for right in range(left + 1, len(arrays)):
                if np.std(arrays[left]) > 0 and np.std(arrays[right]) > 0:
                    correlations.append(float(np.corrcoef(arrays[left], arrays[right])[0, 1]))
        stacked = np.stack(arrays, axis=1)
        observed_any += float(np.any(stacked > 0, axis=1).sum())
        probabilities = stacked.mean(axis=0)
        expected_any += len(stacked) * float(1.0 - np.prod(1.0 - probabilities))
        rows += len(stacked)
    values = np.asarray(correlations, dtype=float)
    return {
        "source_packet_rows": rows,
        "candidate_pairs": len(correlations),
        "mean_pairwise_phi": float(values.mean()),
        "median_pairwise_phi": float(np.median(values)),
        "minimum_pairwise_phi": float(values.min()),
        "maximum_pairwise_phi": float(values.max()),
        "observed_any_receiver_rate": observed_any / rows,
        "independent_marginal_expected_any_receiver_rate": expected_any / rows,
        "observed_to_independent_any_receiver_ratio": observed_any / expected_any,
    }


def _work_checks(reference: ForwardingArm, candidate: ForwardingArm) -> dict[str, object]:
    left = dict(reference.work)
    right = dict(candidate.work)
    common_capacity = (
        "probe_tx", "route_command_link_hops", "block_ack_link_hops",
        "requested_source_tx_capacity", "requested_relay_tx_capacity",
    )
    exact = {
        axis: bool(np.array_equal(left[axis], right[axis])) for axis in common_capacity
    }
    totals_left = reference.work_totals()
    totals_right = candidate.work_totals()
    guarded = (
        "probe_tx", "route_command_link_hops", "route_command_candidate_id_bytes",
        "block_ack_link_hops", "requested_source_tx_capacity",
        "requested_relay_tx_capacity", "candidate_listen_windows",
        "sink_listen_windows", "realized_source_tx", "realized_relay_tx",
    )
    return {
        "exact_common_tx_capacity_by_axis": exact,
        "exact_common_tx_capacity": all(exact.values()),
        "all_guarded_work_nonincrease": all(
            totals_right[axis] <= totals_left[axis] for axis in guarded
        ),
        "worse_axes": [
            axis for axis in guarded if totals_right[axis] > totals_left[axis]
        ],
    }


def _selection_arms(
    trace: FlockLabPacketTrace,
    plans: Mapping[str, PriorityPlan],
    sources: tuple[int, ...],
    sink: int,
    offsets: tuple[int, ...],
) -> tuple[ForwardingArm, ...]:
    names = tuple(
        f"{estimator}_k{size}"
        for estimator in ("historical_prior", "uniform_32", "selected_two_stage_32")
        for size in (1, 2, 3)
    )
    return tuple(
        roll_forwarding(
            _receiver_arm_name(name), trace, plans[name], sources, sink, offsets,
        )
        for name in names
    )


def run_opportunistic_pilot(
    july: FlockLabSkyTrace,
    aggregates: Mapping[str, FlockLabSkyTrace],
    packets: Mapping[str, FlockLabPacketTrace],
    base: PersistentProbeConfig,
    packet_config: PacketSemanticsConfig,
    config: OpportunisticPilotConfig,
) -> dict[str, object]:
    config.validate()
    packet_config.validate()
    base.validate()
    if tuple(aggregates) != ("2019-10", "2019-11", "2019-12") or tuple(packets) != tuple(aggregates):
        raise ValueError("opportunistic month order changed")
    expected = dict(config.retained_tests)
    if len(july.test_ids) != expected["2019-07"]:
        raise ValueError("opportunistic July denominator changed")
    for month in aggregates:
        if len(aggregates[month].test_ids) != expected[month] or packets[month].test_ids != aggregates[month].test_ids:
            raise ValueError("opportunistic packet denominator changed")
    recipe, development = fit_frozen_recipe(july, CrossMonthConfig())
    pools, _, _ = _recipe_inputs(july, recipe, base)
    relays = tuple(sorted({relay for pool in pools.values() for relay in pool}))
    offsets = config.alignment_offsets
    selection_prior = _prior(
        (july, aggregates["2019-10"]), recipe.sources, pools, relays, recipe.sink,
    )
    validation_prior = _prior(
        (july, aggregates["2019-10"], aggregates["2019-11"]),
        recipe.sources, pools, relays, recipe.sink,
    )
    selection_plans = priority_plans(
        packets["2019-11"], recipe.sources, pools, relays, recipe.sink,
        *selection_prior, offsets,
    )
    selection_arms = _selection_arms(
        packets["2019-11"], selection_plans, recipe.sources, recipe.sink, offsets,
    )
    fitted_orders = fit_fixed_orders(
        packets["2019-11"], recipe.sources, pools, recipe.sink, offsets,
    )
    validation_trace = packets["2019-12"]
    validation_plans = priority_plans(
        validation_trace, recipe.sources, pools, relays, recipe.sink,
        *validation_prior, offsets,
    )
    for size in (2, 3):
        key = f"selected_two_stage_32_anchored_k{size}"
        validation_plans[key] = anchored_fallback_plan(
            key,
            validation_plans["selected_two_stage_32_k1"],
            validation_plans[f"selected_two_stage_32_k{size}"],
        )
    dummy_rx = validation_plans["historical_prior_k1"].probe_successes
    for size in (1, 2, 3):
        key = f"fit_fixed_k{size}"
        validation_plans[key] = fixed_fit_plan(
            key, fitted_orders[size], len(offsets), len(validation_trace.test_ids), dummy_rx,
        )
    validation_plans.update(full_prefix_plans(
        validation_trace, recipe.sources, pools, relays, recipe.sink,
        validation_prior[0], offsets,
    ))
    validation_plans.update(suffix_oracle_plans(
        validation_trace, recipe.sources, pools, relays, recipe.sink, offsets,
    ))
    arms: dict[str, ForwardingArm] = {}
    for plan_name, plan in validation_plans.items():
        name = _receiver_arm_name(plan_name)
        arms[name] = roll_forwarding(
            name, validation_trace, plan, recipe.sources, recipe.sink, offsets,
        )
    for size in (2, 3):
        plan = validation_plans[f"selected_two_stage_32_k{size}"]
        for mode in ("dummy", "round_robin", "flood"):
            name = f"selected_two_stage_32_{mode}_k{size}"
            arms[name] = roll_forwarding(
                name, validation_trace, plan, recipe.sources, recipe.sink, offsets, mode=mode,
            )
        anchored = validation_plans[f"selected_two_stage_32_anchored_k{size}"]
        for mode in ("dummy",):
            name = f"selected_two_stage_32_anchored_{mode}_k{size}"
            arms[name] = roll_forwarding(
                name, validation_trace, anchored, recipe.sources, recipe.sink,
                offsets, mode=mode,
            )
    reference_plan = validation_plans["selected_two_stage_32_k1"]
    for attempts in (2, 3):
        name = f"selected_two_stage_32_static_retry_k{attempts}"
        arms[name] = roll_static_retry(
            name, validation_trace, reference_plan, recipe.sources, recipe.sink,
            offsets, attempts,
        )
    oracle_plan = validation_plans["suffix_oracle_k3"]
    arms["per_packet_both_hop_oracle_k3"] = roll_forwarding(
        "per_packet_both_hop_oracle_k3", validation_trace, oracle_plan,
        recipe.sources, recipe.sink, offsets, mode="oracle",
    )
    rotated = rotate_receiver_suffixes(validation_trace, recipe.sources, pools)
    for size in (1, 2, 3):
        plan = validation_plans[f"selected_two_stage_32_k{size}"]
        name = f"control_rotated_receiver_priority_k{size}"
        arms[name] = roll_forwarding(name, rotated, plan, recipe.sources, recipe.sink, offsets)

    reference_name = config.reference
    candidate_name = config.primary_candidate
    secondary_name = config.secondary_candidate
    reference = arms[reference_name]
    candidate = arms[candidate_name]
    secondary = arms[secondary_name]
    rows = {
        name: _arm_row(arm, reference, config.cases)
        for name, arm in sorted(arms.items())
    }
    task_gain = _improvement(reference.mean_loss, candidate.mean_loss)
    case_gains = _case_gains(reference, candidate, config.cases)
    interval = _block_interval(
        reference.per_test_loss, candidate.per_test_loss,
        _case_slices(len(reference.per_test_loss), config.cases),
    )
    work_checks = _work_checks(reference, candidate)
    task_signal = (
        task_gain >= config.minimum_improvement
        and sum(value >= config.minimum_improvement for value in case_gains) >= config.minimum_case_wins
        and interval[0] > 0
    )
    if task_signal and work_checks["all_guarded_work_nonincrease"]:
        decision = "PROMOTE_RECEIVER_DRIVEN_WORK_PARETO"
    elif task_signal:
        decision = "PROMOTE_TASK_SIGNAL_MODEL_LISTENING_AND_COORDINATION"
    else:
        decision = "CLOSE_RECEIVER_DRIVEN_FORWARDING_ON_CONSUMED_PACKET_TASK"
    rotated_reference = arms["control_rotated_receiver_priority_k1"]
    rotated_candidate = arms["control_rotated_receiver_priority_k2"]
    return {
        "schema": "autorole.flocklab_native_opportunistic_forwarding_result.v1",
        "task_id": config.task_id,
        "decision": decision,
        "selection": {
            "month": "2019-11",
            "rows": [_selection_row(arm) for arm in selection_arms],
            "fixed_fit_priority_orders_by_node_id": {
                str(july.node_ids[source]): [
                    [july.node_ids[relay] for relay in fitted_orders[size][index]]
                    for size in (1, 2, 3)
                ]
                for index, source in enumerate(recipe.sources)
            },
            "note": "K2 primary was inspected in an engineering screen before this retained run",
        },
        "consumed_pilot": {
            "month": "2019-12",
            "reference_name": reference_name,
            "primary_candidate_name": candidate_name,
            "secondary_candidate_name": secondary_name,
            "arms": rows,
            "gate": {
                "task_signal": task_signal,
                "mean_task_gain": task_gain,
                "case_gains": case_gains,
                "cases_at_or_above_threshold": sum(
                    value >= config.minimum_improvement for value in case_gains
                ),
                "paired_block_95_interval": list(interval),
                "work": work_checks,
            },
        },
        "root_cause": {
            "native_receiver_dependence": _receiver_dependence(
                validation_trace, recipe.sources, pools,
            ),
            "rotated_receiver_dependence": _receiver_dependence(
                rotated, recipe.sources, pools,
            ),
            "rotated_k2_gain_over_rotated_k1": _improvement(
                rotated_reference.mean_loss, rotated_candidate.mean_loss,
            ),
            "native_k2_gain_over_native_k1": task_gain,
            "candidate_vs_dummy_listener_gain": _improvement(
                arms["selected_two_stage_32_anchored_dummy_k2"].mean_loss,
                candidate.mean_loss,
            ),
            "anchored_fallback_gain_over_exact_k1": _improvement(
                reference.mean_loss,
                arms["selected_two_stage_32_anchored_receiver_priority_k2"].mean_loss,
            ),
            "priority_reordering_gain_beyond_anchored_fallback": _improvement(
                arms["selected_two_stage_32_anchored_receiver_priority_k2"].mean_loss,
                candidate.mean_loss,
            ),
            "candidate_vs_round_robin_gain": _improvement(
                arms["selected_two_stage_32_round_robin_k2"].mean_loss, candidate.mean_loss,
            ),
            "perfect_suppression_vs_flood_loss_gap": (
                candidate.mean_loss - arms["selected_two_stage_32_flood_k2"].mean_loss
            ),
            "k2_to_k3_incremental_gain": _improvement(candidate.mean_loss, secondary.mean_loss),
        },
        "recipe": {
            "sink_node_id": july.node_ids[recipe.sink],
            "source_node_ids": [july.node_ids[source] for source in recipe.sources],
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
            "second_hop_sender_slots_cyclically_aligned": True,
            "second_hop_streams_reused_as_per_source_link_templates": True,
            "joint_realized_multihop_network_timeline": False,
            "perfect_priority_suppression_measured": False,
            "physical_airtime_collision_energy_measured": False,
            "january_or_later_opened": False,
            "learner_simulator_firmware_hardware_used": False,
        },
    }


__all__ = ["run_opportunistic_pilot"]
