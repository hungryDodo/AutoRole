"""Causal-global factorized selected-hop teacher on consumed FlockLab months."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Mapping

import numpy as np
import yaml

from autorole.data.flocklab_sky_trace import (
    FlockLabSkyTrace,
    JULY_OCTOBER_COMMON_NODE_IDS,
)
from autorole.data.p1r_flocklab_cross_month import (
    ArmRollout,
    CrossMonthConfig,
    fit_frozen_recipe,
    run_cross_month_evaluation,
)
from autorole.data.p1r_flocklab_online_feedback import (
    _block_interval,
    _case_slices,
    _improvement,
    kl_ucb_plus_index,
    roll_reset_kl_ucb,
)


@dataclass(frozen=True)
class FactorizedTeacherConfig:
    task_id: str
    evaluation_months: tuple[tuple[str, int], ...]
    cases_per_month: int
    min_existing_improvement: float
    min_positive_months: int
    min_worst_month_improvement: float
    min_identity_shuffle_improvement: float
    min_schedule_change: float
    require_positive_month_block_interval: bool
    require_equal_selected_route_work: bool
    packets_per_source_test: int
    block_ack_link_hops_per_source_test: int
    route_command_link_hops_per_source_test: int

    def validate(self) -> None:
        if self.task_id != "flocklab_factorized_selected_hop_teacher_consumed_v1":
            raise ValueError("factorized teacher task identity changed")
        if self.evaluation_months != (
            ("2019-10", 130),
            ("2019-11", 108),
            ("2019-12", 100),
        ):
            raise ValueError("factorized teacher consumed-month roster changed")
        if (
            self.cases_per_month,
            self.min_positive_months,
            self.min_existing_improvement,
            self.min_worst_month_improvement,
            self.min_identity_shuffle_improvement,
            self.min_schedule_change,
        ) != (6, 2, 0.05, -0.01, 0.10, 0.15):
            raise ValueError("factorized teacher gate changed")
        if not (
            self.require_positive_month_block_interval
            and self.require_equal_selected_route_work
        ):
            raise ValueError("factorized teacher safety checks changed")
        if (
            self.packets_per_source_test,
            self.block_ack_link_hops_per_source_test,
            self.route_command_link_hops_per_source_test,
        ) != (100, 2, 2):
            raise ValueError("factorized teacher selected-route work changed")


def load_factorized_teacher_config(path: str | Path) -> FactorizedTeacherConfig:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != (
        "autorole.flocklab_factorized_selected_hop_teacher_consumed.v1"
    ):
        raise ValueError("invalid factorized teacher schema")
    source, recipe = document.get("source"), document.get("recipe")
    teacher, controls = document.get("teacher"), document.get("controls")
    evaluation, boundary = document.get("evaluation"), document.get("information_boundary")
    if not all(
        isinstance(row, dict)
        for row in (source, recipe, teacher, controls, evaluation, boundary)
    ):
        raise ValueError("incomplete factorized teacher config")
    if (
        source.get("development_month") != "2019-07"
        or source.get("platform") != "sky"
        or source.get("july_retained_tests") != 223
        or tuple(source.get("common_node_ids", ())) != JULY_OCTOBER_COMMON_NODE_IDS
    ):
        raise ValueError("factorized teacher source boundary changed")
    months = source.get("consumed_evaluation_months")
    if not isinstance(months, dict):
        raise ValueError("missing factorized teacher month roster")
    expected_recipe = {
        "fit_tests": 74,
        "tune_tests": 74,
        "development_tests": 75,
        "candidate_pool_size": 3,
        "direct_prr_max": 0.5,
        "static_two_hop_prr_min": 0.5,
        "packets_per_source_test": 100,
        "block_ack_link_hops_per_source_test": 2,
        "route_command_link_hops_per_source_test": 2,
    }
    expected_teacher = {
        "name": "factorized_selected_hop_kl_ucb_plus",
        "simultaneous_action_cut": "all_source_routes_are_fixed_before_any_current_hop_outcome",
        "initialization": "each_source_pulls_each_july_fit_ranked_relay_once",
        "first_hop_state": "source_relay_specific_selected_history",
        "second_hop_state": "relay_sink_selected_history_shared_across_sources",
        "same_step_duplicate_second_hop_rule": "one_observation_per_distinct_selected_relay",
        "component_index": "max_q_where_n_bernoulli_kl_empirical_mean_q_le_log_t_over_n",
        "route_score": "first_hop_index_times_second_hop_index",
        "reset": "each_evaluation_month_starts_with_empty_component_history",
        "update": "only_after_all_current_routes_are_selected",
        "tie_break": "lowest_relay_node_id",
        "primary_sources": [
            "https://proceedings.mlr.press/v28/chen13a.html",
            "https://proceedings.mlr.press/v38/kveton15.html",
            "https://proceedings.mlr.press/v161/chen21a.html",
        ],
    }
    if recipe != expected_recipe or teacher != expected_teacher:
        raise ValueError("factorized teacher recipe changed")
    if controls != {
        "deployable_whole_arms": [
            "july_fit_static",
            "july_frozen_round_robin",
            "july_frozen_ema_feedback",
            "reset_kl_ucb_c0",
            "reset_kl_ucb_plus",
        ],
        "identity_control": "cyclic_shift_first_and_second_hop_update_identity",
    }:
        raise ValueError("factorized teacher controls changed")
    if (
        boundary.get("teacher_status") != "causal_global_headroom_only"
        or boundary.get("admission_eligible") is not False
        or boundary.get("telemetry_accounted") is not False
        or boundary.get("forbidden") != [
            "current_outcome_before_action",
            "current_unselected_edge",
            "future_edge",
            "month_label_feature",
            "outcome_selected_parameter",
            "january_or_later",
            "learner",
            "hardware",
            "BLE",
            "energy",
            "deployment_claim",
        ]
    ):
        raise ValueError("factorized teacher information boundary changed")
    if evaluation.get("promotion_only") != "paid_protocol_design":
        raise ValueError("factorized teacher promotion boundary changed")
    config = FactorizedTeacherConfig(
        task_id=str(document.get("task_id")),
        evaluation_months=tuple((str(key), int(value)) for key, value in months.items()),
        cases_per_month=int(evaluation.get("cases_per_month", -1)),
        min_existing_improvement=float(evaluation.get("min_existing_improvement", -1)),
        min_positive_months=int(evaluation.get("min_positive_months", -1)),
        min_worst_month_improvement=float(
            evaluation.get("min_worst_month_improvement", -2)
        ),
        min_identity_shuffle_improvement=float(
            evaluation.get("min_identity_shuffle_improvement", -1)
        ),
        min_schedule_change=float(evaluation.get("min_schedule_change", -1)),
        require_positive_month_block_interval=bool(
            evaluation.get("require_positive_month_block_interval")
        ),
        require_equal_selected_route_work=bool(
            evaluation.get("require_equal_selected_route_work")
        ),
        packets_per_source_test=int(recipe["packets_per_source_test"]),
        block_ack_link_hops_per_source_test=int(
            recipe["block_ack_link_hops_per_source_test"]
        ),
        route_command_link_hops_per_source_test=int(
            recipe["route_command_link_hops_per_source_test"]
        ),
    )
    config.validate()
    return config


@dataclass(frozen=True)
class FactorizedRollout:
    arm: ArmRollout
    first_hop_observations: int
    second_hop_observations: int


def _component_index(values: list[float], decision_number: int) -> float:
    if not values:
        return 1.0
    return kl_ucb_plus_index(float(np.mean(values)), len(values), decision_number)


def roll_factorized_kl_ucb_plus(
    prr: np.ndarray,
    sources: tuple[int, ...],
    sink: int,
    pools: Mapping[int, tuple[int, ...]],
    *,
    shuffle_update_identity: bool = False,
) -> FactorizedRollout:
    if prr.ndim != 3 or len(prr) < 3 or not sources:
        raise ValueError("invalid factorized teacher matrix")
    first = {
        source: {relay: [] for relay in pools[source]}
        for source in sources
    }
    shared_relays = tuple(sorted({relay for source in sources for relay in pools[source]}))
    if len(shared_relays) < 2:
        raise ValueError("factorized teacher needs multiple shared relays")
    second = {relay: [] for relay in shared_relays}
    next_shared = {
        relay: shared_relays[(index + 1) % len(shared_relays)]
        for index, relay in enumerate(shared_relays)
    }
    relay_rows: list[tuple[int, ...]] = []
    reward_rows: list[tuple[float, ...]] = []
    first_observations = second_observations = 0
    for time, matrix in enumerate(prr):
        selected: list[tuple[int, int, int]] = []
        for source in sources:
            pool = pools[source]
            if len(pool) != 3 or len(set(pool)) != 3 or source in pool or sink in pool:
                raise ValueError("factorized teacher requires three valid relays per source")
            if time < len(pool):
                index = time
            else:
                scores = tuple(
                    _component_index(first[source][relay], time + 1)
                    * _component_index(second[relay], time + 1)
                    for relay in pool
                )
                index = min(range(len(pool)), key=lambda item: (-scores[item], pool[item]))
            selected.append((source, index, pool[index]))
        relays = tuple(relay for _, _, relay in selected)
        rewards = tuple(float(matrix[source, relay] * matrix[relay, sink]) for source, _, relay in selected)
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in rewards):
            raise ValueError("invalid factorized teacher path reward")
        relay_rows.append(relays)
        reward_rows.append(rewards)
        for source, index, relay in selected:
            target = pools[source][(index + 1) % 3] if shuffle_update_identity else relay
            first[source][target].append(float(matrix[source, relay]))
            first_observations += 1
        for relay in sorted(set(relays)):
            target = next_shared[relay] if shuffle_update_identity else relay
            second[target].append(float(matrix[relay, sink]))
            second_observations += 1
    name = (
        "factorized_selected_hop_identity_shuffle"
        if shuffle_update_identity
        else "factorized_selected_hop_kl_ucb_plus"
    )
    arm = ArmRollout(
        name=name,
        losses=tuple(1.0 - float(np.mean(row)) for row in reward_rows),
        relays=tuple(relay_rows),
        success=tuple(reward_rows),
    )
    return FactorizedRollout(arm, first_observations, second_observations)


def _modeled_work(
    source_count: int, tests: int, config: FactorizedTeacherConfig
) -> dict[str, int]:
    task = source_count * tests * config.packets_per_source_test * 2
    acknowledgements = source_count * tests * config.block_ack_link_hops_per_source_test
    commands = source_count * tests * config.route_command_link_hops_per_source_test
    return {
        "task_packet_link_attempts": task,
        "block_ack_link_transmissions": acknowledgements,
        "route_command_link_transmissions": commands,
        "total_modeled_link_transmissions": task + acknowledgements + commands,
    }


def run_factorized_teacher_pilot(
    july: FlockLabSkyTrace,
    traces: Mapping[str, FlockLabSkyTrace],
    config: FactorizedTeacherConfig,
) -> dict[str, object]:
    config.validate()
    if tuple(traces) != tuple(month for month, _ in config.evaluation_months):
        raise ValueError("factorized teacher trace order changed")
    recipe, development = fit_frozen_recipe(july, CrossMonthConfig())
    pools = dict(recipe.candidate_pools)
    month_results: dict[str, object] = {}
    gains: list[float] = []
    qualifying = 0
    identity_checks: list[bool] = []
    schedule_checks: list[bool] = []
    work_checks: list[bool] = []
    for month, expected_tests in config.evaluation_months:
        trace = traces[month]
        if trace.node_ids != july.node_ids or len(trace.prr) != expected_tests:
            raise ValueError("factorized teacher trace denominator changed")
        old = run_cross_month_evaluation(
            july,
            trace,
            CrossMonthConfig(
                evaluation_month=month,
                evaluation_tests=expected_tests,
                enforce_snapshot_win_gate=False,
            ),
        )
        path_plus = roll_reset_kl_ucb(
            trace.prr, recipe.sources, recipe.sink, pools, index_variant="log_t_over_n"
        )
        standard = roll_reset_kl_ucb(trace.prr, recipe.sources, recipe.sink, pools)
        candidate = roll_factorized_kl_ucb_plus(
            trace.prr, recipe.sources, recipe.sink, pools
        )
        shuffled = roll_factorized_kl_ucb_plus(
            trace.prr,
            recipe.sources,
            recipe.sink,
            pools,
            shuffle_update_identity=True,
        )
        old_arms = old.evaluation
        arm_losses = {
            "static": float(old_arms["static"]["mean_loss"]),
            "round_robin": float(old_arms["round_robin"]["mean_loss"]),
            "local_feedback": float(old_arms["local_feedback"]["mean_loss"]),
            "reset_kl_ucb_c0": standard.mean_loss,
            "reset_kl_ucb_plus": path_plus.mean_loss,
        }
        existing_name = min(arm_losses, key=lambda name: (arm_losses[name], name))
        existing_losses = (
            np.asarray(old_arms[existing_name]["losses_by_test"], dtype=float)
            if existing_name in old_arms
            else np.asarray(
                standard.losses if existing_name == "reset_kl_ucb_c0" else path_plus.losses
            )
        )
        candidate_losses = np.asarray(candidate.arm.losses)
        cases = _case_slices(expected_tests, config.cases_per_month)
        interval = _block_interval(existing_losses, candidate_losses, cases)
        gain = _improvement(arm_losses[existing_name], candidate.arm.mean_loss)
        identity_gain = _improvement(shuffled.arm.mean_loss, candidate.arm.mean_loss)
        static_relays = np.asarray(old_arms["static"]["relay_node_ids_by_test"])
        candidate_relays = np.asarray(
            [[trace.node_ids[relay] for relay in row] for row in candidate.arm.relays]
        )
        schedule_change = float(np.mean(candidate_relays != static_relays))
        action_change = float(np.mean(candidate_relays[1:] != candidate_relays[:-1]))
        work = _modeled_work(len(recipe.sources), expected_tests, config)
        work_by_arm = {
            name: dict(work)
            for name in (*arm_losses, candidate.arm.name, shuffled.arm.name)
        }
        equal_work = len({tuple(sorted(row.items())) for row in work_by_arm.values()}) == 1
        month_qualifies = gain >= config.min_existing_improvement and (
            interval[0] > 0 if config.require_positive_month_block_interval else True
        )
        qualifying += int(month_qualifies)
        gains.append(gain)
        identity_checks.append(identity_gain >= config.min_identity_shuffle_improvement)
        schedule_checks.append(schedule_change >= config.min_schedule_change)
        work_checks.append(equal_work)
        month_results[month] = {
            "qualifying_month": month_qualifies,
            "metrics": {
                "candidate_loss": candidate.arm.mean_loss,
                "existing_reference_name": existing_name,
                "existing_reference_loss": arm_losses[existing_name],
                "existing_reference_improvement": gain,
                "existing_block_95_interval": list(interval),
                "path_kl_ucb_plus_loss": path_plus.mean_loss,
                "path_kl_ucb_plus_improvement": _improvement(
                    path_plus.mean_loss, candidate.arm.mean_loss
                ),
                "identity_shuffle_loss": shuffled.arm.mean_loss,
                "identity_shuffle_improvement": identity_gain,
                "schedule_change_from_static": schedule_change,
                "candidate_action_change_rate": action_change,
            },
            "case_rows": [
                {
                    "case": case,
                    "start": start,
                    "stop": stop,
                    "tests": stop - start,
                    "existing_reference_improvement": _improvement(
                        float(existing_losses[start:stop].mean()),
                        float(candidate_losses[start:stop].mean()),
                    ),
                }
                for case, (start, stop) in enumerate(cases)
            ],
            "candidate_losses_by_test": list(candidate.arm.losses),
            "candidate_relay_node_ids_by_test": candidate_relays.tolist(),
            "component_observations": {
                "first_hop": candidate.first_hop_observations,
                "deduplicated_second_hop": candidate.second_hop_observations,
            },
            "modeled_work_by_arm": work_by_arm,
            "source_audit": trace.audit,
        }
    checks = {
        "positive_months": qualifying >= config.min_positive_months,
        "worst_month_noninferiority": min(gains) >= config.min_worst_month_improvement,
        "identity_shuffle_improvement": all(identity_checks),
        "schedule_change": all(schedule_checks),
        "equal_selected_route_work": (
            all(work_checks) if config.require_equal_selected_route_work else True
        ),
    }
    passed = all(checks.values())
    return {
        "schema": "autorole.flocklab_factorized_selected_hop_teacher_result.v1",
        "task_id": config.task_id,
        "decision": (
            "PROMOTE_FACTORIZED_TEACHER_TO_PAID_PROTOCOL"
            if passed
            else "REJECT_FACTORIZED_SELECTED_HOP_TEACHER"
        ),
        "promotion_only": "paid_protocol_design",
        "config": {
            "evaluation_months": dict(config.evaluation_months),
            "cases_per_month": config.cases_per_month,
            "min_existing_improvement": config.min_existing_improvement,
            "min_positive_months": config.min_positive_months,
            "min_worst_month_improvement": config.min_worst_month_improvement,
            "min_identity_shuffle_improvement": config.min_identity_shuffle_improvement,
            "min_schedule_change": config.min_schedule_change,
        },
        "development": development,
        "gate": {
            "pass": passed,
            "checks": checks,
            "metrics": {
                "qualifying_months": qualifying,
                "worst_month_improvement": min(gains),
                "mean_month_improvement": float(np.mean(gains)),
            },
        },
        "months": month_results,
        "information_boundary": {
            "simultaneous_actions": True,
            "current_selected_hops_used_only_after_action": True,
            "current_unselected_edges_used": False,
            "future_edges_used": False,
            "global_pooling_admission_eligible": False,
            "global_telemetry_accounted": False,
            "selected_route_work_matched": True,
            "january_or_later_opened": False,
        },
    }


__all__ = [
    "FactorizedTeacherConfig",
    "load_factorized_teacher_config",
    "roll_factorized_kl_ucb_plus",
    "run_factorized_teacher_pilot",
]
