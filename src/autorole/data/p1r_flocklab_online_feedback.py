"""Consumed-month FlockLab pilot for a reset KL-UCB selected-route policy."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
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
    FrozenRecipe,
    fit_frozen_recipe,
    run_cross_month_evaluation,
)


@dataclass(frozen=True)
class OnlineFeedbackConfig:
    task_id: str
    policy_name: str
    index_variant: str
    evaluation_months: tuple[tuple[str, int], ...]
    cases_per_month: int
    min_static_improvement: float
    min_existing_feedback_improvement: float
    min_positive_cases: int
    min_identity_shuffle_improvement: float
    min_schedule_change: float
    require_block_interval_low_above_zero: bool
    require_equal_modeled_work: bool
    packets_per_source_test: int
    block_ack_link_hops_per_source_test: int
    route_command_link_hops_per_source_test: int

    def validate(self) -> None:
        accepted = {
            (
                "flocklab_reset_kl_ucb_consumed_months_pilot_v1",
                "reset_kl_ucb_c0",
                "log_t",
            ),
            (
                "flocklab_kl_ucb_plus_consumed_months_pilot_v1",
                "reset_kl_ucb_plus",
                "log_t_over_n",
            ),
        }
        if (self.task_id, self.policy_name, self.index_variant) not in accepted:
            raise ValueError("online-feedback policy identity changed")
        if self.evaluation_months != (("2019-10", 130), ("2019-11", 108)):
            raise ValueError("online-feedback pilot must remain on consumed October/November")
        if self.cases_per_month != 6 or self.min_positive_cases != 4:
            raise ValueError("online-feedback dependence-aware case rule changed")
        expected = (0.15, 0.03, 0.10, 0.15)
        actual = (
            self.min_static_improvement,
            self.min_existing_feedback_improvement,
            self.min_identity_shuffle_improvement,
            self.min_schedule_change,
        )
        if actual != expected:
            raise ValueError("online-feedback promotion thresholds changed")
        if not self.require_block_interval_low_above_zero or not self.require_equal_modeled_work:
            raise ValueError("online-feedback safety gates changed")
        if (
            self.packets_per_source_test,
            self.block_ack_link_hops_per_source_test,
            self.route_command_link_hops_per_source_test,
        ) != (100, 2, 2):
            raise ValueError("online-feedback modeled-work semantics changed")


def load_online_feedback_config(path: str | Path) -> OnlineFeedbackConfig:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("invalid FlockLab online-feedback schema")
    identities = {
        "autorole.flocklab_reset_kl_ucb_consumed_pilot.v1": (
            "flocklab_reset_kl_ucb_consumed_months_pilot_v1",
            "reset_kl_ucb_c0",
            "log_t",
        ),
        "autorole.flocklab_kl_ucb_plus_consumed_pilot.v1": (
            "flocklab_kl_ucb_plus_consumed_months_pilot_v1",
            "reset_kl_ucb_plus",
            "log_t_over_n",
        ),
    }
    identity = identities.get(document.get("schema"))
    if identity is None:
        raise ValueError("invalid FlockLab online-feedback schema")
    task_id, policy_name, index_variant = identity
    if document.get("task_id") != task_id:
        raise ValueError("invalid FlockLab online-feedback task identity")
    source, recipe = document.get("source"), document.get("recipe")
    policy, evaluation = document.get("policy"), document.get("evaluation")
    if not all(isinstance(row, dict) for row in (source, recipe, policy, evaluation)):
        raise ValueError("incomplete FlockLab online-feedback config")
    if (
        source.get("development_month") != "2019-07"
        or source.get("platform") != "sky"
        or source.get("july_retained_tests") != 223
        or tuple(source.get("common_node_ids", ())) != JULY_OCTOBER_COMMON_NODE_IDS
    ):
        raise ValueError("FlockLab online-feedback source boundary changed")
    months = source.get("consumed_evaluation_months")
    if not isinstance(months, dict):
        raise ValueError("missing consumed FlockLab month roster")
    month_rows = tuple((str(month), int(count)) for month, count in months.items())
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
    if recipe != expected_recipe:
        raise ValueError("FlockLab online-feedback July recipe changed")
    expected_policy = {
        "name": policy_name,
        "reward_range": [0.0, 1.0],
        "initialization": "pull_each_july_fit_ranked_candidate_once",
        "index": (
            "max_q_where_n_bernoulli_kl_empirical_mean_q_le_log_t"
            if index_variant == "log_t"
            else "max_q_where_n_bernoulli_kl_empirical_mean_q_le_log_t_over_n"
        ),
        "reset": "each_evaluation_month_starts_with_empty_reward_history",
        "update": "only_the_selected_route_reward_after_the_action",
        "tie_break": "lowest_relay_node_id",
        "primary_source": (
            "https://proceedings.mlr.press/v19/garivier11a.html"
            if index_variant == "log_t"
            else "https://www.jmlr.org/papers/volume25/21-0916/21-0916.pdf"
        ),
    }
    if index_variant == "log_t":
        expected_policy["exploration_c"] = 0.0
    if policy != expected_policy or evaluation.get("promotion_only") is not True:
        raise ValueError("FlockLab KL-UCB policy contract changed")
    config = OnlineFeedbackConfig(
        task_id=task_id,
        policy_name=policy_name,
        index_variant=index_variant,
        evaluation_months=month_rows,
        cases_per_month=int(evaluation["cases_per_month"]),
        min_static_improvement=float(evaluation["min_static_improvement"]),
        min_existing_feedback_improvement=float(
            evaluation["min_existing_feedback_improvement"]
        ),
        min_positive_cases=int(evaluation["min_positive_cases"]),
        min_identity_shuffle_improvement=float(
            evaluation["min_identity_shuffle_improvement"]
        ),
        min_schedule_change=float(evaluation["min_schedule_change"]),
        require_block_interval_low_above_zero=bool(
            evaluation["require_block_interval_low_above_zero"]
        ),
        require_equal_modeled_work=bool(evaluation["require_equal_modeled_work"]),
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


def _bernoulli_kl(left: float, right: float) -> float:
    epsilon = 1e-12
    left = min(max(float(left), epsilon), 1.0 - epsilon)
    right = min(max(float(right), epsilon), 1.0 - epsilon)
    return left * math.log(left / right) + (1.0 - left) * math.log(
        (1.0 - left) / (1.0 - right)
    )


def kl_ucb_index(mean: float, count: int, decision_number: int) -> float:
    if not 0.0 <= mean <= 1.0 or count <= 0 or decision_number <= count:
        raise ValueError("invalid KL-UCB index inputs")
    budget = math.log(decision_number) / count
    low, high = float(mean), 1.0
    for _ in range(48):
        middle = (low + high) / 2.0
        if _bernoulli_kl(mean, middle) <= budget:
            low = middle
        else:
            high = middle
    return low


def kl_ucb_plus_index(mean: float, count: int, decision_number: int) -> float:
    if not 0.0 <= mean <= 1.0 or count <= 0 or decision_number < count:
        raise ValueError("invalid KL-UCB+ index inputs")
    budget = max(0.0, math.log(decision_number / count)) / count
    low, high = float(mean), 1.0
    for _ in range(48):
        middle = (low + high) / 2.0
        if _bernoulli_kl(mean, middle) <= budget:
            low = middle
        else:
            high = middle
    return low


def _path_success(matrix: np.ndarray, source: int, relay: int, sink: int) -> float:
    value = float(matrix[source, relay] * matrix[relay, sink])
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("invalid selected-route reward")
    return value


def roll_reset_kl_ucb(
    prr: np.ndarray,
    sources: tuple[int, ...],
    sink: int,
    pools: Mapping[int, tuple[int, ...]],
    *,
    index_variant: str = "log_t",
    shuffle_update_identity: bool = False,
) -> ArmRollout:
    if prr.ndim != 3 or len(prr) < 3 or not sources:
        raise ValueError("invalid KL-UCB rollout matrix")
    if index_variant not in {"log_t", "log_t_over_n"}:
        raise ValueError("unknown KL-UCB index variant")
    index_function = kl_ucb_index if index_variant == "log_t" else kl_ucb_plus_index
    histories = {source: [[] for _ in pools[source]] for source in sources}
    relay_rows: list[tuple[int, ...]] = []
    reward_rows: list[tuple[float, ...]] = []
    for time in range(len(prr)):
        indices: list[int] = []
        relays: list[int] = []
        for source in sources:
            pool = pools[source]
            if len(pool) != 3 or len(set(pool)) != 3 or source in pool or sink in pool:
                raise ValueError("KL-UCB requires three valid relay candidates per source")
            if time < len(pool):
                index = time
            else:
                scores = tuple(
                    index_function(float(np.mean(values)), len(values), time + 1)
                    for values in histories[source]
                )
                index = min(
                    range(len(pool)), key=lambda item: (-scores[item], pool[item])
                )
            indices.append(index)
            relays.append(pool[index])
        rewards = tuple(
            _path_success(prr[time], source, relay, sink)
            for source, relay in zip(sources, relays)
        )
        relay_rows.append(tuple(relays))
        reward_rows.append(rewards)
        for source, index, reward in zip(sources, indices, rewards):
            update = (index + 1) % 3 if shuffle_update_identity else index
            histories[source][update].append(reward)
    base_name = "reset_kl_ucb" if index_variant == "log_t" else "reset_kl_ucb_plus"
    name = f"{base_name}_identity_shuffle" if shuffle_update_identity else base_name
    losses = tuple(1.0 - float(np.mean(row)) for row in reward_rows)
    return ArmRollout(name, losses, tuple(relay_rows), tuple(reward_rows))


def _case_slices(length: int, count: int) -> tuple[tuple[int, int], ...]:
    quotient, remainder = divmod(length, count)
    starts: list[tuple[int, int]] = []
    start = 0
    for case in range(count):
        stop = start + quotient + int(case < remainder)
        starts.append((start, stop))
        start = stop
    if start != length or any(left == right for left, right in starts):
        raise ValueError("invalid online-feedback case partition")
    return tuple(starts)


def _improvement(reference: float, candidate: float) -> float:
    if not math.isfinite(reference) or not math.isfinite(candidate) or reference <= 0:
        raise ValueError("invalid online-feedback comparison")
    return (reference - candidate) / reference


def _block_interval(
    reference: np.ndarray,
    candidate: np.ndarray,
    cases: tuple[tuple[int, int], ...],
) -> tuple[float, float]:
    sums = tuple(
        (float(reference[a:b].sum()), float(candidate[a:b].sum()), b - a)
        for a, b in cases
    )
    gains = []
    for selected in product(range(len(cases)), repeat=len(cases)):
        ref = sum(sums[index][0] for index in selected)
        got = sum(sums[index][1] for index in selected)
        gains.append(_improvement(ref, got))
    low, high = np.quantile(np.asarray(gains), (0.025, 0.975))
    return float(low), float(high)


def _modeled_work(source_count: int, tests: int, config: OnlineFeedbackConfig) -> dict[str, int]:
    task = source_count * tests * config.packets_per_source_test * 2
    acknowledgements = source_count * tests * config.block_ack_link_hops_per_source_test
    commands = source_count * tests * config.route_command_link_hops_per_source_test
    return {
        "task_packet_link_attempts": task,
        "block_ack_link_transmissions": acknowledgements,
        "route_command_link_transmissions": commands,
        "total_modeled_link_transmissions": task + acknowledgements + commands,
    }


def _hindsight_static(
    trace: FlockLabSkyTrace, recipe: FrozenRecipe, pools: Mapping[int, tuple[int, ...]]
) -> ArmRollout:
    relays = {
        source: min(
            pools[source],
            key=lambda relay: (
                -float(np.mean(
                    trace.prr[:, source, relay] * trace.prr[:, relay, recipe.sink]
                )),
                relay,
            ),
        )
        for source in recipe.sources
    }
    relay_rows = tuple(
        tuple(relays[source] for source in recipe.sources) for _ in trace.test_ids
    )
    rewards = tuple(
        tuple(
            _path_success(trace.prr[time], source, relays[source], recipe.sink)
            for source in recipe.sources
        )
        for time in range(len(trace.prr))
    )
    return ArmRollout(
        "month_hindsight_static",
        tuple(1.0 - float(np.mean(row)) for row in rewards),
        relay_rows,
        rewards,
    )


def run_consumed_month_pilot(
    july: FlockLabSkyTrace,
    evaluation_traces: Mapping[str, FlockLabSkyTrace],
    config: OnlineFeedbackConfig,
) -> dict[str, object]:
    config.validate()
    if tuple(evaluation_traces) != tuple(month for month, _ in config.evaluation_months):
        raise ValueError("online-feedback trace order or roster changed")
    base = CrossMonthConfig()
    recipe, development = fit_frozen_recipe(july, base)
    pools = dict(recipe.candidate_pools)
    month_results: dict[str, object] = {}
    all_pass = True
    for month, expected_tests in config.evaluation_months:
        trace = evaluation_traces[month]
        if trace.node_ids != july.node_ids or len(trace.prr) != expected_tests:
            raise ValueError("online-feedback evaluation trace changed")
        old = run_cross_month_evaluation(
            july,
            trace,
            CrossMonthConfig(evaluation_month=month, evaluation_tests=expected_tests),
        )
        candidate = roll_reset_kl_ucb(
            trace.prr,
            recipe.sources,
            recipe.sink,
            pools,
            index_variant=config.index_variant,
        )
        shuffled = roll_reset_kl_ucb(
            trace.prr,
            recipe.sources,
            recipe.sink,
            pools,
            index_variant=config.index_variant,
            shuffle_update_identity=True,
        )
        hindsight = _hindsight_static(trace, recipe, pools)
        old_arms = old.evaluation
        existing_name = min(
            ("static", "round_robin", "local_feedback"),
            key=lambda name: (float(old_arms[name]["mean_loss"]), name),
        )
        static_losses = np.asarray(old_arms["static"]["losses_by_test"], dtype=float)
        existing_losses = np.asarray(old_arms[existing_name]["losses_by_test"], dtype=float)
        candidate_losses = np.asarray(candidate.losses, dtype=float)
        cases = _case_slices(expected_tests, config.cases_per_month)
        static_ci = _block_interval(static_losses, candidate_losses, cases)
        existing_ci = _block_interval(existing_losses, candidate_losses, cases)
        case_rows = tuple(
            {
                "case": case,
                "start": start,
                "stop": stop,
                "tests": stop - start,
                "static_improvement": _improvement(
                    float(static_losses[start:stop].mean()),
                    float(candidate_losses[start:stop].mean()),
                ),
                "existing_reference_improvement": _improvement(
                    float(existing_losses[start:stop].mean()),
                    float(candidate_losses[start:stop].mean()),
                ),
            }
            for case, (start, stop) in enumerate(cases)
        )
        static_gain = _improvement(float(static_losses.mean()), candidate.mean_loss)
        existing_gain = _improvement(float(existing_losses.mean()), candidate.mean_loss)
        identity_gain = _improvement(shuffled.mean_loss, candidate.mean_loss)
        static_relays = np.asarray(old_arms["static"]["relay_node_ids_by_test"])
        candidate_relays = np.asarray(
            [[trace.node_ids[relay] for relay in row] for row in candidate.relays]
        )
        schedule_change = float(np.mean(candidate_relays != static_relays))
        action_change = float(np.mean(candidate_relays[1:] != candidate_relays[:-1]))
        work = _modeled_work(len(recipe.sources), expected_tests, config)
        feedback_arm_names = (
            ("reset_kl_ucb", "kl_ucb_identity_shuffle")
            if config.index_variant == "log_t"
            else ("reset_kl_ucb_plus", "reset_kl_ucb_plus_identity_shuffle")
        )
        checks = {
            "static_improvement": static_gain >= config.min_static_improvement,
            "static_block_interval": (
                static_ci[0] > 0 if config.require_block_interval_low_above_zero else True
            ),
            "positive_cases": sum(row["static_improvement"] > 0 for row in case_rows)
            >= config.min_positive_cases,
            "existing_feedback_improvement": existing_gain
            >= config.min_existing_feedback_improvement,
            "identity_shuffle_improvement": identity_gain
            >= config.min_identity_shuffle_improvement,
            "schedule_change": schedule_change >= config.min_schedule_change,
            "equal_modeled_work": config.require_equal_modeled_work,
        }
        month_pass = all(checks.values())
        all_pass = all_pass and month_pass
        month_results[month] = {
            "pass": month_pass,
            "checks": checks,
            "metrics": {
                "candidate_loss": candidate.mean_loss,
                "static_loss": float(static_losses.mean()),
                "static_improvement": static_gain,
                "static_block_95_interval": list(static_ci),
                "positive_static_cases": sum(
                    row["static_improvement"] > 0 for row in case_rows
                ),
                "existing_reference_name": existing_name,
                "existing_reference_loss": float(existing_losses.mean()),
                "existing_reference_improvement": existing_gain,
                "existing_block_95_interval": list(existing_ci),
                "identity_shuffle_loss": shuffled.mean_loss,
                "identity_shuffle_improvement": identity_gain,
                "month_hindsight_static_loss": hindsight.mean_loss,
                "schedule_change_from_static": schedule_change,
                "candidate_action_change_rate": action_change,
            },
            "case_rows": list(case_rows),
            "candidate_losses_by_test": list(candidate.losses),
            "candidate_relay_node_ids_by_test": candidate_relays.tolist(),
            "modeled_work_by_arm": {
                name: dict(work)
                for name in (
                    "static", "round_robin", "local_feedback",
                    *feedback_arm_names,
                )
            },
            "privileged": {
                "month_hindsight_static_admission_eligible": False,
                "current_full_matrix_loss": old_arms[
                    "privileged_current_full_matrix"
                ]["mean_loss"],
                "previous_full_matrix_loss": old_arms[
                    "privileged_previous_full_matrix"
                ]["mean_loss"],
            },
            "source_audit": trace.audit,
        }
    return {
        "schema": (
            "autorole.flocklab_reset_kl_ucb_consumed_result.v1"
            if config.index_variant == "log_t"
            else "autorole.flocklab_kl_ucb_plus_consumed_result.v1"
        ),
        "task_id": config.task_id,
        "decision": {
            ("reset_kl_ucb_c0", True): "PROMOTE_RESET_KL_UCB_TO_FRESH_MONTH",
            ("reset_kl_ucb_c0", False): "REJECT_RESET_KL_UCB_CONSUMED_PILOT",
            ("reset_kl_ucb_plus", True): "PROMOTE_KL_UCB_PLUS_TO_FRESH_MONTH",
            ("reset_kl_ucb_plus", False): "REJECT_KL_UCB_PLUS_CONSUMED_PILOT",
        }[(config.policy_name, all_pass)],
        "promotion_only": True,
        "confirmation_evidence": False,
        "config": asdict(config),
        "development": development,
        "recipe": {
            "sink_node_id": july.node_ids[recipe.sink],
            "source_node_ids": [july.node_ids[source] for source in recipe.sources],
            "candidate_pool_node_ids": {
                str(july.node_ids[source]): [july.node_ids[relay] for relay in pool]
                for source, pool in recipe.candidate_pools
            },
        },
        "months": month_results,
        "information_boundary": {
            "current_unselected_values_used": False,
            "future_values_used": False,
            "month_label_used_as_feature": False,
            "reward_history_reset_each_month": True,
            "selected_reward_available_only_after_action": True,
            "december_or_later_opened": False,
            "matched_work_is_modeled_not_energy": True,
            "index_variant": config.index_variant,
        },
    }


__all__ = [
    "OnlineFeedbackConfig",
    "kl_ucb_index",
    "kl_ucb_plus_index",
    "load_online_feedback_config",
    "roll_reset_kl_ucb",
    "run_consumed_month_pilot",
]
