"""Fixed-work relay-to-sink probe frontier on consumed FlockLab months."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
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
    CrossMonthConfig,
    FrozenRecipe,
    fit_frozen_recipe,
    run_cross_month_evaluation,
)
from autorole.data.p1r_flocklab_online_feedback import (
    _block_interval,
    _case_slices,
    _improvement,
    roll_reset_kl_ucb,
)


@dataclass(frozen=True)
class PaidProbeConfig:
    task_id: str
    evaluation_months: tuple[tuple[str, int], ...]
    probe_packets: tuple[int, ...]
    probe_seeds: tuple[int, ...]
    probe_relay_node_ids: tuple[int, ...]
    cases_per_month: int
    min_existing_improvement: float
    min_seed_wins: int
    min_identity_shuffle_improvement: float
    require_block_interval_low_above_zero: bool
    require_all_three_months: bool
    baseline_total_link_transmissions: int
    fixed_control_link_transmissions: int
    base_task_packets_per_source: int
    prior_alpha: float
    prior_beta: float

    def validate(self) -> None:
        if self.task_id != "flocklab_paid_second_hop_probe_frontier_consumed_v1":
            raise ValueError("paid-probe task identity changed")
        if self.evaluation_months != (
            ("2019-10", 130), ("2019-11", 108), ("2019-12", 100)
        ):
            raise ValueError("paid-probe consumed-month roster changed")
        if self.probe_packets != (4, 8, 16, 32) or self.probe_seeds != (
            9101, 9109, 9127, 9133, 9151, 9173
        ):
            raise ValueError("paid-probe bounded frontier changed")
        if self.probe_relay_node_ids != (1, 2, 3, 11, 15, 20, 23, 25, 26, 32):
            raise ValueError("paid-probe relay roster changed")
        if (
            self.cases_per_month,
            self.min_seed_wins,
            self.min_existing_improvement,
            self.min_identity_shuffle_improvement,
        ) != (6, 5, 0.05, 0.10):
            raise ValueError("paid-probe gate changed")
        if not self.require_block_interval_low_above_zero or not self.require_all_three_months:
            raise ValueError("paid-probe cross-month gate changed")
        if (
            self.baseline_total_link_transmissions,
            self.fixed_control_link_transmissions,
            self.base_task_packets_per_source,
            self.prior_alpha,
            self.prior_beta,
        ) != (3264, 64, 100, 1.0, 1.0):
            raise ValueError("paid-probe work or posterior changed")


def load_paid_probe_config(path: str | Path) -> PaidProbeConfig:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != (
        "autorole.flocklab_paid_second_hop_probe_frontier_consumed.v1"
    ):
        raise ValueError("invalid paid-probe config schema")
    source, recipe = document.get("source"), document.get("recipe")
    probe, work = document.get("probe"), document.get("work")
    evaluation, boundary = document.get("evaluation"), document.get("information_boundary")
    if not all(
        isinstance(row, dict)
        for row in (source, recipe, probe, work, evaluation, boundary)
    ):
        raise ValueError("incomplete paid-probe config")
    if (
        source.get("development_month") != "2019-07"
        or source.get("platform") != "sky"
        or source.get("july_retained_tests") != 223
        or tuple(source.get("common_node_ids", ())) != JULY_OCTOBER_COMMON_NODE_IDS
    ):
        raise ValueError("paid-probe source boundary changed")
    months = source.get("consumed_evaluation_months")
    if not isinstance(months, dict):
        raise ValueError("missing paid-probe month roster")
    expected_recipe = {
        "fit_tests": 74,
        "tune_tests": 74,
        "development_tests": 75,
        "candidate_pool_size": 3,
        "direct_prr_max": 0.5,
        "static_two_hop_prr_min": 0.5,
        "source_count": 16,
        "frozen_sink_node_id": 10,
        "frozen_probe_relay_node_ids": [1, 2, 3, 11, 15, 20, 23, 25, 26, 32],
        "base_task_packets_per_source": 100,
        "block_ack_link_hops_per_source_test": 2,
        "route_command_link_hops_per_source_test": 2,
    }
    expected_probe = {
        "phase": "before_current_task_route_decision",
        "packets_per_relay_frontier": [4, 8, 16, 32],
        "paired_probe_seeds": [9101, 9109, 9127, 9133, 9151, 9173],
        "outcome_model": "keyed_nested_bernoulli_draws_from_current_relay_to_sink_prr",
        "posterior": "beta_binomial_mean",
        "prior_alpha": 1.0,
        "prior_beta": 1.0,
        "first_hop_model": "july_fit_mean_source_to_relay",
        "route_score": "july_first_hop_mean_times_current_probe_posterior",
        "probe_ack_transmissions": 0,
        "rationale": "sink_directly_counts_received_probe_packets",
        "wrong_identity_control": "cyclic_shift_probe_posterior_over_sorted_relay_ids",
        "exact_current_second_hop_ceiling": "same_task_capacity_and_probe_cost_but_true_current_prr",
    }
    expected_work = {
        "baseline_total_link_transmissions_per_test": 3264,
        "fixed_control_link_transmissions_per_test": 64,
        "candidate_task_packets_per_source_rule": "floor_remaining_link_budget_divided_by_two_hops_and_16_sources",
        "leftover_link_transmissions": "dummy_and_task_ineligible",
        "require_exact_total_equality": True,
        "task_loss": "one_minus_expected_successful_task_packets_divided_by_1600_baseline_capacity",
    }
    if recipe != expected_recipe or probe != expected_probe or work != expected_work:
        raise ValueError("paid-probe recipe, probe, or work boundary changed")
    if (
        evaluation.get("selection") != "lowest_probe_count_passing_every_gate"
        or evaluation.get("promotion_only") != "freeze_one_budget_for_january_confirmation"
    ):
        raise ValueError("paid-probe selection boundary changed")
    if (
        boundary.get("candidate_status") != "paid_link_task_controller"
        or boundary.get("deployment_claim") is not False
        or boundary.get("forbidden") != [
            "current_source_to_relay_prr",
            "unprobed_current_value",
            "future_value",
            "outcome_selected_seed",
            "outcome_selected_frontier",
            "january_or_later",
            "learner",
            "hardware",
            "BLE",
            "physical_energy_claim",
            "deployment_claim",
        ]
    ):
        raise ValueError("paid-probe information boundary changed")
    if document.get("primary_source") != "https://doi.org/10.1109/ISIT57864.2024.10619238":
        raise ValueError("paid-probe primary source changed")
    config = PaidProbeConfig(
        task_id=str(document.get("task_id")),
        evaluation_months=tuple((str(key), int(value)) for key, value in months.items()),
        probe_packets=tuple(int(value) for value in probe["packets_per_relay_frontier"]),
        probe_seeds=tuple(int(value) for value in probe["paired_probe_seeds"]),
        probe_relay_node_ids=tuple(int(value) for value in recipe["frozen_probe_relay_node_ids"]),
        cases_per_month=int(evaluation.get("cases_per_month", -1)),
        min_existing_improvement=float(evaluation.get("min_existing_improvement", -1)),
        min_seed_wins=int(evaluation.get("min_seed_wins", -1)),
        min_identity_shuffle_improvement=float(
            evaluation.get("min_identity_shuffle_improvement", -1)
        ),
        require_block_interval_low_above_zero=bool(
            evaluation.get("require_block_interval_low_above_zero")
        ),
        require_all_three_months=bool(evaluation.get("require_all_three_months")),
        baseline_total_link_transmissions=int(
            work["baseline_total_link_transmissions_per_test"]
        ),
        fixed_control_link_transmissions=int(
            work["fixed_control_link_transmissions_per_test"]
        ),
        base_task_packets_per_source=int(recipe["base_task_packets_per_source"]),
        prior_alpha=float(probe["prior_alpha"]),
        prior_beta=float(probe["prior_beta"]),
    )
    config.validate()
    return config


@dataclass(frozen=True)
class ProbeRollout:
    losses: tuple[float, ...]
    relay_rows: tuple[tuple[int, ...], ...]
    probe_draw_sha256: str
    work: dict[str, int]
    task_packets_per_source: int

    @property
    def mean_loss(self) -> float:
        return float(np.mean(self.losses))


def _probe_uniforms(
    seed: int, month: str, test_id: int, relay_node_id: int, maximum: int
) -> np.ndarray:
    key = f"autorole-paid-probe-v1|{seed}|{month}|{test_id}|{relay_node_id}"
    integer = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")
    return np.random.default_rng(integer).random(maximum)


def _candidate_work(
    source_count: int, relay_count: int, probe_packets: int, config: PaidProbeConfig
) -> tuple[dict[str, int], int]:
    probe = relay_count * probe_packets
    available = (
        config.baseline_total_link_transmissions
        - config.fixed_control_link_transmissions
        - probe
    )
    task_packets = available // (2 * source_count)
    task_attempts = task_packets * 2 * source_count
    dummy = available - task_attempts
    work = {
        "task_packet_link_attempts": task_attempts,
        "block_ack_link_transmissions": source_count * 2,
        "route_command_link_transmissions": source_count * 2,
        "probe_link_transmissions": probe,
        "dummy_link_transmissions": dummy,
        "total_modeled_link_transmissions": (
            task_attempts + source_count * 4 + probe + dummy
        ),
    }
    if work["total_modeled_link_transmissions"] != config.baseline_total_link_transmissions:
        raise ValueError("paid-probe work does not close exactly")
    return work, task_packets


def roll_paid_second_hop_probe(
    trace: FlockLabSkyTrace,
    recipe: FrozenRecipe,
    first_hop_means: Mapping[tuple[int, int], float],
    config: PaidProbeConfig,
    *,
    probe_packets: int,
    seed: int,
    wrong_identity: bool = False,
    exact_current_ceiling: bool = False,
) -> ProbeRollout:
    config.validate()
    pools = dict(recipe.candidate_pools)
    relays = tuple(sorted({relay for pool in pools.values() for relay in pool}))
    relay_nodes = tuple(trace.node_ids[relay] for relay in relays)
    if relay_nodes != config.probe_relay_node_ids:
        raise ValueError("paid-probe runtime relay roster changed")
    if probe_packets not in config.probe_packets or seed not in config.probe_seeds:
        raise ValueError("paid-probe runtime budget or seed changed")
    work, task_packets = _candidate_work(
        len(recipe.sources), len(relays), probe_packets, config
    )
    next_relay = {
        relay: relays[(index + 1) % len(relays)]
        for index, relay in enumerate(relays)
    }
    losses: list[float] = []
    relay_rows: list[tuple[int, ...]] = []
    digest = hashlib.sha256()
    maximum = max(config.probe_packets)
    for offset, matrix in enumerate(trace.prr):
        estimates: dict[int, float] = {}
        for relay in relays:
            probability = float(matrix[relay, recipe.sink])
            if not 0 <= probability <= 1:
                raise ValueError("invalid paid-probe probability")
            uniforms = _probe_uniforms(
                seed,
                str(trace.audit.get("month")),
                trace.test_ids[offset],
                trace.node_ids[relay],
                maximum,
            )
            successes = int(np.sum(uniforms[:probe_packets] < probability))
            digest.update(successes.to_bytes(2, "little"))
            estimate = (
                probability
                if exact_current_ceiling
                else (successes + config.prior_alpha)
                / (probe_packets + config.prior_alpha + config.prior_beta)
            )
            target = next_relay[relay] if wrong_identity else relay
            estimates[target] = estimate
        selected = tuple(
            min(
                pools[source],
                key=lambda relay: (
                    -first_hop_means[source, relay] * estimates[relay],
                    relay,
                ),
            )
            for source in recipe.sources
        )
        expected_successes = task_packets * sum(
            float(matrix[source, relay] * matrix[relay, recipe.sink])
            for source, relay in zip(recipe.sources, selected)
        )
        capacity = config.base_task_packets_per_source * len(recipe.sources)
        loss = 1.0 - expected_successes / capacity
        if not math.isfinite(loss) or not 0 <= loss <= 1:
            raise ValueError("invalid paid-probe fixed-capacity loss")
        losses.append(loss)
        relay_rows.append(selected)
    return ProbeRollout(
        losses=tuple(losses),
        relay_rows=tuple(relay_rows),
        probe_draw_sha256=digest.hexdigest(),
        work=work,
        task_packets_per_source=task_packets,
    )


def _baseline_work(source_count: int, config: PaidProbeConfig) -> dict[str, int]:
    work = {
        "task_packet_link_attempts": (
            source_count * config.base_task_packets_per_source * 2
        ),
        "block_ack_link_transmissions": source_count * 2,
        "route_command_link_transmissions": source_count * 2,
        "probe_link_transmissions": 0,
        "dummy_link_transmissions": 0,
        "total_modeled_link_transmissions": config.baseline_total_link_transmissions,
    }
    if sum(value for key, value in work.items() if key != "total_modeled_link_transmissions") != work["total_modeled_link_transmissions"]:
        raise ValueError("paid-probe baseline work does not close")
    return work


def run_paid_probe_frontier(
    july: FlockLabSkyTrace,
    traces: Mapping[str, FlockLabSkyTrace],
    config: PaidProbeConfig,
) -> dict[str, object]:
    config.validate()
    if tuple(traces) != tuple(month for month, _ in config.evaluation_months):
        raise ValueError("paid-probe trace order changed")
    base = CrossMonthConfig()
    recipe, development = fit_frozen_recipe(july, base)
    if len(recipe.sources) != 16 or july.node_ids[recipe.sink] != 10:
        raise ValueError("paid-probe July recipe identity changed")
    pools = dict(recipe.candidate_pools)
    fit = july.prr[:base.fit_tests]
    first_means = {
        (source, relay): float(np.mean(fit[:, source, relay]))
        for source in recipe.sources
        for relay in pools[source]
    }
    month_context: dict[str, dict[str, object]] = {}
    for month, expected_tests in config.evaluation_months:
        trace = traces[month]
        if trace.node_ids != july.node_ids or len(trace.prr) != expected_tests:
            raise ValueError("paid-probe trace denominator changed")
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
        arm_losses = {
            "static": float(old.evaluation["static"]["mean_loss"]),
            "round_robin": float(old.evaluation["round_robin"]["mean_loss"]),
            "local_feedback": float(old.evaluation["local_feedback"]["mean_loss"]),
            "reset_kl_ucb_c0": standard.mean_loss,
            "reset_kl_ucb_plus": path_plus.mean_loss,
        }
        reference = min(arm_losses, key=lambda name: (arm_losses[name], name))
        reference_losses = (
            np.asarray(old.evaluation[reference]["losses_by_test"], dtype=float)
            if reference in old.evaluation
            else np.asarray(
                standard.losses if reference == "reset_kl_ucb_c0" else path_plus.losses
            )
        )
        month_context[month] = {
            "trace": trace,
            "reference_name": reference,
            "reference_loss": arm_losses[reference],
            "reference_losses": reference_losses,
            "static_relays": np.asarray(
                old.evaluation["static"]["relay_node_ids_by_test"], dtype=int
            ),
            "whole_arm_losses": arm_losses,
        }
    budget_results: dict[str, object] = {}
    selected_budget: int | None = None
    baseline_work = _baseline_work(len(recipe.sources), config)
    for probe_packets in config.probe_packets:
        months: dict[str, object] = {}
        budget_pass = True
        for month, _ in config.evaluation_months:
            context = month_context[month]
            trace = context["trace"]
            assert isinstance(trace, FlockLabSkyTrace)
            candidates = [
                roll_paid_second_hop_probe(
                    trace,
                    recipe,
                    first_means,
                    config,
                    probe_packets=probe_packets,
                    seed=seed,
                )
                for seed in config.probe_seeds
            ]
            wrong = [
                roll_paid_second_hop_probe(
                    trace,
                    recipe,
                    first_means,
                    config,
                    probe_packets=probe_packets,
                    seed=seed,
                    wrong_identity=True,
                )
                for seed in config.probe_seeds
            ]
            ceiling = roll_paid_second_hop_probe(
                trace,
                recipe,
                first_means,
                config,
                probe_packets=probe_packets,
                seed=config.probe_seeds[0],
                exact_current_ceiling=True,
            )
            candidate_by_test = np.mean(
                np.asarray([row.losses for row in candidates]), axis=0
            )
            wrong_by_test = np.mean(np.asarray([row.losses for row in wrong]), axis=0)
            reference_loss = float(context["reference_loss"])
            reference_losses = np.asarray(context["reference_losses"], dtype=float)
            gain = _improvement(reference_loss, float(candidate_by_test.mean()))
            identity_gain = _improvement(
                float(wrong_by_test.mean()), float(candidate_by_test.mean())
            )
            interval = _block_interval(
                reference_losses,
                candidate_by_test,
                _case_slices(len(trace.prr), config.cases_per_month),
            )
            seed_wins = sum(row.mean_loss < reference_loss for row in candidates)
            work_equal = all(
                row.work["total_modeled_link_transmissions"]
                == baseline_work["total_modeled_link_transmissions"]
                for row in (*candidates, *wrong, ceiling)
            )
            checks = {
                "existing_improvement": gain >= config.min_existing_improvement,
                "block_interval": (
                    interval[0] > 0
                    if config.require_block_interval_low_above_zero
                    else True
                ),
                "seed_wins": seed_wins >= config.min_seed_wins,
                "identity_shuffle_improvement": identity_gain
                >= config.min_identity_shuffle_improvement,
                "exact_total_work": work_equal,
            }
            month_pass = all(checks.values())
            budget_pass = budget_pass and month_pass
            static_relays = np.asarray(context["static_relays"])
            schedule_change = float(np.mean([
                np.mean(
                    np.asarray([
                        [trace.node_ids[relay] for relay in row]
                        for row in rollout.relay_rows
                    ])
                    != static_relays
                )
                for rollout in candidates
            ]))
            months[month] = {
                "pass": month_pass,
                "checks": checks,
                "metrics": {
                    "candidate_loss": float(candidate_by_test.mean()),
                    "existing_reference_name": context["reference_name"],
                    "existing_reference_loss": reference_loss,
                    "existing_reference_improvement": gain,
                    "block_95_interval": list(interval),
                    "seed_wins": seed_wins,
                    "wrong_identity_loss": float(wrong_by_test.mean()),
                    "identity_shuffle_improvement": identity_gain,
                    "exact_current_second_hop_ceiling_loss": ceiling.mean_loss,
                    "schedule_change_from_static": schedule_change,
                },
                "candidate_losses_by_test_seed_mean": candidate_by_test.tolist(),
                "seed_rows": [
                    {
                        "seed": seed,
                        "mean_loss": rollout.mean_loss,
                        "probe_draw_sha256": rollout.probe_draw_sha256,
                    }
                    for seed, rollout in zip(config.probe_seeds, candidates)
                ],
            }
        budget_results[str(probe_packets)] = {
            "pass": budget_pass,
            "task_packets_per_source": _candidate_work(
                len(recipe.sources), len(config.probe_relay_node_ids), probe_packets, config
            )[1],
            "candidate_work": _candidate_work(
                len(recipe.sources), len(config.probe_relay_node_ids), probe_packets, config
            )[0],
            "baseline_work": baseline_work,
            "months": months,
        }
        if budget_pass and selected_budget is None:
            selected_budget = probe_packets
    return {
        "schema": "autorole.flocklab_paid_second_hop_probe_frontier_result.v1",
        "task_id": config.task_id,
        "decision": (
            "PROMOTE_PAID_PROBE_BUDGET_TO_JANUARY"
            if selected_budget is not None
            else "REJECT_PAID_SECOND_HOP_PROBE_FRONTIER"
        ),
        "selected_probe_packets_per_relay": selected_budget,
        "promotion_only": True,
        "development": development,
        "probe_relay_node_ids": list(config.probe_relay_node_ids),
        "probe_seeds": list(config.probe_seeds),
        "budgets": budget_results,
        "information_boundary": {
            "current_source_to_relay_used": False,
            "current_second_hop_used_only_through_paid_probe_samples": True,
            "future_values_used": False,
            "exact_current_second_hop_ceiling_admission_eligible": False,
            "total_link_transmissions_matched": True,
            "physical_energy_claim": False,
            "january_or_later_opened": False,
        },
    }


__all__ = [
    "PaidProbeConfig",
    "load_paid_probe_config",
    "roll_paid_second_hop_probe",
    "run_paid_probe_frontier",
]
