"""Persistent periodic relay-state probing on consumed FlockLab traces."""

from __future__ import annotations

from collections import Counter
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
from autorole.data.p1r_flocklab_paid_probe import (
    PaidProbeConfig,
    _probe_uniforms,
    roll_paid_second_hop_probe,
)


@dataclass(frozen=True)
class PersistentProbeConfig:
    task_id: str
    evaluation_months: tuple[tuple[str, int], ...]
    cadence_candidates: tuple[int, ...]
    probe_seeds: tuple[int, ...]
    relay_node_ids: tuple[int, ...]
    incidence: tuple[tuple[int, int], ...]
    weighted_allocation: tuple[tuple[int, int], ...]
    uniform_allocation: tuple[tuple[int, int], ...]
    total_probe_packets: int
    refresh_task_packets: int
    hold_task_packets: int
    total_transmissions: int
    fixed_control_transmissions: int
    cases_per_month: int
    min_improvement: float
    min_seed_wins: int
    min_identity_improvement: float
    min_persistence_removed_gain: float
    prior_alpha: float
    prior_beta: float

    def validate(self) -> None:
        if self.task_id != "flocklab_persistent_periodic_probe_consumed_v1":
            raise ValueError("persistent-probe task identity changed")
        if self.evaluation_months != (
            ("2019-10", 130), ("2019-11", 108), ("2019-12", 100)
        ):
            raise ValueError("persistent-probe consumed roster changed")
        if self.cadence_candidates != (1, 2, 4, 8) or self.probe_seeds != (
            9203, 9209, 9221, 9227, 9239, 9241
        ):
            raise ValueError("persistent-probe bounded selection changed")
        if self.relay_node_ids != (1, 2, 3, 11, 15, 20, 23, 25, 26, 32):
            raise ValueError("persistent-probe relay roster changed")
        if dict(self.incidence) != {
            1: 1, 2: 1, 3: 11, 11: 2, 15: 6,
            20: 4, 23: 9, 25: 5, 26: 4, 32: 5,
        }:
            raise ValueError("persistent-probe pool incidence changed")
        if dict(self.weighted_allocation) != {
            1: 1, 2: 1, 3: 15, 11: 3, 15: 8,
            20: 5, 23: 12, 25: 7, 26: 5, 32: 7,
        } or dict(self.uniform_allocation) != {
            1: 7, 2: 7, 3: 7, 11: 7, 15: 6,
            20: 6, 23: 6, 25: 6, 26: 6, 32: 6,
        }:
            raise ValueError("persistent-probe allocation changed")
        if sum(dict(self.weighted_allocation).values()) != 64 or sum(
            dict(self.uniform_allocation).values()
        ) != 64:
            raise ValueError("persistent-probe allocation does not close")
        if (
            self.total_probe_packets,
            self.refresh_task_packets,
            self.hold_task_packets,
            self.total_transmissions,
            self.fixed_control_transmissions,
        ) != (64, 98, 100, 3264, 64):
            raise ValueError("persistent-probe work changed")
        if (
            self.cases_per_month,
            self.min_seed_wins,
            self.min_improvement,
            self.min_identity_improvement,
            self.min_persistence_removed_gain,
            self.prior_alpha,
            self.prior_beta,
        ) != (6, 5, 0.05, 0.10, 0.10, 1.0, 1.0):
            raise ValueError("persistent-probe gate or posterior changed")


def _integer_map(value: object, name: str) -> tuple[tuple[int, int], ...]:
    if not isinstance(value, dict):
        raise ValueError(f"missing persistent-probe {name}")
    return tuple(sorted((int(key), int(count)) for key, count in value.items()))


def load_persistent_probe_config(path: str | Path) -> PersistentProbeConfig:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != (
        "autorole.flocklab_persistent_periodic_probe_consumed.v1"
    ):
        raise ValueError("invalid persistent-probe config schema")
    source, recipe, probe = document.get("source"), document.get("recipe"), document.get("probe")
    work, evaluation, boundary = (
        document.get("work"), document.get("evaluation"), document.get("information_boundary")
    )
    if not all(isinstance(row, dict) for row in (source, recipe, probe, work, evaluation, boundary)):
        raise ValueError("incomplete persistent-probe config")
    if (
        source.get("development_month") != "2019-07"
        or source.get("platform") != "sky"
        or source.get("july_retained_tests") != 223
        or tuple(source.get("common_node_ids", ())) != JULY_OCTOBER_COMMON_NODE_IDS
        or (recipe.get("fit_tests"), recipe.get("tune_tests"), recipe.get("development_tests"))
        != (74, 74, 75)
        or recipe.get("candidate_pool_size") != 3
        or recipe.get("source_count") != 16
        or recipe.get("frozen_sink_node_id") != 10
    ):
        raise ValueError("persistent-probe source or recipe changed")
    expected_probe = {
        "phase": "before_current_task_route_decision_on_refresh_steps",
        "cadence_selection": "lowest_six_seed_mean_fixed_capacity_loss_on_july_tune_only",
        "posterior": "per_refresh_beta_binomial_mean",
        "hold": "reuse_last_refresh_posterior_until_next_refresh",
        "reset": "each_split_or_month_starts_without_a_held_probe_posterior_and_refreshes_step_zero",
        "first_hop_model": "july_fit_mean_source_to_relay",
        "route_score": "july_first_hop_mean_times_held_relay_posterior",
    }
    if any(probe.get(key) != value for key, value in expected_probe.items()):
        raise ValueError("persistent-probe timing or belief changed")
    if (
        work.get("require_exact_per_test_total_equality") is not True
        or work.get("task_loss")
        != "one_minus_expected_successful_task_packets_divided_by_1600_baseline_capacity"
        or evaluation.get("require_block_interval_low_above_zero") is not True
        or evaluation.get("require_all_three_months") is not True
        or evaluation.get("whole_reference")
        != "strongest_entire_arm_including_equal_cost_uniform_periodic_control"
        or evaluation.get("promotion_only")
        != "freeze_selected_cadence_for_one_later_fresh_month"
    ):
        raise ValueError("persistent-probe evaluation boundary changed")
    if (
        boundary.get("candidate_status") != "paid_persistent_link_state_controller"
        or boundary.get("deployment_claim") is not False
        or boundary.get("current_unprobed_link_visible") is not False
        or boundary.get("current_source_to_relay_visible") is not False
        or boundary.get("no_persistence_ablation_keeps_exact_probe_schedule_draws_and_work") is not True
        or boundary.get("wrong_identity_control_keeps_exact_probe_schedule_draws_and_work") is not True
    ):
        raise ValueError("persistent-probe information boundary changed")
    forbidden = boundary.get("forbidden")
    if forbidden != [
        "consumed_outcome_selected_cadence", "current_unprobed_link",
        "current_source_to_relay_prr", "future_value", "january_or_later",
        "learner", "hardware", "BLE", "physical_energy_claim", "deployment_claim",
    ]:
        raise ValueError("persistent-probe forbidden input roster changed")
    months = source.get("consumed_evaluation_months")
    if not isinstance(months, dict):
        raise ValueError("missing persistent-probe evaluation months")
    config = PersistentProbeConfig(
        task_id=str(document.get("task_id")),
        evaluation_months=tuple((str(key), int(value)) for key, value in months.items()),
        cadence_candidates=tuple(int(value) for value in probe.get("cadence_candidates", ())),
        probe_seeds=tuple(int(value) for value in probe.get("paired_probe_seeds", ())),
        relay_node_ids=tuple(int(value) for value in recipe.get("frozen_probe_relay_node_ids", ())),
        incidence=_integer_map(recipe.get("pool_incidence_by_relay_node_id"), "incidence"),
        weighted_allocation=_integer_map(probe.get("incidence_weighted_allocation"), "weighted allocation"),
        uniform_allocation=_integer_map(probe.get("uniform_control_allocation"), "uniform allocation"),
        total_probe_packets=int(probe.get("total_probe_packets_on_refresh", -1)),
        refresh_task_packets=int(work.get("refresh_task_packets_per_source", -1)),
        hold_task_packets=int(work.get("hold_task_packets_per_source", -1)),
        total_transmissions=int(work.get("total_modeled_link_transmissions_per_test", -1)),
        fixed_control_transmissions=int(work.get("fixed_control_link_transmissions_per_test", -1)),
        cases_per_month=int(evaluation.get("cases_per_month", -1)),
        min_improvement=float(evaluation.get("min_existing_improvement", -1)),
        min_seed_wins=int(evaluation.get("min_seed_wins", -1)),
        min_identity_improvement=float(evaluation.get("min_identity_shuffle_improvement", -1)),
        min_persistence_removed_gain=float(evaluation.get("min_persistence_removed_gain", -1)),
        prior_alpha=float(probe.get("prior_alpha", -1)),
        prior_beta=float(probe.get("prior_beta", -1)),
    )
    config.validate()
    return config


@dataclass(frozen=True)
class PersistentProbeRollout:
    losses: tuple[float, ...]
    relay_rows: tuple[tuple[int, ...], ...]
    work_rows: tuple[dict[str, int], ...]
    probe_draw_sha256: str

    @property
    def mean_loss(self) -> float:
        return float(np.mean(self.losses))


def _slice_trace(trace: FlockLabSkyTrace, start: int, stop: int, label: str) -> FlockLabSkyTrace:
    audit = dict(trace.audit)
    audit["month"] = label
    audit["parent_slice"] = [start, stop]
    return FlockLabSkyTrace(
        timestamps=trace.timestamps[start:stop],
        test_ids=trace.test_ids[start:stop],
        node_ids=trace.node_ids,
        prr=np.asarray(trace.prr[start:stop]).copy(),
        audit=audit,
    )


def _recipe_inputs(
    july: FlockLabSkyTrace, recipe: FrozenRecipe, config: PersistentProbeConfig
) -> tuple[dict[int, tuple[int, ...]], dict[tuple[int, int], float], dict[int, float]]:
    if len(recipe.sources) != 16 or july.node_ids[recipe.sink] != 10:
        raise ValueError("persistent-probe July recipe identity changed")
    pools = dict(recipe.candidate_pools)
    relays = tuple(sorted({relay for pool in pools.values() for relay in pool}))
    if tuple(july.node_ids[relay] for relay in relays) != config.relay_node_ids:
        raise ValueError("persistent-probe relay identity changed")
    incidence = Counter(relay for pool in pools.values() for relay in pool)
    if {july.node_ids[key]: value for key, value in incidence.items()} != dict(config.incidence):
        raise ValueError("persistent-probe runtime incidence changed")
    fit = july.prr[:74]
    first = {
        (source, relay): float(np.mean(fit[:, source, relay]))
        for source in recipe.sources for relay in pools[source]
    }
    second = {relay: float(np.mean(fit[:, relay, recipe.sink])) for relay in relays}
    return pools, first, second


def _work_row(source_count: int, probes: int, task_packets: int, config: PersistentProbeConfig) -> dict[str, int]:
    task = source_count * task_packets * 2
    row = {
        "task_packet_link_attempts": task,
        "block_ack_link_transmissions": source_count * 2,
        "route_command_link_transmissions": source_count * 2,
        "probe_link_transmissions": probes,
        "dummy_link_transmissions": config.total_transmissions - task - source_count * 4 - probes,
        "total_modeled_link_transmissions": config.total_transmissions,
    }
    if row["dummy_link_transmissions"] < 0 or sum(
        value for key, value in row.items() if key != "total_modeled_link_transmissions"
    ) != config.total_transmissions:
        raise ValueError("persistent-probe per-step work does not close")
    return row


def roll_persistent_probe(
    trace: FlockLabSkyTrace,
    recipe: FrozenRecipe,
    first_hop_means: Mapping[tuple[int, int], float],
    july_second_hop_means: Mapping[int, float],
    config: PersistentProbeConfig,
    *,
    cadence: int,
    seed: int,
    allocation: str = "weighted",
    wrong_identity: bool = False,
    keep_persistence: bool = True,
) -> PersistentProbeRollout:
    config.validate()
    if cadence not in config.cadence_candidates or seed not in config.probe_seeds:
        raise ValueError("persistent-probe cadence or seed changed")
    pools = dict(recipe.candidate_pools)
    relays = tuple(sorted({relay for pool in pools.values() for relay in pool}))
    relay_by_node = {trace.node_ids[relay]: relay for relay in relays}
    allocation_by_node = dict(
        config.weighted_allocation if allocation == "weighted" else config.uniform_allocation
    )
    if allocation not in {"weighted", "uniform"} or tuple(sorted(relay_by_node)) != config.relay_node_ids:
        raise ValueError("persistent-probe allocation or relay identity changed")
    assigned = {relay_by_node[node]: count for node, count in allocation_by_node.items()}
    next_relay = {relay: relays[(index + 1) % len(relays)] for index, relay in enumerate(relays)}
    held = dict(july_second_hop_means)
    losses: list[float] = []
    rows: list[tuple[int, ...]] = []
    work_rows: list[dict[str, int]] = []
    digest = hashlib.sha256()
    for offset, matrix in enumerate(trace.prr):
        refresh = offset % cadence == 0
        if refresh:
            updates: dict[int, float] = {}
            for relay in relays:
                count = assigned[relay]
                uniforms = _probe_uniforms(
                    seed, str(trace.audit.get("month")), trace.test_ids[offset],
                    trace.node_ids[relay], count,
                )
                successes = int(np.sum(uniforms < float(matrix[relay, recipe.sink])))
                digest.update(trace.node_ids[relay].to_bytes(2, "little"))
                digest.update(successes.to_bytes(2, "little"))
                target = next_relay[relay] if wrong_identity else relay
                updates[target] = (
                    successes + config.prior_alpha
                ) / (count + config.prior_alpha + config.prior_beta)
            held = updates
        elif not keep_persistence:
            held = dict(july_second_hop_means)
        selected = tuple(
            min(
                pools[source],
                key=lambda relay: (-first_hop_means[source, relay] * held[relay], relay),
            )
            for source in recipe.sources
        )
        task_packets = config.refresh_task_packets if refresh else config.hold_task_packets
        successes = task_packets * sum(
            float(matrix[source, relay] * matrix[relay, recipe.sink])
            for source, relay in zip(recipe.sources, selected)
        )
        loss = 1.0 - successes / (100 * len(recipe.sources))
        if not math.isfinite(loss) or not 0 <= loss <= 1:
            raise ValueError("invalid persistent-probe fixed-capacity loss")
        losses.append(loss)
        rows.append(selected)
        work_rows.append(
            _work_row(
                len(recipe.sources),
                config.total_probe_packets if refresh else 0,
                task_packets,
                config,
            )
        )
    return PersistentProbeRollout(tuple(losses), tuple(rows), tuple(work_rows), digest.hexdigest())


def _paid_reference_config() -> PaidProbeConfig:
    return PaidProbeConfig(
        task_id="flocklab_paid_second_hop_probe_frontier_consumed_v1",
        evaluation_months=(("2019-10", 130), ("2019-11", 108), ("2019-12", 100)),
        probe_packets=(4, 8, 16, 32),
        probe_seeds=(9101, 9109, 9127, 9133, 9151, 9173),
        probe_relay_node_ids=(1, 2, 3, 11, 15, 20, 23, 25, 26, 32),
        cases_per_month=6,
        min_existing_improvement=0.05,
        min_seed_wins=5,
        min_identity_shuffle_improvement=0.10,
        require_block_interval_low_above_zero=True,
        require_all_three_months=True,
        baseline_total_link_transmissions=3264,
        fixed_control_link_transmissions=64,
        base_task_packets_per_source=100,
        prior_alpha=1.0,
        prior_beta=1.0,
    )


def _mean_rollout(rows: list[PersistentProbeRollout]) -> np.ndarray:
    return np.mean(np.asarray([row.losses for row in rows], dtype=np.float64), axis=0)


def run_persistent_probe_pilot(
    july: FlockLabSkyTrace,
    traces: Mapping[str, FlockLabSkyTrace],
    config: PersistentProbeConfig,
) -> dict[str, object]:
    config.validate()
    if tuple(traces) != tuple(month for month, _ in config.evaluation_months):
        raise ValueError("persistent-probe trace order changed")
    base = CrossMonthConfig()
    recipe, development = fit_frozen_recipe(july, base)
    pools, first, july_second = _recipe_inputs(july, recipe, config)
    tune = _slice_trace(july, 74, 148, "2019-07-tune")
    cadence_rows: dict[str, object] = {}
    cadence_losses: dict[int, float] = {}
    for cadence in config.cadence_candidates:
        rolls = [
            roll_persistent_probe(tune, recipe, first, july_second, config, cadence=cadence, seed=seed)
            for seed in config.probe_seeds
        ]
        cadence_losses[cadence] = float(np.mean([row.mean_loss for row in rolls]))
        cadence_rows[str(cadence)] = {
            "mean_loss": cadence_losses[cadence],
            "seed_losses": [row.mean_loss for row in rolls],
            "tests": len(tune.prr),
        }
    selected_cadence = min(config.cadence_candidates, key=lambda value: (cadence_losses[value], -value))
    held_development = _slice_trace(july, 148, 223, "2019-07-development")
    development_rows = [
        roll_persistent_probe(
            held_development, recipe, first, july_second, config,
            cadence=selected_cadence, seed=seed,
        )
        for seed in config.probe_seeds
    ]
    month_results: dict[str, object] = {}
    all_pass = True
    paid_config = _paid_reference_config()
    for month, expected_tests in config.evaluation_months:
        trace = traces[month]
        if trace.node_ids != july.node_ids or len(trace.prr) != expected_tests:
            raise ValueError("persistent-probe evaluation denominator changed")
        old = run_cross_month_evaluation(
            july, trace,
            CrossMonthConfig(
                evaluation_month=month,
                evaluation_tests=expected_tests,
                enforce_snapshot_win_gate=False,
            ),
        )
        standard = roll_reset_kl_ucb(trace.prr, recipe.sources, recipe.sink, pools)
        plus = roll_reset_kl_ucb(
            trace.prr, recipe.sources, recipe.sink, pools, index_variant="log_t_over_n"
        )
        candidates = [
            roll_persistent_probe(
                trace, recipe, first, july_second, config,
                cadence=selected_cadence, seed=seed,
            )
            for seed in config.probe_seeds
        ]
        uniform = [
            roll_persistent_probe(
                trace, recipe, first, july_second, config,
                cadence=selected_cadence, seed=seed, allocation="uniform",
            )
            for seed in config.probe_seeds
        ]
        wrong = [
            roll_persistent_probe(
                trace, recipe, first, july_second, config,
                cadence=selected_cadence, seed=seed, wrong_identity=True,
            )
            for seed in config.probe_seeds
        ]
        no_persistence = [
            roll_persistent_probe(
                trace, recipe, first, july_second, config,
                cadence=selected_cadence, seed=seed, keep_persistence=False,
            )
            for seed in config.probe_seeds
        ]
        always = {
            f"uniform_always_p{count}": np.mean(
                np.asarray([
                    roll_paid_second_hop_probe(
                        trace, recipe, first, paid_config, probe_packets=count, seed=seed
                    ).losses
                    for seed in paid_config.probe_seeds
                ]),
                axis=0,
            )
            for count in (4, 8)
        }
        arm_arrays = {
            "static": np.asarray(old.evaluation["static"]["losses_by_test"]),
            "round_robin": np.asarray(old.evaluation["round_robin"]["losses_by_test"]),
            "local_feedback": np.asarray(old.evaluation["local_feedback"]["losses_by_test"]),
            "reset_kl_ucb_c0": np.asarray(standard.losses),
            "reset_kl_ucb_plus": np.asarray(plus.losses),
            "uniform_periodic_64": _mean_rollout(uniform),
            **always,
        }
        reference_name = min(
            arm_arrays, key=lambda name: (float(arm_arrays[name].mean()), name)
        )
        reference = arm_arrays[reference_name]
        candidate = _mean_rollout(candidates)
        wrong_values = _mean_rollout(wrong)
        no_persistence_values = _mean_rollout(no_persistence)
        gain = _improvement(float(reference.mean()), float(candidate.mean()))
        identity_gain = _improvement(float(wrong_values.mean()), float(candidate.mean()))
        denominator = float(reference.mean() - candidate.mean())
        persistence_removed: float | None = (
            float(no_persistence_values.mean() - candidate.mean()) / denominator
            if denominator > 0 else None
        )
        interval = _block_interval(
            reference, candidate, _case_slices(expected_tests, config.cases_per_month)
        )
        seed_wins = sum(row.mean_loss < float(reference.mean()) for row in candidates)
        work_equal = all(
            all(item["total_modeled_link_transmissions"] == config.total_transmissions for item in row.work_rows)
            for row in (*candidates, *uniform, *wrong, *no_persistence)
        )
        same_schedule = all(
            row.work_rows == candidates[0].work_rows
            for row in (*uniform, *wrong, *no_persistence)
        )
        checks = {
            "whole_reference_improvement": gain >= config.min_improvement,
            "block_interval": interval[0] > 0,
            "seed_wins": seed_wins >= config.min_seed_wins,
            "identity_shuffle_improvement": identity_gain >= config.min_identity_improvement,
            "persistence_removed_gain": (
                persistence_removed is not None
                and persistence_removed >= config.min_persistence_removed_gain
            ),
            "exact_total_work": work_equal,
            "ablation_schedule_equal": same_schedule,
        }
        month_pass = all(checks.values())
        all_pass = all_pass and month_pass
        month_results[month] = {
            "pass": month_pass,
            "checks": checks,
            "candidate_loss": float(candidate.mean()),
            "whole_reference_name": reference_name,
            "whole_reference_loss": float(reference.mean()),
            "whole_reference_improvement": gain,
            "block_95_interval": list(interval),
            "seed_wins": seed_wins,
            "wrong_identity_loss": float(wrong_values.mean()),
            "identity_shuffle_improvement": identity_gain,
            "no_persistence_loss": float(no_persistence_values.mean()),
            "persistence_removed_gain": persistence_removed,
            "arm_losses": {name: float(values.mean()) for name, values in arm_arrays.items()},
            "candidate_losses_by_test_seed_mean": candidate.tolist(),
            "seed_rows": [
                {"seed": seed, "mean_loss": row.mean_loss, "probe_draw_sha256": row.probe_draw_sha256}
                for seed, row in zip(config.probe_seeds, candidates)
            ],
        }
    return {
        "schema": "autorole.flocklab_persistent_periodic_probe_result.v1",
        "task_id": config.task_id,
        "decision": (
            "PROMOTE_PERSISTENT_PERIODIC_PROBE_TO_FRESH_MONTH"
            if all_pass else "REJECT_PERSISTENT_PERIODIC_PROBE"
        ),
        "selected_cadence": selected_cadence,
        "july_tune": {"cadences": cadence_rows, "selected_cadence": selected_cadence},
        "july_development": {
            "tests": len(held_development.prr),
            "mean_loss": float(np.mean([row.mean_loss for row in development_rows])),
        },
        "development_recipe": development,
        "months": month_results,
        "information_boundary": {
            "cadence_selected_on_july_tune_only": True,
            "current_unprobed_link_used": False,
            "current_source_to_relay_used": False,
            "probe_state_persistent_between_refreshes": True,
            "total_link_transmissions_matched_each_test": True,
            "january_or_later_opened": False,
            "learner_used": False,
            "hardware_used": False,
            "physical_energy_claim": False,
        },
    }


__all__ = [
    "PersistentProbeConfig",
    "PersistentProbeRollout",
    "load_persistent_probe_config",
    "roll_persistent_probe",
    "run_persistent_probe_pilot",
]
