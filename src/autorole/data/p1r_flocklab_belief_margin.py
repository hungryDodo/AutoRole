"""Causal belief-margin probe-or-hold policy for consumed FlockLab traces."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Mapping

import numpy as np
import yaml

from autorole.data.flocklab_sky_trace import FlockLabSkyTrace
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
    _probe_uniforms,
    roll_paid_second_hop_probe,
)
from autorole.data.p1r_flocklab_persistent_probe import (
    PersistentProbeConfig,
    _paid_reference_config,
    _recipe_inputs,
    _slice_trace,
    _work_row,
    load_persistent_probe_config,
)


@dataclass(frozen=True)
class BeliefMarginConfig:
    task_id: str
    base_config_path: str
    evaluation_months: tuple[tuple[str, int], ...]
    probe_seeds: tuple[int, ...]
    thresholds: tuple[float, ...]
    minimum_age: int
    maximum_age: int
    cases_per_month: int
    min_improvement: float
    min_seed_wins: int
    min_identity_improvement: float
    min_persistence_removed_gain: float

    def validate(self) -> None:
        if self.task_id != "flocklab_belief_margin_probe_or_hold_consumed_v1":
            raise ValueError("belief-margin task identity changed")
        if self.base_config_path != "configs/tasks/flocklab_persistent_periodic_probe_consumed.yaml":
            raise ValueError("belief-margin base config changed")
        if self.evaluation_months != (
            ("2019-10", 130), ("2019-11", 108), ("2019-12", 100)
        ):
            raise ValueError("belief-margin consumed roster changed")
        if self.probe_seeds != (9403, 9413, 9419, 9421, 9431, 9433):
            raise ValueError("belief-margin paired seeds changed")
        if self.thresholds != (0.35, 0.50, 0.65) or (
            self.minimum_age, self.maximum_age
        ) != (2, 8):
            raise ValueError("belief-margin bounded policy changed")
        if (
            self.cases_per_month,
            self.min_seed_wins,
            self.min_improvement,
            self.min_identity_improvement,
            self.min_persistence_removed_gain,
        ) != (6, 5, 0.03, 0.10, 0.10):
            raise ValueError("belief-margin gate changed")


def load_belief_margin_config(path: str | Path) -> BeliefMarginConfig:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != (
        "autorole.flocklab_belief_margin_probe_or_hold_consumed.v1"
    ):
        raise ValueError("invalid belief-margin config schema")
    source, policy, ablations, evaluation, boundary = (
        document.get("source"), document.get("policy"), document.get("ablations"),
        document.get("evaluation"), document.get("information_boundary"),
    )
    if not all(isinstance(row, dict) for row in (source, policy, ablations, evaluation, boundary)):
        raise ValueError("incomplete belief-margin config")
    if (
        source.get("development_month") != "2019-07"
        or source.get("consumed_evaluation_months")
        != {"2019-10": 130, "2019-11": 108, "2019-12": 100}
        or (
            source.get("july_fit_tests"), source.get("july_tune_tests"),
            source.get("july_development_tests"),
        ) != (74, 74, 75)
    ):
        raise ValueError("belief-margin source boundary changed")
    expected_policy = {
        "name": "causal_belief_margin_probe_or_hold",
        "ambiguity": "mean_over_sources_of_second_best_divided_by_best_route_score",
        "threshold_selection": "lowest_six_seed_mean_fixed_capacity_loss_on_july_tune_only",
        "initial_action": "refresh",
        "refresh_action": "uniform_64_probe_allocation_from_base_config",
        "hold_action": "reuse_last_paid_posterior_without_current_observation",
        "tie_break": "lowest_relay_node_id",
    }
    if any(policy.get(key) != value for key, value in expected_policy.items()):
        raise ValueError("belief-margin information timing changed")
    if ablations != {
        "wrong_identity": "replay_primary_refresh_schedule_and_probe_draws_with_cyclic_relay_shift",
        "no_persistence": "replay_primary_refresh_schedule_and_probe_draws_but_use_july_fit_second_hop_means_between_refreshes",
        "periodic_control": "fixed_cadence_2_uniform_64_probe",
    }:
        raise ValueError("belief-margin ablation boundary changed")
    if (
        evaluation.get("require_block_interval_low_above_zero") is not True
        or evaluation.get("require_all_three_months") is not True
        or evaluation.get("require_exact_per_test_total_work") is not True
        or evaluation.get("promotion_only") != "freeze_one_later_fresh_month_confirmation"
    ):
        raise ValueError("belief-margin evaluation boundary changed")
    if (
        boundary.get("current_unprobed_link_visible") is not False
        or boundary.get("current_source_to_relay_visible") is not False
        or boundary.get("counterfactual_arm_feedback_visible") is not False
        or boundary.get("deployment_claim") is not False
        or boundary.get("forbidden") != [
            "consumed_outcome_selected_threshold", "current_unprobed_link",
            "current_source_to_relay_prr", "future_value", "counterfactual_arm_loss",
            "january_or_later", "learner", "hardware", "BLE",
            "physical_energy_claim", "deployment_claim",
        ]
    ):
        raise ValueError("belief-margin information boundary changed")
    months = source["consumed_evaluation_months"]
    config = BeliefMarginConfig(
        task_id=str(document.get("task_id")),
        base_config_path=str(document.get("base_config")),
        evaluation_months=tuple((str(key), int(value)) for key, value in months.items()),
        probe_seeds=tuple(int(value) for value in policy.get("paired_probe_seeds", ())),
        thresholds=tuple(float(value) for value in policy.get("threshold_candidates", ())),
        minimum_age=int(policy.get("minimum_refresh_age_steps", -1)),
        maximum_age=int(policy.get("maximum_refresh_age_steps", -1)),
        cases_per_month=int(evaluation.get("cases_per_month", -1)),
        min_improvement=float(evaluation.get("min_whole_reference_improvement", -1)),
        min_seed_wins=int(evaluation.get("min_seed_wins", -1)),
        min_identity_improvement=float(evaluation.get("min_identity_shuffle_improvement", -1)),
        min_persistence_removed_gain=float(evaluation.get("min_persistence_removed_gain", -1)),
    )
    config.validate()
    return config


@dataclass(frozen=True)
class BeliefMarginRollout:
    losses: tuple[float, ...]
    relay_rows: tuple[tuple[int, ...], ...]
    refresh_mask: tuple[bool, ...]
    ambiguity_before_action: tuple[float, ...]
    work_rows: tuple[dict[str, int], ...]
    probe_draw_sha256: str

    @property
    def mean_loss(self) -> float:
        return float(np.mean(self.losses))


def _ambiguity(
    sources: tuple[int, ...],
    pools: Mapping[int, tuple[int, ...]],
    first_hop_means: Mapping[tuple[int, int], float],
    held: Mapping[int, float],
) -> float:
    ratios = []
    for source in sources:
        values = sorted(
            (first_hop_means[source, relay] * held[relay] for relay in pools[source]),
            reverse=True,
        )
        if len(values) < 2 or values[0] <= 0:
            raise ValueError("invalid belief-margin route scores")
        ratios.append(values[1] / values[0])
    value = float(np.mean(ratios))
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("invalid belief-margin ambiguity")
    return value


def roll_belief_margin_probe(
    trace: FlockLabSkyTrace,
    recipe: FrozenRecipe,
    first_hop_means: Mapping[tuple[int, int], float],
    july_second_hop_means: Mapping[int, float],
    base: PersistentProbeConfig,
    config: BeliefMarginConfig,
    *,
    threshold: float,
    seed: int,
    forced_refresh_mask: tuple[bool, ...] | None = None,
    wrong_identity: bool = False,
    keep_persistence: bool = True,
) -> BeliefMarginRollout:
    base.validate()
    config.validate()
    if threshold not in config.thresholds or seed not in config.probe_seeds:
        raise ValueError("belief-margin threshold or seed changed")
    if forced_refresh_mask is not None and (
        len(forced_refresh_mask) != len(trace.prr) or not forced_refresh_mask[0]
    ):
        raise ValueError("invalid forced belief-margin refresh schedule")
    pools = dict(recipe.candidate_pools)
    relays = tuple(sorted({relay for pool in pools.values() for relay in pool}))
    relay_by_node = {trace.node_ids[relay]: relay for relay in relays}
    if tuple(sorted(relay_by_node)) != base.relay_node_ids:
        raise ValueError("belief-margin relay identity changed")
    assigned = {
        relay_by_node[node]: count for node, count in dict(base.uniform_allocation).items()
    }
    next_relay = {relay: relays[(index + 1) % len(relays)] for index, relay in enumerate(relays)}
    held = dict(july_second_hop_means)
    last_refresh = -config.maximum_age
    losses: list[float] = []
    relay_rows: list[tuple[int, ...]] = []
    refresh_rows: list[bool] = []
    ambiguity_rows: list[float] = []
    work_rows: list[dict[str, int]] = []
    digest = hashlib.sha256()
    for offset, matrix in enumerate(trace.prr):
        ambiguity = _ambiguity(recipe.sources, pools, first_hop_means, held)
        age = offset - last_refresh
        refresh = (
            forced_refresh_mask[offset]
            if forced_refresh_mask is not None
            else (
                offset == 0
                or age >= config.maximum_age
                or (age >= config.minimum_age and ambiguity >= threshold)
            )
        )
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
                    successes + base.prior_alpha
                ) / (count + base.prior_alpha + base.prior_beta)
            held = updates
            last_refresh = offset
        elif not keep_persistence:
            held = dict(july_second_hop_means)
        selected = tuple(
            min(
                pools[source],
                key=lambda relay: (-first_hop_means[source, relay] * held[relay], relay),
            )
            for source in recipe.sources
        )
        task_packets = base.refresh_task_packets if refresh else base.hold_task_packets
        successes = task_packets * sum(
            float(matrix[source, relay] * matrix[relay, recipe.sink])
            for source, relay in zip(recipe.sources, selected)
        )
        loss = 1.0 - successes / (100 * len(recipe.sources))
        if not math.isfinite(loss) or not 0 <= loss <= 1:
            raise ValueError("invalid belief-margin fixed-capacity loss")
        losses.append(loss)
        relay_rows.append(selected)
        refresh_rows.append(bool(refresh))
        ambiguity_rows.append(ambiguity)
        work_rows.append(
            _work_row(
                len(recipe.sources), base.total_probe_packets if refresh else 0,
                task_packets, base,
            )
        )
    return BeliefMarginRollout(
        tuple(losses), tuple(relay_rows), tuple(refresh_rows), tuple(ambiguity_rows),
        tuple(work_rows), digest.hexdigest(),
    )


def _mean(rows: list[BeliefMarginRollout]) -> np.ndarray:
    return np.mean(np.asarray([row.losses for row in rows]), axis=0)


def run_belief_margin_pilot(
    july: FlockLabSkyTrace,
    traces: Mapping[str, FlockLabSkyTrace],
    base: PersistentProbeConfig,
    config: BeliefMarginConfig,
) -> dict[str, object]:
    base.validate()
    config.validate()
    if tuple(traces) != tuple(month for month, _ in config.evaluation_months):
        raise ValueError("belief-margin trace order changed")
    recipe, development = fit_frozen_recipe(july, CrossMonthConfig())
    pools, first, july_second = _recipe_inputs(july, recipe, base)
    tune = _slice_trace(july, 74, 148, "2019-07-tune")
    threshold_rows: dict[str, object] = {}
    threshold_losses: dict[float, float] = {}
    for threshold in config.thresholds:
        rows = [
            roll_belief_margin_probe(
                tune, recipe, first, july_second, base, config,
                threshold=threshold, seed=seed,
            )
            for seed in config.probe_seeds
        ]
        threshold_losses[threshold] = float(np.mean([row.mean_loss for row in rows]))
        threshold_rows[str(threshold)] = {
            "mean_loss": threshold_losses[threshold],
            "mean_refresh_rate": float(np.mean([np.mean(row.refresh_mask) for row in rows])),
            "seed_losses": [row.mean_loss for row in rows],
            "tests": len(tune.prr),
        }
    selected = min(config.thresholds, key=lambda value: (threshold_losses[value], -value))
    development_trace = _slice_trace(july, 148, 223, "2019-07-development")
    development_rows = [
        roll_belief_margin_probe(
            development_trace, recipe, first, july_second, base, config,
            threshold=selected, seed=seed,
        )
        for seed in config.probe_seeds
    ]
    paid = _paid_reference_config()
    month_rows: dict[str, object] = {}
    all_pass = True
    for month, expected_tests in config.evaluation_months:
        trace = traces[month]
        if trace.node_ids != july.node_ids or len(trace.prr) != expected_tests:
            raise ValueError("belief-margin evaluation denominator changed")
        old = run_cross_month_evaluation(
            july, trace,
            CrossMonthConfig(
                evaluation_month=month, evaluation_tests=expected_tests,
                enforce_snapshot_win_gate=False,
            ),
        )
        standard = roll_reset_kl_ucb(trace.prr, recipe.sources, recipe.sink, pools)
        plus = roll_reset_kl_ucb(
            trace.prr, recipe.sources, recipe.sink, pools, index_variant="log_t_over_n"
        )
        candidates = [
            roll_belief_margin_probe(
                trace, recipe, first, july_second, base, config,
                threshold=selected, seed=seed,
            )
            for seed in config.probe_seeds
        ]
        wrong = [
            roll_belief_margin_probe(
                trace, recipe, first, july_second, base, config,
                threshold=selected, seed=seed,
                forced_refresh_mask=candidate.refresh_mask, wrong_identity=True,
            )
            for seed, candidate in zip(config.probe_seeds, candidates)
        ]
        no_state = [
            roll_belief_margin_probe(
                trace, recipe, first, july_second, base, config,
                threshold=selected, seed=seed,
                forced_refresh_mask=candidate.refresh_mask, keep_persistence=False,
            )
            for seed, candidate in zip(config.probe_seeds, candidates)
        ]
        periodic = [
            roll_belief_margin_probe(
                trace, recipe, first, july_second, base, config,
                threshold=selected, seed=seed,
                forced_refresh_mask=tuple(offset % 2 == 0 for offset in range(expected_tests)),
            )
            for seed in config.probe_seeds
        ]
        always = {
            f"uniform_always_p{count}": np.mean(
                np.asarray([
                    roll_paid_second_hop_probe(
                        trace, recipe, first, paid, probe_packets=count, seed=seed
                    ).losses
                    for seed in paid.probe_seeds
                ]), axis=0,
            )
            for count in (4, 8)
        }
        arm_arrays = {
            "static": np.asarray(old.evaluation["static"]["losses_by_test"]),
            "round_robin": np.asarray(old.evaluation["round_robin"]["losses_by_test"]),
            "local_feedback": np.asarray(old.evaluation["local_feedback"]["losses_by_test"]),
            "reset_kl_ucb_c0": np.asarray(standard.losses),
            "reset_kl_ucb_plus": np.asarray(plus.losses),
            "uniform_periodic_64_c2": np.mean(
                np.asarray([row.losses for row in periodic]), axis=0
            ),
            **always,
        }
        reference_name = min(
            arm_arrays, key=lambda name: (float(arm_arrays[name].mean()), name)
        )
        reference = arm_arrays[reference_name]
        candidate_values = _mean(candidates)
        wrong_values = _mean(wrong)
        no_state_values = _mean(no_state)
        gain = _improvement(float(reference.mean()), float(candidate_values.mean()))
        identity_gain = _improvement(float(wrong_values.mean()), float(candidate_values.mean()))
        denominator = float(reference.mean() - candidate_values.mean())
        removed: float | None = (
            float(no_state_values.mean() - candidate_values.mean()) / denominator
            if denominator > 0 else None
        )
        interval = _block_interval(
            reference, candidate_values, _case_slices(expected_tests, config.cases_per_month)
        )
        seed_wins = sum(row.mean_loss < float(reference.mean()) for row in candidates)
        exact_work = all(
            all(work["total_modeled_link_transmissions"] == base.total_transmissions for work in row.work_rows)
            for row in (*candidates, *wrong, *no_state)
        )
        paired = all(
            candidate.refresh_mask == wrong_row.refresh_mask == state_row.refresh_mask
            and candidate.work_rows == wrong_row.work_rows == state_row.work_rows
            and candidate.probe_draw_sha256 == wrong_row.probe_draw_sha256 == state_row.probe_draw_sha256
            for candidate, wrong_row, state_row in zip(candidates, wrong, no_state)
        )
        checks = {
            "whole_reference_improvement": gain >= config.min_improvement,
            "block_interval": interval[0] > 0,
            "seed_wins": seed_wins >= config.min_seed_wins,
            "identity_shuffle_improvement": identity_gain >= config.min_identity_improvement,
            "persistence_removed_gain": (
                removed is not None and removed >= config.min_persistence_removed_gain
            ),
            "exact_total_work": exact_work,
            "ablation_schedule_draw_work_equal": paired,
        }
        passed = all(checks.values())
        all_pass = all_pass and passed
        month_rows[month] = {
            "pass": passed,
            "checks": checks,
            "candidate_loss": float(candidate_values.mean()),
            "whole_reference_name": reference_name,
            "whole_reference_loss": float(reference.mean()),
            "whole_reference_improvement": gain,
            "block_95_interval": list(interval),
            "seed_wins": seed_wins,
            "mean_refresh_rate": float(np.mean([np.mean(row.refresh_mask) for row in candidates])),
            "wrong_identity_loss": float(wrong_values.mean()),
            "identity_shuffle_improvement": identity_gain,
            "no_persistence_loss": float(no_state_values.mean()),
            "persistence_removed_gain": removed,
            "arm_losses": {name: float(values.mean()) for name, values in arm_arrays.items()},
            "candidate_losses_by_test_seed_mean": candidate_values.tolist(),
            "seed_rows": [
                {
                    "seed": seed,
                    "mean_loss": row.mean_loss,
                    "refresh_rate": float(np.mean(row.refresh_mask)),
                    "probe_draw_sha256": row.probe_draw_sha256,
                }
                for seed, row in zip(config.probe_seeds, candidates)
            ],
        }
    return {
        "schema": "autorole.flocklab_belief_margin_probe_result.v1",
        "task_id": config.task_id,
        "decision": (
            "PROMOTE_BELIEF_MARGIN_PROBE_TO_FRESH_MONTH"
            if all_pass else "REJECT_BELIEF_MARGIN_PROBE_OR_HOLD"
        ),
        "selected_threshold": selected,
        "july_tune": {"thresholds": threshold_rows, "selected_threshold": selected},
        "july_development": {
            "tests": len(development_trace.prr),
            "mean_loss": float(np.mean([row.mean_loss for row in development_rows])),
            "mean_refresh_rate": float(np.mean([np.mean(row.refresh_mask) for row in development_rows])),
        },
        "development_recipe": development,
        "months": month_rows,
        "information_boundary": {
            "threshold_selected_on_july_tune_only": True,
            "current_unprobed_link_used": False,
            "current_source_to_relay_used": False,
            "counterfactual_arm_feedback_used": False,
            "ablation_schedule_draw_work_paired": True,
            "january_or_later_opened": False,
            "learner_used": False,
            "hardware_used": False,
            "physical_energy_claim": False,
        },
    }


def load_configs(
    config_path: str | Path, root: str | Path
) -> tuple[BeliefMarginConfig, PersistentProbeConfig]:
    config = load_belief_margin_config(config_path)
    base = load_persistent_probe_config(Path(root) / config.base_config_path)
    return config, base


__all__ = [
    "BeliefMarginConfig", "BeliefMarginRollout", "load_belief_margin_config",
    "load_configs", "roll_belief_margin_probe", "run_belief_margin_pilot",
]
