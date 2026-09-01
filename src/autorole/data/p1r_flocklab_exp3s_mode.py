"""Selected-feedback fixed-share switching between paid probing and passive routing."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Mapping, Sequence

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
    roll_persistent_probe,
)


MODE_PROBE = "paid_uniform_current_probe"
MODE_PASSIVE = "passive_selected_route_ema"
MODES = (MODE_PROBE, MODE_PASSIVE)


@dataclass(frozen=True)
class Exp3SParameters:
    name: str
    gamma: float
    alpha: float

    def validate(self) -> None:
        if self.name not in {"slow_share", "medium_share", "fast_share"}:
            raise ValueError("invalid fixed-share parameter identity")
        expected = {
            "slow_share": (0.10, 0.0025),
            "medium_share": (0.20, 0.0100),
            "fast_share": (0.35, 0.0250),
        }
        if (self.gamma, self.alpha) != expected[self.name]:
            raise ValueError("fixed-share parameter grid changed")


@dataclass(frozen=True)
class Exp3SModeConfig:
    task_id: str
    base_config_path: str
    evaluation_months: tuple[tuple[str, int], ...]
    seeds: tuple[int, ...]
    parameters: tuple[Exp3SParameters, ...]
    cases_per_month: int
    min_improvement: float
    min_seed_wins: int
    min_identity_improvement: float

    def validate(self) -> None:
        if self.task_id != "flocklab_exp3s_probe_passive_mode_consumed_v1":
            raise ValueError("fixed-share mode task identity changed")
        if self.base_config_path != "configs/tasks/flocklab_persistent_periodic_probe_consumed.yaml":
            raise ValueError("fixed-share base config changed")
        if self.evaluation_months != (
            ("2019-10", 130), ("2019-11", 108), ("2019-12", 100)
        ):
            raise ValueError("fixed-share consumed roster changed")
        if self.seeds != (9601, 9607, 9619, 9623, 9631, 9643):
            raise ValueError("fixed-share seed roster changed")
        if tuple(row.name for row in self.parameters) != (
            "slow_share", "medium_share", "fast_share"
        ):
            raise ValueError("fixed-share parameter roster changed")
        for row in self.parameters:
            row.validate()
        if (self.cases_per_month, self.min_improvement, self.min_seed_wins,
            self.min_identity_improvement) != (6, 0.03, 5, 0.10):
            raise ValueError("fixed-share gate changed")


def load_configs(
    path: str | Path, root: str | Path
) -> tuple[Exp3SModeConfig, PersistentProbeConfig]:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != (
        "autorole.flocklab_exp3s_probe_passive_mode_consumed.v1"
    ):
        raise ValueError("invalid fixed-share mode config schema")
    source = document.get("source")
    policy = document.get("policy")
    controls = document.get("controls")
    evaluation = document.get("evaluation")
    boundary = document.get("information_boundary")
    if not all(isinstance(row, dict) for row in (source, policy, controls, evaluation, boundary)):
        raise ValueError("incomplete fixed-share mode config")
    expected_policy = {
        "name": "causal_exp3s_probe_passive_mode",
        "modes": list(MODES),
        "parameter_selection": "lowest_six_seed_mean_fixed_capacity_loss_on_july_tune_only",
        "initial_mode_weights": [1.0, 1.0],
        "mode_probability": "exp3s_mixture_of_normalized_weight_and_uniform_gamma",
        "reward": "one_minus_fixed_capacity_loss_of_executed_mode",
        "reward_update": "selected_mode_only_importance_weighted_then_exp3s_fixed_share",
        "weight_normalization": "divide_by_sum_after_each_update",
        "paid_probe_mode": "uniform_64_current_relay_to_sink_probes_then_98_task_packets_per_source",
        "passive_mode": "selected_route_ema_then_100_task_packets_per_source",
        "passive_ema_alpha": 0.25,
        "passive_stale_bonus": 0.05,
        "passive_stale_cap_decisions": 12,
        "shared_feedback": "update_only_each_executed_source_route_after_task_outcome",
        "reset": "each_split_or_month_starts_with_equal_mode_weights_and_july_fit_route_state",
        "tie_break": "lowest_relay_node_id",
    }
    if any(policy.get(key) != value for key, value in expected_policy.items()):
        raise ValueError("fixed-share policy or causal update changed")
    if source != {
        "development_month": "2019-07",
        "consumed_evaluation_months": {"2019-10": 130, "2019-11": 108, "2019-12": 100},
        "july_fit_tests": 74,
        "july_tune_tests": 74,
        "july_development_tests": 75,
    }:
        raise ValueError("fixed-share source split changed")
    if controls != {
        "whole_arms": [
            "uniform_periodic_64_c2", "uniform_always_p4", "uniform_always_p8",
            "static", "round_robin", "passive_ema", "reset_kl_ucb_c0",
            "reset_kl_ucb_plus",
        ],
        "wrong_identity": "apply_selected_reward_to_the_other_mode_without_observing_that_modes_reward",
    }:
        raise ValueError("fixed-share control roster changed")
    if (
        evaluation.get("require_block_interval_low_above_zero") is not True
        or evaluation.get("require_all_three_months") is not True
        or evaluation.get("require_exact_per_test_total_work") is not True
        or evaluation.get("promotion_only") != "freeze_one_later_fresh_month_confirmation"
    ):
        raise ValueError("fixed-share evaluation boundary changed")
    if boundary != {
        "current_unprobed_link_visible": False,
        "current_source_to_relay_visible": False,
        "counterfactual_mode_reward_visible": False,
        "selected_mode_reward_available_after_action_only": True,
        "deployment_claim": False,
        "forbidden": [
            "consumed_outcome_selected_parameters", "current_unprobed_link",
            "current_source_to_relay_prr", "future_value", "unchosen_mode_reward",
            "january_or_later", "learner", "hardware", "BLE",
            "physical_energy_claim", "deployment_claim",
        ],
    }:
        raise ValueError("fixed-share information boundary changed")
    raw_parameters = policy.get("parameter_candidates")
    if not isinstance(raw_parameters, list) or len(raw_parameters) != 3:
        raise ValueError("missing fixed-share parameter candidates")
    parameters = tuple(
        Exp3SParameters(str(row.get("name")), float(row.get("gamma")), float(row.get("alpha")))
        for row in raw_parameters if isinstance(row, dict)
    )
    months = source["consumed_evaluation_months"]
    config = Exp3SModeConfig(
        task_id=str(document.get("task_id")),
        base_config_path=str(document.get("base_config")),
        evaluation_months=tuple((str(key), int(value)) for key, value in months.items()),
        seeds=tuple(int(value) for value in policy.get("paired_mode_seeds", ())),
        parameters=parameters,
        cases_per_month=int(evaluation.get("cases_per_month", -1)),
        min_improvement=float(evaluation.get("min_whole_reference_improvement", -1)),
        min_seed_wins=int(evaluation.get("min_seed_wins", -1)),
        min_identity_improvement=float(evaluation.get("min_wrong_identity_improvement", -1)),
    )
    config.validate()
    base = load_persistent_probe_config(Path(root) / config.base_config_path)
    return config, base


@dataclass(frozen=True)
class Exp3SModeRollout:
    losses: tuple[float, ...]
    modes: tuple[str, ...]
    relay_rows: tuple[tuple[int, ...], ...]
    work_rows: tuple[dict[str, int], ...]
    mode_probabilities: tuple[tuple[float, float], ...]
    mode_draw_sha256: str
    probe_draw_sha256: str

    @property
    def mean_loss(self) -> float:
        return float(np.mean(self.losses))


def _keyed_uniform(seed: int, month: str, test_id: int) -> float:
    key = f"autorole-exp3s-mode-v1|{seed}|{month}|{test_id}"
    integer = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")
    return float(np.random.default_rng(integer).random())


def _mode_probabilities(weights: np.ndarray, gamma: float) -> np.ndarray:
    if weights.shape != (2,) or not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("invalid fixed-share mode weights")
    probabilities = (1.0 - gamma) * weights / float(weights.sum()) + gamma / 2.0
    if not np.all(np.isfinite(probabilities)) or not math.isclose(float(probabilities.sum()), 1.0):
        raise ValueError("invalid fixed-share probabilities")
    return probabilities


def _exp3s_update(
    weights: np.ndarray, selected: int, probability: float, reward: float,
    parameters: Exp3SParameters, *, wrong_identity: bool,
) -> np.ndarray:
    if selected not in (0, 1) or not 0 < probability <= 1 or not 0 <= reward <= 1:
        raise ValueError("invalid selected-mode feedback")
    estimate = np.zeros(2, dtype=np.float64)
    update = 1 - selected if wrong_identity else selected
    estimate[update] = reward / probability
    total = float(weights.sum())
    updated = weights * np.exp(parameters.gamma * estimate / 2.0)
    updated += math.e * parameters.alpha * total / 2.0
    updated /= float(updated.sum())
    if not np.all(np.isfinite(updated)) or np.any(updated <= 0):
        raise ValueError("invalid fixed-share update")
    return updated


def roll_exp3s_modes(
    trace: FlockLabSkyTrace,
    recipe: FrozenRecipe,
    first_hop_means: Mapping[tuple[int, int], float],
    base: PersistentProbeConfig,
    config: Exp3SModeConfig,
    *,
    parameters: Exp3SParameters,
    seed: int,
    wrong_identity: bool = False,
    forced_modes: Sequence[str] | None = None,
) -> Exp3SModeRollout:
    config.validate()
    parameters.validate()
    if seed not in config.seeds or (forced_modes is not None and len(forced_modes) != len(trace.prr)):
        raise ValueError("fixed-share seed or forced schedule changed")
    pools = dict(recipe.candidate_pools)
    initial = dict(recipe.initial_estimates)
    relays = tuple(sorted({relay for pool in pools.values() for relay in pool}))
    relay_by_node = {trace.node_ids[relay]: relay for relay in relays}
    if tuple(sorted(relay_by_node)) != base.relay_node_ids:
        raise ValueError("fixed-share relay identity changed")
    assigned = {relay_by_node[node]: count for node, count in dict(base.uniform_allocation).items()}
    estimates = {
        source: np.asarray(initial[source], dtype=np.float64).copy()
        for source in recipe.sources
    }
    ages = {source: np.zeros(len(pools[source]), dtype=np.int64) for source in recipe.sources}
    weights = np.ones(2, dtype=np.float64)
    losses: list[float] = []
    modes: list[str] = []
    relay_rows: list[tuple[int, ...]] = []
    work_rows: list[dict[str, int]] = []
    probability_rows: list[tuple[float, float]] = []
    mode_digest = hashlib.sha256()
    probe_digest = hashlib.sha256()
    month = str(trace.audit.get("month"))
    for offset, matrix in enumerate(trace.prr):
        probabilities = _mode_probabilities(weights, parameters.gamma)
        uniform = _keyed_uniform(seed, month, trace.test_ids[offset])
        selected_mode = 0 if uniform < float(probabilities[0]) else 1
        if forced_modes is not None:
            if forced_modes[offset] not in MODES:
                raise ValueError("invalid forced fixed-share mode")
            selected_mode = MODES.index(forced_modes[offset])
        mode = MODES[selected_mode]
        mode_digest.update(np.float64(uniform).tobytes())
        mode_digest.update(selected_mode.to_bytes(1, "little"))
        if mode == MODE_PROBE:
            second: dict[int, float] = {}
            for relay in relays:
                count = assigned[relay]
                uniforms = _probe_uniforms(
                    seed, month, trace.test_ids[offset], trace.node_ids[relay], count
                )
                successes = int(np.sum(uniforms < float(matrix[relay, recipe.sink])))
                second[relay] = (successes + base.prior_alpha) / (
                    count + base.prior_alpha + base.prior_beta
                )
                probe_digest.update(trace.node_ids[relay].to_bytes(2, "little"))
                probe_digest.update(successes.to_bytes(2, "little"))
            selected_relays = tuple(
                min(
                    pools[source],
                    key=lambda relay: (-first_hop_means[source, relay] * second[relay], relay),
                )
                for source in recipe.sources
            )
            task_packets = base.refresh_task_packets
            probes = base.total_probe_packets
        else:
            selected_relays = tuple(
                pools[source][min(
                    range(len(pools[source])),
                    key=lambda index: (
                        -float(estimates[source][index] + 0.05 * min(
                            int(ages[source][index]), 12
                        ) / 12),
                        pools[source][index],
                    ),
                )]
                for source in recipe.sources
            )
            task_packets = base.hold_task_packets
            probes = 0
        rewards = tuple(
            float(matrix[source, relay] * matrix[relay, recipe.sink])
            for source, relay in zip(recipe.sources, selected_relays)
        )
        capacity_reward = task_packets * sum(rewards) / (100 * len(recipe.sources))
        loss = 1.0 - capacity_reward
        if not math.isfinite(loss) or not 0 <= loss <= 1:
            raise ValueError("invalid fixed-share task loss")
        for source, relay, reward in zip(recipe.sources, selected_relays, rewards):
            ages[source] += 1
            index = pools[source].index(relay)
            estimates[source][index] = 0.75 * estimates[source][index] + 0.25 * reward
            ages[source][index] = 0
        weights = _exp3s_update(
            weights, selected_mode, float(probabilities[selected_mode]), capacity_reward,
            parameters, wrong_identity=wrong_identity,
        )
        losses.append(loss)
        modes.append(mode)
        relay_rows.append(selected_relays)
        work_rows.append(_work_row(len(recipe.sources), probes, task_packets, base))
        probability_rows.append((float(probabilities[0]), float(probabilities[1])))
    return Exp3SModeRollout(
        tuple(losses), tuple(modes), tuple(relay_rows), tuple(work_rows),
        tuple(probability_rows), mode_digest.hexdigest(), probe_digest.hexdigest(),
    )


def _mean(rows: Sequence[Exp3SModeRollout]) -> np.ndarray:
    return np.mean(np.asarray([row.losses for row in rows], dtype=np.float64), axis=0)


def _reference_arms(
    july: FlockLabSkyTrace,
    trace: FlockLabSkyTrace,
    recipe: FrozenRecipe,
    first: Mapping[tuple[int, int], float],
    base: PersistentProbeConfig,
) -> dict[str, np.ndarray]:
    month = str(trace.audit.get("month"))
    old = run_cross_month_evaluation(
        july, trace,
        CrossMonthConfig(
            evaluation_month=month,
            evaluation_tests=len(trace.prr),
            enforce_snapshot_win_gate=False,
        ),
    )
    pools = dict(recipe.candidate_pools)
    standard = roll_reset_kl_ucb(trace.prr, recipe.sources, recipe.sink, pools)
    plus = roll_reset_kl_ucb(
        trace.prr, recipe.sources, recipe.sink, pools, index_variant="log_t_over_n"
    )
    periodic = [
        roll_persistent_probe(
            trace, recipe, first, _recipe_inputs(july, recipe, base)[2], base,
            cadence=2, seed=seed, allocation="uniform",
        )
        for seed in base.probe_seeds
    ]
    paid = _paid_reference_config()
    always = {
        f"uniform_always_p{count}": np.mean(np.asarray([
            roll_paid_second_hop_probe(
                trace, recipe, first, paid, probe_packets=count, seed=seed
            ).losses
            for seed in paid.probe_seeds
        ]), axis=0)
        for count in (4, 8)
    }
    return {
        "static": np.asarray(old.evaluation["static"]["losses_by_test"], dtype=float),
        "round_robin": np.asarray(old.evaluation["round_robin"]["losses_by_test"], dtype=float),
        "passive_ema": np.asarray(old.evaluation["local_feedback"]["losses_by_test"], dtype=float),
        "reset_kl_ucb_c0": np.asarray(standard.losses, dtype=float),
        "reset_kl_ucb_plus": np.asarray(plus.losses, dtype=float),
        "uniform_periodic_64_c2": np.mean(
            np.asarray([row.losses for row in periodic], dtype=float), axis=0
        ),
        **always,
    }


def run_exp3s_mode_pilot(
    july: FlockLabSkyTrace,
    traces: Mapping[str, FlockLabSkyTrace],
    base: PersistentProbeConfig,
    config: Exp3SModeConfig,
) -> dict[str, object]:
    config.validate()
    if tuple(traces) != tuple(month for month, _ in config.evaluation_months):
        raise ValueError("fixed-share trace order changed")
    recipe, development = fit_frozen_recipe(july, CrossMonthConfig())
    _, first, _ = _recipe_inputs(july, recipe, base)
    tune = _slice_trace(july, 74, 148, "2019-07-tune")
    tune_rows: dict[str, object] = {}
    tune_losses: dict[str, float] = {}
    for parameters in config.parameters:
        rows = [
            roll_exp3s_modes(
                tune, recipe, first, base, config, parameters=parameters, seed=seed
            )
            for seed in config.seeds
        ]
        tune_losses[parameters.name] = float(np.mean([row.mean_loss for row in rows]))
        tune_rows[parameters.name] = {
            "gamma": parameters.gamma,
            "alpha": parameters.alpha,
            "mean_loss": tune_losses[parameters.name],
            "seed_losses": [row.mean_loss for row in rows],
        }
    selected = min(config.parameters, key=lambda row: (tune_losses[row.name], row.name))
    held = _slice_trace(july, 148, 223, "2019-07-development")
    held_rows = [
        roll_exp3s_modes(held, recipe, first, base, config, parameters=selected, seed=seed)
        for seed in config.seeds
    ]
    months: dict[str, object] = {}
    all_pass = True
    for month, expected_tests in config.evaluation_months:
        trace = traces[month]
        if trace.node_ids != july.node_ids or len(trace.prr) != expected_tests:
            raise ValueError("fixed-share evaluation denominator changed")
        candidates = [
            roll_exp3s_modes(trace, recipe, first, base, config, parameters=selected, seed=seed)
            for seed in config.seeds
        ]
        wrong = [
            roll_exp3s_modes(
                trace, recipe, first, base, config, parameters=selected, seed=seed,
                wrong_identity=True,
            )
            for seed in config.seeds
        ]
        arms = _reference_arms(july, trace, recipe, first, base)
        reference_name = min(arms, key=lambda name: (float(arms[name].mean()), name))
        reference = arms[reference_name]
        candidate = _mean(candidates)
        wrong_values = _mean(wrong)
        gain = _improvement(float(reference.mean()), float(candidate.mean()))
        identity_gain = _improvement(float(wrong_values.mean()), float(candidate.mean()))
        interval = _block_interval(
            reference, candidate, _case_slices(expected_tests, config.cases_per_month)
        )
        seed_wins = sum(row.mean_loss < float(reference.mean()) for row in candidates)
        exact_work = all(
            all(item["total_modeled_link_transmissions"] == base.total_transmissions
                for item in row.work_rows)
            for row in (*candidates, *wrong)
        )
        checks = {
            "whole_reference_improvement": gain >= config.min_improvement,
            "block_interval": interval[0] > 0,
            "seed_wins": seed_wins >= config.min_seed_wins,
            "wrong_identity_improvement": identity_gain >= config.min_identity_improvement,
            "exact_total_work": exact_work,
        }
        month_pass = all(checks.values())
        all_pass = all_pass and month_pass
        mode_probe_fraction = float(np.mean([
            np.mean(np.asarray(row.modes) == MODE_PROBE) for row in candidates
        ]))
        switch_rate = float(np.mean([
            np.mean(np.asarray(row.modes)[1:] != np.asarray(row.modes)[:-1])
            for row in candidates
        ]))
        months[month] = {
            "pass": month_pass,
            "checks": checks,
            "candidate_loss": float(candidate.mean()),
            "whole_reference_name": reference_name,
            "whole_reference_loss": float(reference.mean()),
            "whole_reference_improvement": gain,
            "block_95_interval": list(interval),
            "seed_wins": seed_wins,
            "wrong_identity_loss": float(wrong_values.mean()),
            "wrong_identity_improvement": identity_gain,
            "probe_mode_fraction": mode_probe_fraction,
            "mode_switch_rate": switch_rate,
            "arm_losses": {name: float(values.mean()) for name, values in arms.items()},
            "candidate_losses_by_test_seed_mean": candidate.tolist(),
            "seed_rows": [
                {
                    "seed": seed,
                    "mean_loss": row.mean_loss,
                    "probe_mode_fraction": float(np.mean(np.asarray(row.modes) == MODE_PROBE)),
                    "mode_switches": int(np.sum(np.asarray(row.modes)[1:] != np.asarray(row.modes)[:-1])),
                    "mode_draw_sha256": row.mode_draw_sha256,
                    "probe_draw_sha256": row.probe_draw_sha256,
                }
                for seed, row in zip(config.seeds, candidates)
            ],
        }
    return {
        "schema": "autorole.flocklab_exp3s_probe_passive_mode_result.v1",
        "task_id": config.task_id,
        "decision": (
            "PROMOTE_EXP3S_MODE_TO_FRESH_MONTH" if all_pass
            else "REJECT_EXP3S_PROBE_PASSIVE_MODE"
        ),
        "selected_parameters": {
            "name": selected.name, "gamma": selected.gamma, "alpha": selected.alpha
        },
        "july_tune": {"parameters": tune_rows, "selected": selected.name},
        "july_development": {
            "tests": len(held.prr),
            "mean_loss": float(np.mean([row.mean_loss for row in held_rows])),
        },
        "development_recipe": development,
        "months": months,
        "information_boundary": {
            "parameters_selected_on_july_tune_only": True,
            "mode_selected_before_current_probe_or_task_outcome": True,
            "mode_update_uses_selected_reward_only": True,
            "current_unprobed_link_used": False,
            "counterfactual_mode_reward_used": False,
            "total_link_transmissions_matched_each_test": True,
            "january_or_later_opened": False,
            "learner_used": False,
            "hardware_used": False,
            "physical_energy_claim": False,
        },
    }


__all__ = [
    "Exp3SModeConfig", "Exp3SModeRollout", "Exp3SParameters", "MODE_PASSIVE",
    "MODE_PROBE", "load_configs", "roll_exp3s_modes", "run_exp3s_mode_pilot",
]
