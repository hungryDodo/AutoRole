"""Finite-count-aware sparse FlockLab relay probing on consumed months."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Mapping

import numpy as np
import yaml

from autorole.data.flocklab_sky_trace import FlockLabSkyTrace, JULY_OCTOBER_COMMON_NODE_IDS
from autorole.data.p1r_flocklab_compressed_probe import (
    RidgeLinkModel,
    _fit_ridge,
    _mean_loss,
    _month_row,
    _predict,
    _route_losses,
    _sample_observed,
    _second_hops,
    _smooth,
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
from autorole.data.p1r_flocklab_paid_probe import roll_paid_second_hop_probe
from autorole.data.p1r_flocklab_persistent_probe import (
    PersistentProbeConfig,
    _paid_reference_config,
    _recipe_inputs,
    _work_row,
    roll_persistent_probe,
)


@dataclass(frozen=True)
class FiniteCountProbeConfig:
    task_id: str
    base_config_path: str
    output_json: str
    retained_result_path: str
    fit_months: tuple[tuple[str, int], ...]
    selection_month: tuple[str, int]
    validation_month: tuple[str, int]
    relay_node_ids: tuple[int, ...]
    subset_sizes: tuple[int, ...]
    ridge_candidates: tuple[float, ...]
    retain_per_size: int
    posterior_candidates: tuple[str, ...]
    alpha_candidates: tuple[float, ...]
    selection_seeds: tuple[int, ...]
    validation_seeds: tuple[int, ...]
    probes_per_test: int
    task_packets_per_source: int
    total_transmissions: int
    cases: int
    min_improvement: float
    min_seed_wins: int
    min_identity_improvement: float

    def validate(self) -> None:
        if self.task_id != "flocklab_finite_count_aware_compressed_probe_consumed_v1":
            raise ValueError("finite-count probe task identity changed")
        if self.base_config_path != "configs/tasks/flocklab_persistent_periodic_probe_consumed.yaml":
            raise ValueError("finite-count probe base config changed")
        if self.retained_result_path != (
            "outputs/p1r_flocklab/flocklab_chronological_compressed_probe_consumed_v1.json"
        ):
            raise ValueError("finite-count probe retained comparison changed")
        if self.fit_months != (("2019-07", 223), ("2019-10", 130)):
            raise ValueError("finite-count probe fit chronology changed")
        if self.selection_month != ("2019-11", 108) or self.validation_month != (
            "2019-12", 100
        ):
            raise ValueError("finite-count probe month boundary changed")
        if self.relay_node_ids != (1, 2, 3, 11, 15, 20, 23, 25, 26, 32):
            raise ValueError("finite-count probe relay roster changed")
        if self.subset_sizes != (3, 4, 5, 6) or self.ridge_candidates != (
            0.001, 0.1, 10.0
        ) or self.retain_per_size != 5:
            raise ValueError("finite-count probe bounded search changed")
        if self.posterior_candidates != ("laplace", "jeffreys") or self.alpha_candidates != (
            0.75, 0.9, 1.0
        ):
            raise ValueError("finite-count probe observation family changed")
        if self.selection_seeds != (9601, 9613, 9619, 9623, 9629, 9631):
            raise ValueError("finite-count probe selection seeds changed")
        if self.validation_seeds != (9203, 9209, 9221, 9227, 9239, 9241):
            raise ValueError("finite-count probe validation seeds changed")
        if (self.probes_per_test, self.task_packets_per_source, self.total_transmissions) != (
            32, 99, 3264
        ):
            raise ValueError("finite-count probe work changed")
        if (self.cases, self.min_improvement, self.min_seed_wins, self.min_identity_improvement) != (
            6, 0.05, 5, 0.10
        ):
            raise ValueError("finite-count probe gate changed")


def load_finite_count_probe_config(path: str | Path) -> FiniteCountProbeConfig:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != (
        "autorole.flocklab_finite_count_aware_compressed_probe.v1"
    ):
        raise ValueError("invalid finite-count probe schema")
    source, model, probe, evaluation, boundary = (
        document.get("source"), document.get("model"), document.get("probe"),
        document.get("evaluation"), document.get("information_boundary"),
    )
    if not all(isinstance(row, dict) for row in (source, model, probe, evaluation, boundary)):
        raise ValueError("incomplete finite-count probe config")
    expected_model = {
        "family": "finite_count_aware_multioutput_ridge_link_compression",
        "exact_prescreen": "top_five_models_per_subset_size_on_2019_11_exact_inputs",
        "sampled_selection": "lowest_six_seed_route_loss_across_prescreened_models_on_2019_11",
        "final_refit": "same_selected_subset_and_ridge_on_2019_07_plus_2019_10_plus_2019_11",
    }
    if any(model.get(key) != value for key, value in expected_model.items()):
        raise ValueError("finite-count probe model semantics changed")
    if (
        tuple(source.get("common_node_ids", ())) != JULY_OCTOBER_COMMON_NODE_IDS
        or probe.get("allocation") != "quotient_remainder_in_ascending_selected_relay_node_id"
        or evaluation.get("whole_reference")
        != "strongest_complete_arm_including_uniform_periodic_c2"
        or evaluation.get("require_positive_block_interval") is not True
        or evaluation.get("require_exact_per_test_work") is not True
        or evaluation.get("diagnostic_only") is not True
    ):
        raise ValueError("finite-count probe source, work, or evaluation semantics changed")
    expected_boundary = {
        "offline_full_matrices_allowed_only_before_diagnostic_validation_month": True,
        "validation_current_unprobed_link_visible_to_policy": False,
        "validation_current_source_to_relay_visible_to_policy": False,
        "validation_outcomes_used_for_model_or_recipe": False,
        "same_step_paid_subset_visible_before_route": True,
        "january_or_later_opened": False,
        "neural_model_used": False,
        "hardware_used": False,
        "physical_energy_claim": False,
    }
    if any(boundary.get(key) != value for key, value in expected_boundary.items()):
        raise ValueError("finite-count probe information boundary changed")
    if boundary.get("forbidden") != [
        "validation_current_unprobed_link", "validation_current_source_to_relay_prr",
        "validation_outcome_selected_recipe", "future_value", "january_or_later",
        "neural_sweep", "hardware", "BLE", "physical_energy_claim", "deployment_claim",
    ]:
        raise ValueError("finite-count probe forbidden roster changed")
    fit = source.get("offline_fit_months")
    if not isinstance(fit, dict):
        raise ValueError("missing finite-count probe fit months")
    config = FiniteCountProbeConfig(
        task_id=str(document.get("task_id")),
        base_config_path=str(document.get("base_config")),
        output_json=str(document.get("output_json")),
        retained_result_path=str(evaluation.get("retained_fixed6_result")),
        fit_months=tuple((str(month), int(count)) for month, count in fit.items()),
        selection_month=_month_row(source.get("selection_month"), "selection month"),
        validation_month=_month_row(
            source.get("diagnostic_validation_month"), "validation month"
        ),
        relay_node_ids=tuple(int(value) for value in source.get("second_hop_relay_node_ids", ())),
        subset_sizes=tuple(int(value) for value in model.get("subset_size_candidates", ())),
        ridge_candidates=tuple(float(value) for value in model.get("ridge_candidates", ())),
        retain_per_size=int(model.get("exact_models_retained_per_size", -1)),
        posterior_candidates=tuple(str(value) for value in model.get("posterior_candidates", ())),
        alpha_candidates=tuple(float(value) for value in model.get("smoothing_alpha_candidates", ())),
        selection_seeds=tuple(int(value) for value in model.get("selection_probe_seeds", ())),
        validation_seeds=tuple(int(value) for value in probe.get("validation_probe_seeds", ())),
        probes_per_test=int(probe.get("total_probe_packets_per_test", -1)),
        task_packets_per_source=int(probe.get("task_packets_per_source", -1)),
        total_transmissions=int(probe.get("total_modeled_link_transmissions_per_test", -1)),
        cases=int(evaluation.get("cases", -1)),
        min_improvement=float(evaluation.get("min_relative_improvement", -1)),
        min_seed_wins=int(evaluation.get("min_seed_wins", -1)),
        min_identity_improvement=float(evaluation.get("require_wrong_identity_improvement", -1)),
    )
    config.validate()
    return config


def _prescreen_models(
    fit_values: np.ndarray,
    trace: FlockLabSkyTrace,
    values: np.ndarray,
    recipe: FrozenRecipe,
    pools: Mapping[int, tuple[int, ...]],
    first: Mapping[tuple[int, int], float],
    relays: tuple[int, ...],
    config: FiniteCountProbeConfig,
) -> tuple[list[tuple[float, RidgeLinkModel]], int]:
    retained: list[tuple[float, RidgeLinkModel]] = []
    total = 0
    for size in config.subset_sizes:
        rows: list[tuple[float, tuple[int, ...], float, RidgeLinkModel]] = []
        for subset in combinations(range(len(relays)), size):
            for ridge in config.ridge_candidates:
                model = _fit_ridge(fit_values, subset, ridge)
                loss = _mean_loss(
                    _route_losses(
                        trace, recipe, pools, first, relays,
                        _predict(model, values[:, subset]),
                        task_packets=config.task_packets_per_source,
                    )
                )
                rows.append((loss, subset, ridge, model))
        total += len(rows)
        rows.sort(key=lambda row: row[:3])
        retained.extend((loss, model) for loss, _, _, model in rows[: config.retain_per_size])
    return retained, total


def _select_sampled_model(
    retained: list[tuple[float, RidgeLinkModel]],
    trace: FlockLabSkyTrace,
    recipe: FrozenRecipe,
    pools: Mapping[int, tuple[int, ...]],
    first: Mapping[tuple[int, int], float],
    relays: tuple[int, ...],
    config: FiniteCountProbeConfig,
) -> tuple[RidgeLinkModel, str, float, dict[str, object]]:
    rows: list[tuple[float, int, tuple[int, ...], float, str, float, RidgeLinkModel, float]] = []
    cache: dict[tuple[tuple[int, ...], str, int], np.ndarray] = {}
    for exact_loss, model in retained:
        for posterior in config.posterior_candidates:
            samples = []
            for seed in config.selection_seeds:
                key = model.subset, posterior, seed
                if key not in cache:
                    cache[key] = _sample_observed(
                        trace, relays, model.subset, seed=seed,
                        total_probes=config.probes_per_test, posterior=posterior,
                    )
                samples.append(cache[key])
            for alpha in config.alpha_candidates:
                losses = [
                    _mean_loss(
                        _route_losses(
                            trace, recipe, pools, first, relays,
                            _smooth(_predict(model, observed), alpha),
                            task_packets=config.task_packets_per_source,
                        )
                    )
                    for observed in samples
                ]
                rows.append((
                    float(np.mean(losses)), len(model.subset), model.subset, model.ridge,
                    posterior, alpha, model, exact_loss,
                ))
    selected = min(rows, key=lambda row: row[:6])
    return selected[6], selected[4], selected[5], {
        "sampled_selection_loss": selected[0],
        "selected_subset_size": selected[1],
        "selected_subset_positions": list(selected[2]),
        "selected_ridge": selected[3],
        "selected_posterior": selected[4],
        "selected_alpha": selected[5],
        "selected_exact_selection_loss": selected[7],
        "prescreened_models": len(retained),
        "sampled_recipe_candidates": len(rows),
    }


def _baseline_arrays(
    july: FlockLabSkyTrace,
    trace: FlockLabSkyTrace,
    recipe: FrozenRecipe,
    pools: Mapping[int, tuple[int, ...]],
    first: Mapping[tuple[int, int], float],
    july_second: Mapping[int, float],
    base: PersistentProbeConfig,
    seeds: tuple[int, ...],
) -> dict[str, np.ndarray]:
    old = run_cross_month_evaluation(
        july, trace,
        CrossMonthConfig(evaluation_month="2019-12", evaluation_tests=100, enforce_snapshot_win_gate=False),
    )
    standard = roll_reset_kl_ucb(trace.prr, recipe.sources, recipe.sink, pools)
    plus = roll_reset_kl_ucb(
        trace.prr, recipe.sources, recipe.sink, pools, index_variant="log_t_over_n"
    )
    periodic = [
        roll_persistent_probe(
            trace, recipe, first, july_second, base,
            cadence=2, seed=seed, allocation="uniform",
        )
        for seed in seeds
    ]
    paid = _paid_reference_config()
    return {
        "static": np.asarray(old.evaluation["static"]["losses_by_test"]),
        "round_robin": np.asarray(old.evaluation["round_robin"]["losses_by_test"]),
        "local_feedback": np.asarray(old.evaluation["local_feedback"]["losses_by_test"]),
        "reset_kl_ucb_c0": np.asarray(standard.losses),
        "reset_kl_ucb_plus": np.asarray(plus.losses),
        "uniform_periodic_64_c2": np.mean(np.asarray([row.losses for row in periodic]), axis=0),
        **{
            f"uniform_always_p{count}": np.mean(
                np.asarray([
                    roll_paid_second_hop_probe(
                        trace, recipe, first, paid, probe_packets=count, seed=seed
                    ).losses
                    for seed in paid.probe_seeds
                ]), axis=0,
            )
            for count in (4, 8)
        },
    }


def run_finite_count_probe_pilot(
    july: FlockLabSkyTrace,
    traces: Mapping[str, FlockLabSkyTrace],
    base: PersistentProbeConfig,
    config: FiniteCountProbeConfig,
    *,
    retained_fixed6_loss: float,
) -> dict[str, object]:
    base.validate()
    config.validate()
    expected = {"2019-10": 130, "2019-11": 108, "2019-12": 100}
    if tuple(traces) != tuple(expected) or any(len(traces[key].prr) != count for key, count in expected.items()):
        raise ValueError("finite-count probe trace chronology changed")
    recipe, development = fit_frozen_recipe(july, CrossMonthConfig())
    pools, first, july_second = _recipe_inputs(july, recipe, base)
    relays = tuple(sorted({relay for pool in pools.values() for relay in pool}))
    if tuple(july.node_ids[relay] for relay in relays) != config.relay_node_ids:
        raise ValueError("finite-count probe runtime relay identity changed")
    fit_values = np.concatenate((
        _second_hops(july, relays, recipe.sink),
        _second_hops(traces["2019-10"], relays, recipe.sink),
    ))
    selection_trace = traces["2019-11"]
    selection_values = _second_hops(selection_trace, relays, recipe.sink)
    retained, exact_model_count = _prescreen_models(
        fit_values, selection_trace, selection_values,
        recipe, pools, first, relays, config,
    )
    selected, posterior, alpha, selection = _select_sampled_model(
        retained, selection_trace, recipe, pools, first, relays, config
    )
    selection["exact_model_candidates"] = exact_model_count
    selection["selected_relay_node_ids"] = [
        july.node_ids[relays[position]] for position in selected.subset
    ]
    final_model = _fit_ridge(
        np.concatenate((fit_values, selection_values)), selected.subset, selected.ridge
    )
    trace = traces["2019-12"]
    true_values = _second_hops(trace, relays, recipe.sink)
    candidate_rows: list[tuple[float, ...]] = []
    wrong_rows: list[tuple[float, ...]] = []
    for seed in config.validation_seeds:
        observed = _sample_observed(
            trace, relays, selected.subset, seed=seed,
            total_probes=config.probes_per_test, posterior=posterior,
        )
        candidate_rows.append(
            _route_losses(
                trace, recipe, pools, first, relays,
                _smooth(_predict(final_model, observed), alpha),
                task_packets=config.task_packets_per_source,
            )
        )
        wrong_rows.append(
            _route_losses(
                trace, recipe, pools, first, relays,
                _smooth(_predict(final_model, np.roll(observed, 1, axis=1)), alpha),
                task_packets=config.task_packets_per_source,
            )
        )
    candidate = np.mean(np.asarray(candidate_rows), axis=0)
    wrong = np.mean(np.asarray(wrong_rows), axis=0)
    arms = _baseline_arrays(july, trace, recipe, pools, first, july_second, base, config.validation_seeds)
    reference_name = min(arms, key=lambda name: (float(arms[name].mean()), name))
    reference = arms[reference_name]
    gain = _improvement(float(reference.mean()), float(candidate.mean()))
    identity_gain = _improvement(float(wrong.mean()), float(candidate.mean()))
    interval = _block_interval(reference, candidate, _case_slices(100, config.cases))
    seed_wins = sum(_mean_loss(row) < float(reference.mean()) for row in candidate_rows)
    work = _work_row(len(recipe.sources), config.probes_per_test, config.task_packets_per_source, base)
    exact_work = work["total_modeled_link_transmissions"] == config.total_transmissions
    exact_losses = _route_losses(
        trace, recipe, pools, first, relays,
        _smooth(_predict(final_model, true_values[:, selected.subset]), alpha),
        task_packets=config.task_packets_per_source,
    )
    checks = {
        "minimum_improvement": gain >= config.min_improvement,
        "minimum_seed_wins": seed_wins >= config.min_seed_wins,
        "positive_block_interval": interval[0] > 0,
        "wrong_identity_improvement": identity_gain >= config.min_identity_improvement,
        "exact_per_test_work": exact_work,
        "improves_retained_fixed6": float(candidate.mean()) < retained_fixed6_loss,
    }
    return {
        "schema": "autorole.flocklab_finite_count_aware_compressed_probe_result.v1",
        "task_id": config.task_id,
        "decision": (
            "PROMOTE_FINITE_COUNT_COMPRESSED_PROBE_TO_FRESH_BOUNDARY"
            if all(checks.values()) else "REJECT_FINITE_COUNT_COMPRESSED_PROBE"
        ),
        "selection": selection,
        "validation": {
            "month": "2019-12",
            "tests": 100,
            "candidate_loss": float(candidate.mean()),
            "retained_fixed6_loss": retained_fixed6_loss,
            "improvement_over_retained_fixed6": _improvement(
                retained_fixed6_loss, float(candidate.mean())
            ),
            "whole_reference_name": reference_name,
            "whole_reference_loss": float(reference.mean()),
            "whole_reference_improvement": gain,
            "block_95_interval": list(interval),
            "seed_wins": seed_wins,
            "wrong_identity_loss": float(wrong.mean()),
            "wrong_identity_improvement": identity_gain,
            "exact_current_subset_loss": _mean_loss(exact_losses),
            "exact_current_subset_improvement": _improvement(
                float(reference.mean()), _mean_loss(exact_losses)
            ),
            "arm_losses": {name: float(values.mean()) for name, values in arms.items()},
            "candidate_losses_by_test_seed_mean": candidate.tolist(),
            "seed_losses": [_mean_loss(row) for row in candidate_rows],
            "checks": checks,
        },
        "work": work,
        "development_recipe": development,
        "information_boundary": {
            "chronological_fit_selection_validation_split": True,
            "finite_count_used_during_selection": True,
            "validation_current_unprobed_link_used": False,
            "validation_current_source_to_relay_used": False,
            "validation_outcomes_selected_model_or_recipe": False,
            "same_step_paid_subset_used": True,
            "total_link_transmissions_matched_each_test": True,
            "january_or_later_opened": False,
            "neural_model_used": False,
            "hardware_used": False,
            "physical_energy_claim": False,
            "diagnostic_only": True,
        },
    }


__all__ = [
    "FiniteCountProbeConfig", "load_finite_count_probe_config",
    "run_finite_count_probe_pilot",
]
