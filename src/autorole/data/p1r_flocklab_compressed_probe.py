"""Chronological sparse-probe link compression on consumed FlockLab months."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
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
    _probe_uniforms,
    roll_paid_second_hop_probe,
)
from autorole.data.p1r_flocklab_persistent_probe import (
    PersistentProbeConfig,
    _paid_reference_config,
    _recipe_inputs,
    _work_row,
    roll_persistent_probe,
)


@dataclass(frozen=True)
class CompressedProbeConfig:
    task_id: str
    base_config_path: str
    output_json: str
    fit_months: tuple[tuple[str, int], ...]
    selection_month: tuple[str, int]
    validation_month: tuple[str, int]
    relay_node_ids: tuple[int, ...]
    subset_size: int
    ridge_candidates: tuple[float, ...]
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
        if self.task_id != "flocklab_chronological_compressed_probe_consumed_v1":
            raise ValueError("compressed-probe task identity changed")
        if self.base_config_path != "configs/tasks/flocklab_persistent_periodic_probe_consumed.yaml":
            raise ValueError("compressed-probe base config changed")
        if self.fit_months != (("2019-07", 223), ("2019-10", 130)):
            raise ValueError("compressed-probe fit chronology changed")
        if self.selection_month != ("2019-11", 108) or self.validation_month != (
            "2019-12", 100
        ):
            raise ValueError("compressed-probe selection or validation month changed")
        if self.relay_node_ids != (1, 2, 3, 11, 15, 20, 23, 25, 26, 32):
            raise ValueError("compressed-probe relay roster changed")
        if self.subset_size != 6 or self.ridge_candidates != (0.001, 0.1, 10.0):
            raise ValueError("compressed-probe bounded model family changed")
        if self.posterior_candidates != ("laplace", "jeffreys") or self.alpha_candidates != (
            0.75, 0.9, 1.0
        ):
            raise ValueError("compressed-probe observation family changed")
        if self.selection_seeds != (9601, 9613, 9619, 9623, 9629, 9631):
            raise ValueError("compressed-probe selection seeds changed")
        if self.validation_seeds != (9203, 9209, 9221, 9227, 9239, 9241):
            raise ValueError("compressed-probe validation seeds changed")
        if (self.probes_per_test, self.task_packets_per_source, self.total_transmissions) != (
            32, 99, 3264
        ):
            raise ValueError("compressed-probe work changed")
        if (self.cases, self.min_improvement, self.min_seed_wins, self.min_identity_improvement) != (
            6, 0.05, 5, 0.10
        ):
            raise ValueError("compressed-probe gate changed")


def _month_row(value: object, name: str) -> tuple[str, int]:
    if not isinstance(value, dict) or len(value) != 1:
        raise ValueError(f"invalid compressed-probe {name}")
    month, count = next(iter(value.items()))
    return str(month), int(count)


def load_compressed_probe_config(path: str | Path) -> CompressedProbeConfig:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != (
        "autorole.flocklab_chronological_compressed_probe.v1"
    ):
        raise ValueError("invalid compressed-probe schema")
    source, model, probe, evaluation, boundary = (
        document.get("source"), document.get("model"), document.get("probe"),
        document.get("evaluation"), document.get("information_boundary"),
    )
    if not all(isinstance(row, dict) for row in (source, model, probe, evaluation, boundary)):
        raise ValueError("incomplete compressed-probe config")
    expected_model = {
        "family": "chronological_multioutput_ridge_link_compression",
        "subset_and_ridge_selection": "lowest_exact_current_subset_route_loss_on_2019_11_only",
        "posterior_and_smoothing_selection": "lowest_six_seed_sampled_route_loss_on_2019_11_only",
        "final_refit": "same_selected_subset_and_ridge_on_2019_07_plus_2019_10_plus_2019_11",
        "runtime_input": "current_paid_probe_counts_for_selected_relays_only",
        "output": "current_estimated_prr_for_all_ten_relay_to_sink_links",
    }
    if any(model.get(key) != value for key, value in expected_model.items()):
        raise ValueError("compressed-probe model semantics changed")
    if (
        source.get("platform") != "sky"
        or tuple(source.get("common_node_ids", ())) != JULY_OCTOBER_COMMON_NODE_IDS
        or probe.get("allocation") != "quotient_remainder_in_ascending_selected_relay_node_id"
        or probe.get("periodic_control")
        != "uniform_64_probe_every_two_tests_with_98_refresh_and_100_hold_task_packets"
        or evaluation.get("whole_reference")
        != "strongest_complete_arm_including_uniform_periodic_c2"
        or evaluation.get("require_positive_block_interval") is not True
        or evaluation.get("require_exact_per_test_work") is not True
        or evaluation.get("diagnostic_only") is not True
    ):
        raise ValueError("compressed-probe source, work, or evaluation semantics changed")
    expected_boundary = {
        "offline_full_matrices_allowed_only_before_diagnostic_validation_month": True,
        "validation_current_unprobed_link_visible_to_policy": False,
        "validation_current_source_to_relay_visible_to_policy": False,
        "same_step_paid_subset_visible_before_route": True,
        "validation_outcomes_used_for_model_or_recipe": False,
        "january_or_later_opened": False,
        "learner": "linear_ridge_only",
        "hardware_used": False,
        "physical_energy_claim": False,
    }
    if any(boundary.get(key) != value for key, value in expected_boundary.items()):
        raise ValueError("compressed-probe information boundary changed")
    forbidden = boundary.get("forbidden")
    if forbidden != [
        "validation_current_unprobed_link", "validation_current_source_to_relay_prr",
        "validation_outcome_selected_recipe", "future_value", "january_or_later",
        "neural_sweep", "hardware", "BLE", "physical_energy_claim", "deployment_claim",
    ]:
        raise ValueError("compressed-probe forbidden roster changed")
    fit = source.get("offline_fit_months")
    if not isinstance(fit, dict):
        raise ValueError("missing compressed-probe fit months")
    config = CompressedProbeConfig(
        task_id=str(document.get("task_id")),
        base_config_path=str(document.get("base_config")),
        output_json=str(document.get("output_json")),
        fit_months=tuple((str(month), int(count)) for month, count in fit.items()),
        selection_month=_month_row(source.get("selection_month"), "selection month"),
        validation_month=_month_row(
            source.get("diagnostic_validation_month"), "validation month"
        ),
        relay_node_ids=tuple(int(value) for value in source.get("second_hop_relay_node_ids", ())),
        subset_size=int(model.get("subset_size", -1)),
        ridge_candidates=tuple(float(value) for value in model.get("ridge_candidates", ())),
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


@dataclass(frozen=True)
class RidgeLinkModel:
    subset: tuple[int, ...]
    ridge: float
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray


def _second_hops(
    trace: FlockLabSkyTrace, relays: tuple[int, ...], sink: int
) -> np.ndarray:
    values = np.asarray([[row[relay, sink] for relay in relays] for row in trace.prr], dtype=float)
    if values.shape != (len(trace.prr), len(relays)) or not np.isfinite(values).all():
        raise ValueError("invalid compressed-probe second-hop matrix")
    return values


def _fit_ridge(values: np.ndarray, subset: tuple[int, ...], ridge: float) -> RidgeLinkModel:
    inputs = values[:, subset]
    mean, scale = inputs.mean(axis=0), inputs.std(axis=0)
    scale = np.where(scale < 1e-6, 1.0, scale)
    design = np.column_stack((np.ones(len(inputs)), (inputs - mean) / scale))
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(design.T @ design + ridge * penalty, design.T @ values)
    return RidgeLinkModel(subset, ridge, mean, scale, weights)


def _predict(model: RidgeLinkModel, observed: np.ndarray) -> np.ndarray:
    design = np.column_stack((np.ones(len(observed)), (observed - model.mean) / model.scale))
    values = np.clip(design @ model.weights, 0.0, 1.0)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("invalid compressed-probe prediction")
    return values


def _probe_counts(size: int, total: int) -> tuple[int, ...]:
    quotient, remainder = divmod(total, size)
    counts = tuple(quotient + int(index < remainder) for index in range(size))
    if sum(counts) != total or min(counts) <= 0:
        raise ValueError("invalid compressed-probe allocation")
    return counts


def _sample_observed(
    trace: FlockLabSkyTrace,
    relays: tuple[int, ...],
    subset: tuple[int, ...],
    *,
    seed: int,
    total_probes: int,
    posterior: str,
) -> np.ndarray:
    counts = _probe_counts(len(subset), total_probes)
    rows: list[list[float]] = []
    for matrix, test_id in zip(trace.prr, trace.test_ids):
        row: list[float] = []
        for position, count in zip(subset, counts):
            relay = relays[position]
            uniforms = _probe_uniforms(
                seed, str(trace.audit.get("month")), test_id,
                trace.node_ids[relay], count,
            )
            successes = int(np.sum(uniforms < float(matrix[relay, trace.node_ids.index(10)])))
            if posterior == "laplace":
                value = (successes + 1.0) / (count + 2.0)
            elif posterior == "jeffreys":
                value = (successes + 0.5) / (count + 1.0)
            else:
                raise ValueError("unknown compressed-probe posterior")
            row.append(value)
        rows.append(row)
    return np.asarray(rows, dtype=float)


def _smooth(values: np.ndarray, alpha: float) -> np.ndarray:
    output = np.empty_like(values)
    held: np.ndarray | None = None
    for index, value in enumerate(values):
        held = value.copy() if held is None else alpha * value + (1.0 - alpha) * held
        output[index] = held
    return output


def _route_losses(
    trace: FlockLabSkyTrace,
    recipe: FrozenRecipe,
    pools: Mapping[int, tuple[int, ...]],
    first: Mapping[tuple[int, int], float],
    relays: tuple[int, ...],
    predicted: np.ndarray,
    *,
    task_packets: int,
) -> tuple[float, ...]:
    positions = {relay: index for index, relay in enumerate(relays)}
    losses: list[float] = []
    for matrix, estimate in zip(trace.prr, predicted):
        selected = tuple(
            min(
                pools[source],
                key=lambda relay: (-first[source, relay] * estimate[positions[relay]], relay),
            )
            for source in recipe.sources
        )
        success = task_packets * sum(
            float(matrix[source, relay] * matrix[relay, recipe.sink])
            for source, relay in zip(recipe.sources, selected)
        )
        loss = 1.0 - success / (100 * len(recipe.sources))
        if not math.isfinite(loss) or not 0 <= loss <= 1:
            raise ValueError("invalid compressed-probe task loss")
        losses.append(loss)
    return tuple(losses)


def _mean_loss(losses: tuple[float, ...]) -> float:
    return float(np.mean(np.asarray(losses, dtype=float)))


def _select_model(
    fit_values: np.ndarray,
    selection_trace: FlockLabSkyTrace,
    selection_values: np.ndarray,
    recipe: FrozenRecipe,
    pools: Mapping[int, tuple[int, ...]],
    first: Mapping[tuple[int, int], float],
    relays: tuple[int, ...],
    config: CompressedProbeConfig,
) -> tuple[RidgeLinkModel, dict[str, object]]:
    rows: list[tuple[float, tuple[int, ...], float, RidgeLinkModel]] = []
    for subset in combinations(range(len(relays)), config.subset_size):
        for ridge in config.ridge_candidates:
            model = _fit_ridge(fit_values, subset, ridge)
            loss = _mean_loss(
                _route_losses(
                    selection_trace, recipe, pools, first, relays,
                    _predict(model, selection_values[:, subset]),
                    task_packets=config.task_packets_per_source,
                )
            )
            rows.append((loss, subset, ridge, model))
    exact_loss, subset, ridge, selected = min(rows, key=lambda row: row[:3])
    observation_rows: list[tuple[float, str, float]] = []
    for posterior in config.posterior_candidates:
        sampled = [
            _sample_observed(
                selection_trace, relays, subset, seed=seed,
                total_probes=config.probes_per_test, posterior=posterior,
            )
            for seed in config.selection_seeds
        ]
        for alpha in config.alpha_candidates:
            losses = [
                _mean_loss(
                    _route_losses(
                        selection_trace, recipe, pools, first, relays,
                        _smooth(_predict(selected, values), alpha),
                        task_packets=config.task_packets_per_source,
                    )
                )
                for values in sampled
            ]
            observation_rows.append((float(np.mean(losses)), posterior, alpha))
    sampled_loss, posterior, alpha = min(observation_rows, key=lambda row: row)
    return selected, {
        "exact_selection_loss": exact_loss,
        "selected_subset_positions": list(subset),
        "selected_ridge": ridge,
        "selected_posterior": posterior,
        "selected_alpha": alpha,
        "sampled_selection_loss": sampled_loss,
        "exact_model_candidates": len(rows),
        "observation_recipe_candidates": len(observation_rows),
    }


def run_compressed_probe_diagnostic(
    july: FlockLabSkyTrace,
    traces: Mapping[str, FlockLabSkyTrace],
    base: PersistentProbeConfig,
    config: CompressedProbeConfig,
) -> dict[str, object]:
    base.validate()
    config.validate()
    expected = {**dict(config.fit_months[1:]), config.selection_month[0]: config.selection_month[1], config.validation_month[0]: config.validation_month[1]}
    if tuple(traces) != tuple(expected) or any(len(traces[key].prr) != value for key, value in expected.items()):
        raise ValueError("compressed-probe trace chronology changed")
    recipe, development = fit_frozen_recipe(july, CrossMonthConfig())
    pools, first, _ = _recipe_inputs(july, recipe, base)
    relays = tuple(sorted({relay for pool in pools.values() for relay in pool}))
    if tuple(july.node_ids[relay] for relay in relays) != config.relay_node_ids:
        raise ValueError("compressed-probe runtime relay identity changed")
    fit_values = np.concatenate(
        (_second_hops(july, relays, recipe.sink), _second_hops(traces["2019-10"], relays, recipe.sink))
    )
    selection_trace = traces[config.selection_month[0]]
    selection_values = _second_hops(selection_trace, relays, recipe.sink)
    selected, selection = _select_model(
        fit_values, selection_trace, selection_values, recipe, pools, first, relays, config
    )
    final_values = np.concatenate((fit_values, selection_values))
    final_model = _fit_ridge(final_values, selected.subset, selected.ridge)
    validation_trace = traces[config.validation_month[0]]
    validation_values = _second_hops(validation_trace, relays, recipe.sink)
    posterior, alpha = str(selection["selected_posterior"]), float(selection["selected_alpha"])
    candidate_rows: list[tuple[float, ...]] = []
    wrong_rows: list[tuple[float, ...]] = []
    july_only_rows: list[tuple[float, ...]] = []
    july_model = _fit_ridge(_second_hops(july, relays, recipe.sink), selected.subset, selected.ridge)
    for seed in config.validation_seeds:
        observed = _sample_observed(
            validation_trace, relays, selected.subset, seed=seed,
            total_probes=config.probes_per_test, posterior=posterior,
        )
        candidate_rows.append(
            _route_losses(
                validation_trace, recipe, pools, first, relays,
                _smooth(_predict(final_model, observed), alpha),
                task_packets=config.task_packets_per_source,
            )
        )
        wrong_rows.append(
            _route_losses(
                validation_trace, recipe, pools, first, relays,
                _smooth(_predict(final_model, np.roll(observed, 1, axis=1)), alpha),
                task_packets=config.task_packets_per_source,
            )
        )
        july_only_rows.append(
            _route_losses(
                validation_trace, recipe, pools, first, relays,
                _smooth(_predict(july_model, observed), alpha),
                task_packets=config.task_packets_per_source,
            )
        )
    candidate = np.mean(np.asarray(candidate_rows), axis=0)
    wrong = np.mean(np.asarray(wrong_rows), axis=0)
    july_only = np.mean(np.asarray(july_only_rows), axis=0)
    periodic = [
        roll_persistent_probe(
            validation_trace, recipe, first,
            {relay: float(_second_hops(july, relays, recipe.sink)[:, index].mean()) for index, relay in enumerate(relays)},
            base, cadence=2, seed=seed, allocation="uniform",
        )
        for seed in config.validation_seeds
    ]
    old = run_cross_month_evaluation(
        july, validation_trace,
        CrossMonthConfig(evaluation_month="2019-12", evaluation_tests=100, enforce_snapshot_win_gate=False),
    )
    standard = roll_reset_kl_ucb(validation_trace.prr, recipe.sources, recipe.sink, pools)
    plus = roll_reset_kl_ucb(
        validation_trace.prr, recipe.sources, recipe.sink, pools, index_variant="log_t_over_n"
    )
    paid = _paid_reference_config()
    arm_arrays = {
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
                        validation_trace, recipe, first, paid, probe_packets=count, seed=seed
                    ).losses
                    for seed in paid.probe_seeds
                ]), axis=0,
            )
            for count in (4, 8)
        },
    }
    reference_name = min(arm_arrays, key=lambda name: (float(arm_arrays[name].mean()), name))
    reference = arm_arrays[reference_name]
    gain = _improvement(float(reference.mean()), float(candidate.mean()))
    wrong_gain = _improvement(float(wrong.mean()), float(candidate.mean()))
    interval = _block_interval(reference, candidate, _case_slices(100, config.cases))
    seed_wins = sum(_mean_loss(row) < float(reference.mean()) for row in candidate_rows)
    work = _work_row(len(recipe.sources), config.probes_per_test, config.task_packets_per_source, base)
    exact_work = work["total_modeled_link_transmissions"] == config.total_transmissions and all(
        all(item["total_modeled_link_transmissions"] == config.total_transmissions for item in row.work_rows)
        for row in periodic
    )
    exact_subset = _smooth(
        _predict(final_model, validation_values[:, selected.subset]), alpha
    )
    exact_losses = _route_losses(
        validation_trace, recipe, pools, first, relays, exact_subset,
        task_packets=config.task_packets_per_source,
    )
    checks = {
        "minimum_improvement": gain >= config.min_improvement,
        "minimum_seed_wins": seed_wins >= config.min_seed_wins,
        "positive_block_interval": interval[0] > 0,
        "wrong_identity_improvement": wrong_gain >= config.min_identity_improvement,
        "exact_per_test_work": exact_work,
    }
    centered = fit_values - fit_values.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    explained = np.cumsum(singular * singular) / np.sum(singular * singular)
    return {
        "schema": "autorole.flocklab_chronological_compressed_probe_result.v1",
        "task_id": config.task_id,
        "decision": (
            "PROMOTE_CHRONOLOGICAL_COMPRESSED_PROBE_TO_FRESH_BOUNDARY"
            if all(checks.values()) else "REJECT_CHRONOLOGICAL_COMPRESSED_PROBE"
        ),
        "selection": {
            **selection,
            "selected_relay_node_ids": [july.node_ids[relays[index]] for index in selected.subset],
            "offline_fit_rows": len(fit_values),
            "final_refit_rows": len(final_values),
        },
        "validation": {
            "month": "2019-12",
            "tests": 100,
            "candidate_loss": float(candidate.mean()),
            "whole_reference_name": reference_name,
            "whole_reference_loss": float(reference.mean()),
            "whole_reference_improvement": gain,
            "block_95_interval": list(interval),
            "seed_wins": seed_wins,
            "wrong_identity_loss": float(wrong.mean()),
            "wrong_identity_improvement": wrong_gain,
            "july_only_model_loss": float(july_only.mean()),
            "exact_current_subset_loss": _mean_loss(exact_losses),
            "exact_current_subset_improvement": _improvement(
                float(reference.mean()), _mean_loss(exact_losses)
            ),
            "arm_losses": {name: float(values.mean()) for name, values in arm_arrays.items()},
            "candidate_losses_by_test_seed_mean": candidate.tolist(),
            "seed_losses": [_mean_loss(row) for row in candidate_rows],
            "checks": checks,
        },
        "work": work,
        "diagnostics": {
            "offline_fit_variance_explained_first_three": float(explained[2]),
            "offline_fit_variance_explained_first_six": float(explained[5]),
            "chronological_refit_improvement_over_july_only": _improvement(
                float(july_only.mean()), float(candidate.mean())
            ),
        },
        "development_recipe": development,
        "information_boundary": {
            "chronological_fit_selection_validation_split": True,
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
    "CompressedProbeConfig", "RidgeLinkModel", "load_compressed_probe_config",
    "run_compressed_probe_diagnostic",
]
