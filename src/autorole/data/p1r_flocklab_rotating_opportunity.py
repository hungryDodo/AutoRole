"""Bounded rotating-measurement opportunity audit on consumed FlockLab traces."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
from pathlib import Path
from typing import Mapping

import numpy as np
import yaml

from autorole.data.flocklab_sky_trace import FlockLabSkyTrace
from autorole.data.p1r_flocklab_compressed_probe import (
    _fit_ridge,
    _mean_loss,
    _predict,
    _route_losses,
    _sample_observed,
    _second_hops,
)
from autorole.data.p1r_flocklab_cross_month import (
    CrossMonthConfig,
    _block_interval,
    _case_slices,
    _improvement,
    fit_frozen_recipe,
)
from autorole.data.p1r_flocklab_persistent_probe import (
    PersistentProbeConfig,
    _recipe_inputs,
    _work_row,
    roll_persistent_probe,
)


@dataclass(frozen=True)
class RotatingOpportunityConfig:
    task_id: str
    base_config_path: str
    retained_reference_path: str
    output_json: str
    fit_months: tuple[tuple[str, int], ...]
    selection_month: tuple[str, int]
    validation_month: tuple[str, int]
    relay_node_ids: tuple[int, ...]
    ranks: tuple[int, ...]
    prior_strengths: tuple[float, ...]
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
        if self.task_id != "flocklab_rotating_measurement_opportunity_audit_v1":
            raise ValueError("rotating-opportunity task identity changed")
        if self.base_config_path != "configs/tasks/flocklab_persistent_periodic_probe_consumed.yaml":
            raise ValueError("rotating-opportunity base config changed")
        if self.retained_reference_path != (
            "outputs/p1r_flocklab/flocklab_persistent_periodic_probe_consumed_v1.json"
        ):
            raise ValueError("rotating-opportunity retained reference changed")
        if self.fit_months != (("2019-07", 223), ("2019-10", 130)):
            raise ValueError("rotating-opportunity fit chronology changed")
        if self.selection_month != ("2019-11", 108) or self.validation_month != (
            "2019-12", 100
        ):
            raise ValueError("rotating-opportunity decision boundary changed")
        if self.relay_node_ids != (1, 2, 3, 11, 15, 20, 23, 25, 26, 32):
            raise ValueError("rotating-opportunity relay roster changed")
        if self.ranks != (3, 6) or self.prior_strengths != (0.1, 1.0, 10.0):
            raise ValueError("rotating-opportunity estimator family changed")
        if self.selection_seeds != (9601, 9613, 9619, 9623, 9629, 9631):
            raise ValueError("rotating-opportunity selection seeds changed")
        if self.validation_seeds != (9203, 9209, 9221, 9227, 9239, 9241):
            raise ValueError("rotating-opportunity validation seeds changed")
        if (self.probes_per_test, self.task_packets_per_source, self.total_transmissions) != (
            32, 99, 3264
        ):
            raise ValueError("rotating-opportunity work changed")
        if (self.cases, self.min_improvement, self.min_seed_wins, self.min_identity_improvement) != (
            6, 0.05, 5, 0.10
        ):
            raise ValueError("rotating-opportunity gate changed")


def _month(value: object, label: str) -> tuple[str, int]:
    if not isinstance(value, dict) or len(value) != 1:
        raise ValueError(f"invalid rotating-opportunity {label}")
    key, count = next(iter(value.items()))
    return str(key), int(count)


def load_rotating_opportunity_config(path: str | Path) -> RotatingOpportunityConfig:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != (
        "autorole.flocklab_rotating_measurement_opportunity.v1"
    ):
        raise ValueError("invalid rotating-opportunity schema")
    source, model, probe, evaluation, boundary = (
        document.get("source"), document.get("model"), document.get("probe"),
        document.get("evaluation"), document.get("information_boundary"),
    )
    if not all(isinstance(row, dict) for row in (source, model, probe, evaluation, boundary)):
        raise ValueError("incomplete rotating-opportunity config")
    expected_model = {
        "schedule_family": "all_126_complementary_five_of_ten_partitions_with_two_start_phases",
        "estimator_family": ["held_last", "fixed_basis_recursive_projection"],
        "posterior": "jeffreys",
        "fixed_basis_fit": "centered_svd_on_2019_07_plus_2019_10_full_second_hop_matrices",
        "selection": "lowest_six_seed_mean_route_loss_on_2019_11_only",
    }
    if any(model.get(key) != value for key, value in expected_model.items()):
        raise ValueError("rotating-opportunity model semantics changed")
    expected_evaluation = {
        "whole_reference": "uniform_periodic_64_c2_from_retained_complete_arm",
        "require_positive_block_interval": True,
        "diagnostic_only": True,
    }
    if any(evaluation.get(key) != value for key, value in expected_evaluation.items()):
        raise ValueError("rotating-opportunity evaluation semantics changed")
    expected_boundary = {
        "selection_uses_only_2019_11": True,
        "validation_recipe_frozen_before_2019_12": True,
        "candidate_schedule_is_fixed_before_each_month": True,
        "candidate_uses_only_current_paid_subset_and_prior_candidate_state": True,
        "privileged_previous_full_information_is_diagnostic_only": True,
        "current_action_oracles_are_noncausal_diagnostic_only": True,
        "january_or_later_opened": False,
        "learner": "none",
        "hardware_used": False,
        "physical_energy_claim": False,
    }
    if any(boundary.get(key) != value for key, value in expected_boundary.items()):
        raise ValueError("rotating-opportunity information boundary changed")
    forbidden = {
        "validation_recipe_selection", "current_unprobed_link_in_candidate", "future_value",
        "january_or_later", "neural_model", "simulator", "Q7", "firmware", "hardware",
        "BLE", "physical_energy_claim", "deployment_claim",
    }
    diagnostics = {
        "frozen_pair_current_exact_phase_oracle",
        "all_252_size_five_current_exact_action_oracle",
        "previous_full_information_best_subset_schedule_with_exact_selected_values",
        "previous_full_information_best_subset_schedule_with_sampled_selected_values",
    }
    if set(boundary.get("forbidden", ())) != forbidden or set(
        evaluation.get("opportunity_diagnostics", ())
    ) != diagnostics:
        raise ValueError("rotating-opportunity diagnostic boundary changed")
    fit = source.get("offline_fit_months")
    if not isinstance(fit, dict):
        raise ValueError("missing rotating-opportunity fit months")
    config = RotatingOpportunityConfig(
        task_id=str(document.get("task_id")),
        base_config_path=str(document.get("base_config")),
        retained_reference_path=str(document.get("retained_reference")),
        output_json=str(document.get("output_json")),
        fit_months=tuple((str(key), int(value)) for key, value in fit.items()),
        selection_month=_month(source.get("selection_month"), "selection month"),
        validation_month=_month(source.get("diagnostic_validation_month"), "validation month"),
        relay_node_ids=tuple(int(value) for value in source.get("second_hop_relay_node_ids", ())),
        ranks=tuple(int(value) for value in model.get("fixed_basis_ranks", ())),
        prior_strengths=tuple(float(value) for value in model.get("recursive_prior_strengths", ())),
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


@dataclass(frozen=True, order=True)
class RotationVariant:
    kind: str
    rank: int
    prior_strength: float


def rotation_variants(config: RotatingOpportunityConfig) -> tuple[RotationVariant, ...]:
    return (RotationVariant("held_last", 0, 0.0),) + tuple(
        RotationVariant("fixed_basis_recursive_projection", rank, strength)
        for rank in config.ranks for strength in config.prior_strengths
    )


def complementary_partitions(width: int = 10) -> tuple[tuple[int, ...], ...]:
    if width != 10:
        raise ValueError("rotating-opportunity width changed")
    rows = []
    for subset in combinations(range(width), width // 2):
        complement = tuple(index for index in range(width) if index not in subset)
        if subset < complement:
            rows.append(subset)
    if len(rows) != 126:
        raise ValueError("invalid complementary partition roster")
    return tuple(rows)


def _observations(
    trace: FlockLabSkyTrace,
    relays: tuple[int, ...],
    subsets: tuple[tuple[int, ...], ...],
    seeds: tuple[int, ...],
    probes: int,
) -> dict[tuple[int, tuple[int, ...]], np.ndarray]:
    return {
        (seed, subset): _sample_observed(
            trace, relays, subset, seed=seed, total_probes=probes, posterior="jeffreys"
        )
        for seed in seeds for subset in subsets
    }


def _roll_rotation(
    trace: FlockLabSkyTrace,
    recipe: object,
    pools: Mapping[int, tuple[int, ...]],
    first: Mapping[tuple[int, int], float],
    relays: tuple[int, ...],
    mean: np.ndarray,
    basis: np.ndarray,
    subset: tuple[int, ...],
    phase: int,
    variant: RotationVariant,
    observed: Mapping[tuple[int, tuple[int, ...]], np.ndarray],
    seed: int,
    task_packets: int,
    *,
    wrong_identity: bool = False,
) -> tuple[float, ...]:
    complement = tuple(index for index in range(len(relays)) if index not in subset)
    choices = (subset, complement)
    held = mean.copy()
    state = np.zeros(variant.rank, dtype=float)
    predictions: list[np.ndarray] = []
    for step in range(len(trace.prr)):
        current = choices[(step + phase) % 2]
        values = observed[seed, current][step]
        if wrong_identity:
            values = np.roll(values, 1)
        if variant.kind == "held_last":
            held[list(current)] = values
            prediction = held.copy()
        elif variant.kind == "fixed_basis_recursive_projection":
            local = basis[np.asarray(current), : variant.rank]
            lhs = local.T @ local + variant.prior_strength * np.eye(variant.rank)
            rhs = local.T @ (values - mean[list(current)]) + variant.prior_strength * state
            state = np.linalg.solve(lhs, rhs)
            prediction = np.clip(mean + basis[:, : variant.rank] @ state, 0.0, 1.0)
            prediction[list(current)] = values
        else:
            raise ValueError("unknown rotating-opportunity variant")
        predictions.append(prediction)
    return _route_losses(
        trace, recipe, pools, first, relays, np.asarray(predictions),
        task_packets=task_packets,
    )


def _reference_losses(
    trace: FlockLabSkyTrace,
    recipe: object,
    first: Mapping[tuple[int, int], float],
    july_second: Mapping[int, float],
    base: PersistentProbeConfig,
    seeds: tuple[int, ...],
) -> np.ndarray:
    return np.mean(np.asarray([
        roll_persistent_probe(
            trace, recipe, first, july_second, base,
            cadence=2, seed=seed, allocation="uniform",
        ).losses
        for seed in seeds
    ]), axis=0)


def run_rotating_opportunity_audit(
    july: FlockLabSkyTrace,
    traces: Mapping[str, FlockLabSkyTrace],
    base: PersistentProbeConfig,
    config: RotatingOpportunityConfig,
) -> dict[str, object]:
    base.validate()
    config.validate()
    expected = {"2019-10": 130, "2019-11": 108, "2019-12": 100}
    if tuple(traces) != tuple(expected) or any(len(traces[key].prr) != count for key, count in expected.items()):
        raise ValueError("rotating-opportunity trace chronology changed")
    recipe, development = fit_frozen_recipe(july, CrossMonthConfig())
    pools, first, july_second = _recipe_inputs(july, recipe, base)
    relays = tuple(sorted({relay for pool in pools.values() for relay in pool}))
    if tuple(july.node_ids[relay] for relay in relays) != config.relay_node_ids:
        raise ValueError("rotating-opportunity runtime relay identity changed")
    fit_values = np.concatenate((
        _second_hops(july, relays, recipe.sink),
        _second_hops(traces["2019-10"], relays, recipe.sink),
    ))
    mean = fit_values.mean(axis=0)
    _, singular, right = np.linalg.svd(fit_values - mean, full_matrices=False)
    basis = right.T
    partitions = complementary_partitions()
    all_subsets = tuple(combinations(range(len(relays)), 5))
    variants = rotation_variants(config)
    selection_trace = traces[config.selection_month[0]]
    selection_observed = _observations(
        selection_trace, relays, all_subsets, config.selection_seeds, config.probes_per_test
    )
    selection_rows: list[tuple[float, tuple[int, ...], int, RotationVariant, tuple[float, ...]]] = []
    for subset in partitions:
        for phase in (0, 1):
            for variant in variants:
                losses = tuple(_mean_loss(_roll_rotation(
                    selection_trace, recipe, pools, first, relays, mean, basis,
                    subset, phase, variant, selection_observed, seed,
                    config.task_packets_per_source,
                )) for seed in config.selection_seeds)
                selection_rows.append((float(np.mean(losses)), subset, phase, variant, losses))
    selection_loss, selected_subset, selected_phase, selected_variant, selection_seed_losses = min(
        selection_rows, key=lambda row: (row[0], row[1], row[2], row[3])
    )
    validation_trace = traces[config.validation_month[0]]
    validation_observed = _observations(
        validation_trace, relays, all_subsets, config.validation_seeds, config.probes_per_test
    )
    candidate_rows = tuple(_roll_rotation(
        validation_trace, recipe, pools, first, relays, mean, basis,
        selected_subset, selected_phase, selected_variant, validation_observed, seed,
        config.task_packets_per_source,
    ) for seed in config.validation_seeds)
    wrong_rows = tuple(_roll_rotation(
        validation_trace, recipe, pools, first, relays, mean, basis,
        selected_subset, selected_phase, selected_variant, validation_observed, seed,
        config.task_packets_per_source, wrong_identity=True,
    ) for seed in config.validation_seeds)
    candidate = np.mean(np.asarray(candidate_rows), axis=0)
    wrong = np.mean(np.asarray(wrong_rows), axis=0)
    reference = _reference_losses(
        validation_trace, recipe, first, july_second, base, config.validation_seeds
    )
    candidate_gain = _improvement(float(reference.mean()), float(candidate.mean()))
    wrong_gain = _improvement(float(wrong.mean()), float(candidate.mean()))
    interval = _block_interval(reference, candidate, _case_slices(100, config.cases))
    seed_wins = sum(_mean_loss(row) < float(reference.mean()) for row in candidate_rows)

    exact_values = _second_hops(validation_trace, relays, recipe.sink)
    exact_models = {subset: _fit_ridge(fit_values, subset, 0.001) for subset in all_subsets}
    exact_losses = {
        subset: np.asarray(_route_losses(
            validation_trace, recipe, pools, first, relays,
            _predict(model, exact_values[:, subset]), task_packets=config.task_packets_per_source,
        ))
        for subset, model in exact_models.items()
    }
    complement = tuple(index for index in range(len(relays)) if index not in selected_subset)
    pair_oracle = np.minimum(exact_losses[selected_subset], exact_losses[complement])
    current_oracle = np.min(np.stack(tuple(exact_losses.values())), axis=0)
    previous_schedule = [selected_subset]
    subset_rows = tuple(exact_losses)
    for step in range(1, len(validation_trace.prr)):
        previous_schedule.append(min(subset_rows, key=lambda subset: (exact_losses[subset][step - 1], subset)))
    previous_exact = np.asarray([
        exact_losses[subset][step] for step, subset in enumerate(previous_schedule)
    ])
    previous_sampled_rows = []
    previous_wrong_rows = []
    for seed in config.validation_seeds:
        predictions = []
        wrong_predictions = []
        for step, subset in enumerate(previous_schedule):
            values = validation_observed[seed, subset][step]
            predictions.append(_predict(exact_models[subset], values[None, :])[0])
            wrong_predictions.append(_predict(exact_models[subset], np.roll(values, 1)[None, :])[0])
        previous_sampled_rows.append(_route_losses(
            validation_trace, recipe, pools, first, relays, np.asarray(predictions),
            task_packets=config.task_packets_per_source,
        ))
        previous_wrong_rows.append(_route_losses(
            validation_trace, recipe, pools, first, relays, np.asarray(wrong_predictions),
            task_packets=config.task_packets_per_source,
        ))
    previous_sampled = np.mean(np.asarray(previous_sampled_rows), axis=0)
    previous_wrong = np.mean(np.asarray(previous_wrong_rows), axis=0)
    work = _work_row(
        len(recipe.sources), config.probes_per_test, config.task_packets_per_source, base
    )
    checks = {
        "minimum_improvement": candidate_gain >= config.min_improvement,
        "minimum_seed_wins": seed_wins >= config.min_seed_wins,
        "positive_block_interval": interval[0] > 0,
        "wrong_identity_improvement": wrong_gain >= config.min_identity_improvement,
        "exact_per_test_work": work["total_modeled_link_transmissions"] == config.total_transmissions,
    }
    previous_exact_gain = _improvement(float(reference.mean()), float(previous_exact.mean()))
    close_mechanism = not all(checks.values()) and previous_exact_gain < config.min_improvement
    explained = np.cumsum(singular * singular) / np.sum(singular * singular)
    return {
        "schema": "autorole.flocklab_rotating_measurement_opportunity_result.v1",
        "task_id": config.task_id,
        "decision": (
            "CLOSE_ROTATING_SPARSE_RECONSTRUCTION"
            if close_mechanism else "RETAIN_ROTATING_MEASUREMENT_SUCCESSOR"
        ),
        "selection": {
            "schedule_estimator_candidates": len(partitions) * 2 * len(variants),
            "sampled_recipe_evaluations": len(selection_rows) * len(config.selection_seeds),
            "selected_partition_node_ids": [
                [july.node_ids[relays[index]] for index in selected_subset],
                [july.node_ids[relays[index]] for index in complement],
            ],
            "selected_start_phase": selected_phase,
            "selected_estimator": selected_variant.kind,
            "selected_rank": selected_variant.rank,
            "selected_prior_strength": selected_variant.prior_strength,
            "selection_loss": selection_loss,
            "selection_seed_losses": list(selection_seed_losses),
        },
        "validation": {
            "month": config.validation_month[0],
            "candidate_loss": float(candidate.mean()),
            "whole_reference_name": "uniform_periodic_64_c2",
            "whole_reference_loss": float(reference.mean()),
            "whole_reference_improvement": candidate_gain,
            "block_95_interval": list(interval),
            "seed_wins": seed_wins,
            "seed_losses": [_mean_loss(row) for row in candidate_rows],
            "wrong_identity_loss": float(wrong.mean()),
            "wrong_identity_improvement": wrong_gain,
            "checks": checks,
        },
        "opportunity_decomposition": {
            "frozen_pair_current_exact_phase_oracle_loss": float(pair_oracle.mean()),
            "frozen_pair_current_exact_phase_oracle_gain": _improvement(
                float(reference.mean()), float(pair_oracle.mean())
            ),
            "all_size_five_current_exact_action_oracle_loss": float(current_oracle.mean()),
            "all_size_five_current_exact_action_oracle_gain": _improvement(
                float(reference.mean()), float(current_oracle.mean())
            ),
            "previous_full_information_exact_selected_loss": float(previous_exact.mean()),
            "previous_full_information_exact_selected_gain": previous_exact_gain,
            "previous_full_information_sampled_selected_loss": float(previous_sampled.mean()),
            "previous_full_information_sampled_selected_gain": _improvement(
                float(reference.mean()), float(previous_sampled.mean())
            ),
            "previous_full_information_sampled_wrong_identity_separation": _improvement(
                float(previous_wrong.mean()), float(previous_sampled.mean())
            ),
            "previous_full_information_schedule_change_rate": sum(
                left != right for left, right in zip(previous_schedule, previous_schedule[1:])
            ) / (len(previous_schedule) - 1),
            "previous_full_information_unique_subsets": len(set(previous_schedule)),
            "offline_fit_variance_explained_first_three": float(explained[2]),
            "offline_fit_variance_explained_first_six": float(explained[5]),
        },
        "work": work,
        "development_recipe": development,
        "information_boundary": {
            "chronological_fit_selection_validation_split": True,
            "candidate_current_unprobed_link_used": False,
            "candidate_future_value_used": False,
            "candidate_schedule_fixed_before_validation": True,
            "previous_full_information_diagnostic_only": True,
            "current_action_oracles_noncausal": True,
            "total_link_transmissions_matched_each_test": True,
            "january_or_later_opened": False,
            "learner_used": False,
            "hardware_used": False,
            "physical_energy_claim": False,
            "diagnostic_only": True,
        },
    }


__all__ = [
    "RotatingOpportunityConfig", "RotationVariant", "complementary_partitions",
    "load_rotating_opportunity_config", "rotation_variants", "run_rotating_opportunity_audit",
]
