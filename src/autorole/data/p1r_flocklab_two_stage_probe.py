"""Two-stage same-step Bernoulli probe allocation on consumed FlockLab traces."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Mapping

import numpy as np
import yaml

from autorole.data.flocklab_sky_trace import FlockLabSkyTrace
from autorole.data.p1r_flocklab_compressed_probe import _mean_loss, _second_hops
from autorole.data.p1r_flocklab_cross_month import (
    CrossMonthConfig,
    _block_interval,
    _case_slices,
    _improvement,
    fit_frozen_recipe,
)
from autorole.data.p1r_flocklab_paid_probe import _probe_uniforms
from autorole.data.p1r_flocklab_persistent_probe import (
    PersistentProbeConfig,
    _recipe_inputs,
    _work_row,
)
from autorole.data.p1r_flocklab_rotating_opportunity import _reference_losses


@dataclass(frozen=True)
class TwoStageProbeConfig:
    task_id: str
    base_config_path: str
    retained_opportunity_path: str
    output_json: str
    prior_months: tuple[tuple[str, int], ...]
    selection_month: tuple[str, int]
    validation_month: tuple[str, int]
    relay_node_ids: tuple[int, ...]
    stage_one_counts: tuple[int, ...]
    prior_weights: tuple[float, ...]
    score_modes: tuple[str, ...]
    stage_two_focus_widths: tuple[int, ...]
    stage_three_focus_width: int
    selection_seeds: tuple[int, ...]
    validation_seeds: tuple[int, ...]
    total_probes: int
    task_packets_per_source: int
    total_transmissions: int
    cases: int
    min_improvement: float
    min_seed_wins: int
    min_identity_improvement: float

    def validate(self) -> None:
        if self.task_id != "flocklab_two_stage_current_probe_consumed_v1":
            raise ValueError("two-stage probe task identity changed")
        if self.base_config_path != "configs/tasks/flocklab_persistent_periodic_probe_consumed.yaml":
            raise ValueError("two-stage probe base config changed")
        if self.retained_opportunity_path != (
            "outputs/p1r_flocklab/flocklab_rotating_measurement_opportunity_audit_v1.json"
        ):
            raise ValueError("two-stage probe retained opportunity changed")
        if self.prior_months != (("2019-07", 223), ("2019-10", 130)):
            raise ValueError("two-stage probe prior chronology changed")
        if self.selection_month != ("2019-11", 108) or self.validation_month != (
            "2019-12", 100
        ):
            raise ValueError("two-stage probe decision boundary changed")
        if self.relay_node_ids != (1, 2, 3, 11, 15, 20, 23, 25, 26, 32):
            raise ValueError("two-stage probe relay roster changed")
        if self.stage_one_counts != (2, 3) or self.prior_weights != (0.0, 2.0):
            raise ValueError("two-stage probe count/prior family changed")
        if self.score_modes != ("variance_incidence", "selected_incidence", "route_ambiguity"):
            raise ValueError("two-stage probe analytic score family changed")
        if self.stage_two_focus_widths != (2, 3, 4) or self.stage_three_focus_width != 2:
            raise ValueError("two-stage probe focus family changed")
        if self.selection_seeds != (9601, 9613, 9619, 9623, 9629, 9631):
            raise ValueError("two-stage probe selection seeds changed")
        if self.validation_seeds != (9203, 9209, 9221, 9227, 9239, 9241):
            raise ValueError("two-stage probe validation seeds changed")
        if (self.total_probes, self.task_packets_per_source, self.total_transmissions) != (
            32, 99, 3264
        ):
            raise ValueError("two-stage probe work changed")
        if (self.cases, self.min_improvement, self.min_seed_wins, self.min_identity_improvement) != (
            6, 0.05, 5, 0.10
        ):
            raise ValueError("two-stage probe gate changed")


def _month(value: object, label: str) -> tuple[str, int]:
    if not isinstance(value, dict) or len(value) != 1:
        raise ValueError(f"invalid two-stage probe {label}")
    key, count = next(iter(value.items()))
    return str(key), int(count)


def load_two_stage_probe_config(path: str | Path) -> TwoStageProbeConfig:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != (
        "autorole.flocklab_two_stage_current_probe.v1"
    ):
        raise ValueError("invalid two-stage probe schema")
    source, probe, evaluation, boundary = (
        document.get("source"), document.get("probe"), document.get("evaluation"),
        document.get("information_boundary"),
    )
    if not all(isinstance(row, dict) for row in (source, probe, evaluation, boundary)):
        raise ValueError("incomplete two-stage probe config")
    expected_probe = {
        "stage_two_allocation": "batch_after_all_stage_one_outcomes_before_route",
        "posterior": "jeffreys_with_optional_held_pseudocount",
        "focus_width_when_stage_one_is_three": 2,
        "validation_initial_prior": "mean_full_second_hop_from_2019_07_plus_2019_10_plus_2019_11_after_recipe_selection",
    }
    expected_evaluation = {
        "whole_reference": "strongest_complete_arm_including_uniform_periodic_c2",
        "uniform_current_32_control": "quotient_remainder_across_all_ten_relays",
        "require_positive_block_interval": True,
        "require_exact_per_test_work": True,
        "diagnostic_only": True,
    }
    expected_boundary = {
        "selection_uses_only_2019_11": True,
        "validation_recipe_frozen_before_2019_12": True,
        "stage_two_sees_only_stage_one_paid_outcomes": True,
        "route_sees_only_final_paid_posteriors_and_public_first_hop_means": True,
        "validation_current_unprobed_link_visible": False,
        "validation_task_outcome_visible_before_route": False,
        "january_or_later_opened": False,
        "learner": "none",
        "hardware_used": False,
        "physical_energy_claim": False,
    }
    if any(probe.get(key) != value for key, value in expected_probe.items()):
        raise ValueError("two-stage probe timing semantics changed")
    if any(evaluation.get(key) != value for key, value in expected_evaluation.items()):
        raise ValueError("two-stage probe evaluation semantics changed")
    if any(boundary.get(key) != value for key, value in expected_boundary.items()):
        raise ValueError("two-stage probe information boundary changed")
    forbidden = {
        "validation_recipe_selection", "current_unprobed_link", "current_task_outcome",
        "future_value", "january_or_later", "neural_model", "simulator", "Q7", "firmware",
        "hardware", "BLE", "physical_energy_claim", "deployment_claim",
    }
    if set(boundary.get("forbidden", ())) != forbidden:
        raise ValueError("two-stage probe forbidden roster changed")
    prior = source.get("offline_prior_months")
    if not isinstance(prior, dict):
        raise ValueError("missing two-stage probe prior months")
    config = TwoStageProbeConfig(
        task_id=str(document.get("task_id")),
        base_config_path=str(document.get("base_config")),
        retained_opportunity_path=str(document.get("retained_opportunity_result")),
        output_json=str(document.get("output_json")),
        prior_months=tuple((str(key), int(value)) for key, value in prior.items()),
        selection_month=_month(source.get("selection_month"), "selection month"),
        validation_month=_month(source.get("diagnostic_validation_month"), "validation month"),
        relay_node_ids=tuple(int(value) for value in source.get("second_hop_relay_node_ids", ())),
        stage_one_counts=tuple(int(value) for value in probe.get("stage_one_packets_per_relay_candidates", ())),
        prior_weights=tuple(float(value) for value in probe.get("held_prior_weight_candidates", ())),
        score_modes=tuple(str(value) for value in probe.get("analytic_score_candidates", ())),
        stage_two_focus_widths=tuple(int(value) for value in probe.get("focus_width_candidates_when_stage_one_is_two", ())),
        stage_three_focus_width=int(probe.get("focus_width_when_stage_one_is_three", -1)),
        selection_seeds=tuple(int(value) for value in probe.get("selection_probe_seeds", ())),
        validation_seeds=tuple(int(value) for value in probe.get("validation_probe_seeds", ())),
        total_probes=int(probe.get("total_probe_packets_per_test", -1)),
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
class ProbeRecipe:
    stage_one_count: int
    score_mode: str
    focus_width: int
    prior_weight: float


def probe_recipes(config: TwoStageProbeConfig) -> tuple[ProbeRecipe, ...]:
    rows = []
    for stage_one in config.stage_one_counts:
        widths = config.stage_two_focus_widths if stage_one == 2 else (config.stage_three_focus_width,)
        for mode in config.score_modes:
            for width in widths:
                for prior in config.prior_weights:
                    rows.append(ProbeRecipe(stage_one, mode, width, prior))
    result = tuple(rows)
    if len(result) != 24 or len(set(result)) != 24:
        raise ValueError("invalid two-stage probe recipe roster")
    return result


def _posterior(successes: int, count: int, held: float, prior_weight: float) -> tuple[float, float]:
    alpha = 0.5 + prior_weight * held + successes
    beta = 0.5 + prior_weight * (1.0 - held) + count - successes
    mean = alpha / (alpha + beta)
    variance = alpha * beta / ((alpha + beta) ** 2 * (alpha + beta + 1.0))
    return mean, variance


def _allocation_scores(
    mode: str,
    means: np.ndarray,
    variances: np.ndarray,
    recipe: object,
    pools: Mapping[int, tuple[int, ...]],
    first: Mapping[tuple[int, int], float],
    relays: tuple[int, ...],
    incidence: Mapping[int, int],
) -> np.ndarray:
    positions = {relay: index for index, relay in enumerate(relays)}
    scores = np.zeros(len(relays), dtype=float)
    if mode == "variance_incidence":
        return np.asarray([
            variances[index] * incidence[relay] for index, relay in enumerate(relays)
        ])
    if mode == "selected_incidence":
        for source in recipe.sources:
            selected = min(
                pools[source],
                key=lambda relay: (-first[source, relay] * means[positions[relay]], relay),
            )
            scores[positions[selected]] += 1.0
        return scores + variances * 1e-3
    if mode != "route_ambiguity":
        raise ValueError("unknown two-stage probe score")
    for source in recipe.sources:
        ranked = sorted(
            pools[source],
            key=lambda relay: (-first[source, relay] * means[positions[relay]], relay),
        )
        top = ranked[0]
        for other in ranked[1:]:
            top_position, other_position = positions[top], positions[other]
            top_mean = first[source, top] * means[top_position]
            other_mean = first[source, other] * means[other_position]
            scale = math.sqrt(
                first[source, top] ** 2 * variances[top_position]
                + first[source, other] ** 2 * variances[other_position]
                + 1e-12
            )
            ambiguity = 0.5 * math.erfc(
                abs(top_mean - other_mean) / (math.sqrt(2.0) * scale)
            ) * scale
            scores[top_position] += ambiguity
            scores[other_position] += ambiguity
    return scores


def _extra_allocation(scores: np.ndarray, focus_width: int, remaining: int) -> np.ndarray:
    if remaining <= 0 or focus_width <= 0:
        raise ValueError("invalid two-stage remaining allocation")
    selected = sorted(range(len(scores)), key=lambda index: (-scores[index], index))[:focus_width]
    extra = np.zeros(len(scores), dtype=int)
    for packet in range(remaining):
        extra[selected[packet % len(selected)]] += 1
    if int(extra.sum()) != remaining:
        raise ValueError("two-stage probe allocation does not close")
    return extra


@dataclass(frozen=True)
class TwoStageRollout:
    losses: tuple[float, ...]
    route_agreement: float
    extra_probe_counts: tuple[int, ...]


def _roll_two_stage(
    trace: FlockLabSkyTrace,
    recipe: object,
    pools: Mapping[int, tuple[int, ...]],
    first: Mapping[tuple[int, int], float],
    relays: tuple[int, ...],
    incidence: Mapping[int, int],
    candidate: ProbeRecipe,
    seed: int,
    initial_prior: np.ndarray,
    task_packets: int,
    *,
    wrong_identity: bool = False,
) -> TwoStageRollout:
    positions = {relay: index for index, relay in enumerate(relays)}
    held = np.roll(initial_prior, 1) if wrong_identity else initial_prior.copy()
    losses: list[float] = []
    agreement = 0
    total_routes = 0
    allocation = np.zeros(len(relays), dtype=int)
    for matrix, test_id in zip(trace.prr, trace.test_ids):
        true_values = np.asarray([matrix[relay, recipe.sink] for relay in relays], dtype=float)
        observed_values = np.roll(true_values, 1) if wrong_identity else true_values
        draws = {
            index: _probe_uniforms(
                seed, str(trace.audit.get("month")), test_id, trace.node_ids[relay], 32
            )
            for index, relay in enumerate(relays)
        }
        successes = np.asarray([
            np.sum(draws[index][: candidate.stage_one_count] < observed_values[index])
            for index in range(len(relays))
        ], dtype=int)
        means = np.empty(len(relays), dtype=float)
        variances = np.empty(len(relays), dtype=float)
        for index in range(len(relays)):
            means[index], variances[index] = _posterior(
                int(successes[index]), candidate.stage_one_count,
                float(held[index]), candidate.prior_weight,
            )
        scores = _allocation_scores(
            candidate.score_mode, means, variances, recipe, pools, first, relays, incidence
        )
        remaining = 32 - candidate.stage_one_count * len(relays)
        extra = _extra_allocation(scores, candidate.focus_width, remaining)
        allocation += extra
        final = np.empty(len(relays), dtype=float)
        for index in range(len(relays)):
            count = candidate.stage_one_count + int(extra[index])
            successes[index] += int(np.sum(
                draws[index][candidate.stage_one_count:count] < observed_values[index]
            ))
            final[index], _ = _posterior(
                int(successes[index]), count, float(held[index]), candidate.prior_weight
            )
        held = final
        selected = tuple(min(
            pools[source],
            key=lambda relay: (-first[source, relay] * final[positions[relay]], relay),
        ) for source in recipe.sources)
        oracle = tuple(min(
            pools[source],
            key=lambda relay: (-first[source, relay] * true_values[positions[relay]], relay),
        ) for source in recipe.sources)
        agreement += sum(left == right for left, right in zip(selected, oracle))
        total_routes += len(selected)
        success = task_packets * sum(
            float(matrix[source, relay] * matrix[relay, recipe.sink])
            for source, relay in zip(recipe.sources, selected)
        )
        loss = 1.0 - success / (100 * len(recipe.sources))
        if not math.isfinite(loss) or not 0 <= loss <= 1:
            raise ValueError("invalid two-stage probe loss")
        losses.append(loss)
    return TwoStageRollout(tuple(losses), agreement / total_routes, tuple(int(x) for x in allocation))


def _roll_uniform_current(
    trace: FlockLabSkyTrace,
    recipe: object,
    pools: Mapping[int, tuple[int, ...]],
    first: Mapping[tuple[int, int], float],
    relays: tuple[int, ...],
    seed: int,
    task_packets: int,
) -> tuple[float, ...]:
    positions = {relay: index for index, relay in enumerate(relays)}
    counts = tuple(4 if index < 2 else 3 for index in range(len(relays)))
    losses = []
    for matrix, test_id in zip(trace.prr, trace.test_ids):
        means = []
        for index, (relay, count) in enumerate(zip(relays, counts)):
            draws = _probe_uniforms(
                seed, str(trace.audit.get("month")), test_id, trace.node_ids[relay], count
            )
            successes = int(np.sum(draws < float(matrix[relay, recipe.sink])))
            means.append(_posterior(successes, count, 0.5, 0.0)[0])
        selected = tuple(min(
            pools[source],
            key=lambda relay: (-first[source, relay] * means[positions[relay]], relay),
        ) for source in recipe.sources)
        success = task_packets * sum(
            float(matrix[source, relay] * matrix[relay, recipe.sink])
            for source, relay in zip(recipe.sources, selected)
        )
        losses.append(1.0 - success / (100 * len(recipe.sources)))
    return tuple(losses)


def run_two_stage_probe_pilot(
    july: FlockLabSkyTrace,
    traces: Mapping[str, FlockLabSkyTrace],
    base: PersistentProbeConfig,
    config: TwoStageProbeConfig,
) -> dict[str, object]:
    base.validate()
    config.validate()
    expected = {"2019-10": 130, "2019-11": 108, "2019-12": 100}
    if tuple(traces) != tuple(expected) or any(len(traces[key].prr) != count for key, count in expected.items()):
        raise ValueError("two-stage probe trace chronology changed")
    recipe, development = fit_frozen_recipe(july, CrossMonthConfig())
    pools, first, july_second = _recipe_inputs(july, recipe, base)
    relays = tuple(sorted({relay for pool in pools.values() for relay in pool}))
    if tuple(july.node_ids[relay] for relay in relays) != config.relay_node_ids:
        raise ValueError("two-stage probe runtime relay identity changed")
    incidence = Counter(relay for pool in pools.values() for relay in pool)
    fit_prior = np.concatenate((
        _second_hops(july, relays, recipe.sink),
        _second_hops(traces["2019-10"], relays, recipe.sink),
    )).mean(axis=0)
    selection_trace = traces[config.selection_month[0]]
    rows = []
    for candidate in probe_recipes(config):
        rollouts = tuple(_roll_two_stage(
            selection_trace, recipe, pools, first, relays, incidence, candidate, seed,
            fit_prior, config.task_packets_per_source,
        ) for seed in config.selection_seeds)
        losses = tuple(_mean_loss(row.losses) for row in rollouts)
        rows.append((float(np.mean(losses)), candidate, losses))
    selection_loss, selected, selection_seed_losses = min(
        rows, key=lambda row: (row[0], row[1])
    )
    validation_trace = traces[config.validation_month[0]]
    validation_prior = np.concatenate((
        _second_hops(july, relays, recipe.sink),
        _second_hops(traces["2019-10"], relays, recipe.sink),
        _second_hops(selection_trace, relays, recipe.sink),
    )).mean(axis=0)
    candidate_rows = tuple(_roll_two_stage(
        validation_trace, recipe, pools, first, relays, incidence, selected, seed,
        validation_prior, config.task_packets_per_source,
    ) for seed in config.validation_seeds)
    wrong_rows = tuple(_roll_two_stage(
        validation_trace, recipe, pools, first, relays, incidence, selected, seed,
        validation_prior, config.task_packets_per_source, wrong_identity=True,
    ) for seed in config.validation_seeds)
    uniform_rows = tuple(_roll_uniform_current(
        validation_trace, recipe, pools, first, relays, seed,
        config.task_packets_per_source,
    ) for seed in config.validation_seeds)
    candidate = np.mean(np.asarray([row.losses for row in candidate_rows]), axis=0)
    wrong = np.mean(np.asarray([row.losses for row in wrong_rows]), axis=0)
    uniform = np.mean(np.asarray(uniform_rows), axis=0)
    reference = _reference_losses(
        validation_trace, recipe, first, july_second, base, config.validation_seeds
    )
    gain = _improvement(float(reference.mean()), float(candidate.mean()))
    wrong_gain = _improvement(float(wrong.mean()), float(candidate.mean()))
    interval = _block_interval(reference, candidate, _case_slices(100, config.cases))
    seed_wins = sum(_mean_loss(row.losses) < float(reference.mean()) for row in candidate_rows)
    work = _work_row(
        len(recipe.sources), config.total_probes, config.task_packets_per_source, base
    )
    checks = {
        "minimum_improvement": gain >= config.min_improvement,
        "minimum_seed_wins": seed_wins >= config.min_seed_wins,
        "positive_block_interval": interval[0] > 0,
        "wrong_identity_improvement": wrong_gain >= config.min_identity_improvement,
        "exact_per_test_work": work["total_modeled_link_transmissions"] == config.total_transmissions,
    }
    allocation = np.sum(np.asarray([row.extra_probe_counts for row in candidate_rows]), axis=0)
    return {
        "schema": "autorole.flocklab_two_stage_current_probe_result.v1",
        "task_id": config.task_id,
        "decision": (
            "PROMOTE_TWO_STAGE_CURRENT_PROBE" if all(checks.values())
            else "REJECT_TWO_STAGE_CURRENT_PROBE"
        ),
        "selection": {
            "recipe_candidates": len(probe_recipes(config)),
            "sampled_recipe_evaluations": len(rows) * len(config.selection_seeds),
            "selected_stage_one_packets_per_relay": selected.stage_one_count,
            "selected_score_mode": selected.score_mode,
            "selected_focus_width": selected.focus_width,
            "selected_held_prior_weight": selected.prior_weight,
            "selection_loss": selection_loss,
            "selection_seed_losses": list(selection_seed_losses),
        },
        "validation": {
            "month": config.validation_month[0],
            "candidate_loss": float(candidate.mean()),
            "whole_reference_name": "uniform_periodic_64_c2",
            "whole_reference_loss": float(reference.mean()),
            "whole_reference_improvement": gain,
            "uniform_current_32_loss": float(uniform.mean()),
            "improvement_over_uniform_current_32": _improvement(
                float(uniform.mean()), float(candidate.mean())
            ),
            "block_95_interval": list(interval),
            "seed_wins": seed_wins,
            "seed_losses": [_mean_loss(row.losses) for row in candidate_rows],
            "wrong_identity_loss": float(wrong.mean()),
            "wrong_identity_improvement": wrong_gain,
            "mean_route_agreement_with_exact_current_second_hop_oracle": float(np.mean([
                row.route_agreement for row in candidate_rows
            ])),
            "extra_probe_counts_by_relay_node_id": {
                str(july.node_ids[relay]): int(allocation[index])
                for index, relay in enumerate(relays)
            },
            "checks": checks,
        },
        "work": work,
        "development_recipe": development,
        "information_boundary": {
            "chronological_fit_selection_validation_split": True,
            "stage_two_used_only_stage_one_paid_outcomes": True,
            "candidate_current_unprobed_link_used": False,
            "candidate_current_task_outcome_used": False,
            "validation_outcomes_selected_recipe": False,
            "total_link_transmissions_matched_each_test": True,
            "january_or_later_opened": False,
            "learner_used": False,
            "hardware_used": False,
            "physical_energy_claim": False,
            "diagnostic_only": True,
        },
    }


__all__ = [
    "ProbeRecipe", "TwoStageProbeConfig", "load_two_stage_probe_config",
    "probe_recipes", "run_two_stage_probe_pilot",
]
