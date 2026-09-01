"""One no-retune December confirmation for selected-feedback KL-UCB+."""

from __future__ import annotations

from dataclasses import asdict
import math

import numpy as np

from autorole.data.flocklab_fresh_source import FreshFlockLabConfig
from autorole.data.flocklab_sky_trace import FlockLabSkyTrace
from autorole.data.p1r_flocklab_cross_month import (
    CrossMonthConfig,
    fit_frozen_recipe,
    run_cross_month_evaluation,
)
from autorole.data.p1r_flocklab_online_feedback import (
    _block_interval,
    _case_slices,
    _hindsight_static,
    _improvement,
    roll_reset_kl_ucb,
)


def _base_config() -> CrossMonthConfig:
    return CrossMonthConfig(
        evaluation_month="2019-12",
        evaluation_tests=100,
        evaluation_cases=6,
        min_reference_improvement=0.15,
        min_positive_cases=4,
        enforce_snapshot_win_gate=False,
    )


def _work_from_old(old: dict[str, object]) -> dict[str, int]:
    static = old["static"]
    if not isinstance(static, dict) or not isinstance(static.get("modeled_work"), dict):
        raise ValueError("missing frozen static modeled work")
    work = {str(key): int(value) for key, value in static["modeled_work"].items()}
    if any(value < 0 for value in work.values()):
        raise ValueError("invalid frozen modeled work")
    return work


def run_fresh_flocklab_confirmation(
    july: FlockLabSkyTrace,
    december: FlockLabSkyTrace,
    config: FreshFlockLabConfig,
) -> dict[str, object]:
    config.validate()
    if (
        july.node_ids != config.required_node_ids
        or december.node_ids != config.required_node_ids
        or len(july.prr) != 223
        or len(december.prr) != 100
        or july.audit.get("month") not in {None, "2019-07"}
        or december.audit.get("month") not in {None, "2019-12"}
    ):
        raise ValueError("fresh FlockLab roster, month, or denominator changed")
    base = _base_config()
    old_result = run_cross_month_evaluation(july, december, base)
    old = old_result.evaluation
    recipe, development = fit_frozen_recipe(july, base)
    pools = dict(recipe.candidate_pools)
    candidate = roll_reset_kl_ucb(
        december.prr,
        recipe.sources,
        recipe.sink,
        pools,
        index_variant="log_t_over_n",
    )
    identity_shuffle = roll_reset_kl_ucb(
        december.prr,
        recipe.sources,
        recipe.sink,
        pools,
        index_variant="log_t_over_n",
        shuffle_update_identity=True,
    )
    standard = roll_reset_kl_ucb(
        december.prr,
        recipe.sources,
        recipe.sink,
        pools,
        index_variant="log_t",
    )
    static_losses = np.asarray(old["static"]["losses_by_test"], dtype=float)
    old_names = ("static", "round_robin", "local_feedback")
    existing_name = min(
        old_names,
        key=lambda name: (float(old[name]["mean_loss"]), name),
    )
    existing_losses = np.asarray(old[existing_name]["losses_by_test"], dtype=float)
    candidate_losses = np.asarray(candidate.losses, dtype=float)
    cases = _case_slices(len(december.prr), config.cases)
    static_interval = _block_interval(static_losses, candidate_losses, cases)
    existing_interval = _block_interval(existing_losses, candidate_losses, cases)
    case_rows = [
        {
            "case": case,
            "start": start,
            "stop": stop,
            "tests": stop - start,
            "static_loss": float(static_losses[start:stop].mean()),
            "candidate_loss": float(candidate_losses[start:stop].mean()),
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
    ]
    static_loss = float(static_losses.mean())
    existing_loss = float(existing_losses.mean())
    static_gain = _improvement(static_loss, candidate.mean_loss)
    existing_gain = _improvement(existing_loss, candidate.mean_loss)
    identity_gain = _improvement(identity_shuffle.mean_loss, candidate.mean_loss)
    standard_gain = _improvement(standard.mean_loss, candidate.mean_loss)
    static_relays = np.asarray(old["static"]["relay_node_ids_by_test"], dtype=int)
    candidate_relays = np.asarray(
        [[december.node_ids[relay] for relay in row] for row in candidate.relays],
        dtype=int,
    )
    schedule_change = float(np.mean(candidate_relays != static_relays))
    action_change = float(np.mean(candidate_relays[1:] != candidate_relays[:-1]))
    work = _work_from_old(old)
    eligible_names = (
        "static",
        "round_robin",
        "local_feedback",
        "reset_kl_ucb_c0",
        "reset_kl_ucb_plus",
        "reset_kl_ucb_plus_identity_shuffle",
    )
    work_by_arm = {name: dict(work) for name in eligible_names}
    equal_work = len({tuple(sorted(row.items())) for row in work_by_arm.values()}) == 1
    checks = {
        "static_improvement": static_gain >= config.min_static_improvement,
        "static_block_interval": (
            static_interval[0] > 0
            if config.require_block_interval_low_above_zero
            else True
        ),
        "positive_cases": sum(row["static_improvement"] > 0 for row in case_rows)
        >= config.min_positive_cases,
        "existing_feedback_improvement": existing_gain
        >= config.min_existing_feedback_improvement,
        "identity_shuffle_improvement": identity_gain
        >= config.min_identity_shuffle_improvement,
        "schedule_change": schedule_change >= config.min_schedule_change,
        "equal_modeled_work": equal_work if config.require_equal_modeled_work else True,
    }
    passed = all(checks.values())
    hindsight = _hindsight_static(december, recipe, pools)
    return {
        "schema": "autorole.flocklab_kl_ucb_plus_december_confirmation_result.v1",
        "task_id": config.task_id,
        "decision": (
            "CONFIRM_KL_UCB_PLUS_CROSS_MONTH"
            if passed
            else "REJECT_KL_UCB_PLUS_CROSS_MONTH"
        ),
        "confirmation_evidence": True,
        "fresh_month": "2019-12",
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
        "gate": {
            "pass": passed,
            "checks": checks,
            "thresholds": {
                "min_static_improvement": config.min_static_improvement,
                "min_existing_feedback_improvement": config.min_existing_feedback_improvement,
                "min_positive_cases": config.min_positive_cases,
                "min_identity_shuffle_improvement": config.min_identity_shuffle_improvement,
                "min_schedule_change": config.min_schedule_change,
                "require_block_interval_low_above_zero": config.require_block_interval_low_above_zero,
                "require_equal_modeled_work": config.require_equal_modeled_work,
            },
            "metrics": {
                "candidate_loss": candidate.mean_loss,
                "static_loss": static_loss,
                "static_absolute_effect": static_loss - candidate.mean_loss,
                "static_improvement": static_gain,
                "static_block_95_interval": list(static_interval),
                "positive_static_cases": sum(
                    row["static_improvement"] > 0 for row in case_rows
                ),
                "existing_reference_name": existing_name,
                "existing_reference_loss": existing_loss,
                "existing_reference_improvement": existing_gain,
                "existing_block_95_interval": list(existing_interval),
                "standard_kl_ucb_loss": standard.mean_loss,
                "improvement_over_standard_kl_ucb": standard_gain,
                "identity_shuffle_loss": identity_shuffle.mean_loss,
                "identity_shuffle_improvement": identity_gain,
                "schedule_change_from_static": schedule_change,
                "candidate_action_change_rate": action_change,
            },
        },
        "case_rows": case_rows,
        "per_test": {
            "test_ids": list(december.test_ids),
            "timestamps": [value.isoformat() for value in december.timestamps],
            "candidate_losses": list(candidate.losses),
            "candidate_relay_node_ids": candidate_relays.tolist(),
            "static_losses": static_losses.tolist(),
            "standard_kl_ucb_losses": list(standard.losses),
            "identity_shuffle_losses": list(identity_shuffle.losses),
        },
        "modeled_work_by_arm": work_by_arm,
        "privileged": {
            "admission_eligible": False,
            "month_hindsight_static_loss": hindsight.mean_loss,
            "current_full_matrix_loss": old["privileged_current_full_matrix"]["mean_loss"],
            "previous_full_matrix_loss": old["privileged_previous_full_matrix"]["mean_loss"],
        },
        "source_audit": {
            "july": july.audit,
            "december": december.audit,
        },
        "information_boundary": {
            "current_unselected_values_used": False,
            "future_values_used": False,
            "month_label_used_as_feature": False,
            "december_fit_or_tune": False,
            "reward_history_reset_for_confirmation": True,
            "selected_reward_available_only_after_action": True,
            "matched_work_is_modeled_not_energy": True,
            "standard_kl_ucb_comparison_is_diagnostic": True,
            "later_months_opened": False,
        },
    }


__all__ = ["run_fresh_flocklab_confirmation"]
