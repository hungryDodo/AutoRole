from copy import deepcopy
import math

import numpy as np
import pytest

from autorole.models.gas_evaluation import THRESHOLDS, arm_id, evaluate_joint_gates, paired_day_effects, trial_metrics


def _evaluate(rows, **kwargs):
    return evaluate_joint_gates(rows, fit_selected_cache_threshold=0, **kwargs)


def _rows():
    arms = {"FULL": (1., .8, 1000, 24840, 0), "CHEAP": (1.1, .6, 320, 24840, 0),
            "BEST_STATIC": (1.1, .75, 500, 2760, 0), "CONTEXT_ONLY": (1.4, .4, 20, 414, 0),
            "CONTEXT_ONLY_FULL": (1.3, .5, 40, 414, 0), "PRESTIMULUS_FULL": (1.2, .5, 40, 414, 0)}
    for value in THRESHOLDS:
        arms[arm_id("DIRECT_CONTEXT_H1", value)] = (1., .8, 700, 32940, 8100)
        arms[arm_id("HELD_CONTEXT_H8", value)] = (1.01, .79, 600, 25920, 1080)
        arms[arm_id("LOCAL_EXIT", value)] = (1.01, .79, 900, 24840, 0)
    for value in (0, 16, 64):
        arms[arm_id("LOCAL_CACHE", value)] = (1.01, .79, 800, 20000, 0)
    return [{"arm": arm, "seed": seed, "trial_id": f"{label}:{repeat}", "label": label,
             "day": f"2020{label+1:02d}{repeat+1:02d}", "nll_nats": metrics[0], "accuracy": metrics[1],
             "local_macs": metrics[2], "application_tx_bytes": metrics[3], "feedback_tx_bytes": metrics[4],
             "cost_coverage_complete": True}
            for arm, metrics in arms.items() for seed in (0, 1, 2) for label in range(10) for repeat in range(2)]


def _proof():
    return {seed: {arm: {"nll_degradation": .001, "accuracy_loss": .001}
                  for arm in ("FULL", "CHEAP", arm_id("HELD_CONTEXT_H8", 0.))}
            for seed in (0, 1, 2)}


def test_uniform_trial_metric_nats_ties_and_no_probability_floor():
    metrics = trial_metrics(np.zeros((60, 10)), 0)
    assert metrics["nll_nats"] == pytest.approx(math.log(10)) and metrics["accuracy"] == 1
    logits = np.full((60, 10), -1000.); logits[:, 1] = 0
    assert trial_metrics(logits, 0)["nll_nats"] > 999


def test_all_joint_numeric_gates_and_unproven_proof_defaults():
    rows = _rows()
    absent = _evaluate(rows)
    assert absent["selected_H8"] == arm_id("HELD_CONTEXT_H8", 0.) and not absent["joint_pass"]
    result = _evaluate(rows, c_parity=True, c_action_mismatches=0,
                                  compiled_equal=True, fidelity_by_seed=_proof())
    assert not result["joint_pass"] and result["publication_ready"] is False
    assert all(value for gate, value in result["gates"].items() if gate != "cost_coverage_complete")
    assert not result["gates"]["cost_coverage_complete"]
    assert result["cost_validation"]["missing_reports"] == len(rows)
    proof = _proof(); proof[2]["FULL"]["nll_degradation"] = .03
    assert not _evaluate(rows, c_parity=True, c_action_mismatches=0,
                                    compiled_equal=True, fidelity_by_seed=proof)["joint_pass"]


def test_no_eligible_H8_never_substitutes_qualified_H1():
    rows = _rows()
    for row in rows:
        if row["arm"].startswith("HELD_CONTEXT_H8:"):
            row.update(nll_nats=1.1, accuracy=.7)
    result = _evaluate(rows)
    assert result["selected_H8"] is None and result["best_eligible_H1"] is not None
    assert not result["joint_pass"]


def test_strong_local_cache_can_kill_context_gain_and_missing_arms_reject():
    rows = _rows()
    for row in rows:
        if row["arm"] == arm_id("LOCAL_CACHE", 0):
            row["local_macs"] = 500
    assert not _evaluate(rows)["gates"]["context_causal_gain"]
    with pytest.raises(ValueError, match="strong controls"):
        _evaluate([row for row in rows if row["arm"] != arm_id("LOCAL_CACHE", 0)])


def test_paired_workload_day_seed_metadata_and_independent_units():
    rows = _rows()
    with pytest.raises(ValueError, match="shared workload"):
        _evaluate(rows[:-1])
    changed = deepcopy(rows)
    for row in changed:
        if row["seed"] == 1 and row["trial_id"] == "0:0":
            row["day"] = "20210101"
    with pytest.raises(ValueError, match="across seeds"):
        _evaluate(changed)
    effects = paired_day_effects(rows, arm_id("HELD_CONTEXT_H8", 0))
    assert len(effects) == 20 and sum(map(len, effects.values())) == 60


def test_fit_cache_binding_and_literal_parity_are_required():
    rows = _rows()
    with pytest.raises(ValueError, match="FIT-selected"):
        evaluate_joint_gates(rows)
    for row in rows:
        if row["arm"] == arm_id("LOCAL_CACHE", 64):
            row["local_macs"] = 1
    result = _evaluate(rows)
    assert result["best_eligible_contextfree"] == arm_id("LOCAL_CACHE", 0)
    assert evaluate_joint_gates(rows, fit_selected_cache_threshold=None)["best_eligible_contextfree"].startswith("LOCAL_EXIT:")
    invalid = _evaluate(rows, c_parity="FAILED", c_action_mismatches=0,
                        compiled_equal=True, fidelity_by_seed=_proof())
    assert not invalid["gates"]["integer_fidelity_each_seed"]


def test_report_binding_and_scalar_cost_tampering_reject():
    from autorole.models.gas_costs import cost_report_from_rollout
    from autorole.models.gas_policy import rollout_policy
    from autorole.models.gas_training import export, initialize
    cheap = export("cheap", initialize("cheap", 0)["params"])
    full = export("full", initialize("full", 0)["params"])
    rollout = rollout_policy(np.zeros((60, 9, 32), dtype=np.int8), cheap, full, mode="FULL")
    rows = _rows(); row = rows[0]
    report = cost_report_from_rollout(rollout, binding={key: row[key] for key in ("arm", "seed", "trial_id")})
    row["cost_report"] = report
    # Diagnostic scalars may never override the actual execution totals.
    with pytest.raises(ValueError, match="scalar gate cost"):
        _evaluate(rows)
    row.update(report["gate_scalars"])
    result = _evaluate(rows)
    assert not result["gates"]["cost_coverage_complete"]
    assert result["cost_validation"]["incomplete_reports"] == 1
    row["cost_report"]["binding"]["trial_id"] = "another_trial"
    with pytest.raises(ValueError, match="binding"):
        _evaluate(rows)
