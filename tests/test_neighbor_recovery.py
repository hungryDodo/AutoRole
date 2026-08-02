from __future__ import annotations

from copy import deepcopy

import pytest

from autorole.train.neighbor_recovery import summarize_neighbor_recovery
from autorole.train.replay_evaluation import REPLAY_EVALUATION_PROTOCOL


def _report(stage: str, checkpoint_sha: str, held: float, overall: float) -> dict:
    return {
        "claim_scope": "dense_all_on_causal_content_quality_not_role_or_energy",
        "paper_eligible": False,
        "processed_fingerprint": "data-id",
        "checkpoint": f"{stage}.pt",
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_stage": stage,
        "split": "val",
        "episodes": 4,
        "horizon": 8,
        "seed": 500_007,
        "selection_seed": 7,
        "topology": {"mode": "real"},
        "signal_holdout": {"channel": 0, "fraction": 0.25, "seed": 41},
        "intervention": "all_on_gates",
        "replay_evaluation_protocol": REPLAY_EVALUATION_PROTOCOL,
        "model_selection_metric": "held_system_auprc",
        "schedule": {"sha256": "schedule"},
        "evaluation": {
            "system_auprc": overall,
            "system_held_auprc": held,
            "system_held_auroc": 0.6,
        },
    }


def _checkpoint(seed: int, sha: str = "base-sha") -> dict:
    return {
        "stage": "neighbor_recovery_finetune",
        "seed": seed,
        "data_fingerprint": "data-id",
        "initialization_parent": {
            "stage": "student",
            "checkpoint_sha256": sha,
        },
    }


def _probe() -> dict:
    return {
        "schema": "autorole.neighbor-signal-holdout.v1",
        "split": "val",
        "held_out_test_consulted": False,
        "processed_fingerprint": "data-id",
        "aggregates": [
            {
                "fraction": 0.25,
                "causal_one_hop_auprc": {"mean": 0.3, "std": 0.01},
            }
        ],
    }


def test_neighbor_recovery_summary_keeps_seed_variance_and_bounded_decision() -> None:
    baseline = _report("student", "base-sha", 0.1, 0.4)
    candidates = [
        ("a.json", _report("neighbor_recovery_finetune", "a", 0.12, 0.45), _checkpoint(7)),
        ("b.json", _report("neighbor_recovery_finetune", "b", 0.09, 0.46), _checkpoint(13)),
        ("c.json", _report("neighbor_recovery_finetune", "c", 0.15, 0.47), _checkpoint(23)),
    ]

    summary = summarize_neighbor_recovery(
        ("baseline.json", baseline), candidates, _probe()
    )

    aggregate = summary["candidate_aggregate"]
    assert aggregate["improved_runs"] == 2
    assert aggregate["held_system_auprc"]["min"] == 0.09
    assert aggregate["held_system_auprc"]["max"] == 0.15
    assert summary["decision"]["action"] == "run_bounded_ctde_reconnect"
    assert summary["decision"]["not_a_global_optimum_claim"] is True
    assert summary["held_out_test_consulted"] is False


def test_neighbor_recovery_summary_rejects_unpaired_schedule_and_parent() -> None:
    baseline = _report("student", "base-sha", 0.1, 0.4)
    candidate = _report("neighbor_recovery_finetune", "a", 0.12, 0.45)
    candidate["schedule"] = {"sha256": "other"}
    with pytest.raises(ValueError, match="schedule"):
        summarize_neighbor_recovery(
            ("baseline.json", baseline),
            [("a.json", candidate, _checkpoint(7))],
            _probe(),
        )

    candidate = _report("neighbor_recovery_finetune", "a", 0.12, 0.45)
    bad_parent = deepcopy(_checkpoint(7))
    bad_parent["initialization_parent"]["checkpoint_sha256"] = "other"
    with pytest.raises(ValueError, match="descend"):
        summarize_neighbor_recovery(
            ("baseline.json", baseline),
            [("a.json", candidate, bad_parent)],
            _probe(),
        )
