from __future__ import annotations

import copy
import hashlib
import json

import numpy as np
import pytest

from autorole.train.replay_evaluation import REPLAY_EVALUATION_PROTOCOL
from autorole.train.validation_stability import summarize_validation_stability
from replay_test_support import binary_segment_data


def _report(method: str, seed: int) -> dict:
    episodes = [
        {
            "seed": 100,
            "run_id": "val-run",
            "source_indices": [12, 13, 14],
            "physical_topology_hash": "p",
            "policy_topology_hash": "g",
            "physical_topology_manifest": {},
            "policy_topology_manifest": {},
        },
        {
            "seed": 101,
            "run_id": "val-fault",
            "source_indices": [15, 16, 17],
            "physical_topology_hash": "p",
            "policy_topology_hash": "g",
            "physical_topology_manifest": {},
            "policy_topology_manifest": {},
        },
    ]
    canonical = {
        "split": "val",
        "sampling_policy": "fixture",
        "selection_seed": 7,
        "topology_kind": "ring",
        "topology_seed": 23,
        "topology_spec": None,
        "fault_model": "in_memory_default_no_fault",
        "episodes": episodes,
    }
    digest = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "split": "val",
        "processed_fingerprint": "d" * 64,
        "replay_evaluation_protocol": REPLAY_EVALUATION_PROTOCOL,
        "policy_method": method,
        "policy_seed": seed,
        "evaluation_seed": 100,
        "schedule_manifest": {**canonical, "sha256": digest},
        "evaluation": {
            "replay_evaluation_protocol": REPLAY_EVALUATION_PROTOCOL,
            "system_auprc": 0.4 if method == "direct" else 0.3,
            "selective_auprc": 0.6,
            "coverage_adjusted_auprc": 0.3,
            "task_active_rate": 0.5,
            "mean_realized_energy_uj": 4.0 if method == "direct" else 3.0,
            "mean_attempted_hops": 1.5,
        },
    }


def test_validation_stability_pairs_schedules_and_never_reads_test() -> None:
    data = binary_segment_data()
    data.metadata["event_injection"] = {"channel": 0}
    report = summarize_validation_stability(
        data,
        [("direct.json", _report("direct", 23)), ("latent.json", _report("latent", 7))],
        processed_fingerprint="d" * 64,
    )

    assert report["held_out_test_consulted"] is False
    assert report["paired_schedules"][0]["report_count"] == 2
    assert [row["policy_method"] for row in report["policy_aggregates"]] == [
        "direct",
        "latent",
    ]
    assert report["policy_aggregates"][0]["system_auprc"]["mean"] == 0.4


def test_validation_stability_rejects_test_and_schedule_mismatch() -> None:
    data = binary_segment_data()
    data.metadata["event_injection"] = {"channel": 0}
    invalid = _report("direct", 23)
    invalid["split"] = "test"
    with pytest.raises(ValueError, match="validation reports only"):
        summarize_validation_stability(
            data, [("bad.json", invalid)], processed_fingerprint="d" * 64
        )

    invalid = copy.deepcopy(_report("direct", 23))
    invalid["schedule_manifest"]["episodes"][0]["source_indices"] = [18]
    with pytest.raises(ValueError, match="hash"):
        summarize_validation_stability(
            data, [("bad.json", invalid)], processed_fingerprint="d" * 64
        )
