from __future__ import annotations

from pathlib import Path

import numpy as np

from autorole.data.p1_fault_screen import FAULT_TYPES, run_task_b_fault_screen
from autorole.data.p1_headroom import run_task_a_headroom, write_headroom
from autorole.data.p1_profiling import fixed_linear_probe, profile_sensor_graph, write_profile
from autorole.data.task_spec import BudgetSpec
from autorole.data.types import SensorGraphData, SplitInfo


def _spatial_fixture() -> SensorGraphData:
    steps, nodes = 240, 8
    time = np.arange(steps)[:, None]
    position = np.arange(nodes)[None, :]
    values = (
        np.sin(time / 7.0 + position / 3.0)
        + 0.3 * np.cos(time / 3.0 - position / 2.0)
    )[..., None].astype(np.float32)
    data = SensorGraphData(
        x=values,
        mask=np.ones_like(values),
        timestamps=np.arange(steps),
        node_ids=[f"N{node}" for node in range(nodes)],
        channel_names=["field"],
        coords=np.column_stack((np.arange(nodes), np.zeros(nodes))).astype(np.float32),
        labels={"activity": ((np.arange(steps) // 20) % 3).astype(np.int64)},
        metadata={"sequence_reset_indices": [0], "topology_claim": "g_sense_fixture"},
        split=SplitInfo(np.arange(120), np.arange(120, 160), np.arange(160, 240)),
    )
    data.fit_normalization(method="q7_robust_symmetric")
    return data


def test_profile_and_fixed_probe_are_train_split_bound(tmp_path: Path) -> None:
    data = _spatial_fixture()
    profile = profile_sensor_graph("fixture", data)
    probe = fixed_linear_probe(data, window=8)
    profile["representation_probe"] = probe
    write_profile(profile, tmp_path)
    assert profile["shape"] == [240, 8, 1]
    assert profile["split"]["train"]["count"] == 120
    assert profile["normalization"]["fit_split"] == "train_only"
    assert probe["target_label"] == "activity"
    assert probe["test"]["train_majority_macro_recall"] > 0
    assert probe["train_windows"] == 15
    assert (tmp_path / "profile.json").is_file()
    assert (tmp_path / "channels.csv").is_file()
    assert (tmp_path / "profile.svg").is_file()


def test_headroom_has_exact_arm_block_roster_and_true_outcome_ceiling(tmp_path: Path) -> None:
    data = _spatial_fixture()
    budget = BudgetSpec("fixed_k_2", "fixed_k", 2, "reporters", "samples", ("energy",))
    result = run_task_a_headroom({"fixture": data}, (budget,), seed=17)
    assert len(result.per_block) == 6 * 8
    assert len(result.summary) == 1
    assert len(result.negative_controls) == 4
    row = result.summary[0]
    assert row["o1_ceiling_test_mse"] <= row["reference_test_mse"]
    assert row["selected_reference"] in {
        "train_greedy_static", "train_variance_static", "round_robin", "seeded_random"
    }
    write_headroom(result, tmp_path)
    assert (tmp_path / "per_block_results.csv").is_file()
    assert (tmp_path / "summary.csv").is_file()


def test_fault_screen_uses_all_node_step_denominator_and_all_families() -> None:
    data = _spatial_fixture()
    result = run_task_b_fault_screen("fixture", data, max_steps=160, interval_steps=12)
    assert result["full_node_step_denominator"] == result["steps"] * 8
    assert {row["fault"] for row in result["fault_generation"]} == set(FAULT_TYPES)
    assert result["fault_node_steps"] == len(FAULT_TYPES) * 12
    for name in ("local_train_residual", "causal_peer_previous_step_residual"):
        assert 0 <= result[name]["auprc"] <= 1
