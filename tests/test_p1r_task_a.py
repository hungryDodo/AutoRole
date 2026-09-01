from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from autorole.data.p1r_state_space import LinearFieldRuntime, fit_linear_field_model
from autorole.data.p1r_task_a import (
    ALL_ARMS,
    PRIMARY_ARM,
    run_p1r_task_a_validation,
)
from autorole.data.task_spec import BudgetSpec
from autorole.data.types import SensorGraphData, SplitInfo


def _fixture() -> SensorGraphData:
    steps, nodes = 320, 8
    time = np.arange(steps, dtype=np.float64)[:, None]
    x_position = np.tile(np.arange(4), 2)[None, :]
    y_position = np.repeat(np.arange(2), 4)[None, :]
    field = (
        np.sin(time / 13.0 + x_position / 4.0)
        + 0.35 * np.cos(time / 7.0 - y_position / 3.0)
        + 0.1 * np.sin(time / 3.0 + (x_position + y_position) / 2.0)
    )
    values = np.stack((field, 0.7 * field + np.cos(time / 17.0)), axis=-1).astype(
        np.float32
    )
    mask = np.ones_like(values, dtype=np.float32)
    mask[::11, 3, 0] = 0
    mask[::13, 6, 1] = 0
    data = SensorGraphData(
        x=values,
        mask=mask,
        timestamps=np.arange(steps),
        node_ids=[f"N{node}" for node in range(nodes)],
        channel_names=["a", "b"],
        coords=np.column_stack((x_position.ravel(), y_position.ravel())).astype(np.float32),
        metadata={"sequence_reset_indices": [0, 160, 240]},
        split=SplitInfo(np.arange(160), np.arange(160, 240), np.arange(240, 320)),
    )
    data.fit_normalization(method="q7_robust_symmetric")
    return data


def _budget() -> BudgetSpec:
    return BudgetSpec("fixed_k_2", "fixed_k", 2, "reporters", "samples", ("energy",))


def test_state_space_fit_is_train_only_and_selection_precedes_current_values() -> None:
    data = _fixture()
    model = fit_linear_field_model(data)
    changed = _fixture()
    changed.x[changed.split.val] += 1000
    changed.x[changed.split.test] -= 1000
    changed_model = fit_linear_field_model(changed)
    for name in (
        "node_mean",
        "alpha",
        "initial_covariance",
        "process_covariance",
        "availability",
        "measurement_noise",
    ):
        np.testing.assert_array_equal(getattr(model, name), getattr(changed_model, name))
    first = LinearFieldRuntime(model, reset_steps={0, 160, 240})
    second = LinearFieldRuntime(model, reset_steps={0, 160, 240})
    first.begin_step(160)
    second.begin_step(160)
    np.testing.assert_array_equal(first.select(2), second.select(2))


def test_age_resets_only_for_selected_available_values_and_gap_resets_state() -> None:
    data = _fixture()
    normalized = data.normalized_copy()
    model = fit_linear_field_model(data)
    runtime = LinearFieldRuntime(model, reset_steps={0, 160, 240})
    runtime.begin_step(160)
    runtime.observe(
        normalized.x[160], normalized.mask[160].astype(bool), np.asarray([0])
    )
    runtime.begin_step(161)
    runtime.observe(
        normalized.x[161], normalized.mask[161].astype(bool), np.asarray([0])
    )
    assert runtime.age[0] == 0
    assert runtime.age[1] == 1  # raw node 1 exists, but it was not selected
    runtime.begin_step(162)
    missing = normalized.mask[162].astype(bool).copy()
    missing[1] = False
    runtime.observe(normalized.x[162], missing, np.asarray([1]))
    assert runtime.age[1] == 2
    prior_mean, _ = runtime.begin_step(240)
    np.testing.assert_array_equal(runtime.age, np.zeros(model.node_count, dtype=np.int64))
    np.testing.assert_array_equal(prior_mean, model.node_mean)


def test_p1r_validation_has_exact_fairness_roster_and_never_reads_test() -> None:
    data = _fixture()
    run = run_p1r_task_a_validation({"fixture": data}, (_budget(),), seed=31)
    assert len(run.per_block) == 5 * len(ALL_ARMS) * 8
    assert len(run.summary) == 1
    assert len(run.held_region_summary) == 4
    assert len(run.oracle) == 64
    assert run.audit["test_partition_opened"] is False
    assert run.audit["current_unselected_values_used"] is False
    assert {row["arm"] for row in run.per_block} == set(ALL_ARMS)
    all_rows = [row for row in run.per_block if row["region_id"] == "all"]
    digests = {
        arm: {row["selection_sha256"] for row in all_rows if row["arm"] == arm}
        for arm in ALL_ARMS
    }
    assert digests["train_greedy_spatial"] == digests["train_greedy_state_space"]
    assert digests[PRIMARY_ARM] == digests["causal_information_gain_spatial"]
    assert all(row["reporter_mse"] == 0.0 for row in run.per_block)
    changed = _fixture()
    changed.x[changed.split.test] = 777.0
    changed_run = run_p1r_task_a_validation({"fixture": changed}, (_budget(),), seed=31)
    assert run.summary == changed_run.summary
    assert run.held_region_summary == changed_run.held_region_summary
    assert run.oracle == changed_run.oracle


def test_enriched_action_space_ceiling_never_loses_to_residual_candidate() -> None:
    run = run_p1r_task_a_validation({"fixture": _fixture()}, (_budget(),), seed=37)
    grouped: dict[int, dict[str, float]] = {}
    for row in run.oracle:
        grouped.setdefault(int(row["step"]), {})[str(row["ceiling"])] = float(row["mse"])
        assert row["privileged"] is True
        assert row["admission_eligible"] is False
    for values in grouped.values():
        assert values["greedy_enriched_action_space_ceiling"] <= values["residual_topk_ceiling"]


def test_p1r_cli_dry_run_is_nonwriting() -> None:
    module_path = Path("scripts/data/run_p1r_task_a.py")
    namespace: dict[str, object] = {
        "__name__": "p1r_cli_test",
        "__file__": str(module_path.resolve()),
    }
    exec(compile(module_path.read_text(encoding="utf-8"), str(module_path), "exec"), namespace)
    assert namespace["main"](["--dry-run"]) == 0


def test_p1r_actual_refuses_dirty_launch_before_loading_data(tmp_path: Path) -> None:
    module_path = Path("scripts/data/run_p1r_task_a.py")
    namespace: dict[str, object] = {
        "__name__": "p1r_runner_guard_test",
        "__file__": str(module_path.resolve()),
    }
    exec(compile(module_path.read_text(encoding="utf-8"), str(module_path), "exec"), namespace)
    namespace["LAUNCH_STATE"] = ("0" * 40, (" M unrelated_human_work.py",))
    with pytest.raises(RuntimeError, match="clean launch tree"):
        namespace["run"](tmp_path, tmp_path / "output")
