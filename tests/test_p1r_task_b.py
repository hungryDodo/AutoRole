from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from autorole.data.p1r_fault_runtime import RobustFieldRuntime, fit_fault_runtime_model
from autorole.data.p1r_fault_tape import (
    PILOT_FAULT_FAMILIES,
    TUNE_FAULT_FAMILIES,
    build_persistent_fault_tape,
    train_location_scale,
)
from autorole.data.p1r_task_b import (
    ALL_ARMS,
    PRIMARY_ARM,
    _evaluate_arm,
    run_p1r_task_b_validation,
)
from autorole.data.p1r_task_b_oracle import run_p1r_task_b_fault_oracle
from autorole.data.task_spec import BudgetSpec
from autorole.data.types import SensorGraphData, SplitInfo


def _fixture() -> SensorGraphData:
    steps, nodes = 768, 8
    time = np.arange(steps, dtype=np.float64)[:, None]
    x_position = np.tile(np.arange(4), 2)[None, :]
    y_position = np.repeat(np.arange(2), 4)[None, :]
    field = (
        np.sin(time / 19.0 + x_position / 4.0)
        + 0.25 * np.cos(time / 11.0 - y_position / 3.0)
        + 0.08 * np.sin(time / 5.0 + (x_position + y_position) / 2.0)
    )
    values = np.stack((field, 0.65 * field + np.cos(time / 23.0)), axis=-1).astype(
        np.float32
    )
    mask = np.ones_like(values, dtype=np.float32)
    mask[::17, 3, 0] = 0
    mask[::19, 6, 1] = 0
    data = SensorGraphData(
        x=values,
        mask=mask,
        timestamps=np.arange(steps),
        node_ids=[f"N{node}" for node in range(nodes)],
        channel_names=["a", "b"],
        coords=np.column_stack((x_position.ravel(), y_position.ravel())).astype(np.float32),
        metadata={"sequence_reset_indices": [0, 384, 640]},
        split=SplitInfo(np.arange(384), np.arange(384, 640), np.arange(640, 768)),
    )
    data.fit_normalization(method="q7_robust_symmetric")
    return data


def _budget() -> BudgetSpec:
    return BudgetSpec("fixed_k_4", "fixed_k", 4, "reporters", "samples", ("energy",))


def _pilot_tape(data: SensorGraphData):
    normalized = data.normalized_copy()
    x = normalized.x.astype(np.float64)
    mask = normalized.mask.astype(bool)
    location, scale = train_location_scale(x, mask, data.split.train)
    indices = data.split.val[85:]
    return build_persistent_fault_tape(
        x[indices],
        mask[indices],
        location,
        scale,
        families=PILOT_FAULT_FAMILIES,
        duration_steps=12,
        recovery_steps=6,
        severity_train_scale=2.5,
        seed=41,
    )


def test_fault_tapes_preserve_native_missingness_and_cover_every_node() -> None:
    data = _fixture()
    tape = _pilot_tape(data)
    assert len(tape.intervals) == tape.node_count == 8
    assert {row.family for row in tape.intervals} == set(PILOT_FAULT_FAMILIES)
    assert {row.node for row in tape.intervals} == set(range(8))
    assert np.all(tape.corrupt_mask <= tape.clean_mask)
    for row in tape.intervals:
        assert not np.any(tape.labels[row.stop : row.recovery_stop, row.node])
        if row.family == "unavailable":
            assert not np.any(tape.corrupt_mask[row.start : row.stop, row.node])
            np.testing.assert_array_equal(
                tape.corrupt_mask[row.stop : row.recovery_stop, row.node],
                tape.clean_mask[row.stop : row.recovery_stop, row.node],
            )
    same = _pilot_tape(data)
    assert same.tape_sha256 == tape.tape_sha256
    assert TUNE_FAULT_FAMILIES != PILOT_FAULT_FAMILIES


def test_fault_model_is_train_only_and_selection_precedes_current_sample() -> None:
    data = _fixture()
    model = fit_fault_runtime_model(data)
    changed = _fixture()
    changed.x[changed.split.val] += 500.0
    changed.x[changed.split.test] -= 500.0
    changed_model = fit_fault_runtime_model(changed)
    np.testing.assert_array_equal(model.innovation_scale, changed_model.innovation_scale)
    assert model.innovation_threshold == changed_model.innovation_threshold
    first = RobustFieldRuntime(model, reset_steps={0, 384, 640})
    second = RobustFieldRuntime(model, reset_steps={0, 384, 640})
    first.begin_step(384)
    second.begin_step(384)
    np.testing.assert_array_equal(
        first.ranking(use_fault_belief=True), second.ranking(use_fault_belief=True)
    )


def test_robust_runtime_updates_only_selected_fault_belief_and_saturates_outlier() -> None:
    data = _fixture()
    normalized = data.normalized_copy()
    model = fit_fault_runtime_model(data)
    robust = RobustFieldRuntime(model)
    plain = RobustFieldRuntime(model)
    robust.begin_step(384)
    plain.begin_step(384)
    current = normalized.x[384].astype(np.float64).copy()
    current[0, 0] += 1000.0
    observed = normalized.mask[384].astype(bool)
    robust_prediction, robust_belief = robust.observe(
        current, observed, np.asarray([0, 1, 2, 3]), robust=True
    )
    plain_prediction, _ = plain.observe(
        current, observed, np.asarray([0, 1, 2, 3]), robust=False
    )
    assert robust_belief[0] > robust_belief[4] == 0.0
    assert abs(robust_prediction[0, 0] - model.field.node_mean[0, 0]) < abs(
        plain_prediction[0, 0] - model.field.node_mean[0, 0]
    )


def test_task_b_has_full_rosters_same_budget_and_no_test_dependency() -> None:
    data = _fixture()
    run = run_p1r_task_b_validation({"fixture": data}, (_budget(),), seed=43)
    assert len(run.arm_summaries) == len(ALL_ARMS)
    assert len(run.per_block) == len(ALL_ARMS) * 8
    assert len(run.interval_rows) == len(ALL_ARMS) * 8
    assert len(run.comparisons) == 3
    assert len(run.tune_selection) == 1
    assert run.audit["test_partition_opened"] is False
    assert run.audit["fault_labels_available_to_policy"] is False
    assert run.audit["current_unselected_values_available_to_policy"] is False
    attempts = {row["sensing_attempts"] for row in run.arm_summaries}
    tape_hashes = {row["fault_tape_sha256"] for row in run.arm_summaries}
    assert len(attempts) == len(tape_hashes) == 1
    assert all(row["fault_full_node_step_denominator"] == 171 * 8 for row in run.arm_summaries)
    changed = _fixture()
    changed.x[changed.split.test] = 999.0
    changed_run = run_p1r_task_b_validation({"fixture": changed}, (_budget(),), seed=43)
    assert run == changed_run


def test_fault_labels_cannot_change_primary_actions() -> None:
    data = _fixture()
    tape = _pilot_tape(data)
    changed_labels = np.logical_not(tape.labels).copy()
    changed_labels.setflags(write=False)
    poisoned = replace(tape, labels=changed_labels)
    model = fit_fault_runtime_model(data)
    normalized = data.normalized_copy()
    x = normalized.x.astype(np.float64)
    mask = normalized.mask.astype(bool)
    static = np.asarray([0, 1, 2, 3], dtype=np.int64)
    indices = data.split.val[85:]
    _, first = _evaluate_arm(
        PRIMARY_ARM, indices, tape, model, static, 4, {0, 384, 640}, seed=47, clean_twin=False
    )
    _, second = _evaluate_arm(
        PRIMARY_ARM,
        indices,
        poisoned,
        model,
        static,
        4,
        {0, 384, 640},
        seed=47,
        clean_twin=False,
    )
    assert first["selection_sha256"] == second["selection_sha256"]
    assert x.shape == mask.shape  # keep fixture normalization explicit in this boundary test


def test_privileged_oracle_only_removes_current_fault_exposure_from_same_reference() -> None:
    data = _fixture()
    main = run_p1r_task_b_validation({"fixture": data}, (_budget(),), seed=43)
    oracle = run_p1r_task_b_fault_oracle({"fixture": data}, (_budget(),), seed=43)
    assert len(oracle.comparisons) == 1
    comparison = oracle.comparisons[0]
    assert comparison["privileged"] is True
    assert comparison["admission_eligible"] is False
    assert comparison["oracle_selected_fault_attempts"] == 0
    reference = main.tune_selection[0]["whole_reference"]
    main_reference = next(
        row for row in main.arm_summaries if row["arm"] == reference
    )
    oracle_reference = next(
        row for row in oracle.arm_summaries if row["arm"] == reference
    )
    assert main_reference["full_mse"] == oracle_reference["full_mse"]
    assert main_reference["selection_sha256"] == oracle_reference["selection_sha256"]
    assert oracle.audit["current_fault_labels_used_for_selection"] is True
    assert oracle.audit["current_clean_values_used_for_selection"] is False


def test_task_b_cli_dry_run_is_nonwriting() -> None:
    module_path = Path("scripts/data/run_p1r_task_b.py")
    namespace: dict[str, object] = {
        "__name__": "p1r_task_b_cli_test",
        "__file__": str(module_path.resolve()),
    }
    exec(compile(module_path.read_text(encoding="utf-8"), str(module_path), "exec"), namespace)
    assert namespace["main"](["--dry-run"]) == 0


def test_task_b_oracle_cli_dry_run_is_nonwriting() -> None:
    module_path = Path("scripts/data/run_p1r_task_b_oracle.py")
    namespace: dict[str, object] = {
        "__name__": "p1r_task_b_oracle_cli_test",
        "__file__": str(module_path.resolve()),
    }
    exec(compile(module_path.read_text(encoding="utf-8"), str(module_path), "exec"), namespace)
    assert namespace["main"](["--dry-run"]) == 0


def test_task_b_actual_refuses_dirty_launch_before_loading_data(tmp_path: Path) -> None:
    module_path = Path("scripts/data/run_p1r_task_b.py")
    namespace: dict[str, object] = {
        "__name__": "p1r_task_b_guard_test",
        "__file__": str(module_path.resolve()),
    }
    exec(compile(module_path.read_text(encoding="utf-8"), str(module_path), "exec"), namespace)
    namespace["LAUNCH_STATE"] = ("0" * 40, (" M unrelated_human_work.py",))
    with pytest.raises(RuntimeError, match="clean launch tree"):
        namespace["run"](tmp_path, tmp_path / "output")
