from __future__ import annotations

import numpy as np
import pytest

from autorole.data.kaist_vibration import FEATURE_NAMES, NODE_IDS
from autorole.data.types import NormalizationStats, SensorGraphData, SplitInfo
from autorole.train.kaist_dropout_gate import (
    KaistDropoutConfig,
    _burst_target,
    _decoder_rows,
    _source_groups,
    run_kaist_dropout_gate,
)


def _synthetic_data() -> SensorGraphData:
    rng = np.random.default_rng(23)
    groups = 45
    steps = 600
    time = np.arange(steps, dtype=np.float64)
    rows = []
    names = []
    for group in range(groups):
        base = np.stack(
            [np.sin(time / (11.0 + channel)) for channel in range(8)], axis=1
        )
        nodes = np.stack(
            [
                base * (1.0 + 0.05 * node)
                + 0.02 * rng.standard_normal(base.shape)
                for node in range(4)
            ],
            axis=1,
        )
        rows.append(nodes.astype(np.float32))
        torque = (0, 2, 4)[group // 15]
        names.extend([f"{torque}Nm_source_{group % 15:02d}.mat"] * steps)
    x = np.concatenate(rows)
    return SensorGraphData(
        x=x,
        mask=np.ones_like(x, dtype=np.float32),
        timestamps=np.arange(len(x)),
        node_ids=list(NODE_IDS),
        channel_names=list(FEATURE_NAMES),
        metadata={
            "dataset": "kaist_rotating_machine_vibration_v6",
            "group_id_schema": "complete_source_mat_member",
            "node_construction": "four_native_accelerometer_measurement_points",
            "split_strategy": "complete_file_torque_holdout_0_train_2_val_4_test",
            "groups_by_time": names,
        },
        split=SplitInfo(
            train=np.arange(0, 15 * steps),
            val=np.arange(15 * steps, 30 * steps),
            test=np.arange(30 * steps, 45 * steps),
        ),
        normalization=NormalizationStats(
            mean=np.zeros(8, dtype=np.float32),
            std=np.ones(8, dtype=np.float32),
            channel_names=list(FEATURE_NAMES),
            contract={
                "method": "standard_zscore_legacy_metadata",
                "fit_split": "train_only",
            },
        ),
    )


def test_kaist_dropout_gate_runs_end_to_end_on_synthetic_fixture() -> None:
    data = _synthetic_data()
    result = run_kaist_dropout_gate(data, KaistDropoutConfig())
    assert result["schema"].endswith(".unbound.v1")
    assert result["evidence_scope"] == "in_memory_unbound"
    assert "decision" not in result
    assert result["description"]["validation_target_steps"] == 1920
    assert result["budget"]["static_and_dynamic_logical_budget_equal"] is True
    assert result["scientific_flags"]["held_out_test_consulted"] is False
    assert set(result["gate_checks"]) == {
        "static_gain",
        "local_bid_gain",
        "source_file_wins",
        "onset_not_worse",
        "interior_not_worse",
        "pair_difference",
        "state_shuffle_attribution",
    }
    for arm in result["metrics"].values():
        assert np.isfinite(arm["macro_rmse"])

    poisoned = _synthetic_data()
    poisoned.x[poisoned.split.test] = np.nan
    assert run_kaist_dropout_gate(poisoned, KaistDropoutConfig()) == result


def test_each_source_file_rotates_through_all_four_targets() -> None:
    for file_rank in range(15):
        assert {_burst_target(file_rank, burst) for burst in range(4)} == set(range(4))


def test_crossfit_subset_preserves_global_source_rank_for_target_rotation() -> None:
    data = _synthetic_data()
    groups = _source_groups(data, "train", expected_groups=15, steps_per_group=600)
    ranks = {name: rank for rank, (name, _) in enumerate(groups)}
    _, _, local_x, _ = _decoder_rows(
        data, [groups[1]], KaistDropoutConfig(), file_ranks=ranks
    )
    one_hot_start = 16 * 8
    observed = [
        int(np.argmax(local_x[burst * 32, one_hot_start : one_hot_start + 4]))
        for burst in range(4)
    ]
    assert observed == [1, 2, 3, 0]


@pytest.mark.parametrize(
    "config",
    [
        KaistDropoutConfig(expected_source_files=1),
        KaistDropoutConfig(source_file_wins_min=-1),
        KaistDropoutConfig(shuffle_retained_gain_max=float("nan")),
        KaistDropoutConfig(shuffle_offset=1),
    ],
)
def test_direct_gate_rejects_nonfrozen_config(config: KaistDropoutConfig) -> None:
    with pytest.raises(ValueError, match="frozen v1"):
        run_kaist_dropout_gate(_synthetic_data(), config)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("node_ids", ["fake"] * 4),
        ("channel_names", [f"fake_{index}" for index in range(8)]),
    ],
)
def test_direct_gate_rejects_tensor_identity_drift(field: str, value: list[str]) -> None:
    data = _synthetic_data()
    setattr(data, field, value)
    with pytest.raises(ValueError, match="tensor identity"):
        run_kaist_dropout_gate(data, KaistDropoutConfig())


def test_direct_gate_rejects_metadata_and_observation_drift() -> None:
    data = _synthetic_data()
    data.metadata["dataset"] = "lookalike"
    with pytest.raises(ValueError, match="metadata"):
        run_kaist_dropout_gate(data, KaistDropoutConfig())

    data = _synthetic_data()
    data.mask[data.split.val[0], 0, 0] = 0.0
    with pytest.raises(ValueError, match="fully observed"):
        run_kaist_dropout_gate(data, KaistDropoutConfig())


def test_validation_target_mutation_does_not_change_local_bid_schedule() -> None:
    baseline_data = _synthetic_data()
    baseline = run_kaist_dropout_gate(baseline_data, KaistDropoutConfig())
    changed = _synthetic_data()
    groups = np.asarray(changed.metadata["groups_by_time"], dtype=object)
    for file_rank, name in enumerate(sorted(set(groups[changed.split.val]))):
        group = np.flatnonzero(groups == name)
        for burst_rank, start in enumerate((32, 176, 320, 464)):
            target = (file_rank + burst_rank) % 4
            changed.x[group[start : start + 32], target] += 1_000.0
    mutated = run_kaist_dropout_gate(changed, KaistDropoutConfig())
    key = "local_bid_k2"
    assert (
        baseline["selection"]["schedule_sha256"][key]
        == mutated["selection"]["schedule_sha256"][key]
    )
