from __future__ import annotations

import numpy as np

from autorole.sim.causal_student import ImitationConfig, build_imitation_sequence, run_capacity_sweep


def test_imitation_sequence_is_deterministic_and_has_disjoint_teacher_targets() -> None:
    config = ImitationConfig(
        node_count=10,
        horizon=2,
        steps=12,
        train_seeds=(1,),
        validation_seeds=(2,),
        epochs=1,
        student_kinds=("contextual_small",),
    )
    first = build_imitation_sequence(config, 1)
    second = build_imitation_sequence(config, 1)

    np.testing.assert_array_equal(first.features, second.features)
    np.testing.assert_array_equal(first.labels, second.labels)
    assert first.features.shape[0] == 12
    assert first.action_losses.shape[0] == 12
    np.testing.assert_allclose(
        first.teacher_losses,
        first.action_losses[np.arange(12), first.labels],
    )


def test_one_epoch_capacity_smoke_reports_parameters_and_teacher_gap() -> None:
    config = ImitationConfig(
        node_count=10,
        horizon=2,
        steps=12,
        train_seeds=(1,),
        validation_seeds=(2,),
        epochs=1,
        student_kinds=("contextual_small", "recurrent_current"),
    )
    result = run_capacity_sweep(config)

    assert result["action_count"] == 10
    for row in result["results"].values():
        assert row["parameters"] > 0
        assert 0.0 <= row["teacher_top1_accuracy"] <= 1.0
        assert row["teacher_gap"] >= -1e-12


def test_random_topology_seed_keeps_cross_seed_feature_and_action_rosters_fixed() -> None:
    config = ImitationConfig(
        node_count=20,
        horizon=3,
        topology="random_connected",
        topology_seed=20260825,
        steps=12,
        train_seeds=(1,),
        validation_seeds=(2,),
        epochs=1,
        student_kinds=("contextual_small",),
    )
    train = build_imitation_sequence(config, 1)
    validation = build_imitation_sequence(config, 2)

    assert train.features.shape == validation.features.shape
    assert train.action_losses.shape == validation.action_losses.shape
