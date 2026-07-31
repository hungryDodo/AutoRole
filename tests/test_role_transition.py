from __future__ import annotations

import numpy as np
import pytest

from autorole.sim.role_transition import RoleUpdateConfig, RoleUpdateController
from autorole.train.role_update_sweep import role_update_candidates


def _step(controller, gate, sensor):
    return controller.step(
        np.full((1, 5), gate, dtype=np.float32),
        np.asarray([[sensor]], dtype=np.float32),
        np.ones((1, 1), dtype=np.float32),
    )


def test_periodic_controller_holds_until_exact_interval() -> None:
    controller = RoleUpdateController(
        1, 5, RoleUpdateConfig(mode="periodic", interval=3, max_hold=8)
    )

    assert _step(controller, 0.2, 0.0).update_mask.tolist() == [True]
    assert _step(controller, 0.8, 0.0).update_mask.tolist() == [False]
    assert _step(controller, 0.8, 0.0).update_mask.tolist() == [False]
    decision = _step(controller, 0.8, 0.0)

    assert decision.update_mask.tolist() == [True]
    np.testing.assert_allclose(decision.gates, 0.8)


def test_event_controller_uses_hysteresis_and_max_hold() -> None:
    controller = RoleUpdateController(
        1,
        5,
        RoleUpdateConfig(
            mode="event",
            min_hold=1,
            max_hold=3,
            sensor_threshold=1.0,
            hysteresis_ratio=0.25,
        ),
    )

    _step(controller, 0.1, 0.0)
    event = _step(controller, 0.7, 2.0)
    held_high = _step(controller, 0.2, 4.0)
    _step(controller, 0.2, 4.0)  # low novelty clears the latch
    retriggered = _step(controller, 0.4, 6.0)

    assert event.update_mask.tolist() == [True]
    assert held_high.update_mask.tolist() == [False]
    assert retriggered.update_mask.tolist() == [True]


def test_switch_and_update_cost_are_explicit() -> None:
    controller = RoleUpdateController(
        1,
        5,
        RoleUpdateConfig(
            mode="every_step", update_penalty=0.2, switch_penalty=0.5
        ),
    )

    first = _step(controller, 0.0, 0.0)
    second = _step(controller, 1.0, 0.0)

    np.testing.assert_allclose(first.transition_cost, [0.2])
    np.testing.assert_allclose(second.switch_l1, [5.0])
    np.testing.assert_allclose(second.transition_cost, [2.7])


def test_event_scores_are_finite_for_initial_mask_and_mailbox_changes() -> None:
    sensor_controller = RoleUpdateController(
        1,
        5,
        RoleUpdateConfig(
            mode="event",
            sensor_threshold=0.5,
            use_hidden_novelty=False,
            use_mailbox_change=False,
        ),
    )
    first = sensor_controller.step(
        np.zeros((1, 5), dtype=np.float32),
        np.zeros((1, 1), dtype=np.float32),
        np.ones((1, 1), dtype=np.float32),
    )
    masked = sensor_controller.step(
        np.ones((1, 5), dtype=np.float32),
        np.zeros((1, 1), dtype=np.float32),
        np.zeros((1, 1), dtype=np.float32),
    )

    assert np.isfinite(first.event_score).all()
    assert first.event_score.tolist() == [0.0]
    assert first.initial_trigger.tolist() == [True]
    assert np.isfinite(masked.event_score).all()
    assert masked.event_score.tolist() == [1.0]
    assert masked.event_source_active.tolist() == [[True, False, False]]

    mailbox_controller = RoleUpdateController(
        1,
        5,
        RoleUpdateConfig(
            mode="event",
            use_sensor_novelty=False,
            use_hidden_novelty=False,
            use_mailbox_change=True,
        ),
    )
    common = (
        np.zeros((1, 5), dtype=np.float32),
        np.zeros((1, 1), dtype=np.float32),
        np.ones((1, 1), dtype=np.float32),
    )
    mailbox_controller.step(*common, mailbox_valid=np.asarray([[False]]))
    changed = mailbox_controller.step(*common, mailbox_valid=np.asarray([[True]]))

    assert changed.event_score.tolist() == [1.0]
    assert changed.event_source_active.tolist() == [[False, False, True]]


def test_role_update_candidate_grid_is_stable_and_rejects_invalid_values() -> None:
    candidates = role_update_candidates(
        [16, 4, 4],
        [1.0, 0.25],
        min_hold=1,
        max_hold=16,
        hysteresis_ratio=0.5,
        update_penalty=0.002,
        switch_penalty=0.001,
    )

    assert list(candidates) == [
        "every_step",
        "periodic_k4",
        "periodic_k16",
        "event_t0.25",
        "event_local_t0.25",
        "event_value_t0.25",
        "event_t1",
        "event_local_t1",
        "event_value_t1",
    ]
    assert candidates["periodic_k16"].interval == 16
    assert candidates["event_t0.25"].sensor_threshold == 0.25
    with pytest.raises(ValueError, match="greater than one"):
        role_update_candidates(
            [1],
            [0.25],
            min_hold=1,
            max_hold=16,
            hysteresis_ratio=0.5,
            update_penalty=0,
            switch_penalty=0,
        )
