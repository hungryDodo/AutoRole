from __future__ import annotations

import numpy as np
import pytest

import autorole.train.opportunity_pair_interaction_lifecycle as lifecycle
from autorole.train.opportunity_selector_model import schedule_sha256
from test_opportunity_pair_interaction_lifecycle import (
    FAIL_ACTION,
    PASS_ACTION,
    _unbound,
)


def _validate(result: dict) -> None:
    lifecycle.validate_unbound(
        result, {"on_pass": PASS_ACTION, "on_failure": FAIL_ACTION}
    )


def test_shift_gain_cannot_flip_pass_to_fail_without_nested_losses() -> None:
    attacked = _unbound(learned_offset=0.03)
    assert attacked["unbound_outcome"] == "PASS"
    learned_gain = attacked["metrics"]["learned_relative_gain"]
    forged_gain = learned_gain * 0.31
    attacked["schedule_temporal_shift"]["gains"] = [forged_gain] * 256
    attacked["metrics"]["schedule_shift_gain_p95"] = forged_gain
    attacked["metrics"]["gain_over_schedule_shift_p95"] = learned_gain - forged_gain
    attacked["metrics"]["schedule_shift_retained_positive_gain"] = 0.31
    attacked["checks"] = lifecycle.evaluate_gate_checks(
        attacked["metrics"], attacked["counts"]
    )
    attacked["unbound_outcome"] = "FAIL"
    attacked["unbound_scope_action"] = FAIL_ACTION
    with pytest.raises(ValueError, match="temporal-shift nested losses"):
        _validate(attacked)


def test_shift_gain_cannot_flip_fail_to_pass_without_nested_losses() -> None:
    attacked = _unbound(learned_offset=0.03, shift_retained=0.31)
    assert attacked["unbound_outcome"] == "FAIL"
    learned_gain = attacked["metrics"]["learned_relative_gain"]
    attacked["schedule_temporal_shift"]["gains"] = [0.0] * 256
    attacked["metrics"]["schedule_shift_gain_p95"] = 0.0
    attacked["metrics"]["gain_over_schedule_shift_p95"] = learned_gain
    attacked["metrics"]["schedule_shift_retained_positive_gain"] = 0.0
    attacked["checks"] = lifecycle.evaluate_gate_checks(
        attacked["metrics"], attacked["counts"]
    )
    attacked["unbound_outcome"] = "PASS"
    attacked["unbound_scope_action"] = PASS_ACTION
    with pytest.raises(ValueError, match="temporal-shift nested losses"):
        _validate(attacked)


def test_historical_cell_win_check_cannot_be_reintroduced() -> None:
    attacked = _unbound()
    attacked["checks"]["cell_wins"] = True
    with pytest.raises(ValueError, match="frozen thresholds"):
        _validate(attacked)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda shift: shift["cell_order"].reverse(),
        lambda shift: shift["per_cell_losses"][0].pop(),
        lambda shift: shift["per_cell_losses"][0].__setitem__(0, float("inf")),
        lambda shift: shift["per_cell_losses"][0].__setitem__(0, 9.0),
        lambda shift: shift["run_shifts"][0].__setitem__(
            "S1-ADL1",
            2 if shift["run_shifts"][0]["S1-ADL1"] == 1 else 1,
        ),
        lambda shift: shift["schedule_sha256"].__setitem__(0, "f" * 64),
    ],
)
def test_shift_nested_shape_order_loss_and_schedule_attacks_fail_closed(
    mutate,
) -> None:
    attacked = _unbound()
    mutate(attacked["schedule_temporal_shift"])
    with pytest.raises(ValueError, match="temporal-shift"):
        _validate(attacked)


def test_matching_offset_and_schedule_hash_still_require_seeded_offsets() -> None:
    attacked = _unbound()
    shift = attacked["schedule_temporal_shift"]
    offsets = dict(shift["run_shifts"][0])
    group = "S1-ADL1"
    offsets[group] = 2 if offsets[group] == 1 else 1
    learned = {
        name: np.asarray(values)
        for name, values in attacked["schedule_pair_indices_by_arm"]["learned"].items()
    }
    forged = {
        name: np.roll(values, offsets[name], axis=0)
        for name, values in learned.items()
    }
    shift["run_shifts"][0] = offsets
    shift["schedule_sha256"][0] = schedule_sha256(forged)
    with pytest.raises(ValueError, match="seeded offsets"):
        _validate(attacked)
