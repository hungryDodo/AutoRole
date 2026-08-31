from __future__ import annotations

from autorole.experiment.persistent_signed_legal_control import (
    LegalAttemptRegulator,
    legal_current_trigger,
)


def test_historical_legal_current_trigger_has_exact_gap_refresh_and_cap() -> None:
    regulator = LegalAttemptRegulator(2)
    prior = None
    attempts = []
    for step in range(64):
        status = regulator.status(1)
        if legal_current_trigger(
            sample_q7=10,
            prior_attempt_q7=prior,
            step=step,
            status=status,
            delta_q7=31,
            refresh_age_steps=12,
            minimum_gap_steps=6,
            attempt_cap=6,
        ):
            regulator.record(1, step, gap=6, cap=6)
            attempts.append(step)
            prior = 10
    assert attempts == [0, 12, 24, 36, 48, 60]
    assert regulator.status(1).attempts == 6
    assert not legal_current_trigger(
        sample_q7=127,
        prior_attempt_q7=10,
        step=63,
        status=regulator.status(1),
        delta_q7=31,
        refresh_age_steps=12,
        minimum_gap_steps=6,
        attempt_cap=6,
    )

    gap = LegalAttemptRegulator(2)
    gap.record(1, 0, gap=6, cap=6)
    for step in range(1, 6):
        assert not legal_current_trigger(
            sample_q7=127,
            prior_attempt_q7=0,
            step=step,
            status=gap.status(1),
            delta_q7=31,
            refresh_age_steps=12,
            minimum_gap_steps=6,
            attempt_cap=6,
        )
    assert legal_current_trigger(
        sample_q7=127,
        prior_attempt_q7=0,
        step=6,
        status=gap.status(1),
        delta_q7=31,
        refresh_age_steps=12,
        minimum_gap_steps=6,
        attempt_cap=6,
    )
