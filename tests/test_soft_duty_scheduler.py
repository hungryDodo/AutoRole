from __future__ import annotations

import numpy as np
import torch

from autorole.sim.role_schedule import DutyCycleScheduler
from autorole.train.soft_duty_scheduler import StraightThroughDutyCycleScheduler


def test_straight_through_scheduler_is_exact_forward_for_seeded_trace() -> None:
    rng = np.random.default_rng(31)
    trace = rng.uniform(0.0, 1.0, size=(256, 7, 5)).astype(np.float32)
    trace[:4] = np.asarray([0.0, 1.0, 0.5, 0.25], dtype=np.float32)[:, None, None]
    exact = DutyCycleScheduler(7)
    surrogate = StraightThroughDutyCycleScheduler(7, temperature=0.1)

    for gates in trace:
        expected = exact.step(gates).active
        actual = surrogate.step(torch.from_numpy(gates)).detach().numpy().astype(bool)
        assert np.array_equal(actual, expected)


def test_straight_through_scheduler_preserves_finite_gate_gradients() -> None:
    scheduler = StraightThroughDutyCycleScheduler(2, temperature=0.1)
    gates = torch.full((8, 2, 5), 0.45, requires_grad=True)
    objective = torch.stack([scheduler.step(step) for step in gates]).sum()

    objective.backward()

    assert gates.grad is not None
    assert torch.isfinite(gates.grad).all()
    assert torch.count_nonzero(gates.grad).item() > 0
