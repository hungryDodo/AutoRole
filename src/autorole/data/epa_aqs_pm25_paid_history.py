"""Acquired-only hourly windows for the exploratory EPA monitoring successor.

This is not a decoder: a paid-sample mean is not the evaluator's raw rolling
truth. The controller receives a copied past-only view; only the environment
adapter sees the raw trace. No current unselected availability is disclosed.
The transport here is ideal centralized delivery, not a radio or role model.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Callable, Sequence

import numpy as np


def _integer(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def _readonly(value: np.ndarray) -> np.ndarray:
    result = value.copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class PaidView:
    hours: np.ndarray
    values: np.ndarray
    attempted: np.ndarray
    total_attempts: int
    total_successes: int

    @property
    def known_counts(self) -> np.ndarray:
        return np.isfinite(self.values).sum(axis=0)

    @property
    def paid_sample_mean(self) -> np.ndarray:
        """Descriptive mean of acquired values, NEVER a full-window truth."""
        counts = self.known_counts
        return np.divide(np.nansum(self.values, axis=0), counts,
                         out=np.full(counts.shape, np.nan), where=counts > 0)


class PaidWindow:
    """An initially empty acquisition window; a new object starts each split.

    Every calendar hour must be advanced once, including missing-source hours.
    This forces the caller to charge failed attempts and expire old observations.
    Only K selected observations enter advance, not an entire source-data row.
    """

    def __init__(self, *, nodes: int, budget: int, window: int = 24) -> None:
        self.nodes = _integer(nodes, 'nodes', minimum=1)
        self.budget = _integer(budget, 'budget', minimum=1)
        self.window = _integer(window, 'window', minimum=1)
        if self.budget > self.nodes:
            raise ValueError('budget exceeds nodes')
        self._next_hour = 0
        self._values = np.full((self.window, self.nodes), np.nan)
        self._attempted = np.zeros((self.window, self.nodes), dtype=bool)
        self._attempts = self._successes = 0

    def view(self) -> PaidView:
        return PaidView(
            _readonly(np.arange(self._next_hour - self.window, self._next_hour)),
            _readonly(self._values), _readonly(self._attempted),
            self._attempts, self._successes,
        )

    def checked_nodes(self, selected: Sequence[int]) -> tuple[int, ...]:
        nodes = tuple(_integer(node, 'selected node') for node in selected)
        if len(nodes) != self.budget or len(set(nodes)) != self.budget or max(nodes) >= self.nodes:
            raise ValueError('selection must contain exactly K distinct in-range nodes')
        return nodes

    def advance(self, hour: int, selected: Sequence[int], observations: Sequence[float]) -> None:
        if _integer(hour, 'hour') != self._next_hour:
            raise ValueError('hours must be consecutive from zero; reset at split boundaries')
        nodes = self.checked_nodes(selected)
        if np.iscomplexobj(observations):
            raise ValueError('observations must be real')
        values = np.asarray(observations, dtype=float)
        if values.shape != (self.budget,) or np.isinf(values).any():
            raise ValueError('selected observations must be K finite values or missing NaNs')
        # All validation precedes mutation. NaN means failed acquisition, not free sleep.
        self._values[:-1] = self._values[1:]
        self._attempted[:-1] = self._attempted[1:]
        self._values[-1] = np.nan
        self._attempted[-1] = False
        self._values[-1, list(nodes)] = values
        self._attempted[-1, list(nodes)] = True
        self._attempts += self.budget
        self._successes += int(np.isfinite(values).sum())
        self._next_hour += 1


@dataclass(frozen=True)
class PaidReplay:
    values: np.ndarray
    attempted: np.ndarray
    final_view: PaidView

    @property
    def total_attempts(self) -> int:
        return self.final_view.total_attempts


def replay_paid_history(
    raw_values: np.ndarray, *, budget: int,
    policy: Callable[[int, PaidView], Sequence[int]], window: int = 24,
) -> PaidReplay:
    """Environment adapter: decide BEFORE acquiring the selected hourly values.

    The policy must not close over evaluator data; intervention tests verify this
    convention for each actual controller. Returned arrays retain only paid data.
    No validation/branch based on hidden raw values or missingness occurs here.
    """
    raw = np.asarray(raw_values)
    if raw.ndim != 2 or raw.shape[0] == 0:
        raise ValueError('raw trace must be a nonempty hour-by-node matrix')
    history = PaidWindow(nodes=raw.shape[1], budget=budget, window=window)
    acquired = np.full(raw.shape, np.nan)
    attempted = np.zeros(raw.shape, dtype=bool)
    for hour in range(len(raw)):
        nodes = history.checked_nodes(policy(hour, history.view()))
        observations = raw[hour, list(nodes)]
        history.advance(hour, nodes, observations)
        acquired[hour, list(nodes)] = observations
        attempted[hour, list(nodes)] = True
    return PaidReplay(_readonly(acquired), _readonly(attempted), history.view())
