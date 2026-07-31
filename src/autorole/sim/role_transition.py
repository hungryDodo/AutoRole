"""Low-cost periodic and event-triggered role/gate hold controllers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RoleUpdateConfig:
    mode: str = "every_step"
    interval: int = 1
    min_hold: int = 1
    max_hold: int = 16
    sensor_threshold: float = 0.25
    hidden_threshold: float = 0.25
    hysteresis_ratio: float = 0.5
    use_sensor_novelty: bool = True
    use_sensor_mask_change: bool = True
    use_hidden_novelty: bool = True
    use_mailbox_change: bool = True
    update_penalty: float = 0.0
    switch_penalty: float = 0.0

    def validate(self) -> None:
        if self.mode not in {"every_step", "periodic", "event", "hybrid"}:
            raise ValueError("role update mode must be every_step, periodic, event, or hybrid")
        if min(self.interval, self.min_hold, self.max_hold) <= 0:
            raise ValueError("role update intervals must be positive")
        if self.min_hold > self.max_hold:
            raise ValueError("min_hold cannot exceed max_hold")
        values = (
            self.sensor_threshold,
            self.hidden_threshold,
            self.update_penalty,
            self.switch_penalty,
        )
        if min(values) < 0 or not 0.0 <= self.hysteresis_ratio <= 1.0:
            raise ValueError("role thresholds/penalties must be non-negative and hysteresis in [0,1]")
        if self.mode in {"event", "hybrid"} and not any(
            (self.use_sensor_novelty, self.use_hidden_novelty, self.use_mailbox_change)
        ):
            raise ValueError("event role updates require at least one enabled trigger source")


@dataclass(frozen=True)
class RoleUpdateDecision:
    gates: np.ndarray
    update_mask: np.ndarray
    event_score: np.ndarray
    age: np.ndarray
    switch_l1: np.ndarray
    transition_cost: np.ndarray
    initial_trigger: np.ndarray
    event_trigger: np.ndarray
    periodic_trigger: np.ndarray
    max_hold_trigger: np.ndarray
    event_source_active: np.ndarray


class RoleUpdateController:
    """Hold gates between cheap local novelty checks.

    This controller is deterministic and evaluation-safe. PPO must mask held steps in
    its likelihood objective before this can become a train-time action schedule.
    """

    def __init__(self, node_count: int, gate_count: int, config: RoleUpdateConfig):
        if min(node_count, gate_count) <= 0:
            raise ValueError("node and gate counts must be positive")
        config.validate()
        self.config = config
        self.node_count = int(node_count)
        self.gate_count = int(gate_count)
        self.reset()

    def reset(self) -> None:
        self._initialized = False
        self._gates = np.zeros((self.node_count, self.gate_count), dtype=np.float32)
        self._age = np.zeros(self.node_count, dtype=np.int64)
        self._latched = np.zeros(self.node_count, dtype=bool)
        self._sensor: np.ndarray | None = None
        self._sensor_mask: np.ndarray | None = None
        self._hidden: np.ndarray | None = None
        self._mailbox_valid: np.ndarray | None = None

    @staticmethod
    def _max_change(current: np.ndarray, previous: np.ndarray | None) -> np.ndarray:
        if previous is None:
            return np.zeros(current.shape[0], dtype=np.float32)
        axes = tuple(range(1, current.ndim))
        return np.max(np.abs(current - previous), axis=axes).astype(np.float32)

    def _event_score(
        self,
        sensor: np.ndarray,
        sensor_mask: np.ndarray,
        hidden: np.ndarray | None,
        mailbox_valid: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._sensor is None:
            sensor_change = np.zeros(self.node_count, dtype=np.float32)
        elif self.config.use_sensor_mask_change:
            sensor_change = self._max_change(
                sensor * sensor_mask, self._sensor * self._sensor_mask
            )
            mask_change = np.any(
                sensor_mask != self._sensor_mask,
                axis=tuple(range(1, sensor_mask.ndim)),
            )
            sensor_change = np.where(
                mask_change,
                max(self.config.sensor_threshold, 1e-12),
                sensor_change,
            )
        else:
            common = sensor_mask * self._sensor_mask
            axes = tuple(range(1, sensor.ndim))
            sensor_change = np.max(
                np.abs((sensor - self._sensor) * common), axis=axes
            ).astype(np.float32)
            no_common = ~np.any(common > 0, axis=tuple(range(1, common.ndim)))
            sensor_change[no_common] = 0.0
        sensor_score = (
            sensor_change / max(self.config.sensor_threshold, 1e-12)
            if self.config.use_sensor_novelty
            else np.zeros(self.node_count, dtype=np.float32)
        )
        hidden_score = np.zeros(self.node_count, dtype=np.float32)
        if self.config.use_hidden_novelty and hidden is not None:
            hidden_score = self._max_change(hidden, self._hidden) / max(
                self.config.hidden_threshold, 1e-12
            )
        mailbox_score = np.zeros(self.node_count, dtype=np.float32)
        if (
            self.config.use_mailbox_change
            and mailbox_valid is not None
            and self._mailbox_valid is not None
        ):
            changed = np.any(
                mailbox_valid != self._mailbox_valid,
                axis=tuple(range(1, mailbox_valid.ndim)),
            )
            mailbox_score[changed] = 1.0
        sources = np.stack(
            [sensor_score >= 1.0, hidden_score >= 1.0, mailbox_score >= 1.0], axis=-1
        )
        return np.maximum.reduce([sensor_score, hidden_score, mailbox_score]), sources

    def step(
        self,
        proposed_gates: np.ndarray,
        sensor: np.ndarray,
        sensor_mask: np.ndarray,
        *,
        hidden: np.ndarray | None = None,
        mailbox_valid: np.ndarray | None = None,
    ) -> RoleUpdateDecision:
        proposed = np.asarray(proposed_gates, dtype=np.float32)
        sensor = np.asarray(sensor, dtype=np.float32)
        sensor_mask = np.asarray(sensor_mask, dtype=np.float32)
        if proposed.shape != (self.node_count, self.gate_count):
            raise ValueError("proposed gates have the wrong shape")
        if sensor.shape != sensor_mask.shape or sensor.shape[0] != self.node_count:
            raise ValueError("sensor and mask must share [nodes, ...] shape")
        if not np.isfinite(proposed).all() or np.any(proposed < 0) or np.any(proposed > 1):
            raise ValueError("proposed gates must be finite and in [0, 1]")
        hidden_array = None if hidden is None else np.asarray(hidden, dtype=np.float32)
        mailbox_array = None if mailbox_valid is None else np.asarray(mailbox_valid)
        was_initialized = self._initialized
        if self._initialized:
            self._age += 1
        score, event_sources = self._event_score(
            sensor, sensor_mask, hidden_array, mailbox_array
        )
        high = score >= 1.0
        low = score <= self.config.hysteresis_ratio
        self._latched[low] = False
        event_condition = high & ~self._latched & (self._age >= self.config.min_hold)
        initial_trigger = np.full(self.node_count, not self._initialized, dtype=bool)
        periodic_trigger = np.zeros(self.node_count, dtype=bool)
        max_hold_trigger = np.zeros(self.node_count, dtype=bool)
        mode = self.config.mode
        if not self._initialized or mode == "every_step":
            update = np.ones(self.node_count, dtype=bool)
        elif mode == "periodic":
            periodic_trigger = self._age >= self.config.interval
            update = periodic_trigger
        elif mode == "event":
            max_hold_trigger = self._age >= self.config.max_hold
            update = event_condition | max_hold_trigger
        else:
            periodic_trigger = self._age >= self.config.interval
            max_hold_trigger = self._age >= self.config.max_hold
            update = event_condition | periodic_trigger | max_hold_trigger
        event_trigger = (
            event_condition
            if mode in {"event", "hybrid"}
            else np.zeros(self.node_count, dtype=bool)
        )
        previous = self._gates.copy()
        self._gates[update] = proposed[update]
        switch = np.abs(self._gates - previous).sum(axis=1)
        if not self._initialized:
            switch.fill(0.0)
        self._age[update] = 0
        self._latched[update & high & was_initialized] = True
        self._initialized = True
        self._sensor = sensor.copy()
        self._sensor_mask = sensor_mask.copy()
        self._hidden = None if hidden_array is None else hidden_array.copy()
        self._mailbox_valid = None if mailbox_array is None else mailbox_array.copy()
        transition_cost = (
            self.config.update_penalty * update.astype(np.float32)
            + self.config.switch_penalty * switch
        )
        return RoleUpdateDecision(
            gates=self._gates.copy(),
            update_mask=update,
            event_score=score,
            age=self._age.copy(),
            switch_l1=switch,
            transition_cost=transition_cost,
            initial_trigger=initial_trigger,
            event_trigger=event_trigger,
            periodic_trigger=periodic_trigger,
            max_hold_trigger=max_hold_trigger,
            event_source_active=event_sources,
        )


__all__ = ["RoleUpdateConfig", "RoleUpdateController", "RoleUpdateDecision"]
