"""Tensorized exact-forward role transition for the no-fault training baseline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from autorole.train.soft_duty_scheduler import (
    StraightThroughDutyCycleScheduler,
    exact_forward_select,
    exact_forward_sigmoid,
)


@dataclass(frozen=True)
class TensorizedRoleOutput:
    active: torch.Tensor
    cached_messages: torch.Tensor
    cached_predictions: torch.Tensor
    predictions: torch.Tensor
    sensor_active: torch.Tensor
    payload_elements: torch.Tensor
    attempted_hops: torch.Tensor
    received_messages: torch.Tensor
    received_payload_elements: torch.Tensor
    mailbox_payload: torch.Tensor
    mailbox_age: torch.Tensor
    mailbox_valid: torch.Tensor
    mailbox_sender: torch.Tensor


class TensorizedRoleTransition:
    """Mirror environment cache/network/mailbox semantics with straight-through gates.

    This first slice intentionally models the deterministic zero-loss, zero-delay backend.
    Fault and delayed-delivery state require a separate parity contract.
    """

    def __init__(
        self,
        neighbors: np.ndarray,
        *,
        message_dim: int,
        mailbox_slots: int,
        mailbox_ttl: int = 4,
        temperature: float = 0.1,
    ):
        topology = np.asarray(neighbors, dtype=np.int64)
        if topology.ndim != 2 or topology.shape[0] <= 0:
            raise ValueError("neighbors must have shape [nodes,slots]")
        if message_dim <= 0 or mailbox_slots <= 0 or mailbox_ttl < 0:
            raise ValueError("invalid tensorized role transition dimensions")
        self.neighbors = topology.copy()
        self.node_count = int(topology.shape[0])
        self.message_dim = int(message_dim)
        self.mailbox_slots = int(mailbox_slots)
        self.mailbox_ttl = int(mailbox_ttl)
        self.temperature = float(temperature)
        self.scheduler = StraightThroughDutyCycleScheduler(
            self.node_count, temperature=temperature
        )
        self.reset()

    def reset(self) -> None:
        self.scheduler.reset()
        self._forced_action_mode: bool | None = None
        self._cached_messages: torch.Tensor | None = None
        self._cached_predictions: torch.Tensor | None = None
        self._mailbox_payload: torch.Tensor | None = None
        self._mailbox_age: torch.Tensor | None = None
        self._mailbox_valid: torch.Tensor | None = None
        self._mailbox_sender: torch.Tensor | None = None
        self._sensor_active: torch.Tensor | None = None

    def _initialize(self, gates: torch.Tensor) -> None:
        self._cached_messages = gates.new_zeros((self.node_count, self.message_dim))
        self._cached_predictions = gates.new_zeros(self.node_count)
        self._mailbox_payload = gates.new_zeros(
            (self.node_count, self.mailbox_slots, self.message_dim)
        )
        self._mailbox_age = gates.new_full(
            (self.node_count, self.mailbox_slots), 0.0
        )
        self._mailbox_valid = gates.new_zeros((self.node_count, self.mailbox_slots))
        self._mailbox_sender = torch.full(
            (self.node_count, self.mailbox_slots),
            0xFFFF,
            dtype=torch.int64,
            device=gates.device,
        )
        self._sensor_active = torch.ones(
            self.node_count, dtype=gates.dtype, device=gates.device
        )

    def observations(
        self,
        sensor: torch.Tensor,
        sensor_mask: torch.Tensor,
        *,
        meta_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build the actor-local observation represented by the current state."""

        if meta_dim < 4:
            raise ValueError("tensorized mailbox metadata requires at least four fields")
        if self._cached_messages is None:
            reference = sensor.new_zeros((self.node_count, 5))
            self._initialize(reference)
        assert self._sensor_active is not None
        assert self._mailbox_payload is not None
        assert self._mailbox_valid is not None
        assert self._mailbox_age is not None
        active = self._sensor_active.unsqueeze(-1).expand_as(sensor)
        observed_sensor = exact_forward_select(active, sensor, torch.zeros_like(sensor))
        observed_mask = exact_forward_select(
            active, sensor_mask, torch.zeros_like(sensor_mask)
        )
        metadata = sensor.new_zeros(
            (self.node_count, self.mailbox_slots, meta_dim)
        )
        metadata[..., 0] = self._mailbox_valid * (127.0 / 128.0)
        metadata[..., 1] = (self._mailbox_age / 16.0).clamp(0.0, 127.0 / 128.0)
        metadata[..., 2] = 127.0 / 128.0
        for slot in range(self.mailbox_slots):
            metadata[:, slot, 3] = ((slot + 1) * 127 // self.mailbox_slots) / 128.0
        return observed_sensor, observed_mask, self._mailbox_payload, metadata

    def _validate(
        self, gates: torch.Tensor, messages: torch.Tensor, tasks: torch.Tensor
    ) -> None:
        if gates.shape != (self.node_count, 5):
            raise ValueError("gates must have shape [nodes,5]")
        if messages.shape != (self.node_count, self.message_dim):
            raise ValueError("messages must have shape [nodes,message_dim]")
        if tasks.shape != (self.node_count,):
            raise ValueError("tasks must have shape [nodes]")
        values = (gates, messages, tasks)
        if any(value.device != gates.device or value.dtype != gates.dtype for value in values):
            raise ValueError("tensorized role inputs must share dtype and device")
        if any(not torch.isfinite(value).all() for value in values):
            raise ValueError("tensorized role inputs must be finite")
        if torch.any(gates < 0.0) or torch.any(gates > 1.0):
            raise ValueError("tensorized role gates must be in [0,1]")

    def _active_actions(
        self, gates: torch.Tensor, forced_active: torch.Tensor | None
    ) -> torch.Tensor:
        forced_mode = forced_active is not None
        if self._forced_action_mode is None:
            self._forced_action_mode = forced_mode
        elif self._forced_action_mode != forced_mode:
            raise ValueError("forced and scheduled action modes cannot mix before reset")
        if forced_active is None:
            return self.scheduler.step(gates)
        if (
            forced_active.shape != gates.shape
            or forced_active.dtype != gates.dtype
            or forced_active.device != gates.device
            or not torch.isfinite(forced_active).all()
            or not torch.all((forced_active == 0.0) | (forced_active == 1.0))
        ):
            raise ValueError("forced actions must be hard bits matching the role gates")
        return forced_active

    def _payload_masks(
        self, message_gates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        payload_elements = torch.ceil(message_gates * self.message_dim).to(torch.int64)
        payload_elements = payload_elements.clamp(0, self.message_dim)
        indices = torch.arange(
            self.message_dim, device=message_gates.device, dtype=message_gates.dtype
        )
        hard_elements = (
            indices.unsqueeze(0) < payload_elements.unsqueeze(-1)
        ).to(message_gates.dtype)
        element_mask = exact_forward_sigmoid(
            hard_elements,
            (
                message_gates.unsqueeze(-1) * self.message_dim
                - indices.unsqueeze(0)
                - 0.5
            )
            / self.temperature,
        )
        hard_nonzero = (payload_elements > 0).to(message_gates.dtype)
        nonzero = exact_forward_sigmoid(
            hard_nonzero,
            (message_gates * self.message_dim - 0.5) / self.temperature,
        )
        return payload_elements, element_mask, nonzero

    def _delivery_slot(self, receiver: int, sender: int) -> int:
        assert self._mailbox_sender is not None
        assert self._mailbox_valid is not None
        assert self._mailbox_age is not None
        sender_row = self._mailbox_sender[receiver].detach()
        valid_row = self._mailbox_valid[receiver].detach()
        matches = torch.nonzero(sender_row == sender).flatten()
        if matches.numel():
            return int(matches[0])
        empty = torch.nonzero(valid_row == 0).flatten()
        if empty.numel():
            return int(empty[0])
        return int(torch.argmax(self._mailbox_age[receiver].detach()))

    def _canonicalize_mailbox(self) -> None:
        """Match firmware's compact ascending-sender mailbox representation."""

        assert self._mailbox_payload is not None
        assert self._mailbox_age is not None
        assert self._mailbox_valid is not None
        assert self._mailbox_sender is not None
        payload = self._mailbox_payload.new_zeros(self._mailbox_payload.shape)
        age = self._mailbox_age.new_zeros(self._mailbox_age.shape)
        valid = self._mailbox_valid.new_zeros(self._mailbox_valid.shape)
        sender = torch.full_like(self._mailbox_sender, 0xFFFF)
        for receiver in range(self.node_count):
            active = torch.nonzero(
                self._mailbox_valid[receiver].detach() > 0.5
            ).flatten()
            if not active.numel():
                continue
            order = torch.argsort(self._mailbox_sender[receiver, active])
            active = active[order]
            count = int(active.numel())
            payload[receiver, :count] = self._mailbox_payload[receiver, active]
            age[receiver, :count] = self._mailbox_age[receiver, active]
            valid[receiver, :count] = self._mailbox_valid[receiver, active]
            sender[receiver, :count] = self._mailbox_sender[receiver, active]
        self._mailbox_payload = payload
        self._mailbox_age = age
        self._mailbox_valid = valid
        self._mailbox_sender = sender

    def step(
        self,
        gates: torch.Tensor,
        messages: torch.Tensor,
        tasks: torch.Tensor,
        *,
        forced_active: torch.Tensor | None = None,
    ) -> TensorizedRoleOutput:
        self._validate(gates, messages, tasks)
        if self._cached_messages is None:
            self._initialize(gates)
        assert self._cached_messages is not None
        assert self._cached_predictions is not None
        assert self._mailbox_payload is not None
        assert self._mailbox_age is not None
        assert self._mailbox_valid is not None
        assert self._mailbox_sender is not None

        active = self._active_actions(gates, forced_active)
        compute = active[:, 2]
        compute_rows = compute.unsqueeze(-1).expand_as(messages)
        self._cached_messages = exact_forward_select(
            compute_rows, messages, self._cached_messages
        )
        self._cached_predictions = exact_forward_select(
            compute, tasks, self._cached_predictions
        )
        payload_elements, element_mask, payload_nonzero = self._payload_masks(gates[:, 3])
        send = active[:, 3] * payload_nonzero
        receive = active[:, 1]
        predictions = exact_forward_select(
            active[:, 4], self._cached_predictions, torch.zeros_like(self._cached_predictions)
        )
        sensor_active = active[:, 0]
        self._sensor_active = sensor_active
        transmitted = self._cached_messages * element_mask

        active_slots = self._mailbox_valid.detach() > 0.5
        self._mailbox_age = torch.where(
            active_slots,
            (self._mailbox_age + 1.0).clamp(max=255.0),
            self._mailbox_age,
        )
        self._mailbox_valid = (
            (self._mailbox_age <= self.mailbox_ttl).to(gates.dtype)
            * self._mailbox_valid
        )
        self._canonicalize_mailbox()
        attempted = gates.new_zeros(self.node_count)
        received = gates.new_zeros(self.node_count)
        received_payload = gates.new_zeros(self.node_count)
        for receiver in range(self.node_count):
            for sender_raw in self.neighbors[receiver]:
                sender = int(sender_raw)
                if sender < 0:
                    continue
                delivery = send[sender] * receive[receiver]
                attempted = attempted.index_add(
                    0,
                    torch.tensor([sender], device=gates.device),
                    delivery.reshape(1),
                )
                received = received.index_add(
                    0,
                    torch.tensor([receiver], device=gates.device),
                    delivery.reshape(1),
                )
                received_payload = received_payload.index_add(
                    0,
                    torch.tensor([receiver], device=gates.device),
                    (delivery * payload_elements[sender].to(gates.dtype)).reshape(1),
                )
                slot = self._delivery_slot(receiver, sender)
                payload = self._mailbox_payload.clone()
                delivery_row = delivery.expand_as(transmitted[sender])
                previous_payload = payload[receiver, slot].clone()
                payload[receiver, slot] = exact_forward_select(
                    delivery_row, transmitted[sender], previous_payload
                )
                self._mailbox_payload = payload
                if bool(delivery.detach() > 0.5):
                    self._mailbox_age[receiver, slot] = 0.0
                    self._mailbox_valid[receiver, slot] = 1.0
                    self._mailbox_sender[receiver, slot] = sender
            self._canonicalize_mailbox()

        return TensorizedRoleOutput(
            active=active,
            cached_messages=self._cached_messages,
            cached_predictions=self._cached_predictions,
            predictions=predictions,
            sensor_active=sensor_active,
            payload_elements=payload_elements,
            attempted_hops=attempted,
            received_messages=received,
            received_payload_elements=received_payload,
            mailbox_payload=self._mailbox_payload,
            mailbox_age=self._mailbox_age,
            mailbox_valid=self._mailbox_valid,
            mailbox_sender=self._mailbox_sender,
        )


__all__ = ["TensorizedRoleOutput", "TensorizedRoleTransition"]
