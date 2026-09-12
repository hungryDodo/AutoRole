"""Bounded, source-free set decoder for :mod:`local_receipt_history` snapshots."""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn

from .local_receipt_history import LocalReceiptSnapshot


@dataclass(frozen=True)
class LocalSetBatch:
    """Padded local-only inputs; receipt IDs are deliberately absent."""

    own_features: Tensor
    receipt_tokens: Tensor
    receipt_mask: Tensor


def snapshot_batch(
    snapshots: Sequence[LocalReceiptSnapshot], payload_dim: int, max_receipts: int | None = None,
    *, device: torch.device | str | None = None, dtype: torch.dtype = torch.float32,
) -> LocalSetBatch:
    """Convert snapshots into masked tensors without exposing source identifiers.

    Own features are ``[prior, current, prior_known, current_known, log1p(prior_age)]``;
    receipt tokens are ``[payload, prior, log1p(pre_receipt_age), prior_known]``.
    """
    if not _positive_int(payload_dim) or not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise ValueError("payload_dim and dtype must be positive/floating")
    if max_receipts is not None and not _nonnegative_int(max_receipts):
        raise ValueError("max_receipts must be a non-negative integer")
    items = tuple(snapshots)
    if not items:
        raise ValueError("snapshots must be non-empty")
    capacity = max(s.received_count for s in items) if max_receipts is None else max_receipts
    own = torch.zeros((len(items), 2 * payload_dim + 3), device=device, dtype=dtype)
    tokens = torch.zeros((len(items), capacity, 2 * payload_dim + 2), device=device, dtype=dtype)
    mask = torch.zeros((len(items), capacity), device=device, dtype=torch.bool)
    for row, snapshot in enumerate(items):
        _check_snapshot(snapshot, payload_dim, capacity)
        prior_known, current_known = snapshot.own_prior_known, snapshot.own_current_known
        if prior_known:
            own[row, :payload_dim] = torch.as_tensor(snapshot.own_prior_value, device=device, dtype=dtype)
        if current_known:
            own[row, payload_dim:2 * payload_dim] = torch.as_tensor(snapshot.own_current_value, device=device, dtype=dtype)
        own[row, -3:] = torch.tensor(
            (prior_known, current_known, math.log1p(snapshot.own_prior_age) if prior_known else 0.0), device=device, dtype=dtype
        )
        count = snapshot.received_count
        if count:
            raw = torch.as_tensor(snapshot.received_tokens, device=device, dtype=dtype)
            tokens[row, :count, :payload_dim] = raw[:, :payload_dim]
            known = raw[:, -1].to(dtype=torch.bool)
            tokens[row, :count, payload_dim:2 * payload_dim] = torch.where(
                known.unsqueeze(1), raw[:, payload_dim:2 * payload_dim], torch.zeros_like(raw[:, payload_dim:2 * payload_dim])
            )
            tokens[row, :count, -2] = torch.where(known, torch.log1p(raw[:, -2]), torch.zeros_like(raw[:, -2]))
            tokens[row, :count, -1] = raw[:, -1]
            mask[row, :count] = True
    return LocalSetBatch(own, tokens, mask)


class LocalSetDecoder(nn.Module):
    """Shared receipt encoder with direct or externally-stateful GRU heads.

    ``prediction_mode='hold_residual'`` learns a correction to the safe local
    prior, while retaining the exact-current-observation reporting guarantee.
    """

    def __init__(self, payload_dim: int, hidden_dim: int, *, mode: str = "gru", element_dim: int | None = None,
                 prediction_mode: str = "absolute", zero_head: bool = False) -> None:
        super().__init__()
        if not _positive_int(payload_dim) or not _positive_int(hidden_dim):
            raise ValueError("payload_dim and hidden_dim must be positive integers")
        if element_dim is None:
            element_dim = hidden_dim
        if not _positive_int(element_dim) or mode not in {"direct", "gru"}:
            raise ValueError("element_dim must be positive and mode must be 'direct' or 'gru'")
        if not isinstance(prediction_mode, str) or prediction_mode not in {"absolute", "hold_residual"}:
            raise ValueError("prediction_mode must be 'absolute' or 'hold_residual'")
        if type(zero_head) is not bool:
            raise ValueError("zero_head must be a boolean")
        self.payload_dim, self.hidden_dim, self.mode = payload_dim, hidden_dim, mode
        self.prediction_mode, self.zero_head = prediction_mode, zero_head
        own_dim, token_dim = 2 * payload_dim + 3, 2 * payload_dim + 2
        self.element = nn.Sequential(nn.Linear(token_dim, element_dim), nn.ReLU(), nn.Linear(element_dim, element_dim), nn.ReLU())
        # Explicit count and empty indicator distinguish an empty set from a zero sum.
        self.context = nn.Sequential(nn.Linear(own_dim + element_dim + 2, hidden_dim), nn.ReLU())
        self.head = nn.Linear(hidden_dim, payload_dim)
        self.cell = nn.GRUCell(hidden_dim, hidden_dim) if mode == "gru" else None
        if zero_head:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, batch: LocalSetBatch, state: Tensor | None = None, reset: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        own, tokens, mask = _checked_batch(batch, self.payload_dim)
        size = own.shape[0]
        if reset is None:
            reset = torch.zeros(size, device=own.device, dtype=torch.bool)
        if reset.dtype != torch.bool or reset.shape != (size,) or reset.device != own.device:
            raise ValueError("reset must be a batch-length boolean tensor on the input device")
        # Mask before *any* learned transform: invalid padding cannot affect values or gradients.
        safe_tokens = torch.where(mask.unsqueeze(-1), tokens, torch.zeros_like(tokens))
        encoded = self.element(safe_tokens) * mask.unsqueeze(-1).to(dtype=own.dtype)
        count = mask.sum(dim=1, keepdim=True).to(dtype=own.dtype)
        pooled = encoded.sum(dim=1)
        features = self.context(torch.cat((own, pooled, count, (count == 0).to(dtype=own.dtype)), dim=1))
        if self.mode == "direct":
            if state is not None:
                raise ValueError("direct mode does not accept recurrent state")
            latent, next_state = features, None
        else:
            if state is None:
                state = torch.zeros(size, self.hidden_dim, device=own.device, dtype=own.dtype)
            if state.shape != (size, self.hidden_dim) or state.device != own.device or state.dtype != own.dtype or not torch.isfinite(state).all():
                raise ValueError("state must be finite with shape (batch, hidden_dim), input device and dtype")
            prior = torch.where(reset.unsqueeze(1), torch.zeros_like(state), state)
            next_state = self.cell(features, prior)
            latent = next_state
        predicted = self.head(latent)
        if self.prediction_mode == "hold_residual":
            predicted = own[:, :self.payload_dim] + predicted
        # A current local observation is a required exact reporter output, not a learned approximation.
        current_known = own[:, 2 * self.payload_dim + 1].to(dtype=torch.bool)
        prediction = torch.where(current_known.unsqueeze(1), own[:, self.payload_dim:2 * self.payload_dim], predicted)
        return prediction, next_state

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def _checked_batch(batch: LocalSetBatch, payload_dim: int) -> tuple[Tensor, Tensor, Tensor]:
    if not isinstance(batch, LocalSetBatch):
        raise TypeError("batch must be LocalSetBatch")
    own, tokens, mask = batch.own_features, batch.receipt_tokens, batch.receipt_mask
    if any(not isinstance(value, Tensor) for value in (own, tokens, mask)):
        raise TypeError("batch fields must be tensors")
    if own.ndim != 2 or own.shape[1] != 2 * payload_dim + 3 or not own.dtype.is_floating_point:
        raise ValueError("own_features must be floating (batch, 2*payload_dim+3)")
    if tokens.ndim != 3 or tokens.shape[:2] != mask.shape or tokens.shape[0] != own.shape[0] or tokens.shape[2] != 2 * payload_dim + 2:
        raise ValueError("receipt tensors have incompatible shapes")
    if not tokens.dtype.is_floating_point or mask.dtype != torch.bool or tokens.device != own.device or mask.device != own.device or tokens.dtype != own.dtype:
        raise ValueError("batch tensors must share floating dtype/device; mask must be boolean")
    prior_known, current_known = own[:, -3], own[:, -2]
    if not _binary(prior_known) or not _binary(current_known):
        raise ValueError("own known masks must be exactly zero or one")
    if (not torch.isfinite(own[:, :payload_dim][prior_known.bool()]).all()
            or not torch.isfinite(own[:, payload_dim:2 * payload_dim][current_known.bool()]).all()
            or not torch.isfinite(own[:, -1][prior_known.bool()]).all()
            or (own[:, -1][prior_known.bool()] < 0).any()):
        raise ValueError("known own values and ages must be finite and non-negative")
    token_known = tokens[:, :, -1]
    valid_known = token_known[mask]
    if not _binary(valid_known):
        raise ValueError("receipt known masks must be exactly zero or one")
    valid_payload = tokens[:, :, :payload_dim][mask]
    valid_prior = tokens[:, :, payload_dim:2 * payload_dim][mask]
    valid_age = tokens[:, :, -2][mask]
    known = (token_known == 1) & mask
    if (not torch.isfinite(valid_payload).all() or not torch.isfinite(valid_prior[known[mask]]).all()
            or not torch.isfinite(valid_age[known[mask]]).all() or (valid_age[known[mask]] < 0).any()):
        raise ValueError("valid receipt tokens must have finite payloads and known prior fields")
    safe_own = own.clone()
    safe_own[:, :payload_dim] = torch.where(prior_known.bool().unsqueeze(1), own[:, :payload_dim], torch.zeros_like(own[:, :payload_dim]))
    safe_own[:, payload_dim:2 * payload_dim] = torch.where(current_known.bool().unsqueeze(1), own[:, payload_dim:2 * payload_dim], torch.zeros_like(own[:, payload_dim:2 * payload_dim]))
    safe_own[:, -1] = torch.where(prior_known.bool(), own[:, -1], torch.zeros_like(own[:, -1]))
    safe_tokens = tokens.clone()
    safe_tokens[:, :, payload_dim:2 * payload_dim] = torch.where(known.unsqueeze(-1), tokens[:, :, payload_dim:2 * payload_dim], torch.zeros_like(tokens[:, :, payload_dim:2 * payload_dim]))
    safe_tokens[:, :, -2] = torch.where(known, tokens[:, :, -2], torch.zeros_like(tokens[:, :, -2]))
    return safe_own, safe_tokens, mask


def _check_snapshot(snapshot: object, payload_dim: int, capacity: int) -> None:
    if (not isinstance(snapshot, LocalReceiptSnapshot) or not _nonnegative_int(snapshot.received_count)
            or snapshot.received_count > capacity or type(snapshot.own_prior_known) is not bool
            or type(snapshot.own_current_known) is not bool):
        raise ValueError("snapshot or receipt capacity is invalid")
    if (np.iscomplexobj(snapshot.own_prior_value) or np.iscomplexobj(snapshot.own_current_value)
            or np.iscomplexobj(snapshot.received_tokens)):
        raise ValueError("snapshot values must be real")
    if snapshot.received_tokens.shape != (snapshot.received_count, 2 * payload_dim + 2):
        raise ValueError("snapshot receipt shape is invalid")
    if snapshot.own_prior_value.shape != (payload_dim,) or snapshot.own_current_value.shape != (payload_dim,):
        raise ValueError("snapshot own-value shape is invalid")
    if snapshot.own_prior_known and not torch.isfinite(torch.as_tensor(snapshot.own_prior_value)).all():
        raise ValueError("known own prior must be finite")
    if snapshot.own_current_known and not torch.isfinite(torch.as_tensor(snapshot.own_current_value)).all():
        raise ValueError("known own current must be finite")
    if snapshot.received_count:
        known = snapshot.received_tokens[:, -1]
        if not np.isin(known, (0.0, 1.0)).all() or not np.isfinite(snapshot.received_tokens[:, :payload_dim]).all():
            raise ValueError("receipt payloads and known masks are invalid")
        selected = snapshot.received_tokens[known.astype(bool), payload_dim:]
        if not np.isfinite(selected).all() or (selected[:, -2] < 0).any():
            raise ValueError("known receipt prior fields must be finite with non-negative age")
    if snapshot.own_prior_known and (not isinstance(snapshot.own_prior_age, Integral) or isinstance(snapshot.own_prior_age, bool)
                                     or snapshot.own_prior_age < 0):
        raise ValueError("known own prior age must be a non-negative integer")


def _nonnegative_int(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 0


def _positive_int(value: object) -> bool:
    return _nonnegative_int(value) and value > 0


def _binary(value: Tensor) -> bool:
    return bool(torch.isfinite(value).all() and ((value == 0) | (value == 1)).all())


__all__ = ["LocalSetBatch", "LocalSetDecoder", "snapshot_batch"]
