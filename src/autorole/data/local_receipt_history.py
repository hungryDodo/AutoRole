"""Bounded, source-free causal state for one observer's delivered receipts.

This module deliberately has no knowledge of a graph, roster, coordinates, labels, or
teacher outputs.  Origin identifiers select persistent local slots only; they are never
returned as numeric model inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Hashable, Iterable

import numpy as np


@dataclass(frozen=True)
class LocalReceiptSnapshot:
    """Features available to one observer at a single causal step.

    ``received_tokens`` has one caller-ordered row per receipt with columns
    ``[current_payload..., prior_payload..., pre_receipt_age, prior_known]``.
    Unknown prior values use an all-zero placeholder and are marked by
    ``prior_known == 0``.  The analogous own-value placeholder is guarded by
    ``own_prior_known`` or ``own_current_known``.
    """

    step: int
    own_prior_value: np.ndarray
    own_prior_known: bool
    own_prior_age: int
    own_current_value: np.ndarray
    own_current_known: bool
    received_tokens: np.ndarray
    received_count: int

    @property
    def own_current_mask(self) -> bool:
        """Alias emphasizing that an absent current sensing value is explicit."""
        return self.own_current_known

    @property
    def tokens(self) -> np.ndarray:
        """Short alias for consumers which pool receipt-token rows."""
        return self.received_tokens

    @property
    def count(self) -> int:
        return self.received_count


@dataclass(frozen=True)
class LocalDecisionSnapshot:
    """Past-only features available immediately before a new observer step.

    ``peer_tokens`` contains one insertion-ordered row per known peer with columns
    ``[last_delivered_payload..., age_since_local_delivery]``.  The age is not a
    source-sample age for delayed or forwarded packets; transport delay remains a
    caller concern.  Origin identifiers select retained history only and are never
    exposed as model inputs.
    """

    step: int
    own_value: np.ndarray
    own_known: bool
    own_age: int
    peer_tokens: np.ndarray
    peer_count: int


class LocalReceiptHistory:
    """Persistent local receipt state for exactly one observer.

    The object is intentionally initialized empty.  Call :meth:`advance` once for
    every observed discrete step, passing only the observer's optional sensing value
    and receipts that were actually delivered at that step.
    """

    def __init__(self, payload_dim: int, max_sources: int) -> None:
        if not _is_nonnegative_int(payload_dim) or payload_dim == 0:
            raise ValueError("payload_dim must be a positive integer")
        if not _is_nonnegative_int(max_sources):
            raise ValueError("max_sources must be a non-negative integer")
        self.payload_dim = int(payload_dim)
        self.max_sources = int(max_sources)
        self._last_step: int | None = None
        self._own_value: np.ndarray | None = None
        self._own_time: int | None = None
        self._sources: dict[Hashable, tuple[np.ndarray, int]] = {}

    def decision_view(self, step: int) -> LocalDecisionSnapshot:
        """Return a copied, past-only view for a prospective causal step.

        This method deliberately accepts no sensing value or receipts: observations
        become available only through a subsequent :meth:`advance` call.
        """
        checked_step = _checked_step(step)
        if self._last_step is not None and checked_step <= self._last_step:
            raise ValueError("step must be strictly increasing")

        own_known = self._own_value is not None
        own_value = self._placeholder() if self._own_value is None else self._own_value.copy()
        own_age = 0 if self._own_time is None else checked_step - self._own_time
        peer_tokens = np.empty((len(self._sources), self.payload_dim + 1), dtype=np.float64)
        for row, (payload, delivered_step) in enumerate(self._sources.values()):
            peer_tokens[row, : self.payload_dim] = payload
            peer_tokens[row, -1] = checked_step - delivered_step
        return LocalDecisionSnapshot(
            step=checked_step,
            own_value=own_value,
            own_known=own_known,
            own_age=own_age,
            peer_tokens=peer_tokens.copy(),
            peer_count=len(self._sources),
        )

    def advance(
        self,
        step: int,
        own_sensed_value: object | None = None,
        received: Iterable[tuple[object, object]] = (),
    ) -> LocalReceiptSnapshot:
        """Validate and atomically apply one causal observer step.

        The returned receipt order matches ``received``.  This makes token matching
        permutation-equivariant while leaving permutation-invariant pooling to the
        caller.  Validation finishes before any persistent state is changed.
        """
        checked_step = _checked_step(step)
        if self._last_step is not None and checked_step <= self._last_step:
            raise ValueError("step must be strictly increasing")
        current = None if own_sensed_value is None else self._checked_vector(
            own_sensed_value, "own_sensed_value"
        )
        receipts = self._checked_receipts(received)
        new_ids = {origin for origin, _ in receipts if origin not in self._sources}
        if len(self._sources) + len(new_ids) > self.max_sources:
            raise ValueError("received sources exceed max_sources")

        prior_own_known = self._own_value is not None
        prior_own = self._placeholder() if self._own_value is None else self._own_value.copy()
        prior_own_age = 0 if self._own_time is None else checked_step - self._own_time
        tokens = np.empty((len(receipts), 2 * self.payload_dim + 2), dtype=np.float64)
        for row, (origin, payload) in enumerate(receipts):
            prior = self._sources.get(origin)
            known = prior is not None
            tokens[row, : self.payload_dim] = payload
            tokens[row, self.payload_dim : 2 * self.payload_dim] = (
                prior[0] if prior is not None else 0.0
            )
            tokens[row, -2] = checked_step - prior[1] if prior is not None else 0.0
            tokens[row, -1] = float(known)

        # Commit only after every input and bounded-capacity condition has passed.
        if current is not None:
            self._own_value = current.copy()
            self._own_time = checked_step
        for origin, payload in receipts:
            self._sources[origin] = (payload.copy(), checked_step)
        self._last_step = checked_step
        return LocalReceiptSnapshot(
            step=checked_step,
            own_prior_value=prior_own,
            own_prior_known=prior_own_known,
            own_prior_age=prior_own_age,
            own_current_value=self._placeholder() if current is None else current.copy(),
            own_current_known=current is not None,
            received_tokens=tokens.copy(),
            received_count=len(receipts),
        )

    def _checked_receipts(
        self, received: Iterable[tuple[object, object]]
    ) -> list[tuple[Hashable, np.ndarray]]:
        try:
            iterator = iter(received)
        except TypeError as error:
            raise ValueError("received must be an iterable of (origin_id, payload) pairs") from error
        rows: list[tuple[Hashable, np.ndarray]] = []
        origins: set[Hashable] = set()
        for item in iterator:
            try:
                origin, payload = item
            except (TypeError, ValueError) as error:
                raise ValueError("each receipt must be an (origin_id, payload) pair") from error
            checked_origin = _checked_origin(origin)
            if checked_origin in origins:
                raise ValueError("duplicate origin_id in received receipts")
            origins.add(checked_origin)
            if len(origins) > self.max_sources:
                raise ValueError("received sources exceed max_sources")
            rows.append((checked_origin, self._checked_vector(payload, "received payload")))
        return rows

    def _checked_vector(self, value: object, name: str) -> np.ndarray:
        if np.iscomplexobj(value):
            raise ValueError(f"{name} must be real")
        try:
            vector = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name} must be a finite payload vector") from error
        if vector.shape != (self.payload_dim,):
            raise ValueError(f"{name} must have shape ({self.payload_dim},)")
        if not np.isfinite(vector).all():
            raise ValueError(f"{name} must be finite")
        return vector.copy()

    def _placeholder(self) -> np.ndarray:
        return np.zeros(self.payload_dim, dtype=np.float64)


def _is_nonnegative_int(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)) and value >= 0


def _checked_step(step: object) -> int:
    if not _is_nonnegative_int(step):
        raise ValueError("step must be a non-negative integer")
    return int(step)


def _checked_origin(origin: object) -> Hashable:
    # A small canonical ID domain avoids accidental equality such as 1 == True.
    if isinstance(origin, str) and origin:
        return ("str", origin)
    if _is_nonnegative_int(origin):
        return ("int", int(origin))
    raise ValueError("origin_id must be a non-empty string or non-negative integer")


__all__ = ["LocalDecisionSnapshot", "LocalReceiptHistory", "LocalReceiptSnapshot"]
