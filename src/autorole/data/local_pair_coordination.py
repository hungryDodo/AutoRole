"""Paid, past-only pair arbitration under a reliable addressed-slot abstraction.

Pair provisioning and synchronization are external. This is neither distributed
matching nor a packet-loss tolerant protocol. Two separate control slots per
pair finish before any data sensing. Only addressed receivers listen in those
slots; interference, retries, airtime, energy and overhearing are not modeled.
"""
from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral
import math
import struct

import numpy as np

from .local_receipt_history import LocalDecisionSnapshot


@dataclass(frozen=True)
class PairCoordinationResult:
    selected: np.ndarray
    frames: tuple  # (sender, receiver, five wire payload bytes)
    costs: dict


@dataclass(frozen=True)
class PairCoordinationPlan:
    """Preprovided step -> disjoint oriented pairs; explicit per-run TX/RX cap.

    Budget bounds each direction separately, not their sum or physical energy.
    Pair setup and clock synchronization are not charged by this host abstraction.
    """
    pairs_by_step: dict
    score: object
    budget_bytes: int
    mode: str = 'adaptive'


def coordinate_pairs(views, selected, adjacency, pairs, eligible, score, *, mode='adaptive'):
    """Exchange one float32 score + credit flag in each direction per pair.

    ``pairs`` is a predefined disjoint list of (baseline donor, recipient).
    ``eligible`` means both sense and data-report credits are available; control
    traffic is charged separately and requires an explicit budget in the caller.
    Each score sees only its own past-only view, without node IDs or peer scores.
    Baseline donor must be eligible; recipient wins only when eligible and its
    decoded score is strictly larger. Retain mode sends identical control frames
    but keeps the original reporter, providing an overhead-matched static arm.
    """
    mask, graph, allowed = map(np.asarray, (selected, adjacency, eligible))
    if (mask.ndim != 1 or not mask.size or mask.dtype != bool
            or allowed.shape != mask.shape or allowed.dtype != bool
            or graph.shape != (mask.size, mask.size) or graph.dtype != bool
            or np.diag(graph).any() or len(views) != mask.size
            or mode not in ('adaptive', 'retain') or not callable(score)):
        raise ValueError('invalid coordination inputs')
    if any(not isinstance(v, LocalDecisionSnapshot) for v in views):
        raise ValueError('past-only decision views required')
    if len({v.step for v in views}) != 1 or np.any(mask & ~allowed):
        raise ValueError('common decision cut and feasible baseline required')
    used = set(); checked = []
    for pair in pairs:
        if len(pair) != 2 or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, Integral) for x in pair):
            raise ValueError('integer endpoint pairs required')
        a, b = map(int, pair)
        if (a == b or not 0 <= a < mask.size or not 0 <= b < mask.size
                or a in used or b in used):
            raise ValueError('disjoint in-range endpoint pairs required')
        if (not mask[a] or mask[b] or not graph[a, b] or not graph[b, a]
                or graph[:, a].sum() != graph[:, b].sum()):
            raise ValueError('baseline donor, unselected recipient and equal-fanout mutual neighbors required')
        used.update((a, b)); checked.append((a, b))
    # Serialize every local message before applying any decision. Do not expose
    # another endpoint's score to the callback or mutate the caller's histories.
    frames = []; delivered = {}
    for a, b in checked:
        for sender, receiver in ((a, b), (b, a)):
            value = float(score(deepcopy(views[sender])))
            if not math.isfinite(value): raise ValueError('finite score required')
            try: payload = struct.pack('<fB', value, int(allowed[sender]))
            except (OverflowError, struct.error) as error:
                raise ValueError('float32-representable score required') from error
            decoded = struct.unpack('<fB', payload)
            if not math.isfinite(decoded[0]): raise ValueError('finite wire score required')
            delivered[sender] = decoded
            frames.append((sender, receiver, payload))
    output = mask.copy()
    for a, b in checked:
        if mode == 'adaptive' and delivered[b][1] and delivered[b][0] > delivered[a][0]:
            output[a], output[b] = False, True
    count = len(frames)
    return PairCoordinationResult(output, tuple(frames), dict(
        coordination_frames=count, tx_bytes=count * 14, rx_bytes=count * 14,
        listening_node_slots=count, control_slots=count, score_evaluations=count))
