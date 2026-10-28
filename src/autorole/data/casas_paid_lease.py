"""Paid control calendar around the bounded lease sender and receiver.

This is an exploratory host instrument, not a deployed shared-int8 role kernel.
The controller receives ``snapshot()`` before the upcoming source row is supplied.
"""
from __future__ import annotations

import numpy as np

from autorole.data.casas_lease_sender import PendingSender
from autorole.data.casas_lease_receiver import PaidReceiver, encode_control, decode_control

NODES, LEASE = 31, 30


def _mode(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value not in (0, 1):
        raise ValueError('mode must be integer 0 or 1')
    return int(value)


class LeaseNetwork:
    """One public-day replay with a provisioned pair and explicit paid mode.

    ``paid=False`` is only for a fixed, unforced control schedule. Its mode is
    supplied once at construction and cannot change during that day's replay.
    No-job control ticks never count as reliable empty data grants.
    """

    def __init__(self, pair, tick_offset=0, *, paid=True, mode=0):
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2 or
                any(isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) for n in pair)
                or not 0 <= pair[0] < pair[1] < NODES or not isinstance(paid, bool)):
            raise ValueError('sorted provisioned pair and boolean paid calendar required')
        self.pair = tuple(map(int, pair))
        self.paid, self.mode, self.steps = paid, _mode(mode), 0
        self.sender, self.receiver = PendingSender(tick_offset), PaidReceiver(tick_offset)

    @property
    def next_tick(self):
        return self.sender.next_tick

    @property
    def boundary(self):
        return self.paid and self.steps % LEASE == 0

    def snapshot(self):
        """Only observations already paid before ``next_tick``; no source row."""
        return self.receiver.snapshot()

    def clone(self):
        other = self.__class__.__new__(self.__class__)
        other.pair, other.paid, other.mode, other.steps = self.pair, self.paid, self.mode, self.steps
        other.sender, other.receiver = self.sender.clone(), self.receiver.clone()
        return other

    def step(self, on, off, *, mode=None):
        boundary = self.boundary
        if boundary:
            next_mode = _mode(mode)
            control = encode_control(self.next_tick, next_mode)
            when, decoded_mode = decode_control(control)
            if when != self.next_tick or decoded_mode != next_mode:
                raise ValueError('control roundtrip')
            queries = ()
        else:
            if mode is not None:
                raise ValueError('mode updates require a paid boundary')
            next_mode, control = self.mode, b''
            queries = self.pair if next_mode else tuple(sorted(((2*self.next_tick) % NODES, (2*self.next_tick+1) % NODES)))
        result = self.sender.step(on, off, queries)
        observation = self.receiver.step(result['jobs'])
        self.mode, self.steps = next_mode, self.steps + 1
        raw_bytes = result['tx_bytes']
        costs = {'raw_TX_bytes': raw_bytes, 'control_TX_bytes': len(control),
                 'TX_bytes': raw_bytes + len(control), 'raw_RX_bytes': raw_bytes,
                 'control_RX_bytes': NODES * len(control), 'RX_bytes': raw_bytes + NODES*len(control),
                 'data_queries': len(queries), 'all_node_history_updates': NODES,
                 'slot_tests': result['slot_tests'], 'expired_records': len(result['expired']),
                 'B12_overflows': int(raw_bytes + len(control) > 12),
                 'individual_recipient_B12_overflows': int(max(raw_bytes, len(control)) > 12),
                 'aggregate_RX_cap_overflows': int(raw_bytes+NODES*len(control) > (186 if boundary else 12))}
        return {'observation': observation, 'control': control, 'costs': costs,
                'jobs': result['jobs'], 'expired': result['expired']}


__all__ = ['LeaseNetwork']
