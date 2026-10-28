"""In-memory LIFO sender instrument for fixed lease/query schedules."""
from __future__ import annotations

import numpy as np

from autorole.data.casas_wire import encode_raw

NODES, WINDOW, UINT32_MAX = 31, 30, 2**32 - 1


def _counts(value, name):
    value = np.asarray(value)
    if value.shape != (NODES,) or value.dtype.kind not in 'iu' or np.any(value < 0) or np.any(value > 65535):
        raise ValueError(name + ' must be integer [31] counts in 0..65535')
    return value.astype(np.uint16, copy=False)


def _queries(value):
    if not isinstance(value, tuple):
        raise ValueError('queries must be a tuple')
    if len(value) == 0:
        return ()
    if len(value) != 2 or any(isinstance(node, (bool, np.bool_)) or not isinstance(node, (int, np.integer)) for node in value):
        raise ValueError('queries must be two node IDs')
    value = tuple(map(int, value))
    if not 0 <= value[0] < value[1] < NODES:
        raise ValueError('queries must be sorted distinct node IDs')
    return value


class PendingSender:
    """Exact H30/pending sender state; jobs use the C kernel's 13-field tuple."""

    def __init__(self, tick_offset=0):
        if (isinstance(tick_offset, (bool, np.bool_)) or not isinstance(tick_offset, (int, np.integer)) or
                not 0 <= tick_offset <= UINT32_MAX):
            raise ValueError('tick_offset')
        self._next_tick = int(tick_offset)
        self._index = 0
        self._current_on = np.zeros(NODES, np.uint16); self._current_off = np.zeros(NODES, np.uint16)
        self._ring_on = np.zeros((NODES, WINDOW), np.uint16); self._ring_off = np.zeros((NODES, WINDOW), np.uint16)
        self._sum_on = np.zeros(NODES, np.uint32); self._sum_off = np.zeros(NODES, np.uint32)
        self._age_on = np.full(NODES, WINDOW, np.uint8); self._age_off = np.full(NODES, WINDOW, np.uint8)
        self._pending = np.zeros(NODES, np.uint32)

    @property
    def next_tick(self):
        return self._next_tick

    def clone(self):
        other = self.__class__.__new__(self.__class__)
        other._next_tick, other._index = self._next_tick, self._index
        for name in ('_current_on', '_current_off', '_ring_on', '_ring_off', '_sum_on', '_sum_off', '_age_on', '_age_off', '_pending'):
            setattr(other, name, getattr(self, name).copy())
        return other

    def step(self, on, off, queries):
        """Advance exactly one fixed tick after validating every input pre-mutation."""
        on, off, queries = _counts(on, 'on'), _counts(off, 'off'), _queries(queries)
        if self._next_tick >= UINT32_MAX:
            raise ValueError('next tick overflows uint32 source clock')
        tick, slot = self._next_tick, self._index
        bit = np.uint32(1 << slot); old_pending = (self._pending & bit) != 0
        expired = [(int(node), tick-WINDOW, int(self._ring_on[node, slot]), int(self._ring_off[node, slot]), tick)
                   for node in np.flatnonzero(old_pending)]
        self._pending &= ~bit
        self._sum_on -= self._ring_on[:, slot].astype(np.uint32); self._sum_off -= self._ring_off[:, slot].astype(np.uint32)
        self._current_on[:] = on; self._current_off[:] = off
        self._ring_on[:, slot] = on; self._ring_off[:, slot] = off
        self._sum_on += on.astype(np.uint32); self._sum_off += off.astype(np.uint32)
        self._age_on[:] = np.where(on > 0, 0, np.minimum(self._age_on.astype(np.uint16) + 1, WINDOW)).astype(np.uint8)
        self._age_off[:] = np.where(off > 0, 0, np.minimum(self._age_off.astype(np.uint16) + 1, WINDOW)).astype(np.uint8)
        self._pending |= np.where((on != 0) | (off != 0), bit, np.uint32(0)).astype(np.uint32)
        jobs, slot_tests, tx_bytes = [], 0, 0
        for node in queries:
            mask = int(self._pending[node]); blob = b''; tests = 0
            if mask:
                for age in range(WINDOW):
                    tests += 1; source_slot = (slot + WINDOW - age) % WINDOW
                    if mask & (1 << source_slot):
                        source = tick-age
                        blob = encode_raw(node, source, int(self._ring_on[node, source_slot]), int(self._ring_off[node, source_slot]))
                        self._pending[node] &= ~np.uint32(1 << source_slot)
                        break
            jobs.append((node, tick, int(on[node]), int(off[node]), int(self._age_on[node]), int(self._age_off[node]),
                         int(self._sum_on[node]), int(self._sum_off[node]), int(self._pending[node]), blob, tests, 0, 0))
            slot_tests += tests; tx_bytes += len(blob)
        self._index = (slot + 1) % WINDOW; self._next_tick = tick + 1
        return {'jobs': jobs, 'expired': expired, 'slot_tests': slot_tests, 'tx_bytes': tx_bytes}

    def snapshot(self):
        out = bytearray()
        for node in range(NODES):
            out += int(self._current_on[node]).to_bytes(2, 'little') + int(self._current_off[node]).to_bytes(2, 'little')
            out += b''.join(int(value).to_bytes(2, 'little') for value in self._ring_on[node])
            out += b''.join(int(value).to_bytes(2, 'little') for value in self._ring_off[node])
            out += int(self._sum_on[node]).to_bytes(4, 'little') + int(self._sum_off[node]).to_bytes(4, 'little')
            out += bytes((int(self._age_on[node]), int(self._age_off[node]), self._index)) + int(self._pending[node]).to_bytes(4, 'little')
        return {'final_bytes': bytes(out), 'next_tick': self._next_tick}


__all__ = ['PendingSender']
