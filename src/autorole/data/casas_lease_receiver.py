"""Stateful receiver-only paid lease observations with explicit control packets."""
from __future__ import annotations

import copy
import numpy as np

from autorole.data.casas_wire import decode_raw

NODES, WINDOW = 31, 30


def _integer(value, name, low=0, high=2**32 - 1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not low <= value <= high:
        raise ValueError(name)
    return int(value)


def encode_control(tick, mode):
    tick, mode = _integer(tick, "tick"), _integer(mode, "mode", 0, 1)
    return ((mode << 37) | (tick << 5) | 31).to_bytes(6, "little")


def decode_control(blob):
    if not isinstance(blob, (bytes, bytearray)) or len(blob) != 6:
        raise ValueError("control width")
    word = int.from_bytes(blob, "little")
    if word >> 38 or (word & 31) != 31:
        raise ValueError("control canonical padding or node")
    return (word >> 5) & ((1 << 32) - 1), (word >> 37) & 1


class PaidReceiver:
    def __init__(self, tick_offset=0):
        self.next_tick = _integer(tick_offset, "tick_offset")
        self._reset = self.next_tick
        self._steps = 0
        self._known = np.zeros((WINDOW, NODES), bool)
        self._on = np.zeros((WINDOW, NODES), np.uint16)
        self._off = np.zeros((WINDOW, NODES), np.uint16)

    def clone(self):
        return copy.deepcopy(self)

    def _snapshot(self):
        shape = (1, NODES)
        if not self._steps:
            known = np.zeros(NODES, bool); on = np.zeros(NODES, np.uint16); off = on.copy()
            roll_on = np.zeros(NODES, np.uint32); roll_off = roll_on.copy()
            age_on = np.full(NODES, WINDOW, np.uint8); age_off = age_on.copy(); fraction = np.zeros(NODES, np.float32)
        else:
            tick, width = self.next_tick - 1, min(self._steps, WINDOW)
            slots = np.arange(tick - width + 1, tick + 1) % WINDOW
            k, values_on, values_off = self._known[slots], self._on[slots], self._off[slots]
            known, on, off = self._known[tick % WINDOW].copy(), self._on[tick % WINDOW].copy(), self._off[tick % WINDOW].copy()
            roll_on, roll_off = values_on.sum(0, dtype=np.uint32), values_off.sum(0, dtype=np.uint32)
            fraction = k.sum(0).astype(np.float32) / width
            def age(values):
                hit = k & (values > 0)
                return np.where(hit.any(0), np.argmax(hit[::-1], axis=0), WINDOW).astype(np.uint8)
            age_on, age_off = age(values_on), age(values_off)
        return {"observed_on": on[None], "observed_off": off[None], "observed_counts": np.stack((on, off), -1)[None],
                "current_known": known[None], "history_age_on": age_on[None], "history_age_off": age_off[None],
                "history_rolling_on": roll_on[None], "history_rolling_off": roll_off[None], "history_known_fraction": fraction[None],
                "history_source_age": np.zeros(shape, np.uint8), "context_cache": np.full(shape, 255, np.uint8),
                "context_source_age": np.full(shape, WINDOW, np.uint8)}

    def snapshot(self):
        return self._snapshot()

    def step(self, jobs):
        if self.next_tick >= 2**32 - 1:
            raise ValueError("next tick overflows uint32 source clock")
        if not isinstance(jobs, (list, tuple)) or len(jobs) not in (0, 2):
            raise ValueError("zero or two public jobs")
        parsed = []
        for job in jobs:
            if not isinstance(job, tuple) or len(job) != 13:
                raise ValueError("C job tuple")
            node, delivery, blob = job[0], job[1], job[9]
            node = _integer(node, "public node", 0, NODES - 1)
            if _integer(delivery, "public delivery") != self.next_tick or not isinstance(blob, (bytes, bytearray)):
                raise ValueError("public delivery/blob")
            blob = bytes(blob)
            if blob:
                packet_node, source, on, off = decode_raw(blob)
                if packet_node != node or not (on or off) or not max(self._reset, self.next_tick - 29) <= source <= self.next_tick:
                    raise ValueError("canonical live raw")
                parsed.append((node, source, on, off))
            else: parsed.append((node, None, None, None))
        if len(parsed) == 2 and not parsed[0][0] < parsed[1][0]:
            raise ValueError("sorted distinct public jobs")
        slot = self.next_tick % WINDOW
        self._known[slot] = False; self._on[slot] = 0; self._off[slot] = 0
        for node, source, on, off in parsed:
            if source is None:
                slots = np.arange(max(self._reset, self.next_tick - 29), self.next_tick + 1) % WINDOW
                self._known[slots[~self._known[slots, node]], node] = True
            else:
                source_slot = source % WINDOW; self._known[source_slot, node] = True
                self._on[source_slot, node], self._off[source_slot, node] = on, off
        self.next_tick += 1; self._steps += 1
        return self.snapshot()


__all__ = ["PaidReceiver", "encode_control", "decode_control"]
