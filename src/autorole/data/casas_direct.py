"""Causal direct-packet control arms for the CASAS FIT pilot.

The simulator deliberately retains receiver knowledge, rather than consulting the
source arrays after a packet has been delivered.  This makes delayed raw packets
and reliable silence usable without an auditor-only source side channel.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from autorole.data.casas_wire import (NODES, WINDOW, build_history, decode_history,
                                      decode_raw, encode_history, encode_raw)

_KINDS = {"raw_k2", "full_current", "full_history", "fifo", "lifo", "history_k1"}


def _inputs(on, off, tick_offset, kind):
    on, off = np.asarray(on), np.asarray(off)
    if (on.ndim != 2 or on.shape[1] != NODES or on.shape != off.shape or not len(on)
            or on.dtype.kind not in "iu" or off.dtype.kind not in "iu"
            or np.any(on > 65535) or np.any(off > 65535)):
        raise ValueError("on/off must be nonempty uint [T,31] counts")
    if isinstance(tick_offset, (bool, np.bool_)) or not isinstance(tick_offset, (int, np.integer)) or not 0 <= tick_offset <= 2**32 - len(on):
        raise ValueError("tick_offset")
    if kind not in _KINDS:
        raise ValueError("kind")
    return on.astype(np.uint16, copy=False), off.astype(np.uint16, copy=False), int(tick_offset)


def _snapshot(known, value_on, value_off, tick):
    """Receiver-side lower bounds over the live 30-source-tick ring."""
    width = min(tick + 1, WINDOW); slots = (np.arange(tick - width + 1, tick + 1) % WINDOW)
    mask, ons, offs = known[slots], value_on[slots], value_off[slots]
    fraction = mask.sum(0, dtype=np.uint8).astype(np.float32) / width
    roll_on = np.where(mask, ons, 0).sum(0, dtype=np.uint32)
    roll_off = np.where(mask, offs, 0).sum(0, dtype=np.uint32)
    ages = []
    for values in (ons, offs):
        hit = mask & (values > 0); reversed_hit = hit[::-1]
        ages.append(np.where(reversed_hit.any(0), reversed_hit.argmax(0), WINDOW).astype(np.uint8))
    return ages[0], ages[1], roll_on, roll_off, fraction


def simulate_direct(on, off, tick_offset=0, kind="raw_k2"):
    """Simulate original raw or summary controls without future-source access.

    ``coords`` are ``(delivery_tick, source_node)`` and each stream slice uses the
    matching entry in ``source_ticks``.  FIFO silence proves only the received
    prefix; LIFO deliveries never imply zeros around an old positive packet.
    """
    on, off, tick_offset = _inputs(on, off, tick_offset, kind); ticks = len(on)
    history = build_history(on, off) if kind == "history_k1" else None
    observed_on = np.zeros_like(on); observed_off = np.zeros_like(off); current = np.zeros(on.shape, bool)
    cache = np.full(on.shape, 255, np.uint8); context_age = np.full(on.shape, WINDOW, np.uint8)
    known = np.zeros((WINDOW, NODES), bool); ring_on = np.zeros((WINDOW, NODES), np.uint16); ring_off = ring_on.copy()
    age_on = np.zeros_like(on, np.uint8); age_off = np.zeros_like(on, np.uint8)
    rolling_on = np.zeros(on.shape, np.uint32); rolling_off = rolling_on.copy()
    fraction = np.zeros(on.shape, np.float32); source_age = np.full(on.shape, WINDOW, np.uint8)
    have_history = np.zeros(NODES, bool); h_on = np.zeros(NODES, np.uint8); h_off = h_on.copy()
    h_roll_on = np.zeros(NODES, np.uint32); h_roll_off = h_roll_on.copy(); h_source = np.full(NODES, WINDOW, np.uint8)
    queues = [deque() for _ in range(NODES)]; packets = []; offsets = [0]; coords = []; source_ticks = []
    tx_bytes = np.zeros(ticks, np.uint32); expired = []; peak = 0

    def put(node, source, value_on, value_off, packet):
        packets.append(packet); offsets.append(offsets[-1] + len(packet)); coords.append((tick, node)); source_ticks.append(source + tick_offset)
        tx_bytes[tick] += len(packet)

    def receive(source, node, value_on, value_off, fifo_prefix=False):
        if source < tick - 29: return
        if fifo_prefix:
            start = max(0, tick - 29)
            for prior in range(start, source):
                slot = prior % WINDOW
                if not known[slot, node]:
                    known[slot, node] = True; ring_on[slot, node] = ring_off[slot, node] = 0
        slot = source % WINDOW; known[slot, node] = True; ring_on[slot, node] = value_on; ring_off[slot, node] = value_off

    for tick in range(ticks):
        slot = tick % WINDOW; known[slot] = False; ring_on[slot] = 0; ring_off[slot] = 0
        eligible = np.array(((2 * (tick + tick_offset)) % NODES, (2 * (tick + tick_offset) + 1) % NODES), dtype=np.int64)
        context_age[tick] = np.minimum(context_age[tick - 1] + 1 if tick else np.full(NODES, WINDOW), WINDOW)
        cache[tick] = cache[tick - 1] if tick else cache[tick]

        if kind in {"fifo", "lifo"}:
            for node in range(NODES):
                queue = queues[node]
                while queue and queue[0][0] < tick - 29:
                    source, value_on, value_off = queue.popleft()
                    expired.append((source + tick_offset, node, value_on, value_off, tick))
                if on[tick, node] or off[tick, node]:
                    if len(queue) == WINDOW:
                        raise RuntimeError("queue capacity invariant")
                    queue.append((tick, int(on[tick, node]), int(off[tick, node])))
                peak = max(peak, len(queue))
            for node in eligible:
                queue = queues[int(node)]
                if not queue:
                    receive(tick, int(node), 0, 0, True)
                else:
                    item = queue.popleft() if kind == "fifo" else queue.pop()
                    source, value_on, value_off = item; packet = encode_raw(int(node), source + tick_offset, value_on, value_off)
                    if decode_raw(packet) != (int(node), source + tick_offset, value_on, value_off): raise ValueError("raw codec")
                    put(int(node), source, value_on, value_off, packet); receive(source, int(node), value_on, value_off, kind == "fifo")
        elif kind == "raw_k2":
            for node in eligible:
                node = int(node)
                cache[tick, node] = 0; context_age[tick, node] = 0
                if on[tick, node] or off[tick, node]:
                    packet = encode_raw(node, tick + tick_offset, int(on[tick, node]), int(off[tick, node]))
                    got = decode_raw(packet)
                    if got != (node, tick + tick_offset, int(on[tick, node]), int(off[tick, node])): raise ValueError("raw codec")
                    put(node, tick, got[2], got[3], packet); receive(tick, node, got[2], got[3])
                else:
                    receive(tick, node, 0, 0)
        elif kind in {"full_current", "full_history"}:
            for node in range(NODES):
                if on[tick, node] or off[tick, node]:
                    packet = encode_raw(node, tick + tick_offset, int(on[tick, node]), int(off[tick, node]))
                    got = decode_raw(packet)
                    if got != (node, tick + tick_offset, int(on[tick, node]), int(off[tick, node])): raise ValueError("raw codec")
                    put(node, tick, got[2], got[3], packet); receive(tick, node, got[2], got[3])
                else:
                    receive(tick, node, 0, 0)
        else:
            selected = ((tick + tick_offset) % NODES,)
            for node in selected:
                node = int(node); ao, af = (int(history["age_on"][tick, node]), int(history["age_off"][tick, node]))
                so, sf = (int(history["rolling_on"][tick, node]), int(history["rolling_off"][tick, node]))
                packet = encode_history(node, tick + tick_offset, int(on[tick, node]), int(off[tick, node]), ao, af, so, sf)
                got = decode_history(packet)
                if got != (node, tick + tick_offset, int(on[tick, node]), int(off[tick, node]), ao, af, so, sf): raise ValueError("history codec")
                put(node, tick, int(on[tick, node]), int(off[tick, node]), packet); receive(tick, node, got[2], got[3])
                h_on[node], h_off[node], h_roll_on[node], h_roll_off[node] = got[4], got[5], got[6], got[7]
                have_history[node] = True; h_source[node] = 0

        current[tick] = known[slot]; observed_on[tick, current[tick]] = ring_on[slot, current[tick]]; observed_off[tick, current[tick]] = ring_off[slot, current[tick]]
        if kind == "history_k1":
            age_on[tick], age_off[tick], rolling_on[tick], rolling_off[tick] = h_on, h_off, h_roll_on, h_roll_off
            fraction[tick] = have_history.astype(np.float32); source_age[tick] = np.minimum(h_source + 1, WINDOW); source_age[tick, have_history] = h_source[have_history]
            h_source = np.minimum(h_source + 1, WINDOW)
        elif kind in {"fifo", "lifo", "full_history"}:
            age_on[tick], age_off[tick], rolling_on[tick], rolling_off[tick], fraction[tick] = _snapshot(known, ring_on, ring_off, tick)
            source_age[tick] = 0

    result = {"streams": b"".join(packets), "offsets": np.asarray(offsets, np.uint32), "coords": np.asarray(coords, np.int64).reshape(-1, 2), "source_ticks": np.asarray(source_ticks, np.uint32), "tx_bytes_per_tick": tx_bytes, "expired_records": np.asarray(expired, np.int64).reshape(-1, 5), "expired_record_count": len(expired), "queue_peak": peak, "observed_on": observed_on, "observed_off": observed_off, "observed_counts": np.stack((observed_on, observed_off), -1), "current_known": current, "context_cache": cache, "context_source_age": context_age}
    if kind in {"fifo", "lifo", "full_history", "history_k1"}:
        result.update(history_age_on=age_on, history_age_off=age_off, history_rolling_on=rolling_on, history_rolling_off=rolling_off, history_known_fraction=fraction, history_source_age=source_age)
    return result


__all__ = ["simulate_direct"]
