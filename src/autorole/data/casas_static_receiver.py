"""Versioned static-pair receiver projection, isolated from frozen pending-record v614."""
from __future__ import annotations

import numpy as np

from autorole.data.casas_wire import decode_raw


NODES, WINDOW = 31, 30


def _integer(value, name, low=0, high=2**32 - 1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not low <= value <= high:
        raise ValueError(name)
    return int(value)


def receive_jobs(jobs, ticks, tick_offset, pair):
    """Reconstruct only receiver-visible state for a fixed, sorted public pair."""
    ticks, offset = _integer(ticks, "ticks", 1), _integer(tick_offset, "tick_offset")
    if (not isinstance(pair, (tuple, list)) or len(pair) != 2
            or any(not isinstance(node, (int, np.integer)) or isinstance(node, (bool, np.bool_)) or not 0 <= node < NODES for node in pair)
            or not isinstance(jobs, (list, tuple)) or len(jobs) != 2 * ticks):
        raise ValueError("sorted static pair and two jobs per tick required")
    pair = tuple(map(int, pair))
    if not pair[0] < pair[1]: raise ValueError("sorted static pair and two jobs per tick required")
    known = np.zeros((WINDOW, NODES), bool)
    stored_on, stored_off = np.zeros((WINDOW, NODES), np.uint16), np.zeros((WINDOW, NODES), np.uint16)
    shape = (ticks, NODES)
    observed_on, observed_off = np.zeros(shape, np.uint16), np.zeros(shape, np.uint16)
    current_known, reports = np.zeros(shape, bool), np.zeros(shape, bool)
    age_on, age_off = np.full(shape, WINDOW, np.uint8), np.full(shape, WINDOW, np.uint8)
    rolling_on, rolling_off = np.zeros(shape, np.uint32), np.zeros(shape, np.uint32)
    fraction = np.zeros(shape, np.float32); blobs, coords, sources, offsets = [], [], [], [0]
    for local in range(ticks):
        delivery, slot = offset + local, (offset + local) % WINDOW
        known[slot] = False; stored_on[slot] = 0; stored_off[slot] = 0
        for position, expected in enumerate(pair):
            job = jobs[2 * local + position]
            if not isinstance(job, tuple) or len(job) != 13:
                raise ValueError("C job tuple")
            node, when, blob = job[0], job[1], job[9]
            if _integer(node, "public node", 0, NODES - 1) != expected or _integer(when, "public delivery") != delivery or not isinstance(blob, (bytes, bytearray)):
                raise ValueError("static public job")
            blob = bytes(blob)
            if blob:
                packet_node, source, on, off = decode_raw(blob)
                if packet_node != node or not (on or off) or not max(offset, delivery - 29) <= source <= delivery:
                    raise ValueError("live canonical raw packet")
                source_slot = source % WINDOW; known[source_slot, node] = True
                stored_on[source_slot, node], stored_off[source_slot, node] = on, off
                reports[local, node] = True; blobs.append(blob); coords.append((local, node)); sources.append(source); offsets.append(offsets[-1] + len(blob))
            else:
                slots = np.arange(max(offset, delivery - 29), delivery + 1, dtype=np.int64) % WINDOW
                missing = ~known[slots, node]
                known[slots[missing], node] = True
        width = min(local + 1, WINDOW); slots = np.arange(delivery - width + 1, delivery + 1) % WINDOW
        k, on, off = known[slots], stored_on[slots], stored_off[slots]
        current_known[local] = known[slot]
        observed_on[local] = stored_on[slot] * known[slot]; observed_off[local] = stored_off[slot] * known[slot]
        rolling_on[local], rolling_off[local] = on.sum(0, dtype=np.uint32), off.sum(0, dtype=np.uint32)
        fraction[local] = k.sum(0).astype(np.float32) / width
        for output, values in ((age_on, on), (age_off, off)):
            hit = k & (values > 0); output[local] = np.where(hit.any(0), np.argmax(hit[::-1], axis=0), WINDOW)
    wire = b"".join(blobs); wire_offsets = np.asarray(offsets, np.uint32); coordinates = np.asarray(coords, np.int64).reshape(-1, 2)
    tx = np.bincount(coordinates[:, 0] if len(coordinates) else [], weights=np.diff(wire_offsets), minlength=ticks).astype(np.uint32)
    return {"streams": wire, "stream_bytes": wire, "wire": wire, "offsets": wire_offsets, "wire_offsets": wire_offsets, "coords": coordinates,
            "source_ticks": np.asarray(sources, np.int64), "tx_bytes_per_tick": tx, "TXreports": reports, "reportmask": reports,
            "observed_on": observed_on, "observed_off": observed_off, "observed_counts": np.stack((observed_on, observed_off), -1), "current_known": current_known,
            "history_age_on": age_on, "history_age_off": age_off, "history_rolling_on": rolling_on, "history_rolling_off": rolling_off,
            "history_known_fraction": fraction, "history_source_age": np.zeros(shape, np.uint8),
            "context_cache": np.full(shape, 255, np.uint8), "context_source_age": np.full(shape, WINDOW, np.uint8)}


__all__ = ["receive_jobs"]
