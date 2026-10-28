"""Receiver-only reconstruction from public K2 jobs and canonical raw packets."""
from __future__ import annotations

import numpy as np

from autorole.data.casas_wire import decode_raw


NODES, WINDOW = 31, 30
_POLICIES = {"lifo", "newest_on", "newest_off"}


def _integer(value, name, low=0, high=2**32 - 1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not low <= value <= high:
        raise ValueError(name)
    return int(value)


def _window_metrics(known, on, off, delivery, span):
    slots = np.arange(delivery - span + 1, delivery + 1) % WINDOW
    known_rows, on_rows, off_rows = known[slots], on[slots], off[slots]
    def age(values):
        hits = values > 0
        last = np.where(hits, np.arange(span)[:, None], -1).max(axis=0)
        return np.where(last >= 0, span - 1 - last, WINDOW).astype(np.uint8)
    return (on_rows.sum(axis=0, dtype=np.uint32), off_rows.sum(axis=0, dtype=np.uint32),
            age(on_rows), age(off_rows), known_rows.sum(axis=0).astype(np.float32) / span)


def receive_jobs(jobs, ticks, tick_offset, policy="lifo"):
    """Reconstruct conservative receiver fields from only node, delivery, and blob.

    ``policy`` is an audit label: all three supported policies intentionally retain
    the same conservative LIFO knownness, never FIFO or prefix-absence inference.
    """
    ticks, tick_offset = _integer(ticks, "ticks", 1), _integer(tick_offset, "tick_offset")
    if policy not in _POLICIES or not isinstance(jobs, (list, tuple)) or len(jobs) != 2 * ticks:
        raise ValueError("public K2 jobs and policy required")
    observed_on = np.zeros((ticks, NODES), np.uint16)
    observed_off = np.zeros((ticks, NODES), np.uint16)
    current_known = np.zeros((ticks, NODES), bool)
    history_age_on = np.full((ticks, NODES), WINDOW, np.uint8)
    history_age_off = np.full((ticks, NODES), WINDOW, np.uint8)
    history_rolling_on = np.zeros((ticks, NODES), np.uint32)
    history_rolling_off = np.zeros((ticks, NODES), np.uint32)
    history_known_fraction = np.zeros((ticks, NODES), np.float32)
    history_source_age = np.zeros((ticks, NODES), np.uint8)
    reports = np.zeros((ticks, NODES), bool)
    known = np.zeros((WINDOW, NODES), bool)
    stored_on = np.zeros((WINDOW, NODES), np.uint16)
    stored_off = np.zeros((WINDOW, NODES), np.uint16)
    blobs, coords, sources, offsets = [], [], [], [0]
    for local_tick in range(ticks):
        delivery = tick_offset + local_tick
        slot = delivery % WINDOW
        known[slot] = False; stored_on[slot] = 0; stored_off[slot] = 0
        for position, expected_node in enumerate(sorted(((2 * delivery) % NODES, (2 * delivery + 1) % NODES))):
            job = jobs[2 * local_tick + position]
            if not isinstance(job, tuple) or len(job) != 13:
                raise ValueError("C job tuple")
            node, job_delivery, blob = job[0], job[1], job[9]
            if _integer(node, "public node", 0, NODES - 1) != expected_node or _integer(job_delivery, "public delivery") != delivery:
                raise ValueError("public job order")
            if not isinstance(blob, (bytes, bytearray)):
                raise ValueError("packet blob")
            blob = bytes(blob)
            if blob:
                packet_node, source, value_on, value_off = decode_raw(blob)
                if packet_node != node or source > delivery or source < max(tick_offset, delivery - WINDOW + 1) or not (value_on or value_off):
                    raise ValueError("noncanonical live raw packet")
                packet_slot = source % WINDOW
                known[packet_slot, node] = True
                stored_on[packet_slot, node], stored_off[packet_slot, node] = value_on, value_off
                reports[local_tick, node] = True
                blobs.append(blob); coords.append((local_tick, node)); sources.append(source); offsets.append(offsets[-1] + len(blob))
            else:
                start = max(tick_offset, delivery - WINDOW + 1)
                absent_slots = np.arange(start, delivery + 1, dtype=np.int64) % WINDOW
                missing = ~known[absent_slots, node]
                known[absent_slots[missing], node] = True
                # Explicit zeros are retained; prior received positives are never erased.
        span = min(local_tick + 1, WINDOW)
        rolling_on, rolling_off, ages_on, ages_off, fraction = _window_metrics(known, stored_on, stored_off, delivery, span)
        current_slot = delivery % WINDOW
        current_known[local_tick] = known[current_slot]
        observed_on[local_tick, current_known[local_tick]] = stored_on[current_slot, current_known[local_tick]]
        observed_off[local_tick, current_known[local_tick]] = stored_off[current_slot, current_known[local_tick]]
        history_rolling_on[local_tick], history_rolling_off[local_tick] = rolling_on, rolling_off
        history_age_on[local_tick], history_age_off[local_tick] = ages_on, ages_off
        history_known_fraction[local_tick] = fraction
    streams = b"".join(blobs)
    wire_offsets = np.asarray(offsets, np.uint32)
    coordinates = np.asarray(coords, np.int64).reshape(-1, 2)
    tx_bytes = np.bincount(coordinates[:, 0] if len(coordinates) else [], weights=np.diff(wire_offsets), minlength=ticks).astype(np.uint32)
    return {"streams": streams, "stream_bytes": streams, "wire": streams, "offsets": wire_offsets, "wire_offsets": wire_offsets,
            "coords": coordinates, "source_ticks": np.asarray(sources, np.int64), "tx_bytes_per_tick": tx_bytes,
            "TXreports": reports, "reportmask": reports, "observed_on": observed_on, "observed_off": observed_off,
            "observed_counts": np.stack((observed_on, observed_off), axis=-1), "current_known": current_known,
            "history_age_on": history_age_on, "history_age_off": history_age_off,
            "history_rolling_on": history_rolling_on, "history_rolling_off": history_rolling_off,
            "history_known_fraction": history_known_fraction, "history_source_age": history_source_age,
            "context_cache": np.full((ticks, NODES), 255, np.uint8),
            "context_source_age": np.full((ticks, NODES), WINDOW, np.uint8)}


__all__ = ["receive_jobs"]
