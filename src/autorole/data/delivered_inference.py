"""Source-free delivered-output evaluator for predeclared frontend grants."""
from __future__ import annotations

import struct

import numpy as np

from . import frontend_grants as g


OUTPUT = struct.Struct('<BBBHHB')
CHEAP, FULL = 3, 4


def _integer(value, low, high):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not low <= value <= high:
        raise ValueError('integer field out of bounds')
    return int(value)


def _nodes(nodes):
    return _integer(nodes, 3, 255)


def shortest_route(sender, nodes):
    """Return the deterministic shortest ring path from sender to sink zero."""
    nodes = _nodes(nodes); sender = _integer(sender, 0, nodes - 1)
    if sender == 0:
        return [0]
    down, up = sender, nodes - sender
    if down < up or (down == up and (sender - 1) % nodes < (sender + 1) % nodes):
        step = -1
    else:
        step = 1
    route = [sender]
    while route[-1] != 0:
        route.append((route[-1] + step) % nodes)
    return route


def output(sender, source_window, sequence, q, *, full=False):
    """Encode one canonical little-endian output frame addressed to sink zero."""
    kind = FULL if full else CHEAP
    sender = _integer(sender, 0, 254)
    source_window = _integer(source_window, 0, 65534)
    sequence = _integer(sequence, 1, 65535)
    q = _integer(q, 0, 255)
    if sequence != source_window + 1:
        raise ValueError('output sequence must follow source window')
    return OUTPUT.pack(kind, sender, 0, source_window, sequence, q)


def parse_output(blob):
    if not isinstance(blob, bytes) or len(blob) != OUTPUT.size:
        raise ValueError('output length')
    kind, src, sink, cue, sequence, q = OUTPUT.unpack(blob)
    if kind not in (CHEAP, FULL) or sink != 0:
        raise ValueError('output type or sink')
    if output(src, cue, sequence, q, full=(kind == FULL)) != blob:
        raise ValueError('output format')
    return kind, src, sink, cue, sequence, q


def accept_output(cache, blob, boundary, nodes):
    """Apply a legal delivered frame; False means a stale or duplicate frame."""
    nodes = _nodes(nodes)
    if isinstance(boundary,bool) or not isinstance(boundary,int) or boundary<0:
        raise ValueError('logical arrival boundary must be a nonnegative integer')
    if not isinstance(cache, list) or len(cache) != nodes:
        raise ValueError('per-node cache shape')
    kind, src, sink, cue, sequence, q = parse_output(blob)
    if sink != 0 or src >= nodes or cue >= boundary:
        raise ValueError('unavailable or nonlocal output')
    if boundary < cue + len(shortest_route(src,nodes)):
        raise ValueError('output arrived before its paid route')
    old = cache[src]
    if old is not None:
        if (not isinstance(old, list) or len(old) != 4 or old[0] < 0 or old[1] not in (CHEAP, FULL)
                or old[2] != old[0] + 1 or not 0 <= old[3] <= 255):
            raise ValueError('invalid cache entry')
        old_window, old_kind, old_sequence, old_q = old
        if (cue, kind, sequence) == (old_window, old_kind, old_sequence):
            if q != old_q:
                raise ValueError('conflicting same-version payload')
            return False
        if cue < old_window or (cue == old_window and kind < old_kind):
            return False
    cache[src] = [cue, kind, sequence, q]
    return True


def _input(case, cheap_q, full_q):
    controls = g.simulate(case)
    ticks = _integer(case['ticks'], 4, 65532)
    nodes = _nodes(case['nodes'])
    if ticks % 4:
        raise ValueError('complete resource blocks required')
    cheap = np.asarray(cheap_q)
    if cheap.dtype != np.uint8 or cheap.shape != (ticks, nodes):
        raise ValueError('uint8 [ticks,nodes] fixture required')
    if getattr(full_q, 'dtype', None) != np.dtype(np.uint8) or getattr(full_q, 'shape', None) != (ticks, nodes):
        raise ValueError('uint8 [ticks,nodes] fixture required')
    if len(controls['trace']) != ticks:
        raise ValueError('control trace horizon')
    return controls, ticks, nodes, cheap, full_q


def _frame(frame_id, kind, sender, window, q, issued, copy, lag, nodes):
    wire = output(sender, window, window + 1, int(q), full=(kind == FULL))
    route = shortest_route(sender, nodes)
    send_tick = issued + copy * lag
    return dict(id=frame_id, kind=kind, sender=sender, source_window=window,
                sequence=window + 1, q=int(q), issued_tick=issued, send_tick=send_tick,
                route=route, copy=copy, wire_hex=wire.hex())


def _hops(frame):
    wire = frame['wire_hex']
    return [dict(frame_id=frame['id'], hop_index=index, sender=left, receiver=right,
                 send_tick=frame['send_tick'] + index, arrival_tick=frame['send_tick'] + index + 1,
                 wire_hex=wire)
            for index, (left, right) in enumerate(zip(frame['route'][:-1], frame['route'][1:], strict=True))]


def _cache_snapshot(cache):
    return [None if value is None else value.copy() for value in cache]


def _boundary(cache, boundary, nodes):
    numerator = sum(255 if value is None else 2 * value[3] for value in cache)
    return dict(boundary=boundary, cache=_cache_snapshot(cache), probability_numerator=numerator,
                probability_denominator=510 * nodes)


def simulate(case, cheap_q, full_q):
    """Replay fixed control grants and output delivery; this is not a policy API."""
    controls, ticks, nodes, cheap, full_q = _input(case, cheap_q, full_q)
    copies = _integer(case['copies'], 1, 2)
    lag = _integer(case.get('duplicate_lag', 0), 0, ticks)
    frames, hops, frame_id = [], [], 0
    for window in range(ticks):
        permitted = controls['trace'][window]['permitted_nodes']
        if len(permitted) != len(set(permitted)) or any(not isinstance(node, int) or not 0 <= node < nodes for node in permitted):
            raise ValueError('control permitted-node trace')
        for sender in range(nodes):
            for kind in (CHEAP, FULL):
                if kind == FULL:
                    if sender not in permitted:
                        continue
                    value = _integer(full_q[window, sender], 0, 255)
                else:
                    value = _integer(cheap[window, sender], 0, 255)
                count = 1 if sender == 0 else copies
                for copy in range(count):
                    frame = _frame(frame_id, kind, sender, window, value, window + 1, copy, lag, nodes)
                    frames.append(frame); hops.extend(_hops(frame)); frame_id += 1
    by_id = {frame['id']: frame for frame in frames}
    final_arrival = {frame['id']: (frame['issued_tick'] if frame['sender'] == 0 else
                                   frame['send_tick'] + len(frame['route']) - 1) for frame in frames}
    deliveries = sorted(((tick, identifier) for identifier, tick in final_arrival.items()), key=lambda pair: pair)
    cache = [None] * nodes
    boundaries = [_boundary(cache, 0, nodes)]
    arrivals = []
    for boundary in range(1, ticks + 1):
        for tick, identifier in deliveries:
            frame = by_id[identifier]
            if tick != boundary or frame['sender'] == 0:
                continue
            accepted = accept_output(cache, bytes.fromhex(frame['wire_hex']), boundary, nodes)
            arrivals.append(dict(frame_id=identifier, arrival_tick=tick, accepted=accepted))
        for tick, identifier in deliveries:
            frame = by_id[identifier]
            if tick == boundary and frame['sender'] == 0:
                accepted = accept_output(cache, bytes.fromhex(frame['wire_hex']), boundary, nodes)
                arrivals.append(dict(frame_id=identifier, arrival_tick=tick, accepted=accepted))
        boundaries.append(_boundary(cache, boundary, nodes))
    drain_arrivals = []
    for tick, identifier in deliveries:
        if tick > ticks:
            frame = by_id[identifier]
            accepted = accept_output(cache, bytes.fromhex(frame['wire_hex']), tick, nodes)
            drain_arrivals.append(dict(frame_id=identifier, arrival_tick=tick, accepted=accepted))
    remote_hops = [hop for hop in hops]
    control_costs = controls['costs']
    reserved_tx = len(remote_hops) * OUTPUT.size
    reserved_rx = reserved_tx
    output_tx_deadline = sum(OUTPUT.size for hop in remote_hops if hop['send_tick'] <= ticks)
    output_rx_deadline = sum(OUTPUT.size for hop in remote_hops if hop['arrival_tick'] <= ticks)
    costs = dict(control_reserved_TX_bytes=control_costs['request_TX_bytes'] + control_costs['token_TX_bytes'],
                 control_reserved_RX_bytes=control_costs['reserved_RX_bytes'],
                 output_reserved_TX_bytes=reserved_tx, output_reserved_RX_bytes=reserved_rx,
                 output_TX_by_deadline_bytes=output_tx_deadline, output_RX_by_deadline_bytes=output_rx_deadline,
                 output_pending_TX_bytes=reserved_tx-output_tx_deadline, output_pending_RX_bytes=reserved_rx-output_rx_deadline,
                 reserved_TX_bytes=control_costs['request_TX_bytes']+control_costs['token_TX_bytes']+reserved_tx,
                 reserved_RX_bytes=control_costs['reserved_RX_bytes']+reserved_rx,
                 cheap_node_windows=nodes*ticks,
                 full_node_windows=sum(len(row['permitted_nodes']) for row in controls['trace']),
                 output_local_frames=sum(frame['sender'] == 0 for frame in frames),
                 output_wire_frames=sum(frame['sender'] != 0 for frame in frames),
                 output_reserved_hops=len(remote_hops),
                 scope='reference application bytes only; not compute operations, energy, or physical radio cycles')
    return dict(controls=controls, frames=frames, hops=hops, arrivals=arrivals, boundaries=boundaries,
                readouts=[dict(boundary=row['boundary'], probability_numerator=row['probability_numerator'],
                               probability_denominator=row['probability_denominator'])
                          for row in boundaries if row['boundary']], pending_frames=[identifier for tick, identifier in deliveries if tick > ticks],
                pending_hops=[dict(frame_id=hop['frame_id'], hop_index=hop['hop_index']) for hop in hops if hop['arrival_tick'] > ticks],
                drain_arrivals=drain_arrivals, final_drain_cache=_cache_snapshot(cache), costs=costs)
