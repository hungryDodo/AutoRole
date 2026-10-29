"""Ordinary frontend-grant control semantics, without perception or task scores."""
from __future__ import annotations
import hashlib
import struct

REQUEST = struct.Struct('<BBBHHB')
TOKEN = struct.Struct('<BBBBIH')


def integer(value, low, high):
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError('integer field out of bounds')
    return value


def neighbors(node, nodes):
    return tuple(sorted({(node - 1) % nodes, (node + 1) % nodes}))


def request(sender, receiver, source_window, sequence, code):
    fields = (integer(sender, 0, 254), integer(receiver, 0, 254),
              integer(source_window, 0, 65534), integer(sequence, 1, 65535), integer(code, 0, 255))
    if sender == receiver: raise ValueError('self request')
    return REQUEST.pack(1, *fields)


def parse_request(blob):
    if len(blob) != 8: raise ValueError('request length')
    kind, src, dst, cue, seq, code = REQUEST.unpack(blob)
    if kind != 1 or request(src, dst, cue, seq, code) != blob: raise ValueError('request format')
    return src, dst, cue, seq, code


def validate_request_send(blob, send_tick, nodes):
    src, dst, cue, seq, code = parse_request(blob)
    if src >= nodes or dst not in neighbors(src, nodes) or cue != send_tick - 1 or seq != send_tick:
        raise ValueError('nonlocal or temporally unavailable cue')
    return src, dst, cue, seq, code


def token(sender, receiver, token_id, epoch, send_tick):
    fields = (integer(sender, 0, 254), integer(receiver, 0, 254), integer(token_id, 0, 254),
              integer(epoch, 1, 2 ** 32 - 1), integer(send_tick, 0, 65535))
    if sender == receiver: raise ValueError('self transfer')
    return TOKEN.pack(2, *fields)


def parse_token(blob):
    if len(blob) != 10: raise ValueError('token length')
    kind, src, dst, tid, epoch, tick = TOKEN.unpack(blob)
    if kind != 2 or token(src, dst, tid, epoch, tick) != blob: raise ValueError('token format')
    return src, dst, tid, epoch, tick


def earliest_grant_window(cue_window, token_delay):
    integer(cue_window, 0, 65530); integer(token_delay, 0, 1)
    decision = ((cue_window + 2 + 3) // 4) * 4
    return decision + token_delay


def cases():
    result = []
    for n, k in ((4, 1), (6, 2)):
        for delay in (0, 1):
            for copies in (1, 2):
                events = [(t, tid, (tid + t // 4 - 1) % n, (tid + t // 4) % n)
                          for t in (4, 8, 12) for tid in range(k)]
                result.append({'name': f'n{n}k{k}_d{delay}_copies{copies}', 'nodes': n, 'tokens': k,
                               'ticks': 16, 'delay': delay, 'copies': copies, 'transfers': events})
    result.append({'name': 'colocation', 'nodes': 4, 'tokens': 2, 'ticks': 12, 'delay': 1, 'copies': 2,
                   'transfers': [(4, 0, 0, 1), (4, 1, 1, 2), (8, 1, 2, 1)]})
    return result


def simulate(case, transfer_packets=None):
    """Validate predeclared control traffic; no policy or expensive model is run."""
    n, k, ticks, delay, copies = (case[x] for x in ('nodes', 'tokens', 'ticks', 'delay', 'copies'))
    duplicate_lag = integer(case.get('duplicate_lag', 0), 0, ticks)
    integer(n, 3, 255); integer(k, 1, n); integer(ticks, 4, 65532)
    integer(delay, 0, 1); integer(copies, 1, 2)
    if ticks % 4: raise ValueError('complete slow blocks required')
    owner = list(range(k)); epoch = [0] * k
    seen = [[-1] * k for _ in range(n)]
    for tid in range(k): seen[tid][tid] = 0
    inbox, queue, trace = {}, [], []
    reqwire, tokenwire = bytearray(), bytearray()
    received_req = received_token = ignored_req = ignored_token = 0
    events = {}
    if transfer_packets is None:
        local_epoch = [0] * k
        for t, tid, src, dst in case['transfers']:
            local_epoch[tid] += 1
            events.setdefault(t, []).append(token(src, dst, tid, local_epoch[tid], t))
    else:
        for t, blob in transfer_packets: events.setdefault(t, []).append(blob)
    if any(t < 0 or t >= ticks for t in events): raise ValueError('transfer outside horizon')

    def accept(blob):
        nonlocal received_req, received_token, ignored_req, ignored_token
        if blob[0] == 1:
            src, dst, cue, seq, code = parse_request(blob)
            received_req += 1
            old = inbox.get((dst, src))
            if old is not None and seq <= old[1]: ignored_req += 1
            else: inbox[dst, src] = (cue, seq, code)
        elif blob[0] == 2:
            src, dst, tid, ver, sent = parse_token(blob)
            received_token += 1
            if ver <= seen[dst][tid]: ignored_token += 1; return
            if owner[tid] is not None or ver != epoch[tid]: raise ValueError('token minted or stale fork')
            seen[dst][tid] = ver; owner[tid] = dst
        else: raise ValueError('packet type')

    for t in range(ticks):
        due = [p for p in queue if p[0] == t]
        queue = [p for p in queue if p[0] != t]
        for _, blob in due: accept(blob)
        if t:
            for src in range(n):
                for dst in neighbors(src, n):
                    blob = request(src, dst, t - 1, t, (t - 1 + src) % 4)
                    validate_request_send(blob, t, n)
                    for copy in range(copies):
                        reqwire.extend(blob); queue.append((t + 1 + copy * duplicate_lag, blob))
        for blob in events.get(t, []):
            src, dst, tid, ver, sent = parse_token(blob)
            if (t < 4 or t % 4 or sent != t or tid >= k or src >= n or dst not in neighbors(src, n)
                    or owner[tid] != src or ver != epoch[tid] + 1):
                raise ValueError('illegal token action')
            owner[tid] = None; epoch[tid] = ver
            for copy in range(copies):
                tokenwire.extend(blob)
                if delay + copy * duplicate_lag: queue.append((t + delay + copy * duplicate_lag, blob))
                else: accept(blob)
        active = sorted({x for x in owner if x is not None})
        inflight = [tid for tid, value in enumerate(owner) if value is None]
        # Evaluator invariant; global locations are never a runtime policy input.
        for tid in inflight:
            if not any(blob[0] == 2 and parse_token(blob)[2:4] == (tid, epoch[tid]) for _, blob in queue):
                raise ValueError('lost token without declared fault model')
        if len(active) > k: raise ValueError('frontend budget exceeded')
        trace.append({'tick': t, 'owners': owner.copy(), 'epochs': epoch.copy(),
                      'permitted_nodes': active, 'inflight_tokens': inflight,
                      'request_cache': [[dst, src, *values] for (dst, src), values in sorted(inbox.items())]})
    requests, tokens = bytes(reqwire), bytes(tokenwire)
    costs = {'request_TX_bytes': len(requests), 'token_TX_bytes': len(tokens),
             'reserved_RX_bytes': len(requests) + len(tokens),
             'within_horizon_request_RX_bytes': received_req * 8,
             'within_horizon_token_RX_bytes': received_token * 10,
             'ignored_duplicate_requests': ignored_req, 'ignored_duplicate_tokens': ignored_token,
             'pending_bytes': sum(len(blob) for _, blob in queue),
             'always_paid_cheapcue_node_windows': n * ticks,
             'permitted_frontend_node_windows': sum(len(x['permitted_nodes']) for x in trace),
             'inflight_token_windows': sum(len(x['inflight_tokens']) for x in trace),
             'scope': 'logical permissions and application bytes, not actual perception, acquisition energy, MACs or radio'}
    return {'trace': trace, 'costs': costs, 'request_stream': requests, 'token_stream': tokens,
            'request_sha256': hashlib.sha256(requests).hexdigest(), 'token_sha256': hashlib.sha256(tokens).hexdigest(),
            'pending': [[t, b.hex()] for t, b in queue]}
