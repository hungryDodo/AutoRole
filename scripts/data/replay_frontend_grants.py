#!/usr/bin/env python3
"""Independent literal timeline and byte replay for the control-only preflight."""
from __future__ import annotations
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / 'src'))
import audit_sensorscope_metadata as caps
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state, verify_file_evidence, write_exclusive_json
BASE = ROOT / 'outputs/p1r_activity/preperception_grants_v1'
CFG = 'configs/tasks/preperception_grants_v1.yaml'


def expected_cases():
    result = []
    for n, k in ((4, 1), (6, 2)):
        for d in (0, 1):
            for copies in (1, 2):
                owner = list(range(k)); events = []
                for t in (4, 8, 12):
                    for tid in range(k):
                        dst = (owner[tid] + 1) % n
                        events.append([t, tid, owner[tid], dst]); owner[tid] = dst
                result.append({'name': f'n{n}k{k}_d{d}_copies{copies}', 'nodes': n, 'tokens': k, 'ticks': 16,
                               'delay': d, 'copies': copies, 'transfers': events})
    result.append({'name': 'colocation', 'nodes': 4, 'tokens': 2, 'ticks': 12, 'delay': 1, 'copies': 2,
                   'transfers': [[4, 0, 0, 1], [4, 1, 1, 2], [8, 1, 2, 1]]})
    return result


def expected(case):
    n, k, ticks, d, copies = (case[x] for x in ('nodes', 'tokens', 'ticks', 'delay', 'copies'))
    req, tok, pending = bytearray(), bytearray(), []
    for t in range(1, ticks):
        for src in range(n):
            for dst in sorted(((src - 1) % n, (src + 1) % n)):
                wire = bytes([1, src, dst]) + (t - 1).to_bytes(2, 'little') + t.to_bytes(2, 'little') + bytes([(t - 1 + src) % 4])
                req.extend(wire * copies)
                if t + 1 >= ticks: pending.extend([[t + 1, wire.hex()]] * copies)
    versions = [0] * k
    for t, tid, src, dst in case['transfers']:
        versions[tid] += 1
        wire = bytes([2, src, dst, tid]) + versions[tid].to_bytes(4, 'little') + t.to_bytes(2, 'little')
        tok.extend(wire * copies)
    trace = []
    for t in range(ticks):
        owners, epochs = [], []
        for tid in range(k):
            owner, epoch = tid, 0
            for sent, token, src, dst in case['transfers']:
                if token == tid and sent <= t:
                    epoch += 1; owner = None if t < sent + d else dst
            owners.append(owner); epochs.append(epoch)
        inbox = []
        if t >= 2:
            for dst in range(n):
                for src in sorted(((dst - 1) % n, (dst + 1) % n)):
                    inbox.append([dst, src, t - 2, t - 1, (t - 2 + src) % 4])
        trace.append({'tick': t, 'owners': owners, 'epochs': epochs,
                      'permitted_nodes': sorted(set(x for x in owners if x is not None)),
                      'inflight_tokens': [i for i, x in enumerate(owners) if x is None], 'request_cache': inbox})
    costs = {'request_TX_bytes': len(req), 'token_TX_bytes': len(tok), 'reserved_RX_bytes': len(req) + len(tok),
             'within_horizon_request_RX_bytes': 2 * n * (ticks - 2) * copies * 8,
             'within_horizon_token_RX_bytes': len(tok), 'ignored_duplicate_requests': 2 * n * (ticks - 2) * (copies - 1),
             'ignored_duplicate_tokens': len(case['transfers']) * (copies - 1), 'pending_bytes': 2 * n * copies * 8,
             'always_paid_cheapcue_node_windows': n * ticks,
             'permitted_frontend_node_windows': sum(len(x['permitted_nodes']) for x in trace),
             'inflight_token_windows': sum(len(x['inflight_tokens']) for x in trace)}
    return bytes(req), bytes(tok), trace, costs, pending


def reject_negative(vector):
    if vector['kind'] == 'request':
        wire = bytes.fromhex(vector['wire']); src, dst = wire[1:3]
        cue = int.from_bytes(wire[3:5], 'little'); seq = int.from_bytes(wire[5:7], 'little')
        return dst not in ((src - 1) % 4, (src + 1) % 4) or cue != vector['send_tick'] - 1 or seq != vector['send_tick']
    owner, epoch = 0, 0
    for t, blob in vector['events']:
        wire = bytes.fromhex(blob); src, dst, tid = wire[1:4]
        ver = int.from_bytes(wire[4:8], 'little'); sent = int.from_bytes(wire[8:10], 'little')
        if t < 4 or t % 4 or sent != t or tid != 0 or src != owner or dst not in ((src - 1) % 4, (src + 1) % 4) or ver != epoch + 1: return True
        owner, epoch = dst, ver
    return False


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--output-dir', type=Path, required=True); args = parser.parse_args()
    caps.establish_resources(); gate = caps.resource_gate(); args.output_dir.mkdir(parents=True, exist_ok=False)
    head, dirty = repository_state(ROOT)
    own = {p: hashlib.sha256(committed_bytes(ROOT / p, ROOT, head)).hexdigest() for p in (CFG, 'scripts/data/replay_frontend_grants.py', 'src/autorole/utils/provenance.py')}
    primary = BASE / 'primary'; report = json.loads((primary / 'result.json').read_text()); assert report['complete']
    for x in report['output_artifacts'] + report['input_bindings']: verify_file_evidence(x)
    for path, digest in report['provenance']['module_sha256'].items():
        assert hashlib.sha256(subprocess.check_output(['git', 'show', f"{report['provenance']['commit']}:{path}"], cwd=ROOT)).hexdigest() == digest
    saved = json.loads((primary / 'cases.json').read_text()); cases = expected_cases(); assert len(saved['cases']) == len(cases) == 9
    proofs = {}
    for case, actual in zip(cases, saved['cases']):
        assert actual['case'] == case
        request, token, trace, costs, pending = expected(case); folder = primary / case['name']
        flags = {'request_bytes': (folder / 'requests.bin').read_bytes() == request,
                 'token_bytes': (folder / 'tokens.bin').read_bytes() == token,
                 'request_SHA': actual['request_sha256'] == hashlib.sha256(request).hexdigest(),
                 'token_SHA': actual['token_sha256'] == hashlib.sha256(token).hexdigest(),
                 'all_trace_fields': actual['trace'] == trace,
                 'all_cost_counts': all(actual['costs'][k] == v for k, v in costs.items()), 'pending': actual['pending'] == pending}
        assert all(flags.values()); proofs[case['name']] = flags
    for x in saved['negative_controls']: assert x['rejected'] and reject_negative(x)
    horizons = []
    for d in (0, 1):
        for cue in range(16):
            decision = cue + 2
            while decision % 4: decision += 1
            horizons.append({'cue_window': cue, 'token_delay': d, 'grant_window': decision + d, 'offset_ticks': decision + d - cue})
    assert horizons == saved['horizon_table'] and report['request_bytes_q2_and_q8'] == [8, 8]
    result = {'schema': 'autorole.frontend-grants-control-replay.v1', 'complete': True, 'case_proofs': proofs,
              'negative_controls': len(saved['negative_controls']), 'horizon_table_exact': True, 'same_wire_q2_q8': True,
              'provenance': {'commit': head, 'git_status': dirty.splitlines(), 'module_sha256': own}, 'resources': gate,
              'input_bindings': [file_evidence(primary / 'result.json', purpose='primary_control')],
              'scope': 'Independent byte construction and literal timelines for nine declared control traces; no primary grant codec/state import, perception, policy quality, source qualification or novelty claim.'}
    write_exclusive_json(args.output_dir / 'result.json', result)
    print(json.dumps({'complete': True, 'cases': len(proofs), 'negative_controls': result['negative_controls']}))


if __name__ == '__main__': main()
