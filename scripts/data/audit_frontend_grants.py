#!/usr/bin/env python3
"""Control-only grant preflight; never runs perception, policies or source loaders."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / 'src'))
import yaml
import audit_sensorscope_metadata as caps
from autorole.data import frontend_grants as g
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state, write_exclusive_json
CFG = 'configs/tasks/preperception_grants_v1.yaml'
BASE = ROOT / 'outputs/p1r_activity/preperception_grants_v1'


def negative_vectors():
    result = [
        {'name': 'current_cue', 'kind': 'request', 'send_tick': 4, 'wire': g.request(0, 1, 4, 4, 2).hex()},
        {'name': 'nonneighbor_request', 'kind': 'request', 'send_tick': 4, 'wire': g.request(0, 2, 3, 4, 2).hex()},
    ]
    for name, events in [
        ('nonowner', [(4, g.token(1, 2, 0, 1, 4))]),
        ('nonneighbor_token', [(4, g.token(0, 2, 0, 1, 4))]),
        ('fast_boundary', [(3, g.token(0, 1, 0, 1, 3))]),
        ('wrong_epoch', [(4, g.token(0, 1, 0, 2, 4))]),
        ('wrong_source_tick', [(4, g.token(0, 1, 0, 1, 5))]),
        ('double_transfer', [(4, g.token(0, 1, 0, 1, 4)), (4, g.token(0, 1, 0, 1, 4))]),
    ]: result.append({'name': name, 'kind': 'transfers', 'events': [[t, b.hex()] for t, b in events]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True); args = parser.parse_args()
    if args.output_dir.resolve() != (BASE / 'primary').resolve(): raise ValueError('fixed output path required')
    caps.establish_resources(); gate = caps.resource_gate(); args.output_dir.mkdir(parents=True, exist_ok=False)
    head, dirty = repository_state(ROOT)
    paths = (CFG, 'src/autorole/data/frontend_grants.py', 'scripts/data/audit_frontend_grants.py', 'src/autorole/utils/provenance.py')
    own = {p: hashlib.sha256(committed_bytes(ROOT / p, ROOT, head)).hexdigest() for p in paths}
    cfg = yaml.safe_load(committed_bytes(ROOT / CFG, ROOT, head))
    parent = ROOT / cfg['parent']['cost_review']
    assert hashlib.sha256(parent.read_bytes()).hexdigest() == cfg['parent']['sha256']
    assert cfg['clocks']['slow_period_ticks'] == 4 and cfg['clocks']['request_latency_ticks'] == 1
    rows, artifacts = [], []
    for case in g.cases():
        trace = g.simulate(case); folder = args.output_dir / case['name']; folder.mkdir(exist_ok=False)
        for key, filename in (('request_stream', 'requests.bin'), ('token_stream', 'tokens.bin')):
            with (folder / filename).open('xb') as stream: stream.write(trace.pop(key))
            artifacts.append(file_evidence(folder / filename, purpose='canonical_control_stream'))
        rows.append({'case': case, **trace})
    negatives = negative_vectors()
    for vector in negatives:
        try:
            if vector['kind'] == 'request': g.validate_request_send(bytes.fromhex(vector['wire']), vector['send_tick'], 4)
            else: g.simulate(g.cases()[0], transfer_packets=[(t, bytes.fromhex(b)) for t, b in vector['events']])
        except ValueError as error: vector.update(rejected=True, error=str(error))
        else: raise AssertionError('negative control accepted')
    horizons = [{'cue_window': c, 'token_delay': d, 'grant_window': g.earliest_grant_window(c, d),
                 'offset_ticks': g.earliest_grant_window(c, d) - c} for d in (0, 1) for c in range(16)]
    casepath = args.output_dir / 'cases.json'; write_exclusive_json(casepath, {'cases': rows, 'negative_controls': negatives, 'horizon_table': horizons})
    artifacts.append(file_evidence(casepath, purpose='control_traces_costs_negative_vectors_and_timing'))
    report = {'schema': 'autorole.frontend-grants-control.v1', 'complete': True, 'case_count': len(rows),
              'negative_controls_rejected': len(negatives), 'horizon_offsets_d0': sorted({x['offset_ticks'] for x in horizons if x['token_delay'] == 0}),
              'horizon_offsets_d1': sorted({x['offset_ticks'] for x in horizons if x['token_delay'] == 1}),
              'request_bytes_q2_and_q8': [len(g.request(0, 1, 0, 1, q)) for q in (3, 255)],
              'provenance': {'commit': head, 'git_status': dirty.splitlines(), 'module_sha256': own, 'command': sys.argv},
              'resources': gate, 'input_bindings': [file_evidence(parent, purpose='host_cost_parent')],
              'output_artifacts': artifacts,
              'scope': 'Nine fixed scripted control traces, eight negative guards, wire/timing/conservation only; no learned policy, actual perception or task quality, native admission, novel algorithm or Goal completion.'}
    assert sum(p.stat().st_size for p in args.output_dir.rglob('*') if p.is_file()) + len(json.dumps(report)) <= 8 << 20
    write_exclusive_json(args.output_dir / 'result.json', report)
    print(json.dumps({k: report[k] for k in ('complete', 'case_count', 'negative_controls_rejected', 'horizon_offsets_d0', 'horizon_offsets_d1', 'request_bytes_q2_and_q8')}))


if __name__ == '__main__': main()
