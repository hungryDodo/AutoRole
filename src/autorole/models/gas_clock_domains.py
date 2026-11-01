"""Source-bound domain cut of unchanged successful typed-clock observations.

The property getter reads the full packed value even for a presence test.  We
retain those executed bytes: only the final getter used by work counters is
audit work.  This module neither rewrites old records nor infers machine loads.
"""
from copy import deepcopy
import hashlib
from pathlib import Path

from autorole.data.gas_nullable_clock import validate_nullable_clock

_SOURCES = {
    'src/autorole/data/gas_wire.py': 'e479c193cdb2dc419331d8ecbfa7bc0d121277ab91d13771121b5ab34e3a970f',
    'src/autorole/data/gas_nullable_clock.py': '67bf2f2ab893b2b8c7ddc9553ecf46910c746449bf41287ffd81195579e1cb6e',
    'src/autorole/models/gas_finite_payloads.py': 'f83a1cfcbed0c2d67dd5bac236ec413c023f93164bb202528adb3ef3a26d59f7',
}


def _source_contract():
    root = Path(__file__).resolve().parents[3]
    for name, expected in _SOURCES.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError('clock source contract changed: ' + name)
    return dict(_SOURCES)


def _schedule(legacy):
    execution = legacy['execution_buffers']; mode = legacy['raw_rollout_counters']['mode']
    fusions = {row['decision_tick'] for row in execution['receiver']['fusions']}
    receiver, beliefs, pending = [], [], False
    for frame in execution['host_frame_schedule']:
        tick = frame['tick']
        if pending:
            beliefs.append((tick, 'CausalBeliefState.receive')); pending = False
        if mode in {'DIRECT_CONTEXT_H1', 'HELD_CONTEXT_H8'}:
            beliefs.append((tick, 'CausalBeliefState.before_decision'))
        receiver.extend((tick, 'ReceiverCache.ingest') for _ in frame['scores'])
        if tick in fusions: receiver.append((tick, 'ReceiverCache.fuse'))
        pending = frame['feedback'] is not None
    if pending: beliefs.append((81, 'CausalBeliefState.receive'))
    return receiver, beliefs


def _one(record, schedule, identity):
    calls = [dict(op='set', value=None)]; tags = [('deployment', 'constructor.init'), ('deployment', 'constructor.reset')]
    last = None
    for tick, site in schedule:
        kinds = [('deployment', site + '.rewind_presence')]
        if last is not None: kinds.append(('deployment', site + '.rewind_value'))
        kinds.append(('audit_runtime', site + '.counter_presence'))
        calls.extend(dict(op='read', result=last) for _ in kinds)
        calls.append(dict(op='set', value=tick))
        tags.extend(kinds); tags.append(('deployment', site + '.state_update')); last = tick
    _, totals = validate_nullable_clock(record, calls)
    if len(tags) != len(record['operations']): raise ValueError('clock domain schedule differs')
    counts = {domain: dict(read_bytes=0, write_bytes=0) for domain in ('deployment', 'audit_runtime')}
    operations = []
    for operation, (domain, site) in zip(record['operations'], tags):
        reads = sum(e['bytes'] for e in operation['events'] if e['operation'] == 'read')
        writes = sum(e['bytes'] for e in operation['events'] if e['operation'] == 'write')
        counts[domain]['read_bytes'] += reads; counts[domain]['write_bytes'] += writes
        operations.append(dict(ordinal=operation['ordinal'], op=operation['op'], domain=domain,
                               site=site, read_bytes=reads, write_bytes=writes,
                               slots=[dict(slot=e['slot'], operation=e['operation'], bytes=e['bytes'], sha256=e['sha256']) for e in operation['events']]))
    for field in ('read_bytes', 'write_bytes'):
        if sum(c[field] for c in counts.values()) != totals[field]: raise ValueError('clock domain conservation differs')
    return dict(identity=identity, transitions=len(schedule), operations=operations, domains=counts, original_totals=deepcopy(totals))


def derive_clock_domains(legacy):
    """Consume an already validated v5 report with actual finite observations."""
    sources = _source_contract(); record = legacy['finite_payload_execution']
    receiver, beliefs = _schedule(legacy)
    rows = [_one(record['receiver_clock'], receiver, 'receiver')]
    mode = legacy['raw_rollout_counters']['mode']
    if len(record['belief_clocks']) != (9 if mode in {'DIRECT_CONTEXT_H1', 'HELD_CONTEXT_H8'} else 0):
        raise ValueError('clock domain belief multiplicity differs')
    for node, item in enumerate(record['belief_clocks']):
        if type(item['node']) is not int or item['node'] != node: raise ValueError('clock node differs')
        rows.append(_one(item['record'], beliefs, f'belief.{node}'))
    totals = {domain: {field: sum(row['domains'][domain][field] for row in rows)
                       for field in ('read_bytes', 'write_bytes')} for domain in ('deployment', 'audit_runtime')}
    total = sum(sum(row.values()) for row in totals.values())
    if total != legacy['finite_payload_summary']['actual_clock_RW_bytes']:
        raise ValueError('clock domains differ from immutable total')
    return dict(schema='autorole.gas-clock-domain-cut.v1', source_contract=sources,
                clocks=rows, domains=totals, total_RW_bytes=total,
                convention='full actual property-getter payload; final counter-only getter audit; all init/reset/state writes deployment',
                unchanged_legacy=True, complete_named_clock_domain_cut=True)


def validate_clock_domains(record, legacy):
    expected = derive_clock_domains(legacy)
    from .gas_caller_validation import _same
    if not _same(record, expected): raise ValueError('clock domain cut differs')
    return expected
