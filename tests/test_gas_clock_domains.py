from copy import deepcopy
import pytest
from autorole.data.gas_nullable_clock import NullableU32Clock
from autorole.models.gas_clock_domains import _one, derive_clock_domains, validate_clock_domains


def _clock(ticks):
    clock = NullableU32Clock(); clock.set(None); last = None
    for tick in ticks:
        for _ in range(2 if last is None else 3): assert clock.read() == last
        clock.set(tick); last = tick
    return clock.record()


def test_full_getter_bytes_partition_and_conserve():
    original = _clock([0, 2]); frozen = deepcopy(original)
    cut = _one(original, [(0, 'ReceiverCache.ingest'), (2, 'ReceiverCache.fuse')], 'receiver')
    assert cut['domains'] == {'deployment': {'read_bytes': 11, 'write_bytes': 20},
                             'audit_runtime': {'read_bytes': 6, 'write_bytes': 0}}
    assert original == frozen
    assert [op['read_bytes'] for op in cut['operations'] if op['domain'] == 'audit_runtime'] == [1, 5]


@pytest.mark.parametrize('mutation', [
    lambda r: r['operations'].pop(2),
    lambda r: r['operations'][2]['events'][0].__setitem__('bytes', 0),
])
def test_omitted_or_altered_actual_access_rejected(mutation):
    record = _clock([0, 2]); mutation(record)
    with pytest.raises(ValueError): _one(record, [(0, 'ingest'), (2, 'fuse')], 'receiver')


def test_empty_schedule_retains_both_initialization_writes():
    cut = _one(_clock([]), [], 'receiver')
    assert cut['domains']['deployment'] == {'read_bytes': 0, 'write_bytes': 10}


def test_report_cut_rejects_domain_tamper():
    record = _clock([0, 0])
    legacy = {'raw_rollout_counters': {'mode': 'FULL'},
              'execution_buffers': {'receiver': {'fusions': [{'decision_tick': 0}]},
                                    'host_frame_schedule': [{'tick': 0, 'scores': [{}], 'feedback': None}]},
              'finite_payload_execution': {'receiver_clock': record, 'belief_clocks': []},
              'finite_payload_summary': {'actual_clock_RW_bytes': 37}}
    cut = derive_clock_domains(legacy)
    assert validate_clock_domains(cut, legacy) == cut
    cut['clocks'][0]['operations'][2]['domain'] = 'audit_runtime'
    with pytest.raises(ValueError): validate_clock_domains(cut, legacy)
