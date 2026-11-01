from copy import deepcopy
import numpy as np
import pytest
from autorole.data.gas_wire import encode_score,decode_score
from autorole.data.gas_wire_buffers import WireBufferObserver
from autorole.models.gas_joined_payloads import JoinedPayloadTimeline


def _wire_path(observe_sources,clone=False):
    with JoinedPayloadTimeline(observe_sources=observe_sources) as joined:
        scores=np.arange(10,dtype=np.int32);joined.array(scores,'external_test_input',produced=False)
        wire=WireBufferObserver();packet=encode_score(21,0,0,scores,buffer_observer=wire)
        joined.caller('packet',operation='acquire',payload=packet,kind='score')
        row=decode_score(packet,buffer_observer=wire)
        value=row['acc'].copy()if clone else row['acc']
        with wire.operation('receiver_ingest',tick=21,node_id=0,packet=packet)as event:
            event('read','decoded_score_acc_i32',value,digest=True)
        del value,row
        joined.caller('packet',operation='audit_transfer',payload=packet,kind='score')
        del scores,packet
    core=joined.record()
    return core,joined.sources.record(core)if observe_sources else None


def test_optional_source_identity_keeps_actual_timeline_unchanged():
    plain,_=_wire_path(False);observed,sidecar=_wire_path(True)
    assert observed==plain and not sidecar['missing_borrowed']


def test_cross_namespace_reads_resolve_exact_decoder_and_packet_owner():
    _,sidecar=_wire_path(True)
    producer=next(e['token']for e in sidecar['buffer_events']if e['operation']=='allocate'and e['field']=='score_acc_i32')
    consumer=next(e['token']for e in sidecar['buffer_events']if e['field']=='decoded_score_acc_i32')
    assert producer==consumer
    assert next(e['token']for e in sidecar['buffer_events']if e['field']=='score_packet_u8_borrowed')is not None


def test_equal_cloned_values_do_not_fabricate_borrowed_owner_identity():
    _,sidecar=_wire_path(True,clone=True)
    assert any(e['field']=='decoded_score_acc_i32'and e['bytes']==40 for e in sidecar['missing_borrowed'])
    assert next(e['token']for e in sidecar['buffer_events']if e['field']=='decoded_score_acc_i32')is None


@pytest.mark.parametrize('value',[1,None,'yes'])
def test_source_observation_switch_is_strict_boolean(value):
    with pytest.raises(ValueError):JoinedPayloadTimeline(observe_sources=value)
