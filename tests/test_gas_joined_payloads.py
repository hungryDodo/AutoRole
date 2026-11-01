from copy import deepcopy
import numpy as np
import pytest
from autorole.models.gas_joined_payloads import JoinedPayloadTimeline,watch_array
from autorole.models.gas_joined_validation import validate_joined_timeline
from autorole.data.gas_ascii_member_parser import parse_ascii_member_token
from autorole.data.gas_parser_work_validation import validate_parser_work

def _balanced():
    with JoinedPayloadTimeline()as timeline:
        for sample in range(2):
            timeline.boundary(dict(boundary='row_begin',second=0,sample=sample,row_bytes=b'one',selected_nodes=(0,)))
            first=watch_array(np.empty(1024,dtype=np.uint8),'parser_digits')
            second=watch_array(np.empty(1,dtype='<i8'),'parser_result')
            del first,second
            timeline.boundary(dict(boundary='row_end',second=0,sample=sample))
    return timeline.record()

def test_shared_balanced_fragments_replay_once_and_preserve_multiplicity():
    record=_balanced();summary=validate_joined_timeline(record,expected_rows_per_bin=[2])
    assert len(record['row_templates'])==1 and summary['rows']==2
    assert summary['peak']['deployment']==1032 and summary['peak']['all_named']==1035

@pytest.mark.parametrize('change',[
    lambda r:r['events'].pop(),lambda r:r['row_runs'][0].__setitem__('count',1),
    lambda r:r['peak'].__setitem__('deployment',0),lambda r:r.__setitem__('clock_steps',0),
    lambda r:next(iter(r['row_templates'].values()))['events'].pop(),
])
def test_omitted_or_forged_owner_fragments_are_rejected(change):
    record=deepcopy(_balanced());change(record)
    with pytest.raises(ValueError):validate_joined_timeline(record,expected_rows_per_bin=[2])

def test_packet_transfer_adopts_original_owner_without_double_charge():
    payload=bytes(46)
    with JoinedPayloadTimeline()as timeline:
        owner=timeline.namespace('wire');timeline.buffer(owner,'allocate','score_packet_u8',46)
        timeline.buffer(owner,'transfer','score_packet_u8',46)
        timeline.caller('packet',operation='acquire',payload=payload,kind='score')
        timeline.caller('packet',operation='audit_transfer',payload=payload,kind='score')
    summary=validate_joined_timeline(timeline.record(),expected_rows_per_bin=[])
    assert summary['peak']['deployment']==46 and timeline.record()['live']==[]

@pytest.mark.parametrize('token,count',[(b'9223372036854.775807',39),(b'1.0000006',2)])
def test_parser_comparisons_follow_evaluated_shortcircuit(token,count):
    work=[];_,record=parse_ascii_member_token(token,work_observer=work.append)
    key='checked_accumulator_comparisons'if token.startswith(b'922')else'ties_even_comparisons'
    assert work[0]['counts'][key]==count
    assert validate_parser_work(work[0],record)['nonMAC_multiplications']>0
