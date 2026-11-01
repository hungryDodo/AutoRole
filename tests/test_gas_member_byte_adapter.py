import pytest
from copy import deepcopy
from decimal import InvalidOperation, localcontext
from autorole.data.gas_member_byte_adapter import adapt_member_row
from autorole.data.gas_member_byte_validation import validate_member_row_record

def _row():
    fields=[b'0']*92
    for n in range(9):
        fields[11+9*n]=b'1'; fields[12+9*n:20+9*n]=[b'1']*8
    return b' '.join(fields)

def test_selected_adapter_output_and_width():
    values,record=adapt_member_row(_row(),expected_width=92,selected_nodes=(0,8))
    assert values.shape==(2,8) and len(record['selected'])==16

def test_adapter_rejects_layout_and_nodes():
    with pytest.raises(ValueError):adapt_member_row(_row(),expected_width=91,selected_nodes=(0,))
    with pytest.raises(ValueError):adapt_member_row(_row(),expected_width=92,selected_nodes=(True,))


@pytest.mark.parametrize('width',[91,92])
@pytest.mark.parametrize('nodes',[(0,),(8,),(2,0,8),tuple(range(9))])
def test_original_tokens_spans_values_and_ownership_replay(width,nodes):
    fields=_row().split()
    for n in range(9):
        fields[12+9*n:20+9*n]=[b'0.00000051',b'0.0000005',b'0.0000015',b'1e-100',
                                   b'100.0000005',b'_+1__e+_2',b'9.223372e12',b'100']
    if width==91:del fields[11]
    line=b'\t'+b'\x1c '.join(fields)+b'\r\n'
    output,record=adapt_member_row(line,expected_width=width,selected_nodes=nodes)
    summary=validate_member_row_record(record,expected_line=line,expected_width=width,selected_nodes=nodes,output=output)
    assert summary['values']==[1,0,2,0,100000000,100000000,9223372000000000000,100000000]*len(nodes)
    assert summary['complete_deployment_cost']is False and record['ownership']['span_initialized_bytes']==4*width


@pytest.mark.parametrize('change',[
    lambda r:r.pop('ownership'),
    lambda r:r['selected'].pop(),
    lambda r:r['selected'][0].__setitem__('node',8),
    lambda r:r['selected'][0].__setitem__('span',[0,1]),
    lambda r:r['selected'][0].__setitem__('result',0),
    lambda r:r['selected'][0]['parser']['actual'].__setitem__('logical_read_bytes',0),
    lambda r:r['traffic'].__setitem__('deployment_adapter_read_bytes',0),
    lambda r:r['traffic'].__setitem__('source_adapter_write_bytes',0),
    lambda r:r['ownership'].__setitem__('weak_span_release_observed',1),
    lambda r:r.__setitem__('known_peak_bytes',0),
    lambda r:r['events'].pop(),
    lambda r:r.__setitem__('native_member_admission',True),
])
def test_changed_or_missing_evidence_is_rejected(change):
    line=_row();output,record=adapt_member_row(line,expected_width=92,selected_nodes=(0,))
    bad=deepcopy(record);change(bad)
    with pytest.raises(ValueError):validate_member_row_record(bad,expected_line=line,expected_width=92,selected_nodes=(0,),output=output)


def test_identity_destination_and_unretained_records_do_not_self_authenticate():
    line=_row();output,record=adapt_member_row(line,expected_width=92,selected_nodes=(0,))
    with pytest.raises(ValueError):validate_member_row_record(record,expected_line=line+b' ',expected_width=92,selected_nodes=(0,))
    output[0,0]=0
    with pytest.raises(ValueError):validate_member_row_record(record,expected_line=line,expected_width=92,selected_nodes=(0,),output=output)
    _,record=adapt_member_row(line,expected_width=92,selected_nodes=(0,),retain_parser_records=False)
    assert record['traffic']['parser_totals']=='unknown_not_invented'
    with pytest.raises(ValueError):validate_member_row_record(record,expected_line=line,expected_width=92,selected_nodes=(0,))


@pytest.mark.parametrize('line',[_row()+b' 0',b'1 '*100,b'\xff',b' '*8193,b''])
def test_invalid_rows_reject_before_unsafe_span_writes(line):
    with pytest.raises(ValueError):adapt_member_row(line,expected_width=92,selected_nodes=(0,))


def test_layout_audit_trap_and_unselected_resistance_boundary():
    fields=_row().split();fields[11]=b'sNaN'
    with localcontext()as context:
        context.traps[InvalidOperation]=False
        with pytest.raises(ValueError):adapt_member_row(b' '.join(fields),expected_width=92,selected_nodes=(0,))
    fields=_row().split();fields[-1]=b'broken'
    values,record=adapt_member_row(b' '.join(fields),expected_width=92,selected_nodes=(0,))
    assert values[0,0]==1000000 and record['requires_independent_legacy_admission']is True


def test_frontend_borrows_adapter_array_and_charges_validation_separately():
    import numpy as np
    import weakref
    from autorole.data.gas_streaming import GasStreamingFrontend
    line=_row();output,_=adapt_member_row(line,expected_width=92,selected_nodes=(0,8))
    reference=weakref.ref(output);frontend=GasStreamingFrontend()
    view=output[0];frontend.consume_parsed_member_array(view)
    assert frontend._current_sum==[1000000]*8
    assert frontend.parsed_member_array_input_record['validation_source_read_bytes']==64
    assert frontend.parsed_member_array_input_record['consumption_source_read_bytes']==64
    assert frontend.counters['decimal_parse_calls']==0
    del view,output
    assert reference()is None
    for bad in (np.zeros(8,dtype=np.int32),np.full(8,-1,dtype='<i8'),np.zeros(16,dtype='<i8')[::2]):
        with pytest.raises(ValueError):frontend.consume_parsed_member_array(bad)
