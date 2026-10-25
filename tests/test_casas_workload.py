from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
from audit_casas_workload import distribution, summarize


def test_sparse_workload_preserves_zeros_private_mask_and_all_node_prechecks():
    on=np.zeros((5,31),np.int32);off=on.copy()
    on[1,:3]=1;off[1,1]=2;off[4,0]=1
    result=summarize(on,off,np.array([False,True,False,False,True]),11)
    all_ticks=result['populations']['all_ticks']['raw_event_push_nodes']
    scored=result['populations']['private_scored_ticks']['raw_event_push_nodes']
    assert all_ticks['histogram']=={'0':3,'1':1,'3':1}
    assert all_ticks['median']==0 and scored['median']==1 and scored['p95']==3
    assert all_ticks['report_caps']['2']['overflow_ticks']==1
    assert all_ticks['report_caps']['2']['excess_reports']==1
    assert result['PIR_record_events']==6 and result['all_node_counter_prechecks']==155
    assert result['logical_payload']['raw_event_push_total']==20
    assert result['logical_payload']['two_nodes_per_tick_score_total']==120


def test_uint16_overflow_is_not_silently_clipped_or_losslessly_claimed():
    on=np.zeros((1,31),np.int32);off=on.copy();on[0,0]=65536
    result=summarize(on,off,np.array([True]),2)
    assert not result['observed_uint16_counter_pair_lossless']
    assert result['logical_payload']['raw_event_push_total'] is None


@pytest.mark.parametrize('values',[[],[-1],[.5],[[1,2]]])
def test_distribution_rejects_invalid_inputs(values):
    with pytest.raises(ValueError):distribution(np.array(values))
