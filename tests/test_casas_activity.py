from pathlib import Path
import json
import sys

import numpy as np
import pytest

from autorole.data.casas_activity import prepare_fit

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
import prepare_casas_activity as runner


def row(clock='00:00:01',sid='M001',tail=b'ON'):
    return b'2010-11-05 '+clock.encode()+b' '+sid.encode()+b' '+tail+b'\n'


def test_fixed_ticks_pir_only_and_private_onset_mask():
    raw=row(tail=b'ON Sleep begin')+row('00:01:02',tail=b'OFF')+row('00:02:01',sid='ENTERHOME',tail=b'Enter_Home begin')
    r=prepare_fit(raw,['2010-11-05'],['M001'])
    assert r['on_counts'].shape==r['off_counts'].shape==(1440,1)
    assert r['on_counts'][0,0]==r['off_counts'][1,0]==1
    assert r['PIR_record_events']==2 and r['common_offline_fit_report_events']==1440
    assert r['vocabulary']==['Enter_Home','Sleep']
    assert r['target_ids'][:3].tolist()==[1,-1,0]
    assert r['scored_mask'].sum()==2 and not r['pseudo_events_in_actor_inputs']
    assert not r['actor_clock_derived_from_source_rows']


def test_pseudo_events_temperature_and_annotations_cannot_change_actor_arrays():
    base=row(tail=b'ON Sleep begin')+row('00:01:02',tail=b'OFF')
    injected=base+row('00:00:02',sid='LEAVEHOME',tail=b'Other begin')+row('00:12:01',sid='T001',tail=b'\xff')
    a=prepare_fit(base,['2010-11-05'],['M001']);b=prepare_fit(injected,['2010-11-05'],['M001'])
    for name in ('on_counts','off_counts','raw_counts'):np.testing.assert_array_equal(a[name],b[name])
    assert a['executed_fit_intervals']==b['executed_fit_intervals']==1440
    assert b['source_rows_on_fit_dates']>a['source_rows_on_fit_dates']
    assert b['target_ids'][0]==-1  # evaluator ambiguity never removes an actor tick


def test_date_gate_before_any_closed_message_or_label_interpretation():
    raw=row(tail=b'ON Sleep begin')+b'2010-11-19 00:00:01 M001 \xff \xfe begin\n'
    r=prepare_fit(raw,['2010-11-05'],['M001'])
    assert r['PIR_record_events']==1 and r['vocabulary']==['Sleep'] and r['unsupported_annotation_suffixes']==0


def test_end_markers_never_supply_future_context_to_onset_target():
    base=row(tail=b'ON Sleep begin')
    a=prepare_fit(base+row('00:02:01',tail=b'OFF Sleep end'),['2010-11-05'],['M001'])
    b=prepare_fit(base+row('00:59:01',tail=b'OFF Sleep end'),['2010-11-05'],['M001'])
    np.testing.assert_array_equal(a['target_ids'],b['target_ids'])
    np.testing.assert_array_equal(a['scored_mask'],b['scored_mask'])
    assert a['end_markers']==b['end_markers']==1


def test_ambiguity_and_duplicate_sameclass_are_declared():
    raw=row(tail=b'ON Sleep begin')+row('00:00:02',tail=b'OFF Sleep begin')+row('00:01:01',tail=b'ON Work begin')+row('00:01:02',tail=b'OFF Eat begin')
    r=prepare_fit(raw,['2010-11-05'],['M001'])
    assert r['repeated_sameclass_BEGINs_in_interval']==1 and r['begin_markers']==4
    assert r['scored_onset_intervals']==1 and r['ambiguous_onset_intervals']==1


def test_unsupported_pir_or_annotation_is_counted_not_silently_repaired():
    raw=row(tail=b'BROKEN Sleep begin')+row('00:01:01',tail=b'ON invalid suffix')
    r=prepare_fit(raw,['2010-11-05'],['M001'])
    assert not r['workload_eligible'] and r['unsupported_PIR_messages']==1 and r['unsupported_annotation_suffixes']==1
    assert r['raw_counts'].sum()==2 and r['on_counts'].sum()+r['off_counts'].sum()==1


@pytest.mark.parametrize('sensor',['D001','T001'])
def test_normal_nonPIR_sensor_cannot_omit_message_and_invent_target(sensor):
    raw=row(tail=b'ON Sleep begin')+row('00:01:01',sid=sensor,tail=b'ON begin')
    r=prepare_fit(raw,['2010-11-05'],['M001'])
    assert r['vocabulary']==['Sleep'] and r['unsupported_annotation_suffixes']==1
    assert r['target_ids'][1]==-1 and not r['workload_eligible']


def test_class_count_cap():
    raw=b''.join(row(f'00:{i:02d}:01',tail=f'ON Class{i} begin'.encode()) for i in range(33))
    with pytest.raises(ValueError,match='class-count'):prepare_fit(raw,['2010-11-05'],['M001'])


def test_workload_gate_uses_fit_onsets_and_pays_unscored_ticks():
    raw=b''.join(row(f'{i//60:02d}:{i%60:02d}:01',tail=(b'ON Eat begin' if i%2 else b'ON Work begin')) for i in range(100))
    r=prepare_fit(raw,['2010-11-05'],['M001'])
    assert r['workload_eligible'] and r['scored_onset_intervals']==100
    assert r['class_counts']=={'Eat':50,'Work':50}
    assert r['executed_fit_intervals']==r['common_offline_fit_report_events']==1440


def test_ten_second_prediction_frames_use_only_current_interval_counts():
    raw=row('00:00:09',tail=b'ON Sleep begin')+row('00:00:10',tail=b'OFF Work begin')
    r=prepare_fit(raw,['2010-11-05'],['M001'],bin_seconds=10)
    assert r['on_counts'].shape==(8640,1) and r['bin_seconds']==10
    assert r['on_counts'][0,0]==r['off_counts'][1,0]==1
    assert r['target_ids'][:2].tolist()==[0,1] and r['scored_onset_intervals']==2


def test_raw_integrity_failure_precedes_activity_parser(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'BASE',tmp_path)
    monkeypatch.setattr(runner,'load',lambda:({}, {}, {}, {}))
    monkeypatch.setattr(runner.clock.metadata,'output_guard',lambda p:p)
    monkeypatch.setattr(runner.clock.metadata.archive,'establish_resources',lambda:None)
    monkeypatch.setattr(runner.clock.metadata.archive,'resource_gate',lambda:{'synthetic':True})
    def fail(*_):raise ValueError('raw CRC failure')
    monkeypatch.setattr(runner,'authenticated_raw',fail)
    monkeypatch.setattr(runner,'prepare_fit',lambda *_:pytest.fail('unauthenticated labels reached parser'))
    assert runner.main()==1
    result=json.loads((tmp_path/'fit/result.json').read_bytes())
    assert not result['complete'] and 'raw CRC failure' in result['terminal_error']
    assert not (tmp_path/'fit/fit.npz').exists()
