from pathlib import Path
import hashlib,json,sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
import audit_dipco_acoustic_proxy as runner


def test_corrupt_graph_child_stops_before_any_array_read(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    child=tmp_path/'raw.bin';child.write_bytes(b'actual')
    parent=tmp_path/'result.json';parent.write_text(json.dumps({'complete':True,'artifacts':[{'path':'raw.bin','size_bytes':6,'sha256':hashlib.sha256(b'wrong!').hexdigest()}]}))
    roots={'one':{'path':'result.json','sha256':hashlib.sha256(parent.read_bytes()).hexdigest()}}
    monkeypatch.setattr(runner.np,'fromfile',lambda *a,**kw:pytest.fail('array read before graph authentication'))
    with pytest.raises(ValueError,match='identity'):runner.authenticate_reports(roots)


def test_controls_shift_before_crop_and_preserve_legacy_rng():
    before=np.random.get_state()
    left,right=runner.delayed_control(4,80,2.,None,0)
    assert np.array_equal(left[:-80]*2,right[80:])
    after=np.random.get_state()
    assert before[0]==after[0] and np.array_equal(before[1],after[1]) and before[2:]==after[2:]


def test_native_summary_retains_ambiguous_windows_in_denominators():
    rows=[]
    for segment in range(2):
        for pair in ('ch0_ch1','ch0_ch2','ch1_ch2'):
            for second in range(180):
                for kind in ('native_corresponding','temporally_mismatched'):
                    reliable=kind=='native_corresponding' and second==0
                    rows.append({'kind':kind,'segment':segment,'pair':pair,'window_second':segment*180+second,
                                 'estimate':{'valid':True,'heuristic_reliable':reliable,'delay_ms':0}})
    summary=runner.summarize(rows,30,.1)
    assert len(summary)==6
    assert summary['segment0_ch0_ch1']['groups']['native_corresponding']['reliable_fraction']==1/180
    assert not summary['segment0_ch0_ch1']['proxy_discrimination_prediction_met']
