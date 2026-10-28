from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
import run_casas_context_clock as clock


def test_quota_rounds_half_up_from_exact_five_day_rows(monkeypatch, tmp_path):
    days=(5,6,7,8,9); values=[np.full(288, i == 0, np.uint8) for i in range(5)]
    monkeypatch.setattr(clock.lease,'days',lambda fold,held=False: days)
    monkeypatch.setattr(clock,'prior',lambda name, bindings:{'stage':name,'fold':0,'day':int(name.rsplit('_d',1)[1]),'policy':'frozen618_excluded_context'})
    monkeypatch.setattr(clock,'npz',lambda path, bindings, purpose:{'modes':values[days.index(int(path.parent.name.rsplit('_d',1)[1]))],'scene_ticks':int(path.parent.name.rsplit('_d',1)[1])*8640+30*np.arange(288)})
    got,s,k,reports=clock.quota_values(0,[])
    assert got.shape==(5*288,) and s==288 and k==58 and len(reports)==5


def test_beatty_has_exact_quota_and_balanced_prefixes():
    for k in (0,1,57,144,288):
        mode=clock.beatty(k)
        assert int(mode.sum())==k
        for n in range(289):
            assert int(mode[:n].sum())==n*k//288


def test_held_clock_requires_both_completed_quotas(monkeypatch, tmp_path):
    monkeypatch.setattr(clock,'quota_complete',lambda bindings: (_ for _ in ()).throw(ValueError('missing quota')))
    with pytest.raises(ValueError,match='missing quota'):
        clock.clock({},tmp_path,[],0,0)


def test_quota_has_no_held_label_or_mode_input(monkeypatch):
    monkeypatch.setattr(clock.lease,'days',lambda fold,held=False:(5,6,7,8,9) if not held else (_ for _ in ()).throw(AssertionError('held days')))
    monkeypatch.setattr(clock,'prior',lambda name, bindings:{'stage':name,'fold':0,'day':int(name.rsplit('_d',1)[1]),'policy':'frozen618_excluded_context'})
    monkeypatch.setattr(clock,'npz',lambda path,*args:{'modes':np.zeros(288,np.uint8),'scene_ticks':int(path.parent.name.rsplit('_d',1)[1])*8640+30*np.arange(288)})
    values,s,k,_=clock.quota_values(0,[])
    assert values.shape==(1440,) and (s,k)==(0,0)


def test_quota_rejects_held_day_mislabeled_as_training(monkeypatch):
    monkeypatch.setattr(clock,'prior',lambda name,bindings:{'stage':name,'fold':0,'day':0,'policy':'frozen618_excluded_context'})
    with pytest.raises(ValueError,match='training report identity'):clock.quota_values(0,[])


def test_daily_run_lengths_keep_zero_and_one_blocks_separate():
    values=np.r_[np.zeros(4,np.uint8),np.ones(3,np.uint8),np.zeros(281,np.uint8)]
    assert clock.runs(values)=={'0':[4,281],'1':[3]}
