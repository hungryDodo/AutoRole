import pathlib
import sys
import json

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / 'scripts' / 'data'))
import run_casas_teacher_exposure as run


def test_selected_mask_is_public_tick_only_and_preserves_order():
    mask = run.selected_mask(np.array([2, 7, 11, 19]), np.array([19, 2]))
    assert mask.tolist() == [True, False, False, True]


def test_rosters_exclude_held_ids_before_any_teacher_fit():
    ticks = np.array([0, 8640, 17280, 25920, 34560], dtype=np.int64)
    with pytest.raises(ValueError):
        run.select_rosters(np.r_[ticks, 43200], np.arange(5), 0)


def test_lease_sums_retains_empty_public_leases():
    values = run.lease_sums(np.array([0, 29, 61]), np.array([1.5, 2.5, 4.]), 0)
    assert values.shape == (288,)
    np.testing.assert_allclose(values[:3], [4., 0., 4.])
    assert values[3:].sum() == 0


def test_certificate_failure_stops_before_evaluation_source(monkeypatch, tmp_path):
    monkeypatch.setattr(run, 'prior', lambda *args: {'normal_equation_relative_residual': 2e-8})
    def source_bomb(*args, **kwargs):
        raise AssertionError('source/input construction must not occur')
    monkeypatch.setattr(run.audit, 'Inputs', source_bomb)
    with pytest.raises(ValueError, match='uncertified predictor'):
        run.evaluate({}, tmp_path, [], 0, 0, 'excluded')


def test_teacher_certificate_failure_is_not_retried():
    with pytest.raises(ValueError, match='no retry'):
        run.require_certificate({'success': False, 'gap_upper_bound': 0.})


def test_parent_audit_pin_is_separate_from_parent_policy_adapter(monkeypatch,tmp_path):
    monkeypatch.setattr(run,'ROOT',tmp_path)
    p=tmp_path/'audit.json';p.write_text(json.dumps({'complete':True,'parent616_gate_unchanged_false':True,'provenance':{'config_sha256':'pinned'}}))
    cfg={'parent_audit':{'result':'audit.json','sha256':run.sha(p)}}
    old={'parent':{'result':'old616','sha256':'fa'}}
    cfgfile=tmp_path/'auditcfg.yaml';cfgfile.write_text('frozen')
    monkeypatch.setattr(run.audit,'CONFIG',cfgfile)
    monkeypatch.setattr(run.audit,'cfgload',lambda:(old,{'config_sha256':'pinned'}))
    monkeypatch.setattr(run.audit,'Inputs',lambda value, bindings:value)
    assert run.inputs(cfg,[])==old
    monkeypatch.setattr(run.audit,'cfgload',lambda:(old,{'config_sha256':'redirected'}))
    with pytest.raises(ValueError,match='617 config differs'):
        run.inputs(cfg,[])


def test_wrong_training_or_held_day_rejected_before_any_inputs(monkeypatch,tmp_path):
    def forbidden(*a):raise AssertionError('source opened')
    monkeypatch.setattr(run,'inputs',forbidden)
    with pytest.raises(ValueError,match='outer-training'):
        run.teacher({},tmp_path,[],0,0,'excluded')
    with pytest.raises(ValueError,match='outer-held'):
        run.evaluate({},tmp_path,[],0,5,'included')


def test_pooled_f1_and_empty_manipulation_groups(monkeypatch,tmp_path):
    monkeypatch.setattr(run.parent,'days',lambda f,held=False: [5*f] if held else [5*(1-f)])
    class Source:
        def report(self,name):return {'table':[]}
    monkeypatch.setattr(run,'inputs',lambda *a:Source())
    cost={'TX_bytes':0,'RX_bytes':0,'B12_overflows':0,'individual_recipient_B12_overflows':0,'aggregate_RX_cap_overflows':0}
    def prior(name,bindings):
        fold=int(name.split('_f')[1][0]);arm=name.rsplit('_',1)[1]
        y=np.full(175,fold,np.int64);p=np.full((175,11),.01)
        p[:,fold if arm=='excluded' else 0]=.9
        return {'fold':fold,'day':5*fold,'arm':arm,'metrics':run.metrics.metrics(y,p),'costs':cost,'analytical_host_state_bytes':147}
    monkeypatch.setattr(run,'prior',prior)
    def arrays(path,bindings,purpose):
        name=path.parent.name;fold=int(name.split('_f')[1][0]);arm=name.rsplit('_',1)[1]
        if path.name=='probabilities.npz':
            y=np.full(175,fold,np.int64);p=np.full((175,11),.01);p[:,fold if arm=='excluded' else 0]=.9
            return {'probabilities':p,'target_ids_private':y}
        return {'scene_ticks':np.array([1,2,1,2]),'mode':np.array([0,0,1,1]),'nll':np.array([1.,2.,3.,4.])+(arm=='included'),
                'target_selected_mask':np.ones(4,bool)}
    monkeypatch.setattr(run,'arrays_from_path',arrays)
    result=run.summarize({},tmp_path,[])
    included=next(x for x in result['table'] if x['arm']=='included')
    assert included['macroF1']==pytest.approx((2/3)/11)
    empty=[x for x in result['teacher_manipulation'] if x['group']=='other_target_ids']
    assert all(x['onsets']==0 and x['G_excluded_minus_included_nats_per_onset'] is None for x in empty)
    assert result['primary_protocol_improvement_gate'] is None
