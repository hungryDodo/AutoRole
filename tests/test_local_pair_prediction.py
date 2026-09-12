from copy import deepcopy
from pathlib import Path
import numpy as np

from autorole.data.local_pair_prediction import fit_pair_score


def test_causal_context_hides_nonpermitted_nodes_and_future_outcomes():
    from autorole.data.causal_pair_context import context_features
    rows=[dict(step=t,node_features=(np.arange(33).reshape(3,11)+t).tolist(),masks=[[True,False,True]]) for t in (7,14,21)]
    changed=deepcopy(rows)
    changed[2]['node_features']=np.full((3,11),999.).tolist()
    changed[1]['cumulative_mse']=[123.]
    for mode in ('pair_current','global_current','global_history'):
        np.testing.assert_array_equal(context_features(rows,1,0,1,mode),context_features(changed,1,0,1,mode))
    changed=deepcopy(rows);changed[1]['node_features'][2]=[999.]*11
    np.testing.assert_array_equal(context_features(rows,1,0,1,'pair_current'),context_features(changed,1,0,1,'pair_current'))
    assert not np.array_equal(context_features(rows,1,0,1,'global_current'),context_features(changed,1,0,1,'global_current'))
    changed=deepcopy(rows);changed[0]['node_features'][0]=[999.]*11
    np.testing.assert_array_equal(context_features(rows,1,0,1,'global_current'),context_features(changed,1,0,1,'global_current'))
    assert not np.array_equal(context_features(rows,1,0,1,'global_history'),context_features(changed,1,0,1,'global_history'))


def test_causal_reference_fit_is_deterministic_and_parameter_matched():
    from autorole.data.causal_pair_context import fit_reference,predict_reference
    rng=np.random.default_rng(12);x=rng.normal(size=(20,615));y=rng.normal(size=20)
    a,meta=fit_reference(x,y,seed=8,updates=2,batch_size=8)
    b,again=fit_reference(x,y,seed=8,updates=2,batch_size=8)
    assert meta==again and meta['parameters']==19745
    np.testing.assert_array_equal(predict_reference(a,meta,x),predict_reference(b,again,x))


def test_finite_action_spo_upper_bound_and_shift_invariance():
    from autorole.data.local_decision_loss import losses
    rng=np.random.default_rng(44)
    for _ in range(100):
        p=rng.normal(size=5);y=rng.normal(size=5);v=losses(p,y)
        assert v['spo_plus']+1e-12>=v['regret']>=0
        for k in v:assert np.isclose(v[k],losses(p+7,y-3)[k])
    assert losses([0.,0.],[0.,1.])==dict(regret=1.,spo_plus=1.)
    assert losses([0.,1.],[0.,1.])==dict(regret=0.,spo_plus=0.)


def test_finite_action_solvers_include_retain_and_fit_known_optimum():
    import pytest
    pytest.importorskip('scipy')
    from autorole.data.local_decision_loss import fit_finite_action
    windows=[(np.array([[0.],[x]]),np.array([0.,x/2])) for x in (-2.,-1.,1.,2.)]
    for objective in ('mse','spo_plus'):
        w,stats=fit_finite_action(windows,objective=objective)
        assert 0<w[0]<=1 and stats['train_regret']==0
        assert stats['train_spo_plus']<1e-10
    with pytest.raises(ValueError):fit_finite_action([],objective='mse')


def test_decision_loss_runner_training_isolation(monkeypatch):
    import pytest
    pytest.importorskip('scipy')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/data'))
    import run_indoor_decision_loss as m
    from run_indoor_local_pair_prediction import score
    assert m.main([])==0
    before=panels()
    for panel in before.values():
        for row in panel['samples']:row['step']+=600
    first_context=next(iter(before)).split('_direct_')[0]
    for name,panel in before.items():
        if name.startswith(first_context+'_direct_'):
            row=deepcopy(panel['samples'][0]);row['step']=620
            row['masks']=row['masks'][:1];row['feasible']=[True];row['cumulative_mse']=row['cumulative_mse'][:1]
            panel['samples'].append(row)
    cfg=dict(fit_cut=651,horizon=8,ridge_alpha=.001,representations=['linear11'])
    def parent(p):return dict(result=dict(panels=p,prediction=score(p,cfg)))
    one=m.analyze(parent(before));after=deepcopy(before)
    for panel in after.values():
        for row in panel['samples']:
            if row['step']>=651:row['cumulative_mse'][1]=123.
    two=m.analyze(parent(after))
    assert one['training_windows']==9
    assert one['solver']==two['solver']
    for rep in ('mse','spo_plus'):assert one['variants'][rep]['model']==two['variants'][rep]['model']


def test_joint_pair_represents_cross_endpoint_effect_and_roundtrips():
    from autorole.data.local_joint_pair_prediction import fit_joint_pair, JointPairScore
    rng=np.random.default_rng(31)
    a=rng.normal(size=(800,11));b=rng.normal(size=(800,11));y=a[:,0]*b[:,0]
    losses={}
    for rep,size in [('linear22',23),('additive154',155),('joint275',276)]:
        model=fit_joint_pair(a,b,y,representation=rep,alpha=1e-7)
        pred=model.predict_pair(a,b);losses[rep]=np.mean((pred-y)**2)
        assert len(model.weights)==size
        saved=model.to_dict()
        restored=JointPairScore(**{k:np.array(v) if k!='representation' else v for k,v in saved.items()})
        np.testing.assert_array_equal(restored.predict_pair(a,b),pred)
    assert losses['joint275']<1e-9
    assert losses['linear22']>.1 and losses['additive154']>.1


def test_joint_pair_training_does_not_read_calibration_labels(monkeypatch):
    from autorole.data.local_joint_pair_prediction import fit_joint_pair
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/data'))
    from run_indoor_local_pair_prediction import score
    from run_indoor_joint_pair_prediction import main
    assert main([])==0
    cfg=dict(fit_cut=60,horizon=8,ridge_alpha=.001,representations=['linear22','additive154','joint275'])
    before=panels();after=deepcopy(before)
    for p in after.values():
        for r in p['samples']:
            if r['step']>=55:r['cumulative_mse'][1]=123.
    one=score(before,cfg,pair_fitter=fit_joint_pair);two=score(after,cfg,pair_fitter=fit_joint_pair)
    assert one['fit_rows']==two['fit_rows']==8
    for rep in cfg['representations']:
        assert one['variants'][rep]['model']==two['variants'][rep]['model']


def test_context_failure_decomposition_keeps_harm_help_and_ties(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/data'))
    import audit_indoor_context_failure as m
    assert m.main([]) == 0
    panel = dict(decisions=[dict(step=i, losses=dict(context=x, pair=2., retain=2.))
                           for i, x in enumerate((4., 1., 2.))],
                 means=dict(context=7/3, pair=2.),
                 errors=[dict(donor=0, recipient=1, prediction=p, target=t)
                         for p,t in ((1.,-1.), (0.,-2.), (-1.,1.))])
    r = m.analyze({'result': {'calibration': {'test': panel}}})['test']
    assert (r['harmed'], r['helped'], r['tied']) == (1,1,1)
    assert r['gross_harm'] == 2 and r['gross_help'] == 1
    assert r['positive_prediction_negative_target'] == 1 and r['predicted_positive'] == 1
    assert r['largest_harm_fraction'] == 1 and r['candidates'] == 3


def test_shared_score_fits_difference_and_reverses_without_pair_intercept():
    rng=np.random.default_rng(3);a=rng.normal(size=(200,11));b=rng.normal(size=(200,11))
    target=2*(b[:,0]-a[:,0])
    for rep,n in [('linear11',11),('quadratic77',77)]:
        m=fit_pair_score(a,b,target,representation=rep,alpha=1e-7)
        pred=m.predict(b)-m.predict(a)
        assert np.mean((pred-target)**2)<1e-8 and len(m.weights)==n
        np.testing.assert_array_equal(m.predict(a)-m.predict(b),-pred)
        np.testing.assert_array_equal(m.predict(a)-m.predict(a),np.zeros(len(a)))


def panels():
    result={}
    for context in ('1_static_pair','1_periodic_staggered','2_static_pair','2_periodic_staggered'):
        for decoder in (1,2):
            rows=[]
            for t in (30,40,55,70,80):
                f=np.zeros((2,11));f[1,0]=t/100
                rows.append(dict(step=t,masks=[[True,False],[False,True]],feasible=[True,True],
                    cumulative_mse=[1.,1.-t/100],node_features=f.tolist()))
            result[f'{context}_direct_h30_peer_seed{decoder}']={'samples':rows}
    return result


def test_pair_runner_training_isolated_from_embargo_and_calibration(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/data'))
    import run_indoor_local_pair_prediction as m
    cfg,_,_,_,_=m.load_config();cfg=dict(cfg,fit_cut=60)
    assert m.main([])==0
    before=panels();after=deepcopy(before)
    for panel in after.values():
        for row in panel['samples']:
            if row['step']>=55:row['cumulative_mse'][1]=100.
    one=m.score(before,cfg);two=m.score(after,cfg)
    assert one['fit_rows']==8
    assert one['static_rules']==two['static_rules']
    for rep in cfg['representations']:
        assert one['variants'][rep]['model']==two['variants'][rep]['model']
        assert all(len(ev['decisions'])==2 for ev in one['variants'][rep]['calibration'].values())


def test_pair_runner_cost_refusal_precedes_native(monkeypatch,tmp_path):
    import json
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/data'))
    import run_indoor_local_pair_prediction as m
    import run_indoor_local_window_opportunity as base
    import autorole.data.indoor_spatial_patterns_loader as loader
    monkeypatch.setattr(loader,'load_development_campaign',lambda *_:(_ for _ in ()).throw(AssertionError('native opened')))
    monkeypatch.setattr(base,'_inside_output',lambda p:tmp_path/p.name)
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):monkeypatch.setenv(name,'1')
    ticks=iter([0.,0.,601.,602.]);monkeypatch.setattr(base.time,'perf_counter',lambda:next(ticks))
    assert base.main(['--allow-source-check'],design_loader=m.load_config,
                     evaluator=lambda *_:panels(),finalize=m.score)==0
    out=json.loads((tmp_path/Path(m.load_config()[0]['output_json']).name).read_text())
    assert out['result']['status']=='SOURCEFREE_COST_EXCEEDED' and not out['result']['panels']


def test_cost_probe_uses_frozen_geometry_without_opening_native(monkeypatch):
    import pytest
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/data'))
    from run_indoor_local_window_opportunity import cost_probe_geometry
    from autorole.data.indoor_spatial_finitehop import geometry_connected_radius
    points=np.c_[np.arange(13),np.zeros(13)]
    _,g=geometry_connected_radius(points)
    parent={'result':{'geometry':g}}
    mesh,actual=cost_probe_geometry(parent,{'sourcefree_geometry':'retained_parent'})
    assert actual==g and actual['edge_count']==12
    assert cost_probe_geometry(parent,{})[1]['edge_count']==78
    parent['result']['geometry']=dict(g,edge_count=99)
    with pytest.raises(ValueError,match='differs'):cost_probe_geometry(parent,{'sourcefree_geometry':'retained_parent'})
def test_other_reporter_changes_exchange_sign_with_identical_endpoint_histories():
    from autorole.data.local_receipt_history import LocalReceiptHistory
    from autorole.data.local_action_utility import reporter_exchange_losses
    from autorole.data.local_risk import risk_features
    x=np.array([0.,2.,0.,2.])[:,None]
    graph=~np.eye(4,dtype=bool)
    histories=[LocalReceiptHistory(1,3) for _ in range(4)]
    for n,h in enumerate(histories):
        h.advance(0,x[n],[(j,x[j]) for j in range(4) if j!=n])
    features=[risk_features(h.decision_view(1)).copy() for h in histories]
    def decoder(snapshots):
        return np.array([s.own_current_value if s.own_current_known else
                         s.received_tokens[:,:1].mean(0) for s in snapshots])
    gains=[]
    for other in (2,3):
        action=np.zeros((1,4),bool);action[0,[0,other]]=True
        masks,feasible,loss=reporter_exchange_losses(histories,1,x[None],action,graph,decoder,
            preceding_actions=np.ones((1,4),bool),credit_period=13,credit_refill=3,credit_capacity=123)
        swapped=action[0].copy();swapped[0]=False;swapped[1]=True
        i=next(i for i,m in enumerate(masks) if np.array_equal(m,swapped))
        assert feasible[i]
        gains.append(float(loss[0].mean()-loss[i].mean()))
        for n,h in enumerate(histories):np.testing.assert_array_equal(risk_features(h.decision_view(1)),features[n])
    # Two reporters and same complete graph in both contexts; only the other
    # reporter changes. Any context-blind endpoint score difference is identical.
    np.testing.assert_array_equal(gains,[1.5,-1.5])
    assert np.mean(np.square(gains))==2.25  # irreducible MSE for one shared prediction
def test_context_static_audit_readiness_and_training_isolation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/data'))
    import audit_indoor_pair_context as m
    import run_indoor_local_pair_prediction as predictor
    assert m.main([])==0
    before=panels()
    # Map synthetic times onto the native training/calibration boundary.
    for panel in before.values():
        for r in panel['samples']:r['step']+=600
    cfg=dict(fit_cut=651,horizon=8,representations=['linear11'],ridge_alpha=.001)
    old=predictor.score(before,cfg)
    parent={'result':{'panels':before,'prediction':old}}
    one=m.analyze(parent);after=deepcopy(parent)
    for panel in after['result']['panels'].values():
        for r in panel['samples']:
            if r['step']>=651:r['cumulative_mse'][1]+=10
    after['result']['prediction']=predictor.score(after['result']['panels'],cfg)
    two=m.analyze(after)
    assert one['rules']==two['rules'] and one['fit_rows']==two['fit_rows']==8
