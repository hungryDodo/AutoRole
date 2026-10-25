import importlib.util
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]; s=importlib.util.spec_from_file_location("f",ROOT/"scripts/data/locata_reliability_forecast.py"); f=importlib.util.module_from_spec(s); s.loader.exec_module(f)

def post(t=40):
    p=np.zeros((t,15,3),np.float32); p[:,:,0]=.7;p[:,:,1]=.2;p[:,:,2]=.1; return p

def test_teacher_future_only_and_features_no_labels_or_future():
    q=np.zeros((30,15),np.uint8); y=np.zeros(30,np.uint8);q[6:16,2]=1
    assert f.future_targets(q,y,2,[5])[0]==1
    p=post(); a=f.history_features(p,2,[5]); p[16:,2]=99
    np.testing.assert_array_equal(a,f.history_features(p,2,[5])); assert f.current_features(p,2,[5]).shape==(1,9)

def test_support_gap_and_folds_all_nodes():
    c=np.arange(4,80); row=f.split_support(c,np.arange(20,30)); assert row['train'].max()<=-1+20-24 or np.all(row['train']>=53)
    assert len(f.folds(c))==4 and all(len(x['held']) for x in f.folds(c))

def test_ridge_dof_alpha_yinvariant_and_residual():
    x=np.column_stack([np.arange(40,dtype=float)**k for k in range(1,10)])
    a=f.fit_ridge(x,np.arange(40.)); b=f.fit_ridge(x,np.arange(40.)[::-1])
    assert abs(a['effective_df']-5)<1e-10 and a['alpha']==b['alpha'] and a['normal_equation_residual_gradInf']<=1e-8


def test_standardized_intercept_translation_and_constant_target():
    rng=np.random.default_rng(2); x=rng.normal(size=(30,9)); y=np.full(30,.37)
    m=f.fit_ridge(x,y); _,p=f.predict(m,x); np.testing.assert_allclose(p,y,atol=1e-12)
    shifted=f.fit_ridge(x+9,y); _,q=f.predict(shifted,x+9); np.testing.assert_allclose(q,p,atol=1e-10)

def test_features_history_needed_and_metrics_gate():
    rng=np.random.default_rng(1); x=rng.normal(size=(60,9)); y=np.clip(.5+.3*x[:,2],0,1); m=f.fit_ridge(x,y); raw,p=f.predict(m,x)
    assert f.metrics(y,raw,p)['mse']<.03
    good={'mse':.05,'mae':.1}; bad={'mse':.1,'mae':.2}; assert f.gate(good,bad,bad,bad,[.1,.1,.1,.2],[.2,.2,.2,.1])
    assert not f.gate(bad,good,good,good,[.1]*4,[.2]*4)

def test_feature_exact_order_and_bounds():
    p=post(20);p[4,0,:2]=(.2,.3); z=f.current_features(p,0,[4])[0]
    np.testing.assert_allclose(z,[.2,.3,.04,.06,.09,.008,.012,.018,.027],rtol=2e-7)
    with pytest.raises(ValueError): f.future_targets(np.zeros((10,15),np.uint8),np.zeros(10,np.uint8),0,[4])


def test_orthogonal_standardized_reference_alpha_weights_and_predictions():
    x=np.zeros((18,9));
    for j in range(9): x[2*j,j],x[2*j+1,j]=3.,-3.
    y=np.linspace(.1,.9,18); model=f.fit_ridge(x,y)
    z=(x-model['mu'])/model['scale']; direct=np.linalg.solve(z.T@z/len(z)+1.25*np.eye(9),z.T@(y-y.mean())/len(z))
    raw,p=f.predict(model,x)
    np.testing.assert_allclose(model['alpha'],1.25,atol=1e-10)
    np.testing.assert_allclose(model['weights'],direct,atol=1e-12)
    np.testing.assert_allclose(raw,z@direct+y.mean(),atol=1e-12)
    np.testing.assert_allclose(p,np.clip(raw,0,1),atol=0)
    assert model['effective_df']==pytest.approx(5,abs=1e-10)


def test_exact_physical_support_gap_23_24_centers():
    centers=np.arange(4,121); held=np.arange(50,60); split=f.split_support(centers,held)
    assert 26 in split['train'] and 27 not in split['train']
    assert 82 not in split['train'] and 83 in split['train']
    assert split['held_support']==(12000+960*50-13439,12000+960*59+9600)
    for lo,hi in split['train_support']:
        assert hi<split['held_support'][0] or lo>split['held_support'][1]
