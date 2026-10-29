import numpy as np
import pytest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
from autorole.data.widar_projection import covariance,fit_projection,operator,window_samples


def source(times=(1000,2000,3000),zero=False):
    x=np.zeros((len(times),3,30,2),np.int8)
    if not zero:
        x[:,0,:,0]=2;x[:,1,:,0]=3;x[:,2,:,0]=4
    return x,np.asarray(times,np.int64)


def test_window_projection_algebra_and_counts():
    x,t=source();w=window_samples(x,t,100000)
    assert w['centered'].shape==(100,60) and w['grid_valid'].sum()==8
    assert np.allclose(w['centered'][w['grid_valid'].astype(bool)],0)  # constant ZOH centers away
    assert w['counts']['packet_decode_calls']==3 and w['counts']['conjugate_real_multiplications']==240*3


def test_zero_energy_and_stale_grid_are_invalid_without_future_packet_values():
    x,t=source(zero=True);w=window_samples(x,t,100000)
    assert not w['grid_valid'].any() and not w['centered'].any()
    x,t=source((1000,));w=window_samples(x,t,100000)
    assert w['grid_valid'][:6].all() and not w['grid_valid'][6:].any()


def test_future_packet_poison_cannot_change_prefix_window():
    x,t=source((1000,2000,3000,150000));a=window_samples(x,t,100000)
    poison=x.copy();poison[-1]=127;b=window_samples(poison,t,100000)
    assert np.array_equal(a['centered'],b['centered']) and np.array_equal(a['grid_indices'],b['grid_indices'])


def test_operator_modes_have_named_costs_and_integer_validity_channel():
    x,t=source();w=window_samples(x,t,100000)
    for mode in ('incoherent','uniform','pca'):
        value=operator(w,mode,vector=np.ones(60,np.complex128)/np.sqrt(60) if mode=='pca' else None)
        assert value['heavy_i8'].shape==(16,) and value['counts']['FFT_API_invocations']==1
    assert operator(w,'uniform')['counts']['uniform_projection_real_multiplications']==200


def test_covariance_and_projection_fit_anchor_and_degenerate_rejection():
    x,t=source();w=window_samples(x,t,100000);C=covariance([w]*10)
    with pytest.raises(ValueError):fit_projection(C)
    C=np.diag(np.arange(60,0,-1,dtype=float)).astype(np.complex128);fit=fit_projection(C)
    assert abs(np.vdot(fit['vector'],fit['vector'])-1)<=1e-12 and fit['vector'][0].imag==0 and fit['vector'][0].real>0


def test_count_regression_for_projection_modes():
    x,t=source();w=window_samples(x,t,100000)
    p=operator(w,'pca',vector=np.ones(60,np.complex128)/np.sqrt(60))['counts'];u=operator(w,'uniform')['counts']
    assert (p['PCA_projection_real_multiplications'],p['PCA_projection_real_additions'])==(24000,23800)
    assert (u['uniform_projection_real_multiplications'],u['uniform_projection_real_additions'])==(200,11800)


def test_complex_covariance_orientation_phase_power_and_empty_window_weight():
    u=np.zeros(60,np.complex128);u[:2]=[1,1j];u/=np.sqrt(2)
    C=3*np.outer(u,u.conj())+np.eye(60)*.001
    fit=fit_projection(C)
    assert np.linalg.norm(np.outer(fit['vector'],fit['vector'].conj())-np.outer(u,u.conj()))<1e-12
    Z=np.zeros((100,60),np.complex128);Z[:2,:2]=[[1,2j],[-1,-2j]]
    w={'centered':Z,'grid_valid':np.r_[np.ones(2,np.uint8),np.zeros(98,np.uint8)],'counts':{}}
    expected=Z[:2].conj().T@Z[:2]/2/10
    empty={'centered':np.zeros_like(Z),'grid_valid':np.zeros(100,np.uint8)}
    assert np.array_equal(covariance([w]+[empty]*9),expected)
    first=operator(w,'pca',fit['vector']);rotated=operator(w,'pca',fit['vector']*1j)
    assert np.allclose(first['power15'],rotated['power15'],rtol=0,atol=1e-10)
    assert np.array_equal(first['heavy_i8'],rotated['heavy_i8'])


def test_degenerate_spectrum_invalid_rows_and_nonunit_weights_cannot_be_hidden():
    for C in (np.eye(60),np.zeros((60,60)),np.diag([5,-1]+[0]*58)):
        with pytest.raises(ValueError):fit_projection(C)
    x,t=source();w=window_samples(x,t,100000);w['centered'][-1]=1
    with pytest.raises(ValueError):operator(w,'uniform')
    w=window_samples(x,t,100000)
    with pytest.raises(ValueError):operator(w,'pca',np.ones(60,np.complex128))


def test_incoherent_operator_matches_existing_raw_packet_frontend():
    from test_widar_frontend import raw_stream
    from autorole.data.widar_frontend import parse_stream,heavy_window
    stream=parse_stream(raw_stream())
    sample=window_samples(stream.canonical_i8,stream.elapsed_us,100000)
    old=heavy_window(stream,100000);new=operator(sample,'incoherent')
    assert np.array_equal(old['heavy_i8'],new['heavy_i8'])
    assert np.array_equal(old['grid_valid'],sample['grid_valid'])
    assert np.allclose(old['power15'],new['power15'],rtol=0,atol=1e-10)


def test_independent_direct_DFT_keeps_valid_constant_rows_and_complex_gauge():
    from replay_widar_projection import direct
    x,t=source();sample=window_samples(x,t,100000)
    vector=np.ones(60,np.complex128)/np.sqrt(60)
    for mode in ('incoherent','uniform','pca'):
        expected=operator(sample,mode,vector if mode=='pca' else None)
        q,power=direct(sample['centered'],sample['grid_valid'],mode,vector)
        assert np.array_equal(q,expected['heavy_i8']) and np.max(np.abs(power-expected['power15']))<=1e-10
    rng=np.random.default_rng(643)
    Z=rng.normal(size=(100,60))+1j*rng.normal(size=(100,60));Z-=Z[:1];Z-=Z.mean(0)
    sample={'centered':Z,'grid_valid':np.ones(100,np.uint8),'counts':{}}
    C=Z.conj().T@Z/100;fit=fit_projection(C)
    svd=np.linalg.svd(C,full_matrices=False)[0][:,0]
    assert np.linalg.norm(np.outer(fit['vector'],fit['vector'].conj())-np.outer(svd,svd.conj()))<=1e-8
    q,power=direct(Z,sample['grid_valid'],'pca',svd)
    expected=operator(sample,'pca',fit['vector'])
    assert np.array_equal(q,expected['heavy_i8']) and np.max(np.abs(power-expected['power15']))<=1e-10


def test_wrong_training_repetition_is_rejected_before_array_load(monkeypatch,tmp_path):
    import qualify_widar_projection as q
    monkeypatch.setattr(q,'prepared',lambda rep:{'units':[{'repetition':2}]*12,'arrays':{'path':'forbidden'}})
    monkeypatch.setattr(q.np,'load',lambda *a,**k:(_ for _ in ()).throw(AssertionError('assessment file opened')))
    with pytest.raises(ValueError,match='training repetition'):q.calibrate({},'f12',tmp_path)
