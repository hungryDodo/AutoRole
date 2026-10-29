import numpy as np
import pytest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
from autorole.models.widar_endpoint_diagnosis import endpoint_diagnosis


def metadata():
    return [{'gesture':g,'repetition':d,'receiver':r,'trial_id':f'g{g:02d}_d{d:02d}'}
            for g in range(1,7) for d in (1,2,5,6,7,8) for r in (1,2)]


def inputs(profile='cheap'):
    d=60 if profile=='cheap' else 124;m=metadata();x=np.zeros((72,d),np.float64)
    return x,m,np.zeros(d),np.ones(d)


def test_exact_pair_roster_shapes_groups_and_stable_metadata_order():
    x,m,mean,std=inputs();out=endpoint_diagnosis(x,m,mean,std,'cheap');a=out['arrays']
    assert a['pair_indices'].shape==(1260,2) and a['pair_indices'].dtype==np.int16
    assert a['pair_group'].dtype==np.int8 and a['pair_same'].dtype==np.uint8 and a['pair_receiver'].dtype==np.int8
    assert np.bincount(a['pair_group'],minlength=3).tolist()==[132,576,552]
    assert a['mse'].shape==(2,4,1260)
    assert a['pair_indices'][0].tolist()==[0,2]  # receiver-one FIT indices preserve input order


def test_handcomputed_preclip_and_phi_distances_and_equality_not_clipped():
    x,m,mean,std=inputs();x[0,0]=2;x[2,0]=4;x[1,5]=6
    out=endpoint_diagnosis(x,m,mean,std,'cheap');a=out['arrays'];pair=np.flatnonzero(np.all(a['pair_indices']==[0,2],axis=1))[0]
    assert a['mse'][0,0,pair]==pytest.approx(1/540) and a['mse'][1,0,pair]==pytest.approx(1/540)
    assert not a['clipmask'][0].any() and np.array_equal(a['preclip'],a['phi'])


def test_clipping_counts_by_block_receiver_and_cohort():
    x,m,mean,std=inputs();x[0,52:56]=12
    out=endpoint_diagnosis(x,m,mean,std,'cheap');rows=[v for v in out['clipping'] if v['block']=='reference_values' and v['receiver']==1 and v['cohort']=='FIT']
    assert rows[0]['clipped_coordinates']==4 and rows[0]['total_coordinates']==48
    assert rows[0]['units_with_any_clip']==1 and rows[0]['node_trials']==12


def test_actual_clipping_changes_geometry_and_perclass_pair_counts_are_incident():
    x,m,mean,std=inputs();x[0,0]=12;x[2,0]=4
    out=endpoint_diagnosis(x,m,mean,std,'cheap');a=out['arrays']
    pair=np.flatnonzero(np.all(a['pair_indices']==[0,2],axis=1))[0]
    assert a['mse'][0,0,pair]==pytest.approx(16/540)
    assert a['mse'][1,0,pair]==pytest.approx(1/540)
    assert a['clipmask'][0,0]==1
    for comparison,same,between in [('FIT_FIT',1,20),('CHALLENGE_FIT',8,40),('CHALLENGE_CHALLENGE',6,80)]:
        group=next(g for g in out['groups'] if g['receiver']==1 and g['space']=='phi' and g['block']=='all' and g['comparison']==comparison)
        assert all(c['count_same']==same and c['count_between']==between for c in group['per_class'])


def test_full_profile_has_fixed_spectrum_and_grid_validity_blocks():
    x,m,mean,std=inputs('full');out=endpoint_diagnosis(x,m,mean,std,'full')
    assert out['blocks']['spectrum']==[29*t+c for t in range(4) for c in range(13,28)]
    assert out['blocks']['grid_validity']==[29*t+28 for t in range(4)]


def test_unapproved_metadata_and_nonfinite_or_bad_scaler_are_rejected():
    x,m,mean,std=inputs();m[-1]['repetition']=9
    with pytest.raises(ValueError):endpoint_diagnosis(x,m,mean,std,'cheap')
    x,m,mean,std=inputs();x[0,0]=np.nan
    with pytest.raises(ValueError):endpoint_diagnosis(x,m,mean,std,'cheap')
    x,m,mean,std=inputs();std[0]=0
    with pytest.raises(ValueError):endpoint_diagnosis(x,m,mean,std,'cheap')


def test_directional_decision_requires_within_challenge_gap_in_every_receiver_and_fold():
    from diagnose_widar_endpoint import decision
    reports={}
    for fold in ('f12','f21'):
        groups=[]
        for receiver in (1,2):
            for name,same,between in [('FIT_FIT',1,4),('CHALLENGE_FIT',2,5),('CHALLENGE_CHALLENGE',2,5)]:
                groups.append(dict(receiver=receiver,space='phi',block='all',comparison=name,
                    mean_same_MSE=same,between_minus_same_MSE=between-same))
        reports[fold+'_full_raw']={'groups':groups}
    cfg={'decision':{'sign_epsilon_MSE':1e-12}}
    assert decision(cfg,reports)['training_diversity_compatible']
    reports['f21_full_raw']['groups'][-1]['between_minus_same_MSE']=0
    assert not decision(cfg,reports)['training_diversity_compatible']


def test_endpoint_selector_cannot_use_later_windows_or_shift_the_deadline():
    from diagnose_widar_endpoint import endpoint_unit
    m=metadata()[0];cheap=np.zeros((12,13),np.int32);heavy=np.zeros((12,16),np.int8)
    cheap[10:]=123;heavy[10:]=127;ends=np.arange(1,13,dtype=np.int64)*100000
    result=endpoint_unit(m,cheap,heavy,ends)
    assert not result['cheap_i32'].any() and not result['heavy_i8'].any()
    with pytest.raises(ValueError):endpoint_unit(m,cheap,heavy,ends+1)


def test_separate_scalar_geometry_and_manual_quantiles_match_analytic_fixture():
    from replay_widar_endpoint_diagnosis import geometry
    x,m,mean,std=inputs();x[:,0]=np.arange(72)/10;x[0,52]=1200000
    first=endpoint_diagnosis(x,m,mean,std,'cheap');other,blocks,groups,clipping=geometry(x,m,mean,std,'cheap')
    assert blocks==first['blocks'] and clipping==first['clipping']
    for key,value in other.items():
        assert value.dtype==first['arrays'][key].dtype
        assert np.allclose(value,first['arrays'][key],rtol=1e-12,atol=1e-12)
    from replay_widar_endpoint_diagnosis import close
    close(groups,first['groups'],'synthetic scalar replay')
    # A difference may inherit cancellation error; its two means and all raw
    # distances still have their own fixed checks. A material error must fail.
    from copy import deepcopy
    damaged=deepcopy(groups);damaged[0]['between_minus_same_MSE']+=400
    with pytest.raises(ValueError):close(damaged,first['groups'],'damaged difference')
