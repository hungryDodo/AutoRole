from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
from diagnose_sensorscope_processing import diagnose
from autorole.data.sensorscope_processing import fit_history, replay_policy


def fixture(missing=False):
    x=np.array([[0,2,4],[0,2,4],[3,2,-2],[3,2,-2],[-3,2,-2],[1,2,-2]],dtype=float)
    if missing: x[3,:]=np.nan
    fitted=fit_history(x,2)
    trace=replay_policy('retain_colder_cyclic_probe',x,np.ones_like(x,int),[0,1,2],2,fitted)
    return x,trace


def test_discovery_recurring_loss_partition_and_one_step_displacement():
    x,trace=fixture(); r=diagnose(x,[0,1,2],2,trace,[0,2])
    assert r['mean_missed_minimum_celsius']==1.75 and r['positive_loss_bins']==2
    assert r['positive_loss_partition']=={
        'no_minimizer_requeried_since_fit':{'bins':1,'missed_minimum_celsius_bin_sum':4.},
        'minimizer_previously_requeried_in_development':{'bins':1,'missed_minimum_celsius_bin_sum':3.}}
    assert r['same_cache_one_step_alternative']['improving_bins']==1
    assert r['same_cache_one_step_alternative']['positive_improvement_celsius_bin_sum']==3
    assert r['hindsight_pair_contains_any_current_minimizer_bins']=={'fit':2,'development':4}
    assert r['adjacent_admissible_minimizer_changes']==2 and r['paid_H2_owner_changes']==3
    assert r['canonical_minimizer_frequency']['development']=={'0':1,'1':0,'2':3}


def test_unscored_missing_reports_are_separate_and_never_bridge_transitions():
    x,trace=fixture(missing=True); r=diagnose(x,[0,1,2],2,trace,[0,2])
    assert r['unscored_bins']==r['unscored_bins_with_selected_missing']==1
    assert r['selected_missing_report_events_on_unscored_bins']==2
    assert r['scored_bins']==3 and r['executed_bins']==4
    assert r['adjacent_admissible_minimizer_changes']==1
    assert sum(r['canonical_minimizer_frequency']['development'].values())==3


def test_ties_zero_loss_and_empty_loss_age():
    x=np.zeros((5,3)); trace=replay_policy('retain_colder_cyclic_probe',x,np.ones_like(x,int),[3,1,2],2,fit_history(x,2))
    r=diagnose(x,[3,1,2],2,trace,[3,2])
    assert r['positive_loss_bins']==0 and r['mean_missed_minimum_celsius']==0
    assert r['canonical_minimizer_frequency']['development']['1']==3
    assert r['hindsight_pair_contains_any_current_minimizer_bins']['development']==3
    assert r['most_recent_minimizer_paid_age_on_positive_loss_bins']=={'count':0,'median_bins':None,'maximum_bins':None}


@pytest.mark.parametrize('mutation',['age','owner'])
def test_invalid_paid_trace_is_rejected(mutation):
    x,trace=fixture()
    if mutation=='age': trace['age_before'][0,0]=0
    else: trace['actions'][0]=[1,2]
    with pytest.raises(ValueError,match='age|owner'):
        diagnose(x,[0,1,2],2,trace,[0,2])
