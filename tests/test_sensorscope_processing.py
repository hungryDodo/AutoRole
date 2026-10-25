import numpy as np
import pytest
from autorole.data.sensorscope_processing import fit_history,replay_policy,static_trace,metrics

def data():
 return np.array([[1.,2.,3.],[2.,np.nan,5.],[3.,4.,6.],[9.,1.,8.],[7.,2.,0.],[6.,3.,4.],[5.,4.,2.],[4.,5.,1.],[3.,6.,0.],[2.,7.,1.],[1.,8.,2.],[0.,9.,3.]]),np.array([20,10,30])
def test_fit_gap_and_development_poison_do_not_change_fit():
 x,ids=data();f=fit_history(x,3); y=x.copy();y[3:]=999
 g=fit_history(y,3);assert f['shared_sigma']==g['shared_sigma'] and f['sigma_fit_differences']==4
 assert f['shared_sigma']==pytest.approx(np.sqrt(7/4))
def test_unselected_development_poison_is_causally_closed_until_revealed():
 x,ids=data();f=fit_history(x,3);base=replay_policy('greedy_cache_min2',x,np.ones_like(x),ids,3,f);y=x.copy()
 for t,a in enumerate(base['actions'],3): y[t,[i for i,v in enumerate(ids) if v not in a]]=[np.nan,999][:1]*(len(ids)-2)
 changed=replay_policy('greedy_cache_min2',y,np.ones_like(x),ids,3,f);assert np.array_equal(base['actions'],changed['actions'])
 z=x.copy();z[3,0]=-100; q=replay_policy('greedy_cache_min2',z,np.ones_like(x),ids,3,f);assert np.array_equal(base['actions'][0],q['actions'][0]) and not np.array_equal(base['actions'][1:],q['actions'][1:])
def test_missing_selected_still_pays_and_ages_and_readout_nan():
 x,ids=data();f=fit_history(x,3);a=replay_policy('greedy_cache_min2',x,np.ones_like(x),ids,3,f);y=x.copy(); chosen=[np.where(ids==v)[0][0] for v in a['actions'][0]];y[3,chosen]=np.nan
 b=replay_policy('greedy_cache_min2',y,np.ones_like(x),ids,3,f);assert np.isnan(b['predictions'][0]) and b['costs']['query_events']==2*(len(x)-3) and np.all(b['age_before'][1,chosen]>b['age_before'][0,chosen])
def test_selector_cut_preserves_actual_readout_but_changes_future_state():
 x,ids=data();f=fit_history(x,3);a=replay_policy('greedy_cache_min2',x,np.ones_like(x),ids,3,f);b=replay_policy('greedy_cache_min2',x,np.ones_like(x),ids,3,f,redact_selector_values=True)
 assert a['predictions'][0]==b['predictions'][0]==1 and not np.array_equal(a['selector_values'],b['selector_values'])
def test_compiled_retain_full_trace_and_cost_parity_with_missing():
 x,ids=data();x[5,1]=np.nan;f=fit_history(x,2);a=replay_policy('retain_colder_cyclic_probe',x,np.ones_like(x),ids,2,f);b=replay_policy('retain_colder_cyclic_probe',x,np.ones_like(x),ids,2,f,compiled=True)
 for k in ('actions','predictions','cache_before','age_before','record_events_per_bin'):assert np.allclose(a[k],b[k],equal_nan=True)
 assert a['costs']==b['costs']
def test_numeric_ties_static_costs_and_linear_p95():
 x=np.array([[2.,2.,4.],[1.,3.,5.]]);ids=np.array([20,10,30]);f=fit_history(np.vstack((x,x)),2);a=replay_policy('greedy_cache_min2',np.vstack((x,x)),np.array([[1,2,3]]*4),ids,2,f);s=static_trace(x,np.ones_like(x),ids,[1,0]);m=metrics([2,4],[1,1],[True,True])
 assert list(a['actions'][0])==[10,20] and s['costs']['raw_record_processing_events']==4 and m['p95_missed_minimum_celsius']==2.9
 assert a['costs']['raw_record_processing_events']==6


def test_retain_owner_has_real_cyclic_probe_and_fit_age_convention():
 x=np.tile([0.,10.,20.,30.],(7,1));ids=[3,4,5,6];f=fit_history(x,2)
 trace=replay_policy('retain_colder_cyclic_probe',x,np.ones_like(x),ids,2,f)
 assert trace['actions'].tolist()==[[3,4],[3,5],[3,6],[3,4],[3,5]]
 assert trace['age_before'][0].tolist()==[1,1,1,1]
 assert trace['costs']['membership_changes']==10


def test_gate_rejects_cyclic_dominance_and_zero_static_headroom():
 from autorole.data.sensorscope_processing import screen_gate
 def profile(name,mean,p95,records,switches):
  return {'name':name,'metrics':{'mean_missed_minimum_celsius':mean,'p95_missed_minimum_celsius':p95},
          'costs':{'raw_record_processing_events':records,'query_events':20,'report_events':20,'membership_changes':switches}}
 candidate=profile('history',1.,2.,100,100);reference=profile('static',1.2,2.2,110,2);cut=profile('cut',1.1,2.1,105,110)
 cyclic=profile('cyclic',.8,1.5,90,90)
 result=screen_gate(candidate,reference,cut,[cyclic])
 assert not result['passes'] and result['dominating_controls']==['cyclic']
 assert screen_gate(candidate,reference,cut,[])['passes']
 zero=profile('zero',0.,0.,110,2)
 assert not screen_gate(candidate,zero,cut,[])['passes']
