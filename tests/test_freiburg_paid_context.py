"""Scientific guards for the frozen paid-context protocol."""
import numpy as np
from autorole.models.int8_affine import export_affine,forward_affine
from autorole.models.freiburg_paid_context import ARMS,prepare,simulate,training_mask,_correction_head

def fixture(hours=48):
 t=np.arange(hours)[:,None];n=np.arange(4)[None,:]
 values=12+np.sin(t*.37+n)*.7+np.cos(t*.09+n)*.3
 observed=np.ones(values.shape,bool);route=np.array([1,0,1,1]);curve=dict(float=[0.]*24,codes=[0]*24)
 def head(w,b=0.):return dict(weights=w,bias=b,integer=export_affine(w,b))
 models=dict(curve=curve,b=head([.15,-.1,.03,.08,.11]),mu=head([.1,.04,-.02,.07,.09]),alpha=.65,correction=_correction_head(.65))
 return values,observed,route,models

def replay(values,observed,route,models):return simulate(prepare(values,observed,route,models['curve']),route,models)

def test_two_int8_correction_preserves_nine_bit_difference():
 q=np.array([[127,-127,0,0,0],[-127,127,0,0,0]],np.int8)
 got=forward_affine(q,_correction_head(1.))
 np.testing.assert_array_equal(got,[25400,-25400])

def test_one_forward_per_four_hour_epoch_and_dead_publisher_pruning():
 v,o,r,m=fixture();z=replay(v,o,r,m);active=np.bincount(r,minlength=len(r))>0
 for name in ('ACTIVE_CONTEXT','IGNORED_CONTEXT','COMPILED_CONTEXT'):
  a=ARMS.index(name)
  for left in range(0,len(v),4):np.testing.assert_array_equal(z['actions'][left:left+4,:,a].sum(axis=0),active)
 np.testing.assert_array_equal(z['actions'][:,~active],False)

def test_static_complete_and_tail_forward_quotas():
 v,o,r,m=fixture(40);z=replay(v,o,r,m);active=np.bincount(r,minlength=len(r))>0
 for name in ARMS:
  if name.startswith('STATIC'):
   a=ARMS.index(name)
   for left in (0,16):np.testing.assert_array_equal(z['actions'][left:left+16,:,a].sum(axis=0),5*active)
   np.testing.assert_array_equal(z['actions'][32:,:,a].sum(axis=0),3*active)

def test_compiled_policy_ties_all_actions_predictions_costs_and_state():
 v,o,r,m=fixture();z=replay(v,o,r,m);a,b=map(ARMS.index,('ACTIVE_CONTEXT','COMPILED_CONTEXT'))
 for key in ('actions','predictions','shadow','costs','state','cache'):
  np.testing.assert_array_equal(z[key][:,:,a],z[key][:,:,b],err_msg=key)

def test_all_report_control_receives_same_correction_decoder():
 v,o,r,m=fixture();z=replay(v,o,r,m);a,d,l=map(ARMS.index,('ACTIVE_CONTEXT','DENSE','LOCAL_MATCHED'))
 received=z['actions'][:,r,a]&z['ready'];assert received.any()
 np.testing.assert_array_equal(z['predictions'][:,:,a][received],z['predictions'][:,:,d][received])
 assert np.any(z['predictions'][:,:,d][z['ready']]!=z['predictions'][:,:,l][z['ready']])

def test_future_observations_cannot_change_prior_actions_or_forecasts():
 v,o,r,m=fixture();z=replay(v,o,r,m);cut=25;v2=v.copy();v2[cut:]+=100;o2=o.copy();o2[cut+2:]=False;other=replay(v2,o2,r,m)
 for key in ('actions','predictions','hints','state','cache','costs'):
  np.testing.assert_array_equal(z[key][:cut],other[key][:cut],err_msg=key)

def test_private_receiver_values_do_not_reach_source_between_hint_ticks():
 v,o,r,m=fixture();z=replay(v,o,r,m);v2=v.copy();v2[20:32,2]+=5;other=replay(v2,o,r,m);source=int(r[2]);a=ARMS.index('ACTIVE_CONTEXT')
 np.testing.assert_array_equal(z['actions'][20:32,source,a],other['actions'][20:32,source,a])

def test_unobserved_storage_values_do_not_enter_local_features():
 v,o,r,m=fixture();o[21,2]=False;v2=v.copy();v2[21,2]=float('nan')
 z=replay(v,o,r,m);other=replay(v2,o,r,m)
 for key in ('owncodes','ready','actions','predictions'):np.testing.assert_array_equal(z[key],other[key])

def test_independent_reference_obeys_slot_one_and_prunes_every_arm():
 from scripts.experiments.freiburg_paid_context_reference import reference_block
 v,o,r,m=fixture();mapped=dict(curve=m['curve'],alpha=m['alpha'],models=dict(B=m['b'],MU=m['mu'],CORRECTION=dict(integer=m['correction'])))
 z=reference_block(v,o,r,mapped);active=np.bincount(r,minlength=len(r))>0
 np.testing.assert_array_equal(z['actions'][:,~active],False)
 expected=replay(v,o,r,m)
 np.testing.assert_array_equal(z['actions'],expected['actions'])
 np.testing.assert_array_equal(z['owncodes'],expected['owncodes'])
 np.testing.assert_array_equal(z['predictions'],expected['predictions'])
 np.testing.assert_allclose(z['shadow'],expected['shadow'],rtol=0,atol=1e-12,equal_nan=True)
 np.testing.assert_array_equal(z['cached_hint'].view(np.uint8),expected['cached_hints'])

def test_training_mask_keeps_future_and_both_peer_validities_out_of_actor():
 v,o,r,m=fixture();o[17,0]=False;o[26,2]=False;p=prepare(v,o,r,m['curve']);expected=np.zeros(o.shape,bool)
 for t in range(5,len(v)-1):
  for node in range(len(r)):
   peer=int(r[node]);expected[t,node]=o[t-5:t+1,node].all() and o[t+1,node] and o[t-2:t+1,peer].all()
 np.testing.assert_array_equal(training_mask(p),expected)

def test_paid_reverse_work_and_forward_opportunity_cost_are_both_counted():
 from autorole.models.freiburg_paid_costs import COSTS
 v,o,r,m=fixture(40);z=replay(v,o,r,m);c=z['costs'];idx={k:i for i,k in enumerate(COSTS)};N=len(r);M=int((np.bincount(r,minlength=N)>0).sum())
 for a in range(3):
  assert c[:,:,a,idx['reverse_publications']].sum()==3*N
  assert c[:,:,a,idx['forward_publications']].sum()==10*M
  assert c[:,:,a,idx['reverse_edge_deliveries']].sum()==3*N
  assert c[:,:,a,idx['forward_edge_deliveries']].sum()==10*N
  assert c[:,:,a,idx['packet_encodes']].sum()==3*N+10*M
  assert c[:,:,a,idx['cache_writes']].sum()==18*N
  assert c[:,:,a,idx['score_refreshes']].sum()==10*M
 for a in range(6,len(ARMS)):
  assert c[:,:,a,idx['forward_publications']].sum()==13*M
  assert c[:,:,a,idx['forward_edge_deliveries']].sum()==13*N
  for field in ('reverse_listens','reverse_publications','reverse_edge_deliveries','cache_writes','score_refreshes'):
   assert c[:,:,a,idx[field]].sum()==0
 for a in (4,5):assert c[:,:,a,idx['forward_listens']].sum()==c[:,:,a,idx['reverse_listens']].sum()==0
 # ABI executes all five products, including tied head's zero-weight entries.
 for a in range(len(ARMS)):
  assert c[:,:,a,idx['integer_MACs']].sum()==5*sum(c[:,:,a,idx[k]].sum()for k in ('b_inferences','mu_inferences','correction_inferences'))

def test_full_reference_state_matches_and_pending_listener_survives_slot_two():
 from scripts.experiments.freiburg_paid_context_reference import reference_block,reference_state
 v,o,r,m=fixture();mapped=dict(curve=m['curve'],alpha=m['alpha'],models=dict(B=m['b'],MU=m['mu'],CORRECTION=dict(integer=m['correction'])))
 ref=reference_block(v,o,r,mapped);state=reference_state(v,o,r,ref);z=replay(v,o,r,m)
 np.testing.assert_array_equal(z['state'],state['state'])
 np.testing.assert_array_equal(z['cache'],state['cache'])
 for t in range(1,len(v),4):
  for a in range(3):
   expected=~z['actions'][t,r,a]
   for s in range(t,min(t+4,len(v))):np.testing.assert_array_equal(z['state'][s,:,a,43],expected)

def test_independent_scalar_costs_match_every_typed_counter():
 from scripts.experiments.freiburg_paid_cost_reference import reference_costs
 from autorole.models.freiburg_paid_costs import COSTS
 v,o,r,m=fixture(40);o[18,2]=False;o[29,0]=False;p=prepare(v,o,r,m['curve']);z=simulate(p,r,m)
 other=reference_costs(o,p['ready'],p['qvalid'],r,z['actions'],z['reverse_publications'],ARMS,COSTS)
 np.testing.assert_array_equal(z['costs'],other)
