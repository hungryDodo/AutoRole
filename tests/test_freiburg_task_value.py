"""Scientific guards for the frozen final source-local reporting baseline."""
import numpy as np
from autorole.models.freiburg_paid_context import prepare
from autorole.models.int8_affine import export_affine
from autorole.models.freiburg_task_value import ARMS,decoder,feature_codes,training_labels,simulate,_quantile,_select_static

def fixture(hours=40):
 t=np.arange(hours)[:,None];n=np.arange(4)[None,:];v=12+.7*np.sin(t*.37+n)+.3*np.cos(t*.09+n);o=np.ones(v.shape,bool);r=np.array([1,0,1,1]);curve=dict(float=[0.]*24,codes=[0]*24)
 def head(w):return dict(weights=w,bias=0.,integer=export_affine(w,0.))
 parent=dict(curve=curve,b=head([.15,-.1,.03,.08,.11]),mu=head([.1,.04,-.02,.07,.09]),alpha=.65,correction=export_affine([.65,-.65,0.,0.,0.],0.))
 utility=dict(weights=[0.]*5,bias=0.,integer=export_affine([0.]*5,0.),cutoffs=dict(main=0,tail=0),train_static=dict(main_slots=[0,3,6,9,12],tail_slots=[0,2,5]))
 return v,o,r,parent,utility
def run(v,o,r,p,u):return simulate(prepare(v,o,r,p['curve']),r,p,u)

def test_polynomial_features_promote_signed_codes_before_products():
 p=dict(current_code=np.array([[-127],[127],[-127]],np.int8),current_valid=np.ones((3,1),bool));x,valid=feature_codes(p)
 np.testing.assert_array_equal(x[1,0],[127,-127,127,-127,127]);np.testing.assert_array_equal(x[2,0],[-127,127,127,-127,127]);assert valid[1:].all()

def test_threshold_quantile_weights_sources_equally_not_rows():
 scores=np.zeros((8,3),np.int64);scores[2:7,0]=1;scores[2,1]=9;valid=np.zeros((8,3),bool);valid[2:7,0]=True;valid[2,1]=True
 assert _quantile(scores,valid,11,16,3)==9 and _quantile(scores,valid,5,8,3)==9

def test_labels_sum_receiver_gains_with_frozen_common_count_weights():
 v,o,r,parent,u=fixture();p=prepare(v,o,r,parent['curve']);d=decoder(p,parent);target=np.full_like(v,np.nan);target[:-1]=v[1:];d['base']=target+1;d['dense']=target.copy()
 labels,mask,counts=training_labels(p,d);np.testing.assert_array_equal(counts,[34]*4)
 np.testing.assert_allclose(labels[10],[40/34,120/34,0,0]);assert mask[10,:2].all() and not mask[:,2:].any()
 d['base'],d['dense']=d['dense'],d['base'];negative,_,_=training_labels(p,d);np.testing.assert_array_equal(negative,-labels)

def test_train_static_search_uses_loss_gain_with_correct_sign():
 v,o,r,parent,u=fixture();p=prepare(v,o,r,parent['curve']);d=decoder(p,parent);target=np.full_like(v,np.nan);target[:-1]=v[1:];d['base']=target+1
 benefit=(np.arange(len(v))%16<5)[:,None];d['dense']=target+np.where(benefit,0.,1.)
 selected=_select_static(p,d);assert selected['pairs']==244608
 assert selected['main_slots']==[0,1,2,3,4] and selected['tail_slots']==[0,1,2]

def test_exact_threshold_tie_exhausted_quota_and_tail():
 v,o,r,p,u=fixture();z=run(v,o,r,p,u);live=np.bincount(r,minlength=4)>0
 for a in (0,1):
  for start in (0,16):np.testing.assert_array_equal(z['actions'][start:start+16,:,a].sum(0),5*live)
  np.testing.assert_array_equal(z['actions'][32:,:,a].sum(0),3*live)
  assert z['actions'][2,0,a] and not z['actions'][7:16,0,a].any()
  np.testing.assert_array_equal(z['state'][:,~live,a,42],0)
 assert not z['utility_used'][:,~live].any()

def test_all_invalid_reports_are_forced_and_paid():
 v,o,r,p,u=fixture();o[:]=False;z=run(v,o,r,p,u);expected=np.zeros(40,bool);expected[11:16]=True;expected[27:32]=True;expected[37:40]=True
 for a in (0,1):np.testing.assert_array_equal(z['actions'][:,0,a],expected)
 assert not z['utility_used'].any()

def test_static_listeners_use_only_public_schedule():
 v,o,r,p,u=fixture();z=run(v,o,r,p,u)
 for a,name in enumerate(ARMS):
  if name.startswith('STATIC')or name=='TRAIN_SELECTED_STATIC':np.testing.assert_array_equal(z['listens'][:,:,a],z['actions'][:,r,a])

def test_state_uses_actual_ring_slots_and_compiled_policy_ties():
 v,o,r,p,u=fixture();z=run(v,o,r,p,u);assert int.from_bytes(z['state'][0,0,0,:4].tobytes(),'little',signed=True)==int(np.rint(v[0,0]*1000))
 for key in ('actions','predictions','shadow','state','utility_used','listens'):np.testing.assert_array_equal(z[key][:,:,0],z[key][:,:,1],err_msg=key)

def test_future_and_other_receiver_values_cannot_reach_source_decisions():
 v,o,r,p,u=fixture();z=run(v,o,r,p,u);v2=v.copy();v2[25:]+=50;o2=o.copy();o2[27:]=False;future=run(v2,o2,r,p,u)
 for key in ('actions','predictions','state','utility_used','listens'):np.testing.assert_array_equal(z[key][:25],future[key][:25],err_msg=key)
 v3=v.copy();v3[:,2]+=30;other=run(v3,o,r,p,u);np.testing.assert_array_equal(z['actions'],other['actions'])

def test_accounting_matches_independent_scalar_receipts():
 from autorole.models.freiburg_task_value_costs import account,COSTS
 from scripts.experiments.freiburg_task_value_cost_reference import reference_costs
 v,o,r,p,u=fixture();o[18,2]=False;o[29,0]=False;prepared=prepare(v,o,r,p['curve']);z=simulate(prepared,r,p,u)
 c=account(prepared,r,z,ARMS)['costs'];ref=reference_costs(o,prepared['ready'],prepared['current_valid'],r,z['actions'],z['listens'],z['utility_used'],z['state'],ARMS,COSTS)
 np.testing.assert_array_equal(c,ref)

def test_independent_labels_preserve_exact_common_mask_and_weighted_gain():
 from scripts.experiments.freiburg_task_value_reference import reference_labels
 v,o,r,parent,u=fixture();o[17,0]=False;o[25,2]=False;p=prepare(v,o,r,parent['curve']);labels,mask,counts=training_labels(p,decoder(p,parent));other=reference_labels(v,o,r,parent)
 np.testing.assert_array_equal(counts,other['common_counts']);np.testing.assert_array_equal(mask,other['fitmask']);np.testing.assert_allclose(labels,other['labels'],atol=1e-12,rtol=0)

def test_independent_runtime_predictions_actions_state_and_head_inputs():
 from scripts.experiments.freiburg_task_value_reference import reference_block
 v,o,r,p,u=fixture();o[18,0]=False;o[27,2]=False;actual=run(v,o,r,p,u);ref=reference_block(v,o,r,p,u)
 for key in ('actions','predictions','state','listens','utility_used'):np.testing.assert_array_equal(actual[key],ref[key],err_msg=key)
 np.testing.assert_allclose(actual['shadow'],ref['shadow'],atol=1e-12,rtol=0,equal_nan=True)
 valid=actual['source_valid'];np.testing.assert_array_equal(actual['utility_input_codes'][valid],ref['utility_input_codes'][valid]);np.testing.assert_array_equal(actual['score_integer'][valid],ref['score_integer'][valid])

def test_independent_full_training_static_family_selection():
 from scripts.experiments.freiburg_task_value_reference import _select_static as independent,reference_labels
 v,o,r,parent,u=fixture();p=prepare(v,o,r,parent['curve']);actual=_select_static(p,decoder(p,parent));common=reference_labels(v,o,r,parent)['common_mask'];other=independent(v,o,r,parent,common)
 assert actual['main_slots']==other['main_slots'] and actual['tail_slots']==other['tail_slots']

def test_priced_inference_rows_are_executed_lazily_and_audits_separate(monkeypatch):
 import autorole.models.freiburg_task_value as module
 from autorole.models.freiburg_task_value_costs import account,COSTS
 v,o,r,p,u=fixture();original=module.forward_affine;counts=dict(b=0,mu=0,correction=0,utility=0);models=dict(b=p['b']['integer'],mu=p['mu']['integer'],correction=p['correction'],utility=u['integer'])
 def watch(codes,model):
  for name,m in models.items():
   if model is m:counts[name]+=len(np.asarray(codes).reshape(-1,5))
  return original(codes,model)
 monkeypatch.setattr(module,'forward_affine',watch);prepared=prepare(v,o,r,p['curve']);z=module.simulate(prepared,r,p,u);c=account(prepared,r,z,ARMS)['costs'].sum(axis=(0,1,2))
 for name,field in [('b','b_inferences'),('mu','mu_inferences'),('correction','correction_inferences')]:assert counts[name]==c[COSTS.index(field)]
 assert counts['utility']==c[COSTS.index('utility_inferences')]+v.size
