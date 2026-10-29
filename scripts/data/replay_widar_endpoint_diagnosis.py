#!/usr/bin/env python3
"""Independent literal replay of the frozen Widar endpoint geometry diagnostic."""
from __future__ import annotations
import argparse,json,math,resource,sys,time
from itertools import combinations
from pathlib import Path
import numpy as np
import yaml
import diagnose_widar_endpoint as producer
from autorole.utils.provenance import file_evidence,verify_file_evidence,repository_state,write_exclusive_json

ROOT=producer.ROOT;BASE=producer.BASE;CONFIG=producer.CONFIG;CASES=producer.CASES
VALUE=np.asarray((6,7,8,12));COUNT=np.asarray((3,4,5,0))
def req(x,m):
 if not x:raise ValueError(m)
def plain(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [plain(v) for v in x]
 return x
def close(a,b,label):
 if isinstance(a,dict):
  req(isinstance(b,dict) and set(a)==set(b),label+' keys')
  for key,value in a.items():
   if key=='between_minus_same_MSE':
    bound=1e-12+1e-12*(abs(float(b['mean_same_MSE']))+abs(float(b['mean_between_MSE'])))
    req(abs(float(value)-float(b[key]))<=bound,label+'.'+key)
   else:close(value,b[key],label+'.'+str(key))
 elif isinstance(a,(list,tuple)):
  req(isinstance(b,(list,tuple)) and len(a)==len(b),label+' length');[close(x,y,label+'[]') for x,y in zip(a,b)]
 elif isinstance(a,(float,np.floating)) or isinstance(b,(float,np.floating)):req(abs(float(a)-float(b))<=1e-12+1e-12*abs(float(b)),label)
 else:req(a==b,label)
def blocks(profile):
 step=13 if profile=='cheap' else 29;d=60 if profile=='cheap' else 124;ref=d-8
 out={'all':list(range(d)),'header_history':[step*t+c for t in range(4) for c in range(13)],'reference_values':list(range(ref,ref+4)),'reference_flags':list(range(ref+4,ref+8))}
 if profile=='full':out.update(spectrum=[29*t+c for t in range(4) for c in range(13,28)],grid_validity=[29*t+28 for t in range(4)])
 return out
def rows(units,profile):
 out=[]
 for unit in units:
  cheap=unit['cheap_i32'];heavy=unit['heavy_i8'] if profile=='full' else None;step=cheap[-4:] if heavy is None else np.concatenate((cheap[-4:],heavy[-4:]),1)
  out.append(np.r_[step.astype(np.float64).reshape(-1),cheap[0,VALUE].astype(np.float64),(cheap[0,COUNT]>0).astype(np.float64)])
 return np.asarray(out,np.float64)
def stat(values,same):
 a=[float(x) for x,keep in zip(values,same) if keep];b=[float(x) for x,keep in zip(values,same) if not keep]
 ma=math.fsum(a)/len(a);mb=math.fsum(b)/len(b)
 def quantiles(items):
  ordered=sorted(items);out=[]
  for q in (5,25,50,75,95):
   index=(len(ordered)-1)*q/100;lo=math.floor(index);hi=math.ceil(index)
   out.append(ordered[lo]+(ordered[hi]-ordered[lo])*(index-lo))
  return out
 return {'count_same':len(a),'count_between':len(b),'mean_same_MSE':ma,'mean_between_MSE':mb,'between_minus_same_MSE':mb-ma,'same_quantiles':quantiles(a),'between_quantiles':quantiles(b)}
def geometry(X,meta,mean,std,profile):
 B=blocks(profile);d=X.shape[1];req(X.shape==(72,d) and mean.shape==std.shape==(d,),'shapes');pre=(X-mean)/std/6;phi=np.clip(pre,-1,1);clip=(np.abs(pre)>1).astype(np.uint8)
 fit={r:[i for i,m in enumerate(meta) if m['receiver']==r and m['repetition'] in (1,2)] for r in (1,2)};challenge={r:[i for i,m in enumerate(meta) if m['receiver']==r and m['repetition'] in (5,6,7,8)] for r in (1,2)};pairs=[];group=[]
 for r in (1,2):
  for a,b in combinations(fit[r],2):pairs.append((a,b));group.append(0)
  for a in challenge[r]:
   for b in fit[r]:pairs.append((a,b));group.append(1)
  for a,b in combinations(challenge[r],2):pairs.append((a,b));group.append(2)
 pair=np.asarray(pairs,np.int16);group=np.asarray(group,np.int8);same=np.asarray([meta[a]['gesture']==meta[b]['gesture'] for a,b in pairs],np.uint8);rx=np.asarray([meta[a]['receiver'] for a,b in pairs],np.int8);req(pair.shape==(1260,2) and np.bincount(group,minlength=3).tolist()==[132,576,552],'pairs')
 mse=np.empty((2,len(B),len(pair)),np.float64)
 for si,z in enumerate((pre,phi)):
  for bi,indices in enumerate(B.values()):
   mse[si,bi]=[math.fsum((float(z[a,j])-float(z[b,j]))**2 for j in indices)/len(indices) for a,b in pair]
 names=('FIT_FIT','CHALLENGE_FIT','CHALLENGE_CHALLENGE');report=[]
 for si,space in enumerate(('preclip','phi')):
  for bi,name in enumerate(B):
   for receiver in (1,2):
    for code,comparison in enumerate(names):
     ix=(rx==receiver)&(group==code);row={'space':space,'block':name,'receiver':receiver,'comparison':comparison,**stat(mse[si,bi,ix],same[ix].astype(bool))};classes=[]
     for gesture in range(1,7):
      if code==1:cx=ix&np.asarray([meta[a]['gesture']==gesture for a,b in pairs])
      else:cx=ix&np.asarray([(meta[a]['gesture']==gesture or meta[b]['gesture']==gesture) for a,b in pairs])
      classes.append({'class_gesture':gesture,**stat(mse[si,bi,cx],same[cx].astype(bool))})
     row['per_class']=classes;report.append(row)
 clipping=[]
 for name,indices in B.items():
  for receiver in (1,2):
   for cohort,reps in (('FIT',(1,2)),('CHALLENGE',(5,6,7,8))):
    ix=np.asarray([m['receiver']==receiver and m['repetition'] in reps for m in meta]);c=clip[ix][:,indices];clipping.append({'block':name,'receiver':receiver,'cohort':cohort,'clipped_coordinates':int(c.sum()),'total_coordinates':int(c.size),'units_with_any_clip':int(np.count_nonzero(c.any(1))),'node_trials':int(ix.sum())})
 return {'pair_indices':pair,'pair_group':group,'pair_same':same,'pair_receiver':rx,'preclip':pre,'phi':phi,'clipmask':clip,'mse':mse},B,report,clipping
def decision(cfg,reports):
 eps=cfg['decision']['sign_epsilon_MSE'];out={}
 for fold in ('f12','f21'):
  selected={(g['receiver'],g['comparison']):g for g in reports[fold+'_full_raw']['groups'] if g['space']=='phi' and g['block']=='all'};out[fold]={}
  for receiver in (1,2):
   fit=selected[receiver,'FIT_FIT'];cross=selected[receiver,'CHALLENGE_FIT'];within=selected[receiver,'CHALLENGE_CHALLENGE'];displacement=cross['mean_same_MSE']-fit['mean_same_MSE'];flags=dict(cross_class_gap=bool(cross['between_minus_same_MSE']>eps),within_challenge_class_gap=bool(within['between_minus_same_MSE']>eps),displacement=bool(displacement>eps))
   out[fold][str(receiver)]=dict(FIT_same_MSE=fit['mean_same_MSE'],CHALLENGE_FIT_same_MSE=cross['mean_same_MSE'],cross_class_gap_MSE=cross['between_minus_same_MSE'],within_challenge_class_gap_MSE=within['between_minus_same_MSE'],displacement_MSE=displacement,flags=flags)
 compatible=all(all(row['flags'].values()) for fold in out.values() for row in fold.values())
 return dict(contrasts=out,training_diversity_compatible=compatible,decision='DIRECTIONAL_GEOMETRY_COMPATIBLE_ONLY' if compatible else 'MIXED_GEOMETRY_REDIRECT_ENCODER_TASK_EVIDENCE',no_causal_drift_insufficient_training_or_feature_absence_proof=True,no_actor_or640_rescue=True,publication_goal_ACTIVE=True)
def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.parse_args();out=BASE/'replay';req(not out.exists(),'append-only replay');out.mkdir(parents=True);started=time.monotonic();head,dirty=repository_state(ROOT);bindings=[]
 result=dict(schema='autorole.widar-endpoint-diagnosis-independent-replay.v1',stage='replay',complete=False,all_required_proofs_complete=False,source_bindings=bindings,provenance=dict(commit=head,git_status=dirty.splitlines(),argv=sys.argv),new_fits=0,new_network_requests=0,original_DEV_numeric_files_opened=0)
 try:
  data=producer.load_sources();req(len(data['units'])==72 and set(data['scalers'])==set(CASES),'authenticated sources/scalers');bindings.extend(data['input_bindings']);meta=[u['meta'] for u in data['units']];wanted={(g,d,r) for g in range(1,7) for d in (1,2,5,6,7,8) for r in (1,2)};req({(m['gesture'],m['repetition'],m['receiver']) for m in meta}==wanted,'72 roster')
  reports={}
  for case in CASES:
   path=BASE/'primary'/case/'result.json';bindings.append(file_evidence(path,purpose='primary geometry report'));saved=json.loads(path.read_text());req(saved.get('complete') is True and saved['case']==case,'primary case')
   for item in saved.get('input_bindings',()):verify_file_evidence(item)
   evidence=saved.get('arrays');req(isinstance(evidence,dict),'primary arrays evidence');verify_file_evidence(evidence);bindings.append(file_evidence(evidence['path'],purpose='authenticated primary geometry arrays'))
   profile=case.split('_')[1];X=rows(data['units'],profile);arrays,B,groups,clipping=geometry(X,meta,data['scalers'][case]['mean'],data['scalers'][case]['std'],profile)
   with np.load(evidence['path'],allow_pickle=False) as archive:stored={key:archive[key].copy() for key in archive.files}
   req('rawX' in stored and stored['rawX'].dtype==np.float64 and np.array_equal(stored['rawX'],X),'rawX exact')
   req(saved['unit_metadata']==meta,'exact endpoint row metadata')
   for key,value in arrays.items():req(key in stored and value.dtype==stored[key].dtype and value.shape==stored[key].shape and (np.allclose(value,stored[key],rtol=1e-12,atol=1e-12) if value.dtype.kind=='f' else np.array_equal(value,stored[key])),'array '+key)
   close(B,saved['blocks'],'blocks');close(groups,saved['groups'],'groups');close(clipping,saved['clipping'],'clipping');reports[case]=dict(case=case,profile=profile,blocks=B,groups=groups,clipping=clipping,arrays_checked=True)
  review_path=BASE/'review/result.json';bindings.append(file_evidence(review_path,purpose='primary diagnosis review'));saved_review=json.loads(review_path.read_text());req(saved_review.get('complete') is True,'primary review')
  for item in saved_review.get('input_bindings',()):verify_file_evidence(item)
  cfg=yaml.safe_load(CONFIG.read_text());req(cfg['schema']=='autorole.widar-endpoint-diagnosis.v1','frozen config')
  own=decision(cfg,reports)
  for key,value in own.items():close(value,saved_review[key],'directional decision '+key)
  result.update(complete=True,all_required_proofs_complete=True,cases=reports,review=own,flags=dict(endpoint_rows_exact=True,pair_rosters_metadata_counts_exact=True,preclip_phi_mse_quantiles_perclass_frozen_tolerance=True,clipping_exact=True,all12_full_phi_directional_flags_exact=True))
 except Exception as error:result['terminal_error']=type(error).__name__+': '+str(error)
 result.update(elapsed_seconds=time.monotonic()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 if result['elapsed_seconds']>25:result.update(complete=False,all_required_proofs_complete=False,terminal_error='StageBudgetExceeded')
 req(len(json.dumps(plain(result)))<=8<<20,'output cap');write_exclusive_json(out/'result.json',plain(result));print(json.dumps({k:result.get(k) for k in ('complete','terminal_error')}));return 0 if result['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
