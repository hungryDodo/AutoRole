#!/usr/bin/env python3
"""Independent replay for the frozen DSADS three-unit perception design.

This deliberately shares only the producer's authentication/roster entrypoints;
CSV decoding, frontend mathematics, saved-fit certification, quantization and
scoring are reproduced here. No optimizer is run. Frontend float64 mathematics
is checked at 1e-10 tolerance; head replay uses authenticated producer feature
bytes after that check, so integer/C parity has an exact fixed-input meaning.
"""
from __future__ import annotations
import argparse, binascii, hashlib, json, math, re, zipfile
from pathlib import Path
import numpy as np
from autorole.utils.provenance import file_evidence, verify_file_evidence, write_exclusive_json

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/tasks/dsads_three_unit_perception_v1.yaml'
BASE=ROOT/'outputs/p1r_activity/dsads_three_unit_perception_v1'
SUBJECTS=range(1,6); ACTIVITIES=range(1,20); SLICES=(1,11,21,31,41,51); UNITS=('T','RL','LL')
SOURCE_SHA='f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e'

def need(ok,msg):
 if not ok: raise ValueError(msg)
def plain(x):
 if isinstance(x,np.ndarray): return x.tolist()
 if isinstance(x,np.generic): return x.item()
 if isinstance(x,dict): return {str(k):plain(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)): return [plain(v) for v in x]
 return x
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def loadj(p): return json.loads(Path(p).read_text())
def loadnpz(p):
 with np.load(p,allow_pickle=False) as z: return {k:z[k].copy() for k in z.files}
def evidence(records):
 for record in records: verify_file_evidence(record)
def bound(records,paths,label):
 need(isinstance(records,list),label+' binding list')
 indexed={}
 for record in records:
  path=verify_file_evidence(record).resolve()
  need(path not in indexed,label+' duplicate binding'); indexed[path]=record
 for path in paths: need(Path(path).resolve() in indexed,label+' mandatory binding '+str(path))
 return indexed
def instrument_paths():
 import run_dsads_perception as producer
 return [CONFIG,producer.PARENT]+[ROOT/p for p in producer.CODE]
def authenticated_result(path,stage,inputs=(),artifacts=()):
 r=loadj(path); need(r.get('complete') is True and r.get('stage')==stage,'producer '+stage+' complete')
 config_ok(r)
 bound(r.get('input_bindings'),instrument_paths()+list(inputs),'producer inputs')
 bound(r.get('artifacts'),artifacts,'producer artifacts')
 return r
def config_ok(result):
 config=result.get('config'); actual=digest(CONFIG)
 if isinstance(config,dict): need(config.get('sha256',config.get('config_sha256'))==actual,'producer config SHA')
 else: need(config==actual,'producer config SHA')
def producer_array(path,result):
 item=result.get('arrays'); need(isinstance(item,dict) and 'path' in item,'producer arrays binding')
 evidence([item]); p=Path(item['path']); need(p.resolve()==path.resolve(),'producer array path'); return loadnpz(path)
def compare_arrays(actual,saved,keys,label,float_keys=()):
 need(set(keys)<=set(saved),label+' keys')
 for key in keys:
  need(actual[key].shape==saved[key].shape,label+' shape '+key)
  if key in float_keys: close(actual[key],saved[key],label+' '+key)
  else: need(np.array_equal(actual[key],saved[key]),label+' '+key)
def write_report(path,report):
 report['artifacts']=[file_evidence(p,purpose='independent replay artifact') for p in sorted(path.iterdir()) if p.is_file()]
 write_exclusive_json(path/'result.json',plain(report))
def softmax(a):
 a=a-a.max(1,keepdims=True); a=np.exp(a); return a/a.sum(1,keepdims=True)
def close(a,b,name):
 need(np.allclose(a,b,rtol=1e-10,atol=1e-10),name)
def standardize(X,mean,std):
 need(np.isfinite(X).all() and np.isfinite(mean).all() and np.isfinite(std).all() and np.all(std>0),'valid scaler')
 return np.clip((X-mean)/std,-6,6)/6
def auth():
 # Authentication is intentionally the sole producer import.
 import run_dsads_perception as producer
 cfg=producer.load_config()
 need(CONFIG.is_file() and digest(CONFIG)=='7b04a58314ade53ed5e0a3da76dc63447d0be6cf08ff38595322bfd372de1854','frozen config SHA')
 roster=producer.source_roster(cfg)
 need(isinstance(roster,dict) and set(('archive','members'))<=set(roster),'source roster schema')
 archive=Path(roster['archive']); members=roster['members']
 return cfg,archive,list(members)
def fields(member):
 return int(member.get('subject')),int(member.get('activity')),int(member.get('slice'))
def member_path(m): return str(m.get('path',m.get('member',m.get('name'))))
def selected_roster(all_members,subject):
 need(subject in SUBJECTS,'reserved subject rejected before open')
 seen=set()
 for m in all_members:
  match=re.fullmatch(r'(?:data/)?a(0[1-9]|1[0-9])/p([1-5])/s(01|11|21|31|41|51)\.txt',member_path(m))
  need(match is not None,'source path whitelist before open')
  a,s,sl=map(int,match.groups()); need(fields(m)==(s,a,sl),'source path metadata before open')
  need((s,a,sl) not in seen,'duplicate source identity'); seen.add((s,a,sl))
 need(len(seen)==570,'exact full source whitelist')
 found={(fields(m),member_path(m)):m for m in all_members if fields(m)[0]==subject and fields(m)[1] in ACTIVITIES and fields(m)[2] in SLICES}
 ordered=[]
 for a in ACTIVITIES:
  for sl in SLICES:
   hits=[m for (key,_),m in found.items() if key==(subject,a,sl)]
   need(len(hits)==1,'exact source member')
   ordered.append(hits[0])
 need(len(ordered)==114,'114 selected members'); return ordered
def raw_decode(archive,members):
 out=[]; evidence=[]
 columns={'T':range(0,9),'RL':range(27,36),'LL':range(36,45)}
 with zipfile.ZipFile(archive) as z:
  for m in members:
   # Revalidate path/metadata even if this decoder is called outside prepare().
   name=member_path(m); match=re.fullmatch(r'(?:data/)?a(0[1-9]|1[0-9])/p([1-5])/s(01|11|21|31|41|51)\.txt',name)
   need(match is not None,'source path whitelist before open')
   a,s,sl=map(int,match.groups()); need(fields(m)==(s,a,sl),'source path metadata before open')
   info=z.getinfo(name); need(info.file_size<=1048576 and not info.flag_bits&1,'bounded unencrypted source member')
   raw=z.read(info); need(len(raw)==info.file_size and binascii.crc32(raw)&0xffffffff==info.CRC,'full EOF size CRC')
   lines=raw.decode('utf-8-sig').splitlines(); need(len(lines)==125,'125 rows')
   a=np.empty((125,3,9),np.float64)
   for row,line in enumerate(lines):
    parts=line.split(','); need(len(parts)==45,'45 fields')
    for u,k in enumerate(UNITS): a[row,u]=[float(parts[i]) for i in columns[k]]
   need(np.isfinite(a).all(),'finite selected numeric fields')
   out.append(a); s,act,sl=fields(m)
   evidence.append(dict(path=name,activity=act,subject=s,slice=sl,raw_sha256=hashlib.sha256(raw).hexdigest(),zip_CRC=info.CRC,raw_bytes=len(raw)))
 return np.asarray(out),evidence
def feature(raw,profile):
 """Scalar float64 frontend plus a direct DFT cross-check."""
 need(raw.shape==(114,125,3,9),'raw shape')
 axes=raw.transpose(0,2,3,1).reshape(-1,125)
 x0=axes[:,:1]; d=axes-x0; mu=d.sum(1,keepdims=True)/125; center=d-mu
 common=np.column_stack((x0[:,0]+mu[:,0],np.sqrt((center*center).sum(1)/125),axes.min(1),axes.max(1)))
 if profile=='cheap': return common.reshape(114,3,36).reshape(342,36)
 hann=.5-.5*np.cos(2*np.pi*np.arange(125)/124); pad=np.zeros((len(axes),128)); pad[:,:125]=center*hann
 fft=np.fft.rfft(pad,axis=1)[:,1:65]; power=fft.real*fft.real+fft.imag*fft.imag
 basis=np.exp(-2j*np.pi*np.outer(np.arange(1,65),np.arange(125))/128)
 direct=(center*hann)@basis.T; dp=direct.real*direct.real+direct.imag*direct.imag
 close(power,dp,'direct DFT power')
 total=power.sum(1); bands=np.column_stack([power[:,lo-1:hi].sum(1) for lo,hi in ((1,5),(6,15),(16,30),(31,64))])
 bands=np.divide(bands,total[:,None],out=np.zeros_like(bands),where=total[:,None]>0)
 direct_total=dp.sum(1); direct_bands=np.column_stack([dp[:,lo-1:hi].sum(1) for lo,hi in ((1,5),(6,15),(16,30),(31,64))])
 direct_bands=np.divide(direct_bands,direct_total[:,None],out=np.zeros_like(direct_bands),where=direct_total[:,None]>0)
 result=np.column_stack((common,bands)); close(result,np.column_stack((common,direct_bands)),'direct DFT features')
 constant=np.all(center==0,axis=1); need(np.array_equal(bands[constant],np.zeros((constant.sum(),4))),'constant spectral zero')
 return result.reshape(114,3,72).reshape(342,72)
def labels_meta(subject,members):
 labels=[]; units=[]; trials=[]; acts=[]; slices=[]; mix=[]
 for ix,m in enumerate(members):
  _,a,sl=fields(m)
  for unit in UNITS:
   labels.append(a-1); units.append(unit); trials.append(f'p{subject}_a{a:02d}_{unit}'); acts.append(a); slices.append(sl); mix.append(ix)
 return tuple(np.asarray(x) for x in (labels,units,trials,acts,slices,mix))
def save_npz_exclusive(path,**values):
 need(not path.exists(),'append-only artifact'); np.savez_compressed(path,**values)
def cost_map(raw):
 axes=raw.transpose(0,2,3,1).reshape(-1,125); d=axes-axes[:,:1]; centered=d-d.sum(1,keepdims=True)/125
 pad=np.zeros((len(axes),128)); pad[:,:125]=centered*(.5-.5*np.cos(2*np.pi*np.arange(125)/124))
 power=np.abs(np.fft.rfft(pad,axis=1)[:,1:65])**2
 positive=int((power.sum(1)>0).sum())
 common=dict(first_difference_subtractions=384750,mean_additions=381672,mean_divisions=3078,mean_restore_additions=3078,centering_subtractions=384750,square_multiplications=384750,variance_additions=381672,variance_divisions=3078,square_roots=3078,min_comparisons=381672,max_comparisons=381672,reference_total=2693250)
 extra=dict(hann_taper_multiplications=384750,rfft_128_transforms=3078,rfft_API_invocations=342,zero_pad_values=9234,power_multiplications=393984,power_additions=196992,total_power_additions=193914,band_sum_additions=184680,normalization_divisions=4*positive)
 buffers=dict(cheap=dict(raw_float64_bytes=9000,centered_float64_bytes=9000,is_peak_ram=False),full=dict(raw_float64_bytes=9000,centered_float64_bytes=9000,is_peak_ram=False,hann_float64_bytes=1000,complex_fft_output_bytes=9360))
 return dict(node_jobs=342,common=common,extra=extra,named_buffers_per_node=buffers,offline_actual_common_invocations=684,offline_actual_spectral_invocations=342,reference_counts_not_CPU_or_peakRAM=True)
def prepare_paths(base,s):
 folder=base/'prepare'/f'p{s}'
 return folder/'result.json',folder/'arrays.npz'
def checked_prepare(base,s):
 rp,ap=prepare_paths(base,s); r=authenticated_result(rp,'prepare',artifacts=[ap])
 need(r.get('subject')==s and r.get('unique_members')==114 and r.get('reserved_subject_values_opened') is False,'producer prepare boundary')
 verify_file_evidence(r['archive']); need(r['archive']['sha256']==SOURCE_SHA,'source SHA')
 need(Path(r['arrays']['path']).resolve()==ap.resolve(),'producer array path'); verify_file_evidence(r['arrays'])
 return r
def checked_replay(base,stage,s=None,profile=None):
 rel=f'prepare_p{s}' if stage=='prepare' else f'fit_p{s}_{profile}'
 rp=base/'replay'/rel/'result.json'; r=loadj(rp)
 need(r.get('complete') is True and r.get('all_required_proofs_complete') is True and r.get('stage')==stage,'replay '+stage+' proof')
 config_ok(r)
 if stage=='prepare':
  pp,pa=prepare_paths(base,s); inputs=[pp,pa]
 else:
  folder=base/'fits'/f'p{s}_{profile}'
  inputs=[folder/'result.json']+[base/'replay'/f'prepare_p{i}'/'result.json' for i in SUBJECTS]
  inputs += [prepare_paths(base,i)[1] for i in SUBJECTS]
 bound(r.get('input_bindings'),instrument_paths()+inputs,'replay inputs')
 bound(r.get('artifacts'),[rp.parent/'arrays.npz'],'replay artifacts')
 return r
def prepare(args):
 subject=args.subject; out=args.base/'replay'/f'prepare_p{subject}'; out.mkdir(parents=True,exist_ok=False)
 report=dict(schema='autorole.dsads-three-unit-perception-independent-replay.v1',stage='prepare',subject=subject,n_classes=19,config=dict(path=str(CONFIG),sha256=digest(CONFIG)),complete=False,all_required_proofs_complete=False)
 try:
  cfg,archive,roster=auth(); producer=checked_prepare(args.base,subject); saved=producer_array(prepare_paths(args.base,subject)[1],producer)
  members=selected_roster(roster,subject); raw,records=raw_decode(archive,members); cheap=feature(raw,'cheap'); full=feature(raw,'full'); labels,units,trials,acts,slices,mix=labels_meta(subject,members)
  actual=dict(raw_values=raw,cheapX=cheap,fullX=full,labels=labels.astype(np.int64),subjects=np.full(342,subject,np.int8),units=np.asarray(units),trials=np.asarray(trials),activities=np.asarray(acts,np.int8),slices=np.asarray(slices,np.int8),member_ix=np.asarray(mix,np.int16))
  compare_arrays(actual,saved,actual.keys(),'producer prepare arrays',float_keys=('cheapX','fullX'))
  costs=cost_map(raw)
  need(producer['members']==records and producer['source_csv_bytes']==sum(r['raw_bytes'] for r in records),'producer member byte records')
  need(producer.get('costs')==costs,'producer prepare costs')
  save_npz_exclusive(out/'arrays.npz',**actual)
  inputs=instrument_paths()+list(prepare_paths(args.base,subject))
  report.update(archive=producer['archive'],file_evidence=records,members=114,costs=costs,frontend_tolerance=dict(rtol=1e-10,atol=1e-10),
   input_bindings=[file_evidence(p,purpose='authenticated replay input') for p in inputs],all_required_proofs_complete=True,complete=True)
 except Exception as error: report['terminal_error']=type(error).__name__+': '+str(error)
 write_report(out,report); return report
def objective(v,X,y,w,ridge,nclass=19):
 theta=v.reshape(X.shape[1]+1,nclass); d=np.column_stack((X,np.ones(len(X))))
 logits=d@theta; p=softmax(logits); loss=-np.mean(w[y]*np.log(np.maximum(p[np.arange(len(y)),y],1e-300)))+.5*ridge*np.sum(theta*theta)
 p[np.arange(len(y)),y]-=1; p*=w[y,None]/len(y); return loss,(d.T@p+ridge*theta).ravel()
def quant(theta,phi):
 need(np.isfinite(theta).all(),'finite theta')
 maximum=float(np.abs(theta[:-1]).max()); ws=maximum/127 if maximum>0 else 1/127; ins=1/127
 scaled_bias=theta[-1]/(ins*ws); need(np.isfinite(scaled_bias).all() and np.all(np.abs(np.rint(scaled_bias))<=np.iinfo(np.int32).max),'finite bounded scaled bias')
 qx=np.rint(np.clip(phi,-1,1)/ins).astype(np.int8); W=np.clip(np.rint(theta[:-1]/ws),-127,127).astype(np.int8); bias=np.rint(scaled_bias).astype(np.int32)
 bound=np.abs(bias.astype(np.int64))+127*np.abs(W.astype(np.int64)).sum(0); need(np.all(bound<=np.iinfo(np.int32).max),'int32 bound')
 acc=qx.astype(np.int64)@W.astype(np.int64)+bias.astype(np.int64); need(np.all(np.abs(acc)<=np.iinfo(np.int32).max),'int32 accum')
 return qx,W,bias,ins,ws,acc.astype(np.int32)
def score(y,p,trials):
 need(np.isfinite(p).all() and np.all(p>=0) and np.allclose(p.sum(1),1,rtol=1e-12,atol=1e-12),'probability simplex')
 cm=np.zeros((19,19)); vals=[]; details={}
 for t in sorted(set(trials.tolist())):
  ix=trials==t; lab=int(y[ix][0]); need(np.all(y[ix]==lab),'trial label'); prob=p[ix]; nll=float(-np.log(np.maximum(prob[:,lab],1e-12)).mean()); vals.append(nll); np.add.at(cm,(np.full(ix.sum(),lab),prob.argmax(1)),1/ix.sum()); details[str(t)]={'NLL_nats':nll,'rows':int(ix.sum()),'label':lab}
 den=cm.sum(0)+cm.sum(1); return dict(trial_NLL_nats=float(np.mean(vals)),macroF1=float(np.divide(2*np.diag(cm),den,out=np.zeros(19),where=den>0).mean()),confusion=cm.tolist(),node_trials=len(vals),per_node_trial=details)
def load_inputs(base,profile):
 rows=[]; reports=[]
 # Authenticate the complete chain for ALL persons before decoding feature keys.
 for s in SUBJECTS:
  checked_replay(base,'prepare',s); reports.append(checked_prepare(base,s))
 for s,r in zip(SUBJECTS,reports):
  # The independent arrays remain separate evidence; downstream exact integer
  # replay deliberately uses the tolerance-qualified producer cached inputs.
  z=producer_array(prepare_paths(base,s)[1],r)
  labels,units,trials,acts,slices,mix=labels_meta(s,r['members'])
  expected=dict(labels=labels,subjects=np.full(342,s,np.int8),units=units,trials=trials,activities=acts,slices=slices,member_ix=mix)
  compare_arrays(expected,z,expected,'prepared metadata')
  need(z[profile+'X'].shape==(342,36 if profile=='cheap' else 72) and np.isfinite(z[profile+'X']).all(),'fixed feature shape')
  rows.append(z)
 keys=('labels','subjects','units','trials','activities','slices','member_ix')
 return {k:np.concatenate([r[k] for r in rows]) for k in keys}|{'rawX':np.concatenate([r[profile+'X'] for r in rows])},reports
def bound_file(path,result):
 actual=file_evidence(path,purpose='producer fit artifact')
 records=result.get('input_bindings',())+result.get('artifacts',())
 need(any(str(x.get('path'))==str(path) and x.get('sha256')==actual['sha256'] for x in records),'bound producer artifact '+path.name)
 return actual
def same(a,b,label):
 if isinstance(a,dict):
  need(isinstance(b,dict) and set(a)==set(b),label+' keys'); [same(v,b[k],label+'.'+str(k)) for k,v in a.items()]
 elif isinstance(a,list):
  need(isinstance(b,list) and len(a)==len(b),label+' list'); [same(x,y,label) for x,y in zip(a,b)]
 elif isinstance(a,float): need(abs(a-float(b))<=1e-12+1e-12*abs(float(b)),label)
 else: need(a==b,label)
def cacc(path,acc):
 raw=Path(path).read_bytes(); need(len(raw)==acc.size*4,'cacc byte length')
 actual=np.frombuffer(raw,dtype='<i4').reshape(acc.shape); need(np.array_equal(actual,acc),'cacc every accumulator'); return True
def expected_fit_costs(base,reports,held,profile,D,folder):
 byrole={}
 independently_checked={s:checked_replay(base,'prepare',s)['costs'] for s in SUBJECTS}
 for role,persons in [('TRAIN',[s for s in SUBJECTS if s!=held]),('ASSESS',[held])]:
  common={}; extra={}
  for s in persons:
   for key,value in independently_checked[s]['common'].items(): common[key]=common.get(key,0)+value
   for key,value in independently_checked[s]['extra'].items(): extra[key]=extra.get(key,0)+(value if profile=='full' else 0)
  n=342*len(persons)
  byrole[role]=dict(node_jobs=n,common=common,extra=extra,raw_numeric_values_reference=125*9*n,source_csv_bytes=sum(r['source_csv_bytes'] for r in reports if r['subject'] in persons))
 return dict(source_by_role=byrole,dimension=D,n_classes=19,classifier_MACs_per_readout=D*19,bias_adds_per_readout=19,
  standardization_per_readout=dict(subtractions=D,divisions=2*D,clips=D),
  quantization_per_readout=dict(divisions=D,clips=D,RNE=D),int8_parameter_bytes=D*19+19*4,head_scale_parameter_bytes=16,
  scaler_float64_bytes=16*D,float_model_parameter_bytes=8*(21*D+19),
  named_buffers_per_node=independently_checked[1]['named_buffers_per_node'][profile],host_C_executable_bytes=(folder/'int8_head').stat().st_size,
  fixed_acquisition_all9axes_and_paidrawhistory=True,reference_counts_not_CPU_or_peakRAM=True,
  unknown=['physicalenergy','radio','physicalavailability/latency','peakMCURAM','FFTprimitivecycles','endtoendINT8'])
def c_build_proof(folder,W,bias,qx):
 compile_record=loadj(folder/'compile.json'); execute_record=loadj(folder/'execute.json')
 need(compile_record['returncode']==0 and compile_record['command']==['cc','-std=c11','-Wall','-Wextra','-Werror','-O2','-I',str(folder),str(folder/'kernel.c'),'-o',str(folder/'int8_head')],'C compile command')
 need(execute_record['returncode']==0 and execute_record['command']==[str(folder/'int8_head'),str(folder/'qx.bin'),str(folder/'cacc.bin')],'C execute command')
 need((folder/'kernel.c').read_bytes()==(ROOT/'src/autorole/models/int8_head.c').read_bytes(),'C kernel source')
 need((folder/'qx.bin').read_bytes()==qx.tobytes(),'C input bytes')
 header=(folder/'model.h').read_text(); D=W.shape[0]
 need(f'#define MODEL_DIM {D}\n' in header and '#define MODEL_CLASSES 19\n' in header,'C dimensions')
 wtext=header.split('MODEL_WEIGHTS[19][MODEL_DIM] = {',1)[1].split('};',1)[0]
 btext=header.split('MODEL_BIAS[19] = {',1)[1].split('};',1)[0]
 need(np.array_equal(np.asarray([int(v) for v in re.findall(r'-?\d+',wtext)]).reshape(19,D),W.T),'C header weights')
 need(np.array_equal(np.asarray([int(v) for v in re.findall(r'-?\d+',btext)]),bias),'C header biases')
def fit(args):
 profile=args.profile; held=args.held; out=args.base/'replay'/f'fit_p{held}_{profile}'; out.mkdir(parents=True,exist_ok=False)
 report=dict(schema='autorole.dsads-three-unit-perception-independent-replay.v1',stage='fit',profile=profile,held_subject=held,n_classes=19,config=dict(path=str(CONFIG),sha256=digest(CONFIG)),complete=False,all_required_proofs_complete=False)
 try:
  auth(); folder=args.base/'fits'/f'p{held}_{profile}'
  input_paths=[p for s in SUBJECTS for p in prepare_paths(args.base,s)]
  artifact_paths=[folder/p for p in ('float_model.npz','quantized_model.npz','arrays.npz','optimization.json','cacc.bin','qx.bin','model.h','kernel.c','int8_head','compile.json','execute.json')]
  producer=authenticated_result(folder/'result.json','fit',input_paths,artifact_paths)
  inp,reports=load_inputs(args.base,profile); X=inp['rawX']; y=inp['labels']; train=inp['subjects']!=held
  need(X.shape==(1710,36 if profile=='cheap' else 72) and train.sum()==1368 and (~train).sum()==342,'fixed fit shape')
  fpath=folder/'float_model.npz'; qpath=folder/'quantized_model.npz'; apath=folder/'arrays.npz'; opath=folder/'optimization.json'; cp=folder/'cacc.bin'
  floating=loadnpz(fpath); savedq=loadnpz(qpath); saved=loadnpz(apath); opt=loadj(opath)
  mean=X[train].mean(0); std=np.maximum(X[train].std(0),1e-6); counts=np.bincount(y[train],minlength=19); weights=train.sum()/(19*counts)
  need(np.array_equal(floating['mean'],mean) and np.array_equal(floating['std'],std) and np.array_equal(floating['class_weights'],weights),'train-only scaler')
  theta=floating['theta'].astype(np.float64); need(theta.shape==(X.shape[1]+1,19),'saved theta shape'); phi=standardize(X,mean,std); loss,grad=objective(theta.ravel(),phi[train],y[train],weights,.001); gap=float(grad@grad/(2*.001))
  need(opt['success'] is True and opt['basis']=='linear' and opt['n_classes']==19 and opt['ridge']==.001 and np.isclose(opt['final_objective'],loss,rtol=1e-12,atol=1e-12) and np.isclose(opt['gradient_norm'],np.linalg.norm(grad),rtol=1e-12,atol=1e-12) and np.isclose(opt['gap_upper_bound'],gap,rtol=1e-12,atol=1e-12) and gap<=1e-8,'optimizer certificate')
  qx,W,bias,ins,ws,acc=quant(theta,phi); pf=softmax(np.column_stack((phi,np.ones(len(phi))))@theta); pi=softmax(acc.astype(float)*ins*ws)
  compare_arrays(dict(**inp,train_mask=train,qx=qx,acc=acc,pfloat=pf,pint8=pi),saved,tuple(inp)+('train_mask','qx','acc','pfloat','pint8'),'producer fit arrays',float_keys=('pfloat','pint8')); need(np.array_equal(W,savedq['W']) and np.array_equal(bias,savedq['bias']) and float(savedq['input_scale'])==ins and float(savedq['weight_scale'])==ws,'quantized model'); cacc(cp,acc); c_build_proof(folder,W,bias,qx)
  metrics={split:{kind:score(y[ix],p[ix],inp['trials'][ix]) for kind,p in [('float',pf),('int8',pi),('uniform',np.full_like(pf,1/19))]} for split,ix in [('TRAIN',train),('ASSESS',~train)]}
  for split,ix in [('TRAIN',train),('ASSESS',~train)]:
   metrics[split]['per_unit']={u:{kind:score(y[ix&(inp['units']==u)],p[ix&(inp['units']==u)],inp['trials'][ix&(inp['units']==u)]) for kind,p in [('float',pf),('int8',pi)]} for u in UNITS}
  guard=dict(NLL_increase_nats=metrics['ASSESS']['int8']['trial_NLL_nats']-metrics['ASSESS']['float']['trial_NLL_nats'],macroF1_loss=metrics['ASSESS']['float']['macroF1']-metrics['ASSESS']['int8']['macroF1']); guard['passed']=bool(guard['NLL_increase_nats']<=.01 and guard['macroF1_loss']<=.01)
  need(producer.get('optimization_gate') is True and producer.get('C_accumulator_parity') is True,'producer gates'); same(metrics,producer['metrics'],'producer metrics'); same(guard,producer['int8_guard'],'producer guard')
  need(producer['held_subject']==held and producer['profile']==profile and producer['dimension']==X.shape[1] and producer['classifier_fits']==1 and producer['C_accumulators_checked']==32490,'producer fit scope')
  costs=expected_fit_costs(args.base,reports,held,profile,X.shape[1],folder); same(costs,producer['costs'],'producer costs')
  save_npz_exclusive(out/'arrays.npz',**inp,train_mask=train,qx=qx,acc=acc,pfloat=pf,pint8=pi)
  inputs=instrument_paths()+[folder/'result.json']+artifact_paths+input_paths+[args.base/'replay'/f'prepare_p{s}'/'result.json' for s in SUBJECTS]
  report.update(fold=dict(training_rows=int(train.sum()),assessment_rows=int((~train).sum())),optimization_gate=True,gap_upper_bound=gap,C_accumulator_parity=True,C_accumulators_checked=32490,int8_guard=guard,metrics=metrics,costs=costs,
   exact_integer_head_input='authenticated producer features after independent 1e-10 frontend check',new_optimizer_fits=0,
   input_bindings=[file_evidence(p,purpose='authenticated replay input') for p in inputs],all_required_proofs_complete=True,complete=True)
 except Exception as error: report['terminal_error']=type(error).__name__+': '+str(error)
 write_report(out,report); return report
def aggregate(reports):
 need(set(reports)=={(p,s) for p in ('cheap','full') for s in SUBJECTS},'exact ten folds')
 full=[reports['full',s]['metrics']['ASSESS']['int8'] for s in SUBJECTS]; cheap=[reports['cheap',s]['metrics']['ASSESS']['int8'] for s in SUBJECTS]
 fn=np.array([x['trial_NLL_nats'] for x in full]); ff=np.array([x['macroF1'] for x in full]); cn=np.array([x['trial_NLL_nats'] for x in cheap]); cf=np.array([x['macroF1'] for x in cheap]); gain=cn-fn; loss=cf-ff
 need(np.isfinite([fn,ff,cn,cf]).all(),'finite decision metrics')
 folds={str(s):dict(cheap=cheap[s-1],full=full[s-1],NLL_gain_nats=float(gain[s-1]),macroF1_loss=float(loss[s-1])) for s in SUBJECTS}
 summary=dict(full_NLL_mean_nats=float(fn.mean()),full_macroF1_mean=float(ff.mean()),full_macroF1_min=float(ff.min()),NLL_gain_mean_nats=float(gain.mean()),NLL_gain_min=float(gain.min()),NLL_gain_positive_subjects=int((gain>0).sum()),macroF1_loss_mean=float(loss.mean()))
 qguards=[r['int8_guard'] for r in reports.values()]; flags=dict(full_macroF1_mean=bool(ff.mean()>=.4),full_macroF1_each_subject=bool(np.all(ff>=.25)),full_NLL_mean=bool(fn.mean()<=math.log(19)-.1),mean_NLL_gain=bool(gain.mean()>=.05),positive_subjects=bool((gain>0).sum()>=4),each_subject_NLL_gain=bool(np.all(gain>=-.05)),macroF1_mean_loss=bool(loss.mean()<=.02),all10_quant_guards=bool(all(x['passed'] for x in qguards)))
 return folds,summary,flags
def review(args):
 out=args.base/'replay'/'review'; out.mkdir(parents=True,exist_ok=False); report=dict(schema='autorole.dsads-three-unit-perception-independent-replay.v1',stage='review',n_classes=19,config=dict(path=str(CONFIG),sha256=digest(CONFIG)),complete=False,all_required_proofs_complete=False)
 try:
  auth(); fitpaths=[args.base/'fits'/f'p{s}_{p}'/'result.json' for p in ('cheap','full') for s in SUBJECTS]
  producer=authenticated_result(args.base/'review'/'result.json','review',inputs=fitpaths)
  for s in SUBJECTS:
   checked_replay(args.base,'prepare',s); checked_prepare(args.base,s)
  reports={}
  for p in ('cheap','full'):
   for s in SUBJECTS:
    checked=checked_replay(args.base,'fit',s,p)
    authenticated_result(args.base/'fits'/f'p{s}_{p}'/'result.json','fit',inputs=[v for i in SUBJECTS for v in prepare_paths(args.base,i)])
    reports[p,s]=checked
  need(producer.get('classifier_fits')==10 and producer.get('independent_population_confirmation') is False and producer.get('publication_goal_ACTIVE') is True,'producer review scope')
  folds,summary,flags=aggregate(reports)
  same(folds,producer['folds'],'producer folds'); same(summary,producer['summary'],'producer summary'); same(flags,producer['flags'],'producer flags'); need(bool(all(flags.values()))==producer['qualified'],'producer qualified')
  inputs=instrument_paths()+fitpaths+[args.base/'review'/'result.json']+[args.base/'replay'/f'fit_p{s}_{p}'/'result.json' for p in ('cheap','full') for s in SUBJECTS]
  report.update(input_bindings=[file_evidence(p,purpose='authenticated replay input') for p in inputs],counts=dict(subject_folds=5,profile_fits=10),folds=folds,summary=summary,flags=flags,qualified=bool(all(flags.values())),all_required_proofs_complete=True,complete=True)
 except Exception as error: report['terminal_error']=type(error).__name__+': '+str(error)
 write_report(out,report); return report
def main(argv=None):
 ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--base',type=Path,default=BASE); sub=ap.add_subparsers(dest='cmd',required=True)
 p=sub.add_parser('prepare'); p.add_argument('subject',type=int,choices=SUBJECTS)
 p=sub.add_parser('fit'); p.add_argument('held',type=int,choices=SUBJECTS); p.add_argument('profile',choices=('cheap','full'))
 sub.add_parser('review'); a=ap.parse_args(argv); r={'prepare':prepare,'fit':fit,'review':review}[a.cmd](a); print(json.dumps({k:r.get(k) for k in ('complete','stage','all_required_proofs_complete','terminal_error')})); return 0 if r['complete'] and r['all_required_proofs_complete'] else 1
if __name__=='__main__': raise SystemExit(main())
