#!/usr/bin/env python3
"""Independent fixed-input frontend/fit/quantizer/metric proof; no optimizer."""
from __future__ import annotations
import argparse,binascii,hashlib,io,json,subprocess,sys,time,zipfile
from pathlib import Path
import numpy as np
from autorole.utils.provenance import file_evidence,verify_file_evidence,write_exclusive_json
from replay_daphnet_delivered import index_reference,feature_reference,metrics_reference,cost_reference
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'outputs/p1r_activity/daphnet_delivered_local_perception_v1'
RUNS={1:(1,2),2:(1,2),3:(1,2,3),4:(1,),5:(1,2),6:(1,2)}
def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def npz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def ev(p):return file_evidence(Path(p),purpose='independent local perception proof input')
def header_reference(qw,qb):
    need(qw.ndim==2 and qw.shape[1]==2 and qb.shape==(2,),'two-class header tensors')
    D=qw.shape[0];rows=',\n    '.join('{'+', '.join(str(int(qw[j,k])) for j in range(D))+'}' for k in range(2))
    return ('#ifndef MODEL_H\n#define MODEL_H\n#include <stdint.h>\n'+
            f'#define MODEL_DIM {D}\n#define MODEL_CLASSES 2\nstatic const int8_t MODEL_WEIGHTS[2][MODEL_DIM] = {{\n    {rows}\n}};\n'+
            'static const int32_t MODEL_BIAS[2] = {'+', '.join(str(int(v)) for v in qb)+'};\n#endif\n')
def check_C_evidence(folder,qw,qb,kernel):
    need((folder/'model.h').read_text()==header_reference(qw,qb),'independent header tensors and dimensions')
    need((folder/'kernel.c').read_bytes()==kernel,'retained kernel equals frozen source')
    commands={'compile':['cc','-std=c11','-Wall','-Wextra','-Werror','-O2','-I',str(folder),str(folder/'kernel.c'),'-o',str(folder/'int8_head')],
              'execute':[str(folder/'int8_head'),str(folder/'qx.bin'),str(folder/'cacc.bin')]}
    for name,command in commands.items():
        receipt=load(folder/(name+'.json'))
        need(receipt.get('command')==command and type(receipt.get('returncode'))==int and receipt['returncode']==0,'successful exact C '+name+' command')
        need(isinstance(receipt.get('stdout'),str) and isinstance(receipt.get('stderr'),str) and 0<=receipt.get('elapsed_seconds',-1)<=8,'retained bounded C receipt')
def fresh_C(out,qw,qb,qx,kernel,acc):
    (out/'model.h').write_text(header_reference(qw,qb));(out/'kernel.c').write_bytes(kernel);(out/'qx.bin').write_bytes(qx.tobytes())
    commands={'compile':['cc','-std=c11','-Wall','-Wextra','-Werror','-O2','-I',str(out),str(out/'kernel.c'),'-o',str(out/'int8_head')],
              'execute':[str(out/'int8_head'),str(out/'qx.bin'),str(out/'cacc.bin')]}
    for name,command in commands.items():
        start=time.monotonic();r=subprocess.run(command,capture_output=True,text=True,timeout=8)
        write_exclusive_json(out/(name+'.json'),dict(command=command,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr,elapsed_seconds=time.monotonic()-start))
        need(r.returncode==0,'fresh independent C '+name)
    need((out/'cacc.bin').read_bytes()==acc.astype('<i4').tobytes(),'fresh independent C accumulators exact')
def softmax(x):
    e=np.exp(x-x.max(axis=1,keepdims=True));return e/e.sum(axis=1,keepdims=True)
def close(a,b,label,atol=1e-10):
    a=np.asarray(a);b=np.asarray(b);need(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all() and np.allclose(a,b,rtol=1e-10,atol=atol),label)
def compare(actual,saved,label):
    if isinstance(actual,dict):
        need(isinstance(saved,dict) and set(actual)==set(saved),label+' keys')
        for k in actual:compare(actual[k],saved[k],label+'.'+k)
    elif isinstance(actual,(list,tuple)):
        need(isinstance(saved,(list,tuple)) and len(actual)==len(saved),label+' length')
        for a,b in zip(actual,saved,strict=True):compare(a,b,label)
    elif isinstance(actual,(bool,str)) or actual is None:need(type(actual)==type(saved) and actual==saved,label+' exact typed value')
    elif isinstance(actual,(int,np.integer)):need(isinstance(saved,(int,np.integer)) and not isinstance(saved,(bool,np.bool_)) and actual==saved,label+' exact integer')
    else:close(actual,saved,label,1e-12)
def roster():return [(s,r) for s in RUNS for r in RUNS[s]]
def directory(s,r):
    need(type(s)==int and s in RUNS and type(r)==int and r in RUNS[s],'source whitelist before any open')
    return BASE/f'prepare/S{s:02d}R{r:02d}'
def auth():
    import run_daphnet_delivered as p # authentication only, never numerical kernels
    return p,p.config()
def prepare(s,r):
    folder=directory(s,r);p,cfg=auth();saved=p.prepared(s,r,cfg);before=sha(cfg['source']['archive'])
    need(before==cfg['source']['archive_sha256'],'opaque source identity before member read')
    name=f'dataset_fog_release/dataset/S{s:02d}R{r:02d}.txt'
    with zipfile.ZipFile(cfg['source']['archive']) as z:
        info=z.getinfo(name);raw=z.read(name)
    need(len(raw)==info.file_size==saved['source_member_raw_bytes'] and (binascii.crc32(raw)&0xffffffff)==info.CRC==saved['source_member_CRC'] and hashlib.sha256(raw).hexdigest()==saved['source_member_SHA256'],'independent full EOF size CRC SHA')
    # A distinct strict integer decode; no producer parser or old float32 data API.
    lines=[line.split() for line in raw.decode('ascii').splitlines() if line.strip()]
    need(all(len(line)==11 for line in lines),'11 fields')
    rows=np.asarray([[int(v) for v in line] for line in lines],np.int64)
    need(np.isin(rows[:,10],(0,1,2)).all() and np.isin(np.diff(rows[:,0]),(15,16)).all(),'raw clock and annotations')
    need(np.array_equal(rows,npz(folder/'raw_rows.npz')['rows']),'every raw int64 row exact')
    ix=index_reference(rows,s,r);compare(ix,load(folder/'indices.json'),'original-row window/episode indices')
    a=npz(folder/'features.npz');wins=ix['windows'];n=len(wins)
    starts=np.asarray([w['start'] for w in wins],np.int64);ends=starts+255
    meta=dict(labels=(rows[ends,10]==2).astype(np.int64),starts=starts,endpoints=ends,source_clock=rows[ends,0],
              segment_ids=np.asarray([w['segment_id'] for w in wins],np.int64),windows=np.asarray([w['window'] for w in wins],np.int64),
              train_selected=np.asarray([w['train_selected'] for w in wins],bool))
    need(set(a)==set(meta)|{'cheapX','fullX'},'complete feature array schema')
    for k,v in meta.items():need(v.dtype==a[k].dtype and np.array_equal(v,a[k]),'exact window metadata '+k)
    need(a['cheapX'].shape==(n,3,12) and a['fullX'].shape==(n,3,24),'local features shape')
    common={};extra={};buffers=None;max_feature=0.;max_power=0.;shard=None;hann=np.load(folder/'hann.npy',allow_pickle=False)
    for i,w in enumerate(wins):
        if i%96==0:
            shard=npz(folder/f'powers_{i//96:04d}.npz')['powers'];need(shard.shape==(min(96,n-i),3,128,3) and shard.dtype==np.float64,'power shard shape/dtype')
        for node in range(3):
            x=rows[w['start']:w['stop'],1+3*node:4+3*node].astype(np.float64)
            cheap=feature_reference(x,'cheap');full=feature_reference(x,'full')
            close(cheap['features'],a['cheapX'][i,node],'direct cheap statistics')
            close(full['features'],a['fullX'][i,node],'direct full DFT features')
            close(full['power'].T,shard[i%96,node],'all independent DFT power bins')
            close(full['hann'],hann,'frozen Hann')
            max_feature=max(max_feature,float(np.max(np.abs(full['features']-a['fullX'][i,node]))))
            max_power=max(max_power,float(np.max(np.abs(full['power'].T-shard[i%96,node]))))
            fc=cost_reference('full',full['power']);cc=cost_reference('cheap')
            for k,v in fc['common'].items():common[k]=common.get(k,0)+v
            for k,v in fc['extra'].items():extra[k]=extra.get(k,0)+v
            buffers=dict(cheap=cc['buffers'],full=fc['buffers'])
    acquired=sum(e['samples'] for e in ix['episodes'])
    expected=dict(acquired_node_samples=acquired*3,acquired_axis_samples=acquired*9,scored_node_jobs=n*3,
                  warmup_node_samples=sum(e['warmup_samples'] for e in ix['episodes'])*3,tail_node_samples=sum(e['tail_samples'] for e in ix['episodes'])*3,
                  common=common,extra=extra,named_buffers_per_node=buffers,raw_int64_saved_bytes=rows.nbytes,source_ingress_axis_values=acquired*9,source_ingress_dtype_unknown=True,
                  offline_common_feature_invocations=n*6,offline_spectral_feature_invocations=n*3,
                  scope='all-raw acquisition fixed; source values and heterogeneous reference operations, not cycles, physical memory or energy')
    compare(expected,saved['costs'],'complete preparation costs')
    need(sha(cfg['source']['archive'])==before,'source unchanged after proof')
    return dict(subject=s,run=r,all_raw_rows_exact=True,all_indices_exact=True,all_features_and_DFT_bins_close=True,all_costs_exact=True,
                windows=n,node_windows=n*3,decoded_accelerometer_values=int(len(rows)*9),feature_max_abs_difference=max_feature,power_max_abs_difference=max_power,
                float_tolerance=dict(rtol=1e-10,atol=1e-10),source_member_decodes=1,
                input_bindings=[ev(folder/'result.json')]+[ev(q) for q in p.basepaths()]+[ev(Path(z['path'])) for z in saved['artifacts']]+[ev(cfg['source']['archive'])])
def proof_prepared(s,r,p,cfg,raw):
    q=BASE/f'proof_prepare/S{s:02d}R{r:02d}/result.json';report=load(q);need(report.get('complete') is True and report.get('all_required_proofs_complete') is True and report.get('stage')=='prepare','complete independent preparation proof')
    expected=[directory(s,r)/'result.json']+p.basepaths()+[Path(z['path']) for z in raw['artifacts']]+[Path(cfg['source']['archive'])]
    p.binding_set(report.get('input_bindings'),expected);return q
def independent_inputs(profile,prep):
    groups=[];D=12 if profile=='cheap' else 24
    for (s,r),report in zip(roster(),prep,strict=True):
        a=npz(directory(s,r)/'features.npz');n=report['window_count']
        groups.append(dict(X=a[profile+'X'].reshape(n*3,D),labels=np.repeat(a['labels'],3),nodes=np.tile(np.arange(3,dtype=np.int64),n),subjects=np.full(n*3,s,np.int64),
                           recordings=np.full(n*3,100*s+r,np.int64),starts=np.repeat(a['starts'],3),segment_ids=np.repeat(a['segment_ids'],3),windows=np.repeat(a['windows'],3),
                           source_clock=np.repeat(a['source_clock'],3),selected=np.repeat(a['windows']%8==0,3)))
    return {k:np.concatenate([g[k] for g in groups]) for k in groups[0]}
def fit(held,profile,out):
    p,cfg=auth();need(held in range(1,7) and profile in ('cheap','full'),'fixed head')
    preparations=[p.prepared(s,r,cfg) for s,r in roster()]
    proof_paths=[proof_prepared(s,r,p,cfg,raw) for (s,r),raw in zip(roster(),preparations,strict=True)]
    saved=p.fitted(held,profile,preparations);folder=BASE/f'fits/p{held}_{profile}'
    # All input and artifact hashes are authenticated before any model/numeric array decode.
    a=independent_inputs(profile,preparations);X=a['X'];y=a['labels'];train=(a['subjects']!=held)&a['selected'];assess=a['subjects']==held
    arrays=npz(folder/'arrays.npz');m=npz(folder/'float_model.npz');q=npz(folder/'quantized_model.npz');optimization=load(folder/'optimization.json')
    expected_meta={k:v for k,v in a.items() if k!='X'};expected_meta.update(train_mask=train,assess_mask=assess)
    for k,v in expected_meta.items():need(v.dtype==arrays[k].dtype and np.array_equal(v,arrays[k]),'exact all-row metadata/split '+k)
    mean=X[train].mean(0);std=np.maximum(X[train].std(0),1e-6);close(mean,m['mean'],'TRAIN-only mean');close(std,m['std'],'TRAIN-only std')
    phi=np.clip((X-mean)/std,-6,6)/6;design=np.column_stack((phi[train],np.ones(int(train.sum()))));theta=m['theta'];D=X.shape[1]
    need(theta.shape==(D+1,2),'fixed shared binary head');counts=np.bincount(y[train],minlength=2);weights=int(train.sum())/(2*counts.astype(np.float64));close(weights,m['class_weights'],'class weights')
    logits=design@theta;shift=logits-logits.max(1,keepdims=True);logp=shift-np.log(np.exp(shift).sum(1,keepdims=True));prob=np.exp(logp)
    objective=float(-np.mean(weights[y[train]]*logp[np.arange(len(design)),y[train]])+.0005*np.sum(theta*theta))
    residual=prob.copy();residual[np.arange(len(design)),y[train]]-=1;residual*=weights[y[train],None]/len(design)
    gradient=design.T@residual+.001*theta;gap=float(np.sum(gradient*gradient)/.002)
    close(objective,optimization['final_objective'],'saved convex objective',1e-12);close(np.linalg.norm(gradient),optimization['gradient_norm'],'gradient norm',1e-12);close(gap,optimization['gap_upper_bound'],'strong convex gap',1e-12)
    need(optimization['success'] is True and gap<=1e-8,'fixed optimizer certificate')
    ws=float(np.max(np.abs(theta[:-1])))/127 if np.any(theta[:-1]) else 1/127;scale=1/127
    qw=np.clip(np.rint(theta[:-1]/ws),-127,127).astype(np.int8);qb=np.rint(theta[-1]/(ws*scale)).astype(np.int64)
    need(q['W'].dtype==np.int8 and np.array_equal(qw,q['W']) and q['bias'].dtype==np.int32 and np.array_equal(qb,q['bias']),'exact saved weight/bias quantization')
    close(ws,q['weight_scale'],'weight scale',0);close(scale,q['input_scale'],'input scale',0)
    qx=np.rint(np.clip(phi,-1,1)/scale).astype(np.int8);acc=qx.astype(np.int64)@qw.astype(np.int64)+qb
    need(np.all(np.abs(qb)+127*np.abs(qw.astype(np.int64)).sum(0)<=2**31-1),'int32 worst-case bound')
    need(np.array_equal(qx,arrays['qx']) and (folder/'qx.bin').read_bytes()==qx.tobytes(),'all integer inputs exact')
    need(np.array_equal(acc,arrays['acc']) and (folder/'cacc.bin').read_bytes()==acc.astype('<i4').tobytes(),'every independent int64/C accumulator exact')
    kernel=(ROOT/'src/autorole/models/int8_head.c').read_bytes();check_C_evidence(folder,qw,qb,kernel);fresh_C(out,qw,qb,qx,kernel,acc)
    pf=softmax(np.column_stack((phi,np.ones(len(phi))))@theta)[:,1];pi=softmax(acc.astype(np.float64)*scale*ws)[:,1];wire=np.clip(np.rint(255*pi),0,255).astype(np.uint8)
    close(pf,arrays['pfloat'],'all float probabilities');close(pi,arrays['pint8'],'all INT8head probabilities');need(np.array_equal(wire,arrays['wire']),'all wire q bytes exact')
    need(set(arrays)==set(expected_meta)|{'qx','acc','pfloat','pint8','wire'},'complete fit array schema')
    metrics={role:{kind:metrics_reference(y[ix],pr[ix],a['nodes'][ix]) for kind,pr in [('float',pf),('int8',pi),('wire',wire.astype(np.float64)/255),('uniform',np.full(len(y),.5))]} for role,ix in [('TRAIN',train),('ASSESS',assess)]}
    compare(metrics,saved['metrics'],'all split/representation/node metrics')
    guards={}
    for kind in ('int8','wire'):
        ref=metrics['ASSESS']['float'];got=metrics['ASSESS'][kind];dn=got['NLL_nats']-ref['NLL_nats'];df=ref['macroF1']-got['macroF1']
        guards[kind]=dict(NLL_increase_nats=dn,macroF1_loss=df,passed=bool(dn<=.01 and df<=.01))
    compare(guards,saved['quantization_guards'],'all quant guards');compare(all(g['passed'] for g in guards.values()),saved['int8_guard_all'],'combined guard')
    costs=dict(dimension=D,n_classes=2,all_rows=len(y),TRAIN_rows=int(train.sum()),ASSESS_rows=int(assess.sum()),head_MACs_per_job=2*D,bias_adds_per_job=2,
               standardization_per_job=dict(subtractions=D,divisions=2*D,clips=D),quantization_per_job=dict(divisions=D,RNE=D,clips=D),
               probability_per_job=dict(int32_to_float64_casts=2,logit_scale_multiplications=4,float_max_comparisons=1,float_exp=2,float_subtractions=2,float_additions=1,float_divisions=2,wire_multiplications=1,wire_RNE=1,wire_clips=1),
               INT8_parameter_bytes=2*D+8,head_scale_bytes=16,scaler_float64_bytes=16*D,float_model_bytes=(4*D+2)*8,
               all_raw_acquisition_identical=True,reference_preparations=[r['costs'] for r in preparations],profile_uses_spectral_work=profile=='full',
               cheap_output_bytes_per_nodewindow=8,full_extra_output_bytes_per_permitted_nodewindow=8,
               scope='perception reference counts; no schedule or radio executed here, paid delivery uses qualified task; no physical cycles/energy/latency/peakRAM')
    compare(costs,saved['costs'],'complete head costs')
    return dict(held_subject=held,profile=profile,all_split_scaler_optimizer_quantizer_C_metrics_and_costs_complete=True,
                C_accumulators_checked=int(acc.size),fresh_independent_C_build_execute_and_accumulators_exact=True,optimizer_refits=0,independent_gap_upper_bound=gap,
                input_bindings=[ev(folder/'result.json')]+[ev(z) for z in p.fit_inputs(preparations)]+[ev(Path(z['path'])) for z in saved['artifacts']]+[ev(z) for z in proof_paths])
def review():
    p,cfg=auth();saved=load(BASE/'review/result.json');folds={};guards=[];inputs=[];preparations=[p.prepared(s,r,cfg) for s,r in roster()]
    need(saved['complete'] is True,'complete primary review')
    p.binding_set(saved['input_bindings'],[BASE/f'fits/p{s}_{k}/result.json' for s in range(1,7) for k in ('cheap','full')]+p.basepaths())
    for s in range(1,7):
        row={}
        for profile in ('cheap','full'):
            primary=p.fitted(s,profile,preparations);q=BASE/f'proof_fit/p{s}_{profile}/result.json';proof=load(q)
            need(proof.get('complete') is True and proof.get('all_required_proofs_complete') is True and proof['held_subject']==s and proof['profile']==profile,'independent head proof')
            expected=[BASE/f'fits/p{s}_{profile}/result.json']+p.fit_inputs(preparations)+[Path(z['path']) for z in primary['artifacts']]+[BASE/f'proof_prepare/S{a:02d}R{b:02d}/result.json' for a,b in roster()]
            p.binding_set(proof['input_bindings'],expected);row[profile]=primary['metrics']['ASSESS']['wire'];guards.append(primary['int8_guard_all']);inputs.extend([ev(q),ev(BASE/f'fits/p{s}_{profile}/result.json')])
            p.binding_set(proof['artifacts'],[q.parent/n for n in ('model.h','kernel.c','qx.bin','int8_head','cacc.bin','compile.json','execute.json')])
        row['NLL_gain_nats']=row['cheap']['NLL_nats']-row['full']['NLL_nats'];row['macroF1_loss']=row['cheap']['macroF1']-row['full']['macroF1'];folds[str(s)]=row
    fn=np.asarray([r['full']['NLL_nats'] for r in folds.values()]);ff=np.asarray([r['full']['macroF1'] for r in folds.values()]);gain=np.asarray([r['NLL_gain_nats'] for r in folds.values()]);loss=np.asarray([r['macroF1_loss'] for r in folds.values()])
    summary=dict(full_NLL_mean_nats=float(fn.mean()),full_macroF1_mean=float(ff.mean()),NLL_gain_mean_nats=float(gain.mean()),NLL_gain_min=float(gain.min()),NLL_gain_max=float(gain.max()),positive_subjects=int((gain>0).sum()),macroF1_loss_mean=float(loss.mean()))
    flags=dict(full_macroF1_mean=bool(ff.mean()>=.60),full_NLL_mean=bool(fn.mean()<=np.log(2)-.02),mean_NLL_gain=bool(gain.mean()>=.02),positive_subjects=bool((gain>0).sum()>=5),each_subject_NLL_gain=bool(np.all(gain>=-.05)),macroF1_mean_loss=bool(loss.mean()<=.02),all12_quant_guards=all(guards))
    compare(folds,saved['folds'],'all six paired folds');compare(summary,saved['summary'],'summary');compare(flags,saved['flags'],'all opportunity criteria');compare(all(flags.values()),saved['qualified'],'joint criterion')
    return dict(all12_fit_proofs_complete=True,folds=folds,summary=summary,flags=flags,qualified=all(flags.values()),optimizer_refits=0,input_bindings=[ev(BASE/'review/result.json')]+inputs+[ev(z) for z in p.basepaths()])
def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='stage',required=True)
    q=sub.add_parser('prepare');q.add_argument('subject',type=int,choices=range(1,7));q.add_argument('run',type=int,choices=(1,2,3))
    q=sub.add_parser('fit');q.add_argument('held',type=int,choices=range(1,7));q.add_argument('profile',choices=('cheap','full'));sub.add_parser('review');a=ap.parse_args()
    out=BASE/(f'proof_prepare/S{a.subject:02d}R{a.run:02d}' if a.stage=='prepare' else f'proof_fit/p{a.held}_{a.profile}' if a.stage=='fit' else 'proof_review');out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();report=dict(schema='autorole.daphnet-delivered-local-independent.v1',stage=a.stage,complete=False,all_required_proofs_complete=False,publication_goal_ACTIVE=True)
    try:
        result=prepare(a.subject,a.run) if a.stage=='prepare' else fit(a.held,a.profile,out) if a.stage=='fit' else review();report.update(result,complete=True,all_required_proofs_complete=True)
    except Exception as e:report['terminal_error']=type(e).__name__+': '+str(e)
    report['elapsed_seconds']=time.monotonic()-start;report['artifacts']=[ev(p) for p in sorted(out.iterdir()) if p.is_file()]
    need(all(a['size_bytes']<8<<20 for a in report['artifacts']),'independent per-file cap')
    write_exclusive_json(out/'result.json',report);print(json.dumps({k:report.get(k) for k in ('complete','stage','held_subject','profile','qualified','terminal_error')}));return 0 if report['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
