"""Fixed raw-arm readout-position scores and cumulative reference costs."""
from __future__ import annotations
import numpy as np
from autorole.models.widar_perception import score

def require(ok,message):
    if not ok:raise ValueError(message)

def point_indices(arrays,fold,deadline):
    require(fold in ('f12','f21') and deadline in (400000,700000,1000000),'fixed point')
    assess=2 if fold=='f12' else 1
    selected=np.flatnonzero((arrays['repetitions']==assess)&(arrays['window_ends_us']==deadline))
    require(len(selected)==12,'all12 assessment node-trials at each point')
    selected=np.asarray(sorted(selected,key=lambda i:str(arrays['trials'][i])),np.int64)
    wanted={f'g{g:02d}_d{assess:02d}_r{r}' for g in range(1,7) for r in (1,2)}
    require(set(arrays['trials'][selected].tolist())==wanted,'complete fixed node-trial roster')
    for i in selected:
        g=int(arrays['labels'][i])+1;r=int(arrays['receivers'][i])
        require(r in (1,2) and arrays['trials'][i]==f'g{g:02d}_d{assess:02d}_r{r}','point label/receiver identity')
    return selected

def point_quality(arrays,indices):
    y=arrays['labels'][indices];p=arrays['pint8'][indices];trials=arrays['trials'][indices];rx=arrays['receivers'][indices]
    return dict(overall=score(y,p,trials),per_receiver={str(r):score(y[rx==r],p[rx==r],trials[rx==r]) for r in (1,2)})

def prefix_cost(source,profile,deadline):
    require(profile in ('cheap','full') and deadline in (400000,700000,1000000),'fixed profile/deadline')
    z=source['arrays'];m=source['meta'];times=z['elapsed_us'];cheap=z['cheap_i32'];ends=z['window_ends_us']
    k=deadline//100000;dimension=60 if profile=='cheap' else 124
    require(times.dtype==np.int64 and times.shape==(m['records'],) and times[0]==0 and np.all(np.diff(times)>=0),'ordered nominal release times')
    require(cheap.dtype==np.int32 and cheap.shape==(m['windows'],13) and len(ends)>=k
            and np.array_equal(ends,np.arange(1,len(ends)+1)*100000),'all full local windows through point')
    require(source['work']['logged_bytes']==m['records']*215,'fixed qualified frame bytes')
    captured=int(np.searchsorted(times,deadline,side='right'));initial=int(np.count_nonzero(times==0))
    packets=int(cheap[:k,0].sum());require(captured==initial+packets,'initial plus every prefix window packet charged')
    full=profile=='full';jobs=k if full else 0;decodes=packets+k if full else 0;reads=k-3
    return dict(captured_records=captured,logged_bytes=215*captured,initial_records=initial,
        window_packets=packets,cheap_numeric_header_field_reads=6*captured,closed_windows=k,warmup_windows=3,
        scheduled_head_readouts=reads,heavy_jobs=jobs,heavy_packet_decode_calls=decodes,seed_redecodes=k-1 if full else 0,
        FFT_transforms=60*jobs,FFT_API_invocations=jobs,energy_real_multiplications=180*decodes,energy_real_additions=179*decodes,
        conjugate_real_multiplications=240*decodes,conjugate_real_addsubtract=120*decodes,normalization_real_divisions=120*decodes,
        taper_real_multiplications=12000*jobs,head_MACs=dimension*6*reads,bias_adds=6*reads,
        scaler_coordinates=dimension*reads,scaler_fixedscale_coordinates=dimension*reads,
        quantizer_RNE_coordinates=dimension*reads,reference_value_copies=4,reference_validity_checks=4)

def compare_groups(groups,thresholds):
    by={(g['fold'],g['profile'],g['deadline_us']):g for g in groups};result={}
    for fold in ('f12','f21'):
        points={}
        for t in (400000,700000,1000000):
            c=by[fold,'cheap',t]['quality']['overall'];f=by[fold,'full',t]['quality']['overall']
            per_trial=[]
            for g in range(1,7):
                rep=2 if fold=='f12' else 1;trial=f'g{g:02d}_d{rep:02d}'
                delta=sum(c['per_node_trial'][trial+f'_r{r}']['NLL_nats']-f['per_node_trial'][trial+f'_r{r}']['NLL_nats'] for r in (1,2))/2
                per_trial.append(dict(trial_id=trial,cheap_minus_full_NLL_gain_nats=delta))
            points[str(t)]=dict(cheap_NLL_nats=c['trial_NLL_nats'],full_NLL_nats=f['trial_NLL_nats'],
                cheap_minus_full_NLL_gain_nats=c['trial_NLL_nats']-f['trial_NLL_nats'],
                cheap_macroF1=c['macroF1'],full_macroF1=f['macroF1'],cheap_minus_full_F1_loss=c['macroF1']-f['macroF1'],
                paired_wholetrial=per_trial)
        early=points['400000'];late=points['1000000'];nllgain=early['full_NLL_nats']-late['full_NLL_nats'];f1loss=early['full_macroF1']-late['full_macroF1']
        flags=dict(later_full_NLL_gain=nllgain>=thresholds['minimum_full_NLL_gain_t04_to_t10_nats'],
            later_full_F1_guard=f1loss<=thresholds['maximum_full_F1_loss_t04_to_t10'],
            late_full_overcheap_NLL=late['cheap_minus_full_NLL_gain_nats']>=thresholds['minimum_cheap_minus_full_NLL_at_t10_nats'],
            late_full_overcheap_F1=late['cheap_minus_full_F1_loss']<=thresholds['maximum_full_F1_loss_vs_cheap_t10'],
            late_full_minimum_F1=late['full_macroF1']>=thresholds['minimum_full_F1_t10'])
        fullN=[points[str(t)]['full_NLL_nats'] for t in (400000,700000,1000000)]
        fullF=[points[str(t)]['full_macroF1'] for t in (400000,700000,1000000)]
        result[fold]=dict(points=points,full_NLL_gain_t04_to_t10_nats=nllgain,full_F1_loss_t04_to_t10=f1loss,
            support_flags=flags,support=all(flags.values()),full_NLL_monotone_nonincreasing=all(a>=b for a,b in zip(fullN,fullN[1:])),
            full_F1_monotone_nondecreasing=all(a<=b for a,b in zip(fullF,fullF[1:])))
    return result
