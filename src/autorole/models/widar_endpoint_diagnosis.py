"""Pure endpoint geometry diagnostics for the frozen Widar roster."""
from __future__ import annotations
from itertools import combinations
import numpy as np

_NAMES=('FIT_FIT','CHALLENGE_FIT','CHALLENGE_CHALLENGE')
def _require(ok,message):
    if not ok:raise ValueError(message)
def _blocks(profile):
    step=13 if profile=='cheap' else 29
    common={'all':list(range(60 if profile=='cheap' else 124)),'header_history':[step*t+c for t in range(4) for c in range(13)],
            'reference_values':list(range((52 if profile=='cheap' else 116),(56 if profile=='cheap' else 120))),'reference_flags':list(range((56 if profile=='cheap' else 120),(60 if profile=='cheap' else 124)))}
    if profile=='cheap':return common
    if profile=='full':
        common.update(spectrum=[29*t+c for t in range(4) for c in range(13,28)],grid_validity=[29*t+28 for t in range(4)])
        return common
    raise ValueError('profile')
def _stats(values,same):
    a=np.asarray(values)[same];b=np.asarray(values)[~same]
    return {'count_same':int(len(a)),'count_between':int(len(b)),'mean_same_MSE':float(a.mean()),'mean_between_MSE':float(b.mean()),'between_minus_same_MSE':float(b.mean()-a.mean()),'same_quantiles':np.percentile(a,[5,25,50,75,95]).tolist(),'between_quantiles':np.percentile(b,[5,25,50,75,95]).tolist()}
def endpoint_diagnosis(rawX,meta,mean,std,profile):
    blocks=_blocks(profile);D=60 if profile=='cheap' else 124;x=np.asarray(rawX);mean=np.asarray(mean);std=np.asarray(std)
    _require(x.shape==(72,D) and x.dtype==np.float64 and np.isfinite(x).all(),'rawX finite [72,D]')
    _require(mean.shape==(D,) and std.shape==(D,) and np.isfinite(mean).all() and np.isfinite(std).all() and np.all(std>0),'frozen scaler')
    _require(isinstance(meta,list) and len(meta)==72,'metadata72')
    keys=[(m.get('gesture'),m.get('repetition'),m.get('receiver')) for m in meta];want={(g,d,r) for g in range(1,7) for d in (1,2,5,6,7,8) for r in (1,2)}
    _require(len(set(keys))==72 and set(keys)==want and all(m.get('trial_id')==f'g{m["gesture"]:02d}_d{m["repetition"]:02d}' for m in meta),'approved endpoint roster')
    pre=(x-mean)/std/6;phi=np.clip(pre,-1,1);clip=(np.abs(pre)>1).astype(np.uint8)
    fit={r:[i for i,m in enumerate(meta) if m['receiver']==r and m['repetition'] in (1,2)] for r in (1,2)};challenge={r:[i for i,m in enumerate(meta) if m['receiver']==r and m['repetition'] in (5,6,7,8)] for r in (1,2)}
    pairs=[];groups=[]
    for r in (1,2):
        for a,b in combinations(fit[r],2):pairs.append((a,b));groups.append(0)
        for a in challenge[r]:
            for b in fit[r]:pairs.append((a,b));groups.append(1)
        for a,b in combinations(challenge[r],2):pairs.append((a,b));groups.append(2)
    pair=np.asarray(pairs,np.int16);group=np.asarray(groups,np.int8);same=np.asarray([meta[a]['gesture']==meta[b]['gesture'] for a,b in pairs],np.uint8);receiver=np.asarray([meta[a]['receiver'] for a,b in pairs],np.int8)
    _require(pair.shape==(1260,2) and np.bincount(group,minlength=3).tolist()==[132,576,552],'fixed pair roster')
    mse=np.empty((2,len(blocks),len(pair)),np.float64)
    for space,values in enumerate((pre,phi)):
        for bi,indices in enumerate(blocks.values()):mse[space,bi]=np.mean((values[pair[:,0]][:,indices]-values[pair[:,1]][:,indices])**2,axis=1)
    report=[]
    for space,label in enumerate(('preclip','phi')):
        for bi,name in enumerate(blocks):
            for r in (1,2):
                for code,comparison in enumerate(_NAMES):
                    ix=(receiver==r)&(group==code);row={'space':label,'block':name,'receiver':r,'comparison':comparison,**_stats(mse[space,bi,ix],same[ix].astype(bool))};classes=[]
                    for g in range(1,7):
                        if code==1:cx=ix&(np.asarray([meta[a]['gesture']==g for a,b in pairs]))
                        else:cx=ix&np.asarray([(meta[a]['gesture']==g or meta[b]['gesture']==g) for a,b in pairs])
                        classes.append({'class_gesture':g,**_stats(mse[space,bi,cx],same[cx].astype(bool))})
                    row['per_class']=classes;report.append(row)
    clipping=[]
    for name,indices in blocks.items():
        for r in (1,2):
            for cohort,reps in (('FIT',(1,2)),('CHALLENGE',(5,6,7,8))):
                ix=np.asarray([m['receiver']==r and m['repetition'] in reps for m in meta]);c=clip[ix][:,indices]
                clipping.append({'block':name,'receiver':r,'cohort':cohort,'clipped_coordinates':int(c.sum()),'total_coordinates':int(c.size),'units_with_any_clip':int(np.count_nonzero(c.any(1))),'node_trials':int(ix.sum())})
    return {'arrays':{'pair_indices':pair,'pair_group':group,'pair_same':same,'pair_receiver':receiver,'preclip':pre,'phi':phi,'clipmask':clip,'mse':mse},'blocks':blocks,'groups':report,'clipping':clipping}
