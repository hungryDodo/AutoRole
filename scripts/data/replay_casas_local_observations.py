"""Independent packet/source-time knowledge replay; no producer math imports."""
from __future__ import annotations
import hashlib
import numpy as np

def req(value, message):
    if not value: raise ValueError(message)

def fixed_mask(ticks, offset):
    m = np.zeros((ticks,31),bool); rows=np.arange(ticks); g=rows+offset
    m[rows,2*g%31]=True; m[rows,(2*g+1)%31]=True
    return m

def history(on, off):
    out={}; ticks=np.arange(len(on))[:,None]
    for name,values in [('on',on),('off',off)]:
        last=np.maximum.accumulate(np.where(values>0,ticks,-30),axis=0)
        total=np.vstack((np.zeros((1,31),np.int64),np.cumsum(values,axis=0,dtype=np.int64)))
        starts=np.maximum(0,np.arange(len(on))+1-30)
        out['current_'+name]=np.asarray(values,np.uint16)
        out['age_'+name]=np.minimum(30,ticks-last).astype(np.uint8)
        out['rolling_'+name]=(total[1:]-total[starts]).astype(np.uint32)
    return out

def decode(blob, kind):
    word=int.from_bytes(blob,'little'); node=word&31; tick=(word>>5)&(2**32-1); esc=(word>>37)&1
    req(node<31,'node range')
    if kind=='context':
        bits=74 if esc else 48; on=(word>>38)&(65535 if esc else 7)
        off=(word>>(54 if esc else 41))&(65535 if esc else 7); code=(word>>(70 if esc else 44))&15
        req(bool(esc)==(on>7 or off>7),'context canonical escape'); payload=(on,off,code)
    elif kind=='raw':
        bits=70 if esc else 48; on=(word>>38)&(65535 if esc else 31)
        off=(word>>(54 if esc else 43))&(65535 if esc else 31)
        req(bool(esc)==(on>31 or off>31),'raw canonical escape'); payload=(on,off)
    else:
        bits=122 if esc else 78
        shifts=(38,54,70,75,80,101) if esc else (38,43,48,53,58,68)
        masks=(65535,65535,31,31,2**21-1,2**21-1) if esc else (31,31,31,31,1023,1023)
        payload=tuple((word>>s)&m for s,m in zip(shifts,masks)); a,b,ao,af,so,sf=payload
        req(ao<=30 and af<=30 and so<=30*65535 and sf<=30*65535 and so>=a and sf>=b,'history ranges')
        req((a>0)==(ao==0) and (b>0)==(af==0) and (so==0)==(ao==30) and (sf==0)==(af==30),'history coherence')
        req(bool(esc)==(a>31 or b>31 or so>1023 or sf>1023),'history canonical escape')
    req(len(blob)==(bits+7)//8 and word>>bits==0,'packet width or padding')
    return (node,tick)+payload

def receiver_features(obs, indices=None):
    rows=np.arange(len(obs['observed_on'])) if indices is None else np.asarray(indices)
    x=np.zeros((len(rows),31,26),np.float64)
    x[:,:,0]=np.minimum(obs['observed_on'][rows],31)/31; x[:,:,1]=np.minimum(obs['observed_off'][rows],31)/31
    x[:,:,2]=obs['current_known'][rows]
    def values(key,default):return obs[key][rows] if key in obs else np.full((len(rows),31),default)
    for col,key,bound in [(3,'history_age_on',30),(4,'history_age_off',30),(5,'history_rolling_on',1023),(6,'history_rolling_off',1023)]:
        x[:,:,col]=np.minimum(values(key,0),bound)/bound
    x[:,:,7]=values('history_known_fraction',0); x[:,:,8]=np.minimum(values('history_source_age',30),30)/30
    x[:,:,9]=np.minimum(values('context_source_age',30),30)/30
    for code in range(16):x[:,:,10+code]=obs['context_cache'][rows]==code
    return x.reshape(len(rows),806)

def feature_sha256(obs):
    digest=hashlib.sha256()
    for start in range(0,len(obs['observed_on']),512):
        digest.update(receiver_features(obs,np.arange(start,min(start+512,len(obs['observed_on'])))).astype('<f8').tobytes())
    return digest.hexdigest()

def verify(arm,split,*,on,off,mask,tick_offset,wire,offsets,coords,codes=None,source_ticks=None,expired_records=None,**unused):
    """Reconstruct every receiver row from decoded packets and declared silence.

    Source values audit senders and omissions. Receiver updates use decoded
    values or public silence. Queue knowledge uses a full source-time matrix,
    independently of the producer's circular-buffer implementation.
    """
    req(split in ('train','assessment'),'split'); on,off=np.asarray(on),np.asarray(off); ticks=len(on)
    req(np.array_equal(mask,fixed_mask(ticks,tick_offset)),'fixed K2 eligibility')
    kind='context' if arm in ('CUR','HIST','coarse','NULL') else 'history' if arm=='history_k1' else 'raw'
    wire,offsets,coords=np.asarray(wire,np.uint8),np.asarray(offsets),np.asarray(coords)
    req(coords.shape==(len(offsets)-1,2) and offsets[0]==0 and offsets[-1]==len(wire) and np.all(np.diff(offsets.astype(np.int64))>0),'wire offsets')
    events=[{} for _ in range(ticks)]; tx=np.zeros(ticks,np.uint32)
    for i,(delivery,node) in enumerate(coords):
        delivery,node=int(delivery),int(node); req(0<=delivery<ticks and 0<=node<31 and node not in events[delivery],'delivery coordinate')
        value=decode(bytes(wire[offsets[i]:offsets[i+1]]),kind)
        req(value[0]==node and tick_offset<=value[1]<=tick_offset+delivery,'source coordinate')
        if source_ticks is not None:req(value[1]==source_ticks[i],'source_ticks')
        events[delivery][node]=value; tx[delivery]+=offsets[i+1]-offsets[i]
    obs={'observed_on':np.zeros(on.shape,np.uint16),'observed_off':np.zeros(on.shape,np.uint16),'current_known':np.zeros(on.shape,bool),
         'context_cache':np.full(on.shape,255,np.uint8),'context_source_age':np.full(on.shape,30,np.uint8)}
    h=history(on,off)
    if kind=='context':
        req(codes is not None and np.asarray(codes).shape==on.shape,'independently recomputed codes required')
        sender=np.zeros(31,np.uint8); cache=np.full(31,255,np.uint8); age=np.full(31,30,np.uint8)
        for t in range(ticks):
            age=np.minimum(age+1,30); expected=set()
            for n in np.flatnonzero(mask[t]):
                code=int(codes[t,n]); send=bool(on[t,n] or off[t,n] or code!=sender[n])
                if send:
                    expected.add(int(n)); got=events[t].get(int(n))
                    req(got==(n,tick_offset+t,int(on[t,n]),int(off[t,n]),code),'context source or report rule')
                    obs['observed_on'][t,n],obs['observed_off'][t,n],cache[n]=got[2:]; sender[n]=got[4]
                else:cache[n]=sender[n]
                obs['current_known'][t,n]=True; age[n]=0
            req(set(events[t])==expected,'context extras or omissions'); obs['context_cache'][t]=cache; obs['context_source_age'][t]=age
    elif arm in ('full_current','full_history'):
        obs['current_known'][:]=True
        for t in range(ticks):
            req(set(events[t])==set(np.flatnonzero((on[t]>0)|(off[t]>0))),'full push omissions')
            for n,got in events[t].items():
                req(got==(n,tick_offset+t,int(on[t,n]),int(off[t,n])),'full push values')
                obs['observed_on'][t,n],obs['observed_off'][t,n]=got[2:]
        if arm=='full_history':
            rebuilt=history(obs['observed_on'],obs['observed_off'])
            obs.update({('history_'+k):v for k,v in rebuilt.items() if not k.startswith('current_')})
            obs['history_known_fraction']=np.ones(on.shape,np.float32); obs['history_source_age']=np.zeros(on.shape,np.uint8)
    elif arm=='history_k1':
        for k,dtype in [('age_on',np.uint8),('age_off',np.uint8),('rolling_on',np.uint32),('rolling_off',np.uint32)]:obs['history_'+k]=np.zeros(on.shape,dtype)
        obs['history_known_fraction']=np.zeros(on.shape,np.float32); obs['history_source_age']=np.full(on.shape,30,np.uint8)
        held=np.zeros((31,4),np.uint32); seen=np.zeros(31,bool); last=np.full(31,-100,int)
        for t in range(ticks):
            n=(tick_offset+t)%31; req(set(events[t])=={n},'K1 schedule'); got=events[t][n]
            expected=(n,tick_offset+t,int(on[t,n]),int(off[t,n]))+tuple(int(h[k][t,n]) for k in ('age_on','age_off','rolling_on','rolling_off'))
            req(got==expected,'K1 exact source history'); obs['current_known'][t,n]=True
            obs['observed_on'][t,n],obs['observed_off'][t,n]=got[2:4]; held[n]=got[4:]; seen[n]=True; last[n]=t
            for j,k in enumerate(('age_on','age_off','rolling_on','rolling_off')):obs['history_'+k][t]=held[:,j]
            obs['history_known_fraction'][t]=seen; obs['history_source_age'][t]=np.minimum(30,t-last)
    elif arm in ('fifo','lifo'):
        queues=[[] for _ in range(31)]; known=np.zeros(on.shape,bool)
        received_on=np.zeros(on.shape,np.uint16); received_off=np.zeros(on.shape,np.uint16); expired=[]
        for k,dtype in [('age_on',np.uint8),('age_off',np.uint8),('rolling_on',np.uint32),('rolling_off',np.uint32)]:obs['history_'+k]=np.zeros(on.shape,dtype)
        obs['history_known_fraction']=np.zeros(on.shape,np.float32); obs['history_source_age']=np.zeros(on.shape,np.uint8)
        for t in range(ticks):
            lo=max(0,t-29)
            for n in range(31):
                old=[q for q in queues[n] if q[0]<lo]; expired.extend((s+tick_offset,n,a,b,t) for s,a,b in old)
                queues[n]=[q for q in queues[n] if q[0]>=lo]
                if on[t,n] or off[t,n]:queues[n].append((t,int(on[t,n]),int(off[t,n])))
                req(len(queues[n])<=30,'queue capacity')
            expected=set()
            for n in np.flatnonzero(mask[t]):
                if queues[n]:
                    s,a,b=queues[n].pop(0 if arm=='fifo' else -1); expected.add(int(n)); got=events[t].get(int(n))
                    req(got==(n,s+tick_offset,a,b),'queue source/policy')
                    received_on[s,n],received_off[s,n]=got[2:]; known[s,n]=True
                    if arm=='fifo':known[lo:s,n]=True
                else:known[lo:t+1,n]=True
            req(set(events[t])==expected,'queue omissions or extras')
            obs['current_known'][t]=known[t]; obs['observed_on'][t]=received_on[t]; obs['observed_off'][t]=received_off[t]
            view=known[lo:t+1]; width=t-lo+1; obs['history_known_fraction'][t]=view.sum(0).astype(np.float32)/width
            for suffix,r in [('on',received_on),('off',received_off)]:
                values=r[lo:t+1]; hit=view&(values>0); obs['history_rolling_'+suffix][t]=values.sum(0,dtype=np.uint32)
                obs['history_age_'+suffix][t]=np.where(hit.any(0),np.argmax(hit[::-1],axis=0),30)
        expired=np.asarray(expired,np.int64).reshape(-1,5)
        if expired_records is not None:req(np.array_equal(expired,expired_records),'all queue expiry records')
        obs['expired_records']=expired
    else:raise ValueError('unsupported arm')
    return {'observation':obs,'feature_sha256':feature_sha256(obs),'reports':len(coords),'tx_bytes_per_tick':tx}
