"""Independent literal replay of delivered cheap/full inference frames."""
from __future__ import annotations
import hashlib
import struct
import numpy as np

REQUEST=struct.Struct('<BBBHHB'); TOKEN=struct.Struct('<BBBBIH'); OUTPUT=struct.Struct('<BBBHHB')

def need(ok,msg):
 if not ok: raise ValueError(msg)
def integer(value,low,high):
 need(not isinstance(value,bool) and isinstance(value,int) and low<=value<=high,'integer field out of bounds'); return value
def neighbors(node,n): return sorted({(node-1)%n,(node+1)%n})
def route(src,n):
 out=[src]; current=src
 while current:
  options=neighbors(current,n); current=min(options,key=lambda x:(min(x,n-x),x)); out.append(current)
 return out
def _control(case):
 n,k,T,delay,copies=(case[x] for x in ('nodes','tokens','ticks','delay','copies'))
 lag=case.get('duplicate_lag',0); integer(n,3,255); integer(k,1,n); integer(T,4,65532); need(T%4==0,'complete slow blocks'); integer(delay,0,1); integer(copies,1,2); integer(lag,0,T)
 owner=list(range(k)); epoch=[0]*k; seen=[[-1]*k for _ in range(n)]
 for tid in range(k): seen[tid][tid]=0
 inbox={}; queue=[]; requests=bytearray(); tokens=bytearray(); trace=[]; request_seen=token_seen=ignored_request=ignored_token=0
 events={}
 for item in case['transfers']:
  t,tid,src,dst=item; integer(t,4,T-1); integer(tid,0,k-1); integer(src,0,n-1); integer(dst,0,n-1); need(t%4==0 and dst in neighbors(src,n),'illegal transfer')
  events.setdefault(t,[]).append((tid,src,dst))
 def accept(blob):
  nonlocal request_seen,token_seen,ignored_request,ignored_token
  kind=blob[0]
  if kind==1:
   _,src,dst,cue,seq,code=REQUEST.unpack(blob); request_seen+=1; old=inbox.get((dst,src))
   if old is not None and seq<=old[1]: ignored_request+=1
   else: inbox[dst,src]=(cue,seq,code)
  elif kind==2:
   _,src,dst,tid,ver,sent=TOKEN.unpack(blob); token_seen+=1
   if ver<=seen[dst][tid]: ignored_token+=1; return
   need(owner[tid] is None and ver==epoch[tid],'token minted or stale fork'); seen[dst][tid]=ver; owner[tid]=dst
  else: raise ValueError('control kind')
 for t in range(T):
  due=[x for x in queue if x[0]==t]; queue[:]=[x for x in queue if x[0]!=t]
  for _,blob in due: accept(blob)
  if t:
   for src in range(n):
    for dst in neighbors(src,n):
     blob=REQUEST.pack(1,src,dst,t-1,t,(t-1+src)%4)
     for copy in range(copies): requests.extend(blob); queue.append((t+1+copy*lag,blob))
  for tid,src,dst in events.get(t,[]):
   need(owner[tid]==src,'transfer source does not own token'); epoch[tid]+=1; blob=TOKEN.pack(2,src,dst,tid,epoch[tid],t); owner[tid]=None
   for copy in range(copies):
    tokens.extend(blob); arrival=t+delay+copy*lag
    if arrival==t: accept(blob)
    else: queue.append((arrival,blob))
  active=sorted({x for x in owner if x is not None}); inflight=[tid for tid,x in enumerate(owner) if x is None]
  for tid in inflight: need(any(b[0]==2 and TOKEN.unpack(b)[3:5]==(tid,epoch[tid]) for _,b in queue),'lost token')
  trace.append(dict(tick=t,owners=owner.copy(),epochs=epoch.copy(),permitted_nodes=active,inflight_tokens=inflight,request_cache=[[dst,src,*v] for (dst,src),v in sorted(inbox.items())]))
 request_stream=bytes(requests); token_stream=bytes(tokens)
 costs=dict(request_TX_bytes=len(request_stream),token_TX_bytes=len(token_stream),reserved_RX_bytes=len(request_stream)+len(token_stream),within_horizon_request_RX_bytes=request_seen*8,within_horizon_token_RX_bytes=token_seen*10,ignored_duplicate_requests=ignored_request,ignored_duplicate_tokens=ignored_token,pending_bytes=sum(len(b) for _,b in queue),always_paid_cheapcue_node_windows=n*T,permitted_frontend_node_windows=sum(len(x['permitted_nodes']) for x in trace),inflight_token_windows=sum(len(x['inflight_tokens']) for x in trace),scope='logical permissions and application bytes, not actual perception, acquisition energy, MACs or radio')
 return dict(trace=trace,request_stream=request_stream,token_stream=token_stream,request_sha256=hashlib.sha256(request_stream).hexdigest(),token_sha256=hashlib.sha256(token_stream).hexdigest(),pending=[[t,b.hex()] for t,b in queue],costs=costs)
def expected(case,cheap_q,full_q):
 """Construct controls, deliveries and sink readouts without the primary kernel."""
 controls=_control(case); n=case['nodes']; T=case['ticks']; copies=case['copies']; lag=case.get('duplicate_lag',0)
 cheap=np.asarray(cheap_q); need(cheap.dtype==np.uint8 and cheap.shape==(T,n),'cheap uint8 fixture shape'); need(getattr(full_q,'dtype',None)==np.uint8 and getattr(full_q,'shape',None)==(T,n),'full uint8 fixture shape')
 frames=[]; hops=[]
 for c in range(T):
  permitted=set(controls['trace'][c]['permitted_nodes'])
  for src in range(n):
   kinds=[(3,cheap[c,src])]+([(4,full_q[c,src])] if src in permitted else [])
   for kind,q in kinds:
     need(not isinstance(q,(bool,np.bool_)) and isinstance(q,np.integer) and 0<=int(q)<=255,'output q')
     q=int(q)
     path=route(src,n); local=(src==0)
     for copy in range(1 if local else copies):
      ident=len(frames); issued=c+1; send=issued+copy*lag; wire=OUTPUT.pack(kind,src,0,c,c+1,q)
      frame=dict(id=ident,kind=kind,sender=src,source_window=c,sequence=c+1,q=q,issued_tick=issued,send_tick=send,route=path,copy=copy,wire_hex=wire.hex())
      frames.append(frame)
      for h,(sender,receiver) in enumerate(zip(path,path[1:])):
       st=send+h; hops.append(dict(frame_id=ident,hop_index=h,sender=sender,receiver=receiver,send_tick=st,arrival_tick=st+1,wire_hex=wire.hex()))
 arrivals=[]
 for f in frames: arrivals.append(dict(frame_id=f['id'],arrival_tick=f['issued_tick'] if len(f['route'])==1 else f['send_tick']+len(f['route'])-1))
 arrivals.sort(key=lambda x:(x['arrival_tick'],x['frame_id']))
 cache=[None]*n; boundaries=[]; readouts=[]; accepted={}
 def deliver(item):
  f=frames[item['frame_id']]; old=cache[f['sender']]; version=[f['source_window'],f['kind'],f['sequence'],f['q']]
  if old is not None and old[:3]==version[:3]:
   need(old[3]==version[3],'conflicting payload same version'); return False
  if old is not None and (version[0],version[1],version[2])<(old[0],old[1],old[2]): return False
  cache[f['sender']]=version; return True
 pos=0
 for b in range(T+1):
  while pos<len(arrivals) and arrivals[pos]['arrival_tick']<=b: accepted[arrivals[pos]['frame_id']]=deliver(arrivals[pos]); pos+=1
  snap=[None if x is None else x.copy() for x in cache]; numerator=sum(255 if x is None else 2*x[3] for x in cache); boundaries.append(dict(boundary=b,cache=snap,probability_numerator=numerator,probability_denominator=510*n))
  if b: readouts.append(dict(boundary=b,probability_numerator=numerator,probability_denominator=510*n))
 drain=[]
 while pos<len(arrivals):
  item=arrivals[pos]; ok=deliver(item); accepted[item['frame_id']]=ok; drain.append(dict(frame_id=item['frame_id'],arrival_tick=item['arrival_tick'],accepted=ok)); pos+=1
 pending_frames=[a['frame_id'] for a in arrivals if a['arrival_tick']>T]
 pending_hops=[dict(frame_id=h['frame_id'],hop_index=h['hop_index']) for h in hops if h['arrival_tick']>T]
 reserved=8*len(hops); tx_deadline=8*sum(h['send_tick']<=T for h in hops); rx_deadline=8*sum(h['arrival_tick']<=T for h in hops)
 costs={'control_reserved_TX_bytes':len(controls['request_stream'])+len(controls['token_stream']),'control_reserved_RX_bytes':len(controls['request_stream'])+len(controls['token_stream']),'output_reserved_TX_bytes':reserved,'output_reserved_RX_bytes':reserved,'output_TX_by_deadline_bytes':tx_deadline,'output_RX_by_deadline_bytes':rx_deadline,'output_pending_TX_bytes':reserved-tx_deadline,'output_pending_RX_bytes':reserved-rx_deadline,'reserved_TX_bytes':len(controls['request_stream'])+len(controls['token_stream'])+reserved,'reserved_RX_bytes':len(controls['request_stream'])+len(controls['token_stream'])+reserved,'cheap_node_windows':n*T,'full_node_windows':sum(len(x['permitted_nodes']) for x in controls['trace']),'output_local_frames':sum(len(f['route'])==1 for f in frames),'output_wire_frames':sum(len(f['route'])>1 for f in frames),'output_reserved_hops':len(hops),'scope':'reference application bytes only; not compute operations, energy, or physical radio cycles'}
 actual_arrivals=[dict(**a,accepted=accepted[a['frame_id']]) for a in arrivals if a['arrival_tick']<=T]
 return dict(controls=controls,frames=frames,hops=hops,arrivals=actual_arrivals,boundaries=boundaries,readouts=readouts,costs=costs,pending_frames=pending_frames,pending_hops=pending_hops,drain_arrivals=drain,final_drain_cache=[None if x is None else x.copy() for x in cache])
