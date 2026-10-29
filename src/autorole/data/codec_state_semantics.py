"""Exhaustive IID six-epoch semantics instrument for lossy shared code state."""
from __future__ import annotations
import ctypes,hashlib,itertools,math
from collections import Counter,defaultdict
from dataclasses import dataclass
T,H,NONE=6,2,7
def _i(v,n,a,b):
 if isinstance(v,bool) or not isinstance(v,int) or not a<=v<=b:raise ValueError(n)
 return v
def pack_grant(epoch):
 epoch=_i(epoch,'epoch',1,5)
 if not epoch%2:raise ValueError('grant must authorize odd tick')
 return 0x80|epoch
def unpack_grant(byte):
 byte=_i(byte,'grant byte',0,255)
 if byte&0x80==0 or byte&0x78 or (byte&0x7f) not in(1,3,5):raise ValueError('canonical grant')
 return _i(byte&0x7f,'grant epoch',1,5)
def observation_codebook(book):
 book=_i(book,'base book',0,7);return book|(book<<3),10
def delta_codebook(book):
 book=_i(book,'delta book',0,7);return book|((book^7)<<3),6
def ordinary_codebook(book):return _i(book,'ordinary book',0,63),10
def generic_codebook(book):
 book=_i(book,'generic book',0,1023);return book&63,book>>6
def _word(F,r,x):return(F>>(r*3+x-1))&1
def _next(U,r,w):return(U>>(r*2+w))&1
def _age(r,a):
 a=min(3,a+1);return(0,a)if a==3 else(r,a)
@dataclass(frozen=True)
class Record:
 tick:int;control:int|None;data:int|None;queried:bool;sender_ref:int;sender_age:int;receiver_ref:int;receiver_age:int;receiver_token:int;raw_ring:int;pending:int
@dataclass(frozen=True)
class Trace:
 bits:tuple[int,...];grant_mask:int;records:tuple[Record,...];wire:dict
def _bits(bits):
 bits=tuple(bits)
 if len(bits)!=T or any(type(x)is not int or x not in(0,1)for x in bits):raise ValueError('six binary bits')
 return bits
def _receive(r,a,t,tick,control,data,U):
 r,a=_age(r,a)
 if control is not None:
  t=unpack_grant(control)
  if t!=tick+1:raise ValueError('strict next-tick grant receipt')
 q=t==tick
 if q:
  t=NONE
  if data is None:r,a=0,0
  else:
   if data not in(0x40,0x41):raise ValueError('canonical data')
   r,a=_next(U,r,data&1),0
 elif data is not None:raise ValueError('data without token')
 return r,a,t,q
def trace(bits,grant_mask,F,U):
 """Wire-only receiver rebuild; private ``bits`` are offline evaluator input."""
 bits=_bits(bits);grant_mask=_i(grant_mask,'grant mask',0,7);F=_i(F,'F',0,63);U=_i(U,'U',0,15)
 sr=rr=raw_ring=pending=0;sa=ra=3;st=rt=NONE;rows=[];wire=Counter()
 for tick in range(T):
  sr,sa=_age(sr,sa);control=data=None
  wire['expired_pending_records']+=(pending>>1)&1
  raw_ring=((raw_ring<<1)|bits[tick])&3;pending=((pending<<1)|bits[tick])&3
  if tick%2==0 and(grant_mask>>(tick//2))&1:control=pack_grant(tick+1);st=tick+1;wire['control_bytes']+=1
  q=st==tick
  if q:
   st=NONE;x=raw_ring
   if pending!=raw_ring:raise AssertionError('disjoint report windows')
   if x==0:sr,sa=0,0;wire['silence_responses']+=1
   else:
    wire['reference_reset_transmissions']+=int(sa==3)
    w=_word(F,sr,x);data=0x40|w;sr,sa=_next(U,sr,w),0;wire['data_bytes']+=1
   pending=0
   wire['responses']+=1
  rr,ra,rt,parsed=_receive(rr,ra,rt,tick,control,data,U)
  if parsed!=q or(sr,sa)!=(rr,ra):raise AssertionError('wire cache parity')
  wire['cache_state_updates']+=int(q);wire['expired_cache_epochs']+=int(ra==3)
  rows.append(Record(tick,control,data,q,sr,sa,rr,ra,rt,raw_ring,pending))
 wire.update(ticks=T,grant_packets=wire['control_bytes']);return Trace(bits,grant_mask,tuple(rows),dict(wire))
def observable_key(value,tick):return tick,tuple((r.control,r.data,r.queried)for r in value.records[:tick+1])
def compatible_windows(traces):
 out=defaultdict(set)
 for v in traces:
  for t in(1,3,5):out[observable_key(v,t)].add(2*v.bits[t-1]+v.bits[t])
 return dict(out)
def raw_known_mask(windows):
 values=tuple(windows);return sum(1<<b for b in range(H)if len({(x>>(H-1-b))&1 for x in values})==1)
def _all(F,U):return[trace(bits,m,F,U)for bits in itertools.product((0,1),repeat=T)for m in range(8)]
def semantic_sweep():
 rows=[];collision=None;witness=None
 for family,maker in(('base',observation_codebook),('delta',delta_codebook)):
  for book in range(8):
   F,U=maker(book);values=_all(F,U)
   if values!=_all(*generic_codebook(F|(U<<6))):raise AssertionError('compiled generic mismatch')
   groups=compatible_windows(values)
   if collision is None:
    for v in values:
     for tick in (1,3,5):
      key=observable_key(v,tick);windows=groups[key]
      if v.records[tick].queried and v.records[tick].data is not None and len(windows)>1:
       collision={'family':family,'book':book,'observable_key':key,'compatible_raw_windows':sorted(windows),'exact_raw':False};break
     if collision is not None:break
   states=defaultdict(set)
   for v in values:
    r=v.records[5]
    if not r.queried and r.receiver_token==NONE:states[(2*v.bits[4]+v.bits[5],raw_known_mask(groups[observable_key(v,5)]))].add((r.receiver_ref,r.receiver_age,v.grant_mask))
   if witness is None:
    for key,state in states.items():
     if len({x[:2]for x in state})>1:witness={'same_current_ownH2':key[0],'same_raw_known_mask':key[1],'expired_token':True,'different_cache_states':sorted(state),'matched_information':False,'reason':'different grant transcript'};break
   digest=hashlib.sha256()
   for value in values:
    for r in value.records:digest.update(bytes((r.tick,255 if r.control is None else r.control,255 if r.data is None else r.data,int(r.queried),r.sender_ref,r.sender_age,r.receiver_ref,r.receiver_age,r.receiver_token,r.raw_ring,r.pending)))
   rows.append({'family':family,'book':book,'traces':512,'sender_receiver_cache_parity':True,'compiled_generic_trace_equal':True,'observable_keys':len(groups),'trace_sha256':digest.hexdigest()})
 if collision is None:raise AssertionError('lossy collision absent')
 return {'trace_record_shape':['tick','control','data','queried','sender_ref','sender_age','receiver_ref','receiver_age','receiver_token','raw_ring','pending'],'observable_key_shape':'(tick, tuple((control,data,queried) through tick))','codec_rows':rows,'lossy_collision_witness':collision,'raw_knownmask_insufficiency_found':witness is not None,'raw_knownmask_insufficiency_witness':witness}
def _metrics(F,U):
 groups=defaultdict(Counter);wire=Counter()
 for v in _all(F,U):
  wire.update(v.wire)
  for t in(1,3,5):groups[observable_key(v,t)][2*v.bits[t-1]+v.bits[t]]+=1
 correct=nll=0.
 for counts in groups.values():
  total=sum(counts.values());correct+=max(counts.values());nll+=sum(-n*math.log(n/total)for n in counts.values())
 return {'correct_numerator':int(correct),'scored_windows':1536,'NLL_nats_per_window':nll/1536,'control_bytes':int(wire['control_bytes']),'data_bytes':int(wire['data_bytes']),'reference_reset_transmissions':int(wire['reference_reset_transmissions']),'wire_state_counts':dict(wire)}
def codebook_sweep(start=0,stop=1104):
 start=_i(start,'start',0,1104);stop=_i(stop,'stop',start,1104);rows=[];index=0
 for family,count,maker in(('base',8,observation_codebook),('ordinary',64,ordinary_codebook),('delta',8,delta_codebook),('generic',1024,generic_codebook)):
  for book in range(count):
   if start<=index<stop:
    F,U=maker(book);rows.append({'family':family,'book':book,'F':F,'U':U,**_metrics(F,U)})
   index+=1
 return rows
class _HostState(ctypes.Structure):_fields_=[('raw_ring',ctypes.c_uint8),('pending',ctypes.c_uint8),('ref',ctypes.c_uint8),('age',ctypes.c_uint8),('token',ctypes.c_uint8),('clock',ctypes.c_uint8)]
def layout_descriptor():return {'logical_bits':13,'logical_bytes_rounded':2,'host_abi_bytes':ctypes.sizeof(_HostState),'fields':[n for n,_ in _HostState._fields_],'scope':'finite ABI instrument only; not Python residency or MCU RAM','not_in_153B_claim':'code cache, ref/age, and inference scratch are separate from prior 153B accounting','raw_knownness':'cache validity is not raw-record knownness'}
__all__=['Record','Trace','pack_grant','unpack_grant','observation_codebook','delta_codebook','ordinary_codebook','generic_codebook','trace','observable_key','compatible_windows','raw_known_mask','semantic_sweep','codebook_sweep','layout_descriptor']
