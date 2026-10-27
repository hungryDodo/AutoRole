"""Canonical little-endian CASAS state packets and causal 30-tick summaries."""
from __future__ import annotations
import numpy as np

NODES=31; WINDOW=30
def _int(x,name,lo,hi):
 if isinstance(x,(bool,np.bool_)) or not isinstance(x,(int,np.integer)) or x<lo or x>hi:raise ValueError(name)
 return int(x)
def _pack(value,bits):return int(value).to_bytes((bits+7)//8,'little')
def _word(blob,bits):
 if not isinstance(blob,(bytes,bytearray)) or len(blob)!=(bits+7)//8:raise ValueError('packet length')
 v=int.from_bytes(blob,'little');
 if v>>bits:raise ValueError('nonzero padding')
 return v
def _header(node,tick,escape):
 return _int(node,'node',0,30)|(_int(tick,'tick',0,2**32-1)<<5)|(int(escape)<<37)
def _head(v):
 node=v&31;tick=(v>>5)&((1<<32)-1);escape=(v>>37)&1
 if node==31:raise ValueError('reserved node')
 return node,tick,bool(escape)
def encode_raw(node,tick,on,off):
 on=_int(on,'on',0,65535);off=_int(off,'off',0,65535);escape=on>=32 or off>=32
 v=_header(node,tick,escape)|(on<<38)|(off<<(54 if escape else 43));return _pack(v,70 if escape else 48)
def decode_raw(blob):
 if not isinstance(blob,(bytes,bytearray)):raise ValueError('packet bytes')
 v=_word(blob,70 if len(blob)==9 else 48);node,tick,escape=_head(v);req=9 if escape else 6
 if len(blob)!=req:raise ValueError('escape length')
 on=(v>>38)&(65535 if escape else 31);off=(v>>(54 if escape else 43))&(65535 if escape else 31)
 if escape and on<32 and off<32:raise ValueError('noncanonical escape')
 return node,tick,on,off
def encode_hard(node,tick,value):
 value=_int(value,'hard class',0,10);return _pack(_header(node,tick,False)|(value<<38),42)
def decode_hard(blob):
 v=_word(blob,42);node,tick,escape=_head(v)
 if escape:raise ValueError('hard escape')
 value=(v>>38)&15
 if value>10:raise ValueError('hard class')
 return node,tick,value
def encode_scores(node,tick,scores):
 if not isinstance(scores,(tuple,list,np.ndarray)) or len(scores)!=11:raise ValueError('scores')
 v=_header(node,tick,False)
 for i,x in enumerate(scores):v|=(_int(x,'score',-128,127)&255)<<(38+8*i)
 return _pack(v,126)
def decode_scores(blob):
 v=_word(blob,126);node,tick,escape=_head(v)
 if escape:raise ValueError('scores escape')
 out=[]
 for i in range(11):
  x=(v>>(38+8*i))&255;out.append(x-256 if x>=128 else x)
 return node,tick,tuple(out)
def _history_values(on,off,ageon,ageoff,sumon,sumoff):
 vals=[_int(on,'on',0,65535),_int(off,'off',0,65535),_int(ageon,'age on',0,30),_int(ageoff,'age off',0,30),_int(sumon,'sum on',0,30*65535),_int(sumoff,'sum off',0,30*65535)]
 if vals[4]<vals[0] or vals[5]<vals[1]:raise ValueError('rolling count')
 if (vals[0]>0)!=(vals[2]==0) or (vals[1]>0)!=(vals[3]==0):raise ValueError('current age coherence')
 if (vals[4]==0)!=(vals[2]==30) or (vals[5]==0)!=(vals[3]==30):raise ValueError('rolling age coherence')
 return vals
def encode_history(node,tick,on,off,ageon,ageoff,sumon,sumoff):
 on,off,ao,af,so,sf=_history_values(on,off,ageon,ageoff,sumon,sumoff);escape=on>=32 or off>=32 or so>=1024 or sf>=1024
 if escape:v=_header(node,tick,True)|(on<<38)|(off<<54)|(ao<<70)|(af<<75)|(so<<80)|(sf<<101);return _pack(v,122)
 v=_header(node,tick,False)|(on<<38)|(off<<43)|(ao<<48)|(af<<53)|(so<<58)|(sf<<68);return _pack(v,78)
def decode_history(blob):
 if not isinstance(blob,(bytes,bytearray)):raise ValueError('packet bytes')
 v=_word(blob,122 if len(blob)==16 else 78);node,tick,escape=_head(v)
 if escape:
  if len(blob)!=16:raise ValueError('escape length')
  on=(v>>38)&65535;off=(v>>54)&65535;ao=(v>>70)&31;af=(v>>75)&31;so=(v>>80)&((1<<21)-1);sf=(v>>101)&((1<<21)-1)
 else:
  if len(blob)!=10:raise ValueError('normal length')
  on=(v>>38)&31;off=(v>>43)&31;ao=(v>>48)&31;af=(v>>53)&31;so=(v>>58)&1023;sf=(v>>68)&1023
 _history_values(on,off,ao,af,so,sf)
 if escape and on<32 and off<32 and so<1024 and sf<1024:raise ValueError('noncanonical escape')
 return node,tick,on,off,ao,af,so,sf
def build_history(on,off):
 def valid(x):
  x=np.asarray(x);
  if x.ndim!=2 or x.shape[1]!=NODES or x.dtype.kind not in 'iu' or np.any(x<0) or np.any(x>65535):raise ValueError('counts must be [T,31] integers 0..65535')
  return x.astype(np.uint16,copy=True)
 on,off=valid(on),valid(off)
 if on.shape!=off.shape or len(on)==0:raise ValueError('matching nonempty count arrays')
 t=len(on)
 def rolling(x):
  c=np.cumsum(x,dtype=np.uint64,axis=0);return (c-np.vstack((np.zeros((WINDOW, NODES),np.uint64),c[:-WINDOW]))[:t]).astype(np.uint32)
 def ages(x):
  out=np.full((t,NODES),WINDOW,np.uint8);last=np.full(NODES,-WINDOW,dtype=np.int64)
  for i in range(t):
   hit=x[i]>0;last[hit]=i;out[i]=np.minimum(i-last,WINDOW)
  return out
 return {'current_on':on,'current_off':off,'age_on':ages(on),'age_off':ages(off),'rolling_on':rolling(on),'rolling_off':rolling(off)}

__all__=['encode_raw','decode_raw','encode_history','decode_history','encode_hard','decode_hard','encode_scores','decode_scores','build_history']
