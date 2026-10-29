#!/usr/bin/env python3
"""Independent NumPy unpackbits/direct-DFT replay of the frozen Widar frontend."""
from __future__ import annotations
import argparse,hashlib,json,zlib
from pathlib import Path
import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[2];CONFIG=ROOT/'configs/tasks/widar_causal_frontend_v1.yaml'
HDR=('timestamp_low','bfee_count','Nrx','Ntx','rssi_a','rssi_b','rssi_c','noise','agc','antenna_sel','csi_length','rate_n_flags')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bind(p,purpose):p=Path(p);return {'path':str(p),'size_bytes':p.stat().st_size,'sha256':sha(p),'purpose':purpose}
def u(raw,o,n,signed=False):return int.from_bytes(raw[o:o+n],'little',signed=signed)
def req(x,m):
 if not x:raise ValueError(m)
def meta(value,rx):
 """Locate the catalog's explicitly selected receiver descriptor."""
 if isinstance(value,dict):
  if rx in value and isinstance(value[rx],dict):return value[rx]
  for v in value.values():
   found=meta(v,rx)
   if found:return found
 if isinstance(value,list):
  for v in value:
   found=meta(v,rx)
   if found:return found
 return None
def inflate(blob,info,*,max_bytes=524288):
 req(type(max_bytes) is int and 0<max_bytes<=1048576,'explicit member cap')
 dec=zlib.decompressobj(-zlib.MAX_WBITS);out=dec.decompress(blob,max_bytes)
 req(dec.eof and not dec.unconsumed_tail and not dec.unused_data and len(out)<=max_bytes,'exact DEFLATE EOF')
 expected_size=info.get('uncompressed_size',info.get('size'));expected_crc=info.get('crc32',info.get('crc'))
 req(expected_size==len(out) and int(expected_crc)==zlib.crc32(out)&0xffffffff,'catalog size/CRC');return out
def decode(raw):
 rows=[];pos=0;last_ts=None;elapsed=0
 while pos<len(raw):
  req(len(rows)<10000,'record cap')
  req(pos+3<=len(raw),'trailing partial frame');length=int.from_bytes(raw[pos:pos+2],'big');end=pos+2+length
  req(1<=length<=4096 and end<=len(raw) and raw[pos+2]==187,'complete code187 framing');body=raw[pos+3:end];req(len(body)>=20,'metadata')
  h=[u(body,0,4),u(body,4,2),body[8],body[9],body[10],body[11],body[12],u(body,13,1,True),body[14],body[15],u(body,16,2),u(body,18,2)]
  nrx,ntx,csi=h[2],h[3],h[10];req((nrx,ntx)==(3,1),'strict Nrx3 Ntx1');expected=(30*(nrx*ntx*16+3)+7)//8;req(csi==expected and len(body)==20+csi,'CSI length')
  payload=np.frombuffer(body[20:],dtype=np.uint8);bits=np.unpackbits(payload,bitorder='little');used=30*(3+16*nrx*ntx);req(0<=len(bits)-used<8,'payload tail')
  fields=bits[:used].reshape(30,3+16*nrx*ntx)[:,3:].reshape(30,nrx,16);weights=(1<<np.arange(8,dtype=np.int16));real=(fields[:,:,:8]*weights).sum(2);imag=(fields[:,:,8:]*weights).sum(2);real=np.where(real>=128,real-256,real).astype(np.int8);imag=np.where(imag>=128,imag-256,imag).astype(np.int8)
  perm=((h[9]>>np.arange(nrx)*2)&3)+1;req(np.array_equal(np.sort(perm),np.arange(1,nrx+1)),'antenna bijection');packet=np.empty((nrx,30,2),np.int8)
  for old,dest in enumerate(perm-1):packet[dest,:,0]=real[:,old];packet[dest,:,1]=imag[:,old]
  if last_ts is not None:
   delta=(h[0]-last_ts)&0xffffffff;req(delta<=1000000,'local timestamp delta')
   elapsed+=delta
  rows.append((h,elapsed,packet));last_ts=h[0];pos=end
 req(0<len(rows)<=10000,'record cap');headers=np.asarray([r[0] for r in rows],np.int64);canonical=np.asarray([r[2] for r in rows],np.int8);times=np.asarray([r[1] for r in rows],np.int64)
 return canonical,headers,times
def rne(x):return np.rint(x).astype(np.int64)
def rne_div(total,count):
 if not count:return 0
 q,r=divmod(int(total),int(count));return q+int(2*r>count or (2*r==count and q%2))
def frontend(canonical,headers,times):
 ends=np.arange(1,times[-1]//100000+1,dtype=np.int64)*100000;cheap=[];heavy=[];powers=[];grids=[];valids=[];work={'heavy_jobs':0,'heavy_packet_decode_calls':0,'seed_duplicate_decode_calls':0,'direct_DFT60x128_calls':0};prev=np.r_[headers[0,1],headers[:-1,1]];d=(headers[:,1]-prev)&0xffff;missing=np.where((d>=1)&(d<=32767),d-1,0);disc=((d==0)|(d>32767));disc[0]=False
 re=canonical[...,0].astype(np.int64);im=canonical[...,1].astype(np.int64);energy=np.sum(re*re+im*im,axis=(1,2));H=re.astype(np.float64)+1j*im.astype(np.float64);z=np.zeros((len(H),60),np.complex128);ok=energy>0;z[ok]=(H[ok,1:,:]*np.conj(H[ok,:1,:])/energy[ok,None,None]).reshape(ok.sum(),60);seen_seeds=set()
 taper=.5*(1-np.cos(2*np.pi*np.arange(100)/99));bins=np.arange(-7,8);basis=np.exp(-2j*np.pi*np.outer(bins,np.arange(100))/128)
 for end in ends:
  current=(times>end-100000)&(times<=end);idx=np.flatnonzero(current);r=headers[idx];nonzero=r[:,4:7]!=0;means=np.array([rne_div(r[nonzero[:,j],4+j].sum(),nonzero[:,j].sum()) for j in range(3)]);ranges=np.array([r[nonzero[:,j],4+j].max()-r[nonzero[:,j],4+j].min() if nonzero[:,j].any() else 0 for j in range(3)])
  cheap.append(np.r_[len(idx),missing[idx].sum(),disc[idx].sum(),nonzero.sum(0),means,ranges,rne_div(r[:,8].sum(),len(r))])
  seed=np.searchsorted(times,end-100000,side='right')-1;req(seed>=0 and len(idx)+1<=512,'heavy job roster');work['heavy_jobs']+=1;work['heavy_packet_decode_calls']+=len(idx)+1;work['seed_duplicate_decode_calls']+=int(seed in seen_seeds);seen_seeds.update([int(seed),*idx.tolist()]);work['direct_DFT60x128_calls']+=60
  grid=end-99000+1000*np.arange(100);hold=np.searchsorted(times,grid,side='right')-1;good=(hold>=0);safe=np.maximum(hold,0);good&=(grid-times[safe]<=5000)&ok[safe];grids.append(np.where(good,hold,-1));valids.append(good.astype(np.uint8));series=np.zeros((100,60),np.complex128)
  if good.any():
   xvalid=z[safe[good]];diff=xvalid-xvalid[0];centered=diff-diff.mean(0);centered[:,np.all(diff==0,axis=0)]=0;series[good]=centered
  series[~good]=0;spec=basis@(series*taper[:,None]);power=np.sum(spec.real*spec.real+spec.imag*spec.imag,axis=1);powers.append(power);total=power.sum();quant=np.zeros(15,np.int8) if total==0 else np.rint(127*power/total).astype(np.int8);heavy.append(np.r_[quant,np.int8(rne_div(127*good.sum(),100))])
 return ends,np.asarray(cheap,np.int32),np.asarray(heavy,np.int8),np.asarray(powers,np.float64),np.asarray(grids,np.int32),np.asarray(valids,np.uint8),work
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--base',type=Path,required=True);ap.add_argument('--output',type=Path);a=ap.parse_args();base=a.base;out=a.output or base/'replay';req(not out.exists(),'append-only replay');cfg=yaml.safe_load(CONFIG.read_text());req(cfg['schema']=='autorole.widar-causal-frontend.v1','config');catalog_path=ROOT/cfg['inputs']['catalog'];catalog=json.loads(catalog_path.read_text());out.mkdir();bindings=[bind(CONFIG,'frozen frontend config'),bind(catalog_path,'selected member catalog')];flags={};diffs={};counts={}
 for rx in ('r1','r2'):
  path=ROOT/cfg['inputs'][rx];req(sha(path)==cfg['inputs'][rx+'_sha256'],'compressed SHA');info=meta(catalog,rx);req(info is not None,'catalog receiver');canonical,headers,times=decode(inflate(path.read_bytes(),info));arrays=frontend(canonical,headers,times);expected=np.load(base/'primary'/rx/'arrays.npz',allow_pickle=False);own={'canonical_i8':canonical,'elapsed_us':times,'headers':headers,'window_ends_us':arrays[0],'cheap_i32':arrays[1],'heavy_i8':arrays[2],'power15':arrays[3],'grid_indices':arrays[4],'grid_valid':arrays[5]};maxdiff=0.
  array_flags={}
  for key,value in own.items():
   req(key in expected.files,'primary array '+key)
   req(value.shape==expected[key].shape,'array shape '+key)
   if key=='power15':maxdiff=max(maxdiff,float(np.max(np.abs(value-expected[key]))) if value.size else 0.);req(maxdiff<=1e-10,'float power mismatch')
   else:req(value.dtype==expected[key].dtype and np.array_equal(value,expected[key]),'integer array '+key)
   array_flags[key]=True
  bindings.extend((bind(path,'full opaque compressed member'),bind(base/'primary'/rx/'arrays.npz','primary frozen frontend arrays')));flags[rx]=array_flags;diffs[rx]=maxdiff;counts[rx]={'records':len(headers),'windows':len(arrays[0]),'counters':arrays[6]}
 report={'schema':'autorole.widar-causal-frontend-replay.v1','complete':True,'config_sha256':sha(CONFIG),'input_bindings':bindings,'all_array_flags':flags,'max_float_power_absdiff':diffs,'counts':counts,'clock_scope':'per-receiver local modulo timestamp only; no shared epoch, sync, availability, or deadline claim','limitations':'no model/performance claim; extra CPU/storage/latency components remain unimplemented'};(out/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'complete':True,'receivers':list(flags)}))
if __name__=='__main__':main()
