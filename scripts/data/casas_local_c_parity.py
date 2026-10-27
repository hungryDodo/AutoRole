"""Host-C parity helper for the fixed integer CASAS local node pipeline."""
from __future__ import annotations
import gzip,hashlib,subprocess
from pathlib import Path
import numpy as np
from autorole.models.int8_linear import accumulate,write_c_header
from autorole.data.casas_context import compile_luts,write_frontend_header,lut_inputs,encode_context

ROOT=Path(__file__).resolve().parents[2]
def _sha(x):return hashlib.sha256(x).hexdigest()
def _gzip(path,data):
 with gzip.GzipFile(filename='',mode='wb',fileobj=path.open('xb'),mtime=0,compresslevel=6) as f:f.write(data)
def _roster(mask,tick_offset):
 mask=np.asarray(mask,bool);expect=np.zeros_like(mask)
 for t in range(len(mask)):
  a=(2*((tick_offset+t)%31))%31;b=(a+1)%31;expect[t,sorted((a,b))]=True
 if not np.array_equal(mask,expect):raise ValueError('fixed global cyclic K2 roster required')
 return expect
def _records(blob,n):
 pos=0;out=[]
 while pos<len(blob):
  if pos+62>len(blob):raise ValueError('truncated C record')
  node=blob[pos];tick=int.from_bytes(blob[pos+1:pos+5],'little');ao=blob[pos+5];af=blob[pos+6];so=int.from_bytes(blob[pos+7:pos+11],'little');sf=int.from_bytes(blob[pos+11:pos+15],'little');acc=np.frombuffer(blob[pos+15:pos+59],dtype='<i4').copy();code=blob[pos+59];sparse=blob[pos+60];ln=blob[pos+61];end=pos+62+ln
  if ln not in (6,10) or end>len(blob):raise ValueError('C packet length')
  out.append((node,tick,ao,af,so,sf,acc,code,sparse,bytes(blob[pos+62:end])));pos=end
 if len(out)!=n:raise ValueError('C output record count')
 return out
def verify(model,qhead,on,off,history,mask,tick_offset,use_history,outdir):
 """Compile/run C and require exact Python integer/LUT/context parity."""
 outdir=Path(outdir);on=np.asarray(on);off=np.asarray(off);mask=_roster(mask,tick_offset)
 if on.shape!=off.shape or on.ndim!=2 or on.shape[1]!=31 or on.dtype.kind not in 'ui' or off.dtype.kind not in 'ui' or np.any(on>65535) or np.any(off>65535):raise ValueError('u16 [T,31] counters')
 if int(model.get('n_classes',3))!=11 or qhead['W'].shape!=(37,11):raise ValueError('C11/D37 model')
 luts=compile_luts(model);write_c_header(qhead,outdir/'model.h');write_frontend_header(luts,outdir/'frontend.h',use_history,tick_offset)
 exe=outdir/'casas_node';cmd=['gcc','-std=c11','-O2','-Wall','-Wextra','-Werror','-I',str(outdir),str(ROOT/'src/autorole/models/casas_node.c'),'-o',str(exe)];version=subprocess.run(['gcc','--version'],capture_output=True,text=True,timeout=3,check=True).stdout
 build=subprocess.run(cmd,capture_output=True,text=True,timeout=8)
 if build.returncode:raise RuntimeError(build.stderr[-4096:])
 inp=np.stack((on,off),axis=2).astype('<u2',copy=False).tobytes();run=subprocess.run([str(exe)],input=inp,capture_output=True,timeout=8)
 if run.returncode:raise RuntimeError(run.stderr.decode(errors='replace')[-4096:])
 coords=np.argwhere(mask).astype(np.int64);qx=lut_inputs(history,coords,luts,use_history);acc_all=accumulate(qhead,qx);records=_records(run.stdout,len(coords));last=np.zeros(31,np.uint8);idx=0
 for t in range(len(on)):
  for node in np.flatnonzero(mask[t]):
   x=qx[idx];acc=acc_all[idx];code=int(np.argmax(acc));sparse=int(on[t,node]!=0 or off[t,node]!=0 or code!=last[node]);packet=encode_context(int(node),tick_offset+t,int(on[t,node]),int(off[t,node]),code);got=records[idx];idx+=1
   expected=(int(node),tick_offset+t,int(history['age_on'][t,node]),int(history['age_off'][t,node]),int(history['rolling_on'][t,node]),int(history['rolling_off'][t,node]))
   if got[:6]!=expected or not np.array_equal(got[6],acc) or got[7:]!=(code,sparse,packet):raise ValueError('C/Python parity')
   if sparse:last[node]=code
 _gzip(outdir/'node_input_u16le.bin.gz',inp);_gzip(outdir/'node_output.bin.gz',run.stdout)
 if any(p.stat().st_size>8<<20 for p in (outdir/'node_input_u16le.bin.gz',outdir/'node_output.bin.gz')):raise ValueError('compressed parity output cap')
 return {'jobs':int(mask.sum()),'accumulators':int(mask.sum()*11),'input_sha256':_sha(inp),'output_sha256':_sha(run.stdout),'streamed_feature_sha256':_sha(qx.tobytes()),'compiler_command':cmd,'compiler_version':version,'compiler_stderr':build.stderr[-4096:],'input_gzip':str(outdir/'node_input_u16le.bin.gz'),'output_gzip':str(outdir/'node_output.bin.gz')}
