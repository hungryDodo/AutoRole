"""Frozen logical row schedules, excluding labels/IDs and unacquired payloads."""
from __future__ import annotations
import struct
from autorole.data.wear_logical import CausalAccelFrontend,quantize_raw_g
LABELS=(
 'jogging','jogging (rotating arms)','jogging (skipping)','jogging (sidesteps)',
 'jogging (butt-kicks)','stretching (triceps)','stretching (lunging)',
 'stretching (shoulders)','stretching (hamstrings)','stretching (lumbar rotation)',
 'push-ups','push-ups (complex)','sit-ups','sit-ups (complex)','burpees',
 'lunges','lunges (complex)','bench-dips','null')
MODES=('FULL','CHEAP')
NODES=('right_arm','right_leg','left_leg','left_arm')
def _mode(mode):
 if mode not in MODES:raise ValueError('mode must be FULL or CHEAP')
def _flags(global_tick,mode):
 local=global_tick%10000
 return int(mode=='FULL' or local%10==9) | (2 if local==0 else 0)
def logical_mode_events(raw_xyz_rows,mode):
 """Yield only selected XYZ payloads; masked values are never inspected."""
 _mode(mode)
 for global_tick,raw in enumerate(raw_xyz_rows):
  flags=_flags(global_tick,mode);codes=(0,0,0)
  if flags&1:
   try:values=tuple(raw)
   except TypeError as error:raise ValueError('selected row requires three finite axes') from error
   if len(values)!=3:raise ValueError('selected row requires three finite axes')
   codes=tuple(quantize_raw_g(value) for value in values)
  yield bytes([flags])+struct.pack('bbb',*codes)
def readout_reference(packed,mode):
 """Direct Python readout/state/cost oracle; outputs use the existing468B codec."""
 _mode(mode)
 if not isinstance(packed,(bytes,bytearray)) or len(packed)%4:raise ValueError('complete four-byte events required')
 frontend=CausalAccelFrontend();trace=bytearray();readouts=0;rows=len(packed)//4
 for global_tick in range(rows):
  flags=packed[4*global_tick]
  if flags!=_flags(global_tick,mode):raise ValueError('event flags differ from frozen schedule')
  codes=struct.unpack_from('bbb',packed,4*global_tick+1)
  local=global_tick%10000
  frontend.step(local,codes,observed=bool(flags&1),reset=bool(flags&2))
  if local>=99 and (local-99)%50==0:
   trace+=bytes(value&255 for value in frontend.features())+frontend.snapshot()+struct.pack('<6Q',*frontend.costs)
   readouts+=1
 return bytes(trace),struct.pack('<8Q',*frontend.costs,rows,readouts)

def _identity_bound_csv_rows(path,sha256,size):
 """Keep one authenticated descriptor throughout text decoding."""
 import csv,hashlib,io,os
 from autorole.data.wear_logical import validate_wear_header
 with path.open('rb') as raw:
  initial=os.fstat(raw.fileno())
  def verify():
   raw.seek(0);digest=hashlib.file_digest(raw,'sha256').hexdigest()
   if os.fstat(raw.fileno()).st_size!=size or digest!=sha256:raise ValueError('source SHA-256 or size changed during event preparation')
   raw.seek(0)
  verify();text=io.TextIOWrapper(raw,encoding='utf-8',newline='')
  try:
   reader=csv.reader(text,strict=True);validate_wear_header(next(reader))
   yield from reader
  finally:text.detach()
  final=os.fstat(raw.fileno())
  if (initial.st_dev,initial.st_ino,initial.st_size,initial.st_mtime_ns)!=(final.st_dev,final.st_ino,final.st_size,final.st_mtime_ns):raise ValueError('source descriptor changed during event preparation')
  verify()


def prepare_wear_file(path,subject,sha256,size,outdir,frontend_binary):
 """Prepare an explicitly authorized file; this API grants no split access.

 The caller must complete the protocol's phase admission before calling.
 Labels/IDs remain evaluator fields. C receives only masked selected XYZ bytes.
 """
 import subprocess
 from contextlib import ExitStack,closing
 from pathlib import Path
 import numpy as np
 from autorole.data.wear_source import audit_wear_csv
 from autorole.utils.provenance import file_evidence,write_exclusive_json
 source=Path(path);out=Path(outdir);binary=Path(frontend_binary)
 audit=audit_wear_csv(source,subject,sha256,size)
 unknown=set(audit['target_token_counts'])-set(LABELS)
 if unknown:raise ValueError('unknown literal target tokens; no relabeling allowed')
 out.mkdir(parents=True,exist_ok=False)
 result=dict(complete=False,subject=subject,source_audit=audit,frontend_binary=file_evidence(binary),
             scope='Only_caller_authorized_logical_export_no_physical_clock_or_costclaim')
 try:
  global_rows=[];targets=[];label_to_id={label:i for i,label in enumerate(LABELS)}
  with ExitStack() as stack:
   streams={(mi,ni):stack.enter_context((out/f'm{mi}_n{ni}.events').open('xb')) for mi in range(2) for ni in range(4)}
   with closing(_identity_bound_csv_rows(source,sha256,size)) as rows:
    for tick,row in enumerate(rows):
     # The FULL counterfactual purchases each source row. CHEAP gets zero bytes
     # for masked payloads; values from FULL cannot enter its ring.
     codes=tuple(quantize_raw_g(float(token)) for token in row[1:13])
     for mi,mode in enumerate(MODES):
      flags=_flags(tick,mode)
      for ni in range(4):
       selected=codes[ni*3:ni*3+3] if flags&1 else (0,0,0)
       streams[mi,ni].write(bytes([flags])+struct.pack('bbb',*selected))
     local=tick%10000
     if local>=99 and (local-99)%50==0:
      global_rows.append(tick);targets.append(label_to_id[row[-1]])
  current=file_evidence(source)
  if current['sha256']!=sha256 or current['size_bytes']!=size:raise ValueError('source changed while preparing events')
  n=audit['row_count'];r=len(global_rows)
  q=np.empty((r,2,4,18),dtype=np.int8);tails=np.empty((2,4,8),dtype=np.uint64)
  dtype=np.dtype([('q','i1',(18,)),('state','u1',(402,)),('cost','<u8',(6,))]);assert dtype.itemsize==468
  for mi,mode in enumerate(MODES):
   for ni in range(4):
    prefix=out/f'm{mi}_n{ni}'
    subprocess.run([str(binary),str(prefix)+'.events',str(prefix)+'.trace',str(prefix)+'.tail',mode],check=True,timeout=10)
    records=np.fromfile(str(prefix)+'.trace',dtype=dtype)
    if len(records)!=r:raise ValueError('C readout count differs from target clock')
    tail=struct.unpack('<8Q',Path(str(prefix)+'.tail').read_bytes());tails[mi,ni]=tail
    expected=(n if mode=='FULL' else n//10,n*4,402*(1+(n+9999)//10000),100*r,
              (300 if mode=='FULL' else 30)*r,(297 if mode=='FULL' else 27)*r,n,r)
    if tail!=expected:raise ValueError('C complete-tail cost counts differ from schedule')
    q[:,mi,ni]=records['q']
    if r and (not np.all(q[:,mi,ni,16]==0) or not np.all(q[:,mi,ni,15]==(127 if mode=='FULL' else 13))
              or not np.all(q[:,mi,ni,17]==(127 if mode=='FULL' else 115))):
     raise ValueError('readout age/coverage/span differs from frozen phase')
  with (out/'features.npz').open('xb') as stream:
   np.savez_compressed(stream,q=q,y=np.asarray(targets,dtype=np.int16),global_rows=np.asarray(global_rows,dtype=np.int64),tail_counts=tails)
  result.update(complete=True,readouts=r,rows=n,features=file_evidence(out/'features.npz'),
                phase_histograms={'FULL':{'age_code0':r*4,'coverage_code127':r*4,'span_code127':r*4},
                                  'CHEAP':{'age_code0':r*4,'coverage_code13':r*4,'span_code115':r*4}},
                no_label_orID_actor_fields=True)
 except Exception as error:
  result['terminal_error']=type(error).__name__+': '+str(error)
  write_exclusive_json(out/'result.json',result);raise
 write_exclusive_json(out/'result.json',result)
 return result
