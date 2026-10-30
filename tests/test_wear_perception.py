"""Source-free checks of the frozen logical episodes and current-row sampling."""
import struct,subprocess
from pathlib import Path
import pytest
from autorole.data.wear_perception import (LABELS,logical_mode_events,readout_reference)
ROOT=Path(__file__).resolve().parents[1]
def raw_rows(n):
 return [tuple((((37*t+19*a+11)%255)-127)*8/127 for a in range(3)) for t in range(n)]
def test_labels_and_sampling_masks_exclude_poison_and_align_current_row():
 assert len(LABELS)==19 and LABELS[-1]=='null'
 masked=[object() for _ in range(100)]
 for t in range(9,100,10):masked[t]=(0,0,0)
 events=b''.join(logical_mode_events(masked,'CHEAP'))
 assert len(events)==400 and events[:4]==b'\x02\0\0\0'
 for t in range(100):
  assert events[4*t]==(int(t%10==9)|int(t==0)*2)
 trace,tail=readout_reference(events,'CHEAP')
 assert len(trace)==468 and list(trace[:15])==[0]*15
 assert list(trace[15:18])==[13,0,115] # round(127*10/100),age0,round(127*90/99)
 assert struct.unpack('<8Q',tail)==(10,400,804,100,30,27,100,1)
 with pytest.raises(ValueError):list(logical_mode_events(masked,'FULL'))
def test_readout_phase_prefix_and_exogenous_resets_not_labels(tmp_path):
 n=10100;rows=raw_rows(n)
 for mode in ('FULL','CHEAP'):
  events=b''.join(logical_mode_events(rows,mode))
  whole,tail=readout_reference(events,mode)
  prefix,ptail=readout_reference(events[:10000*4],mode)
  assert whole.startswith(prefix) and len(whole)==200*468 and len(prefix)==199*468
  last=whole[-468:];fresh,ftail=readout_reference(b''.join(logical_mode_events(rows[10000:],mode)),mode)
  assert last[:420]==fresh[:420]
  assert events[40000]&2 and not any(events[t*4]&2 for t in range(1,10000))
  # Both modes acquire the row scored at99+50k; this is a fixed-phase comparison.
  assert all(events[t*4]&1 for t in range(99,n,50) if t%10000>=99)
  wrong=bytearray(events);wrong[4*100]=3
  with pytest.raises(ValueError):readout_reference(bytes(wrong),mode)
  with pytest.raises(ValueError):readout_reference(events+b'\0',mode)
def test_C_readout_trace_and_all_tail_costs_match_python(tmp_path):
 exe=tmp_path/'readout'
 subprocess.run(['cc','-std=c11','-O2','-Wall','-Wextra','-Werror',str(ROOT/'src/autorole/models/wear_readout.c'),'-o',str(exe)],check=True,timeout=10)
 for mode in ('FULL','CHEAP'):
  events=b''.join(logical_mode_events(raw_rows(20050),mode));input_path=tmp_path/(mode+'.bin');input_path.write_bytes(events)
  out=tmp_path/(mode+'.out');tail=tmp_path/(mode+'.tail')
  subprocess.run([str(exe),str(input_path),str(out),str(tail),mode],check=True,timeout=10)
  expected,expected_tail=readout_reference(events,mode)
  assert out.read_bytes()==expected and tail.read_bytes()==expected_tail
  counts=struct.unpack('<8Q',expected_tail)
  assert counts[6:]==(20050,398) and counts[1]==20050*4
  assert counts[0]==(20050 if mode=='FULL' else 2005)
  assert counts[2]==402*4 # initialize plusreset at0,10000,20000
  assert subprocess.run([str(exe),str(input_path),str(out),str(tail),mode],timeout=10).returncode!=0
  # Invalid suffix cannot preinspect/erase a completed valid prefix.
  bad=tmp_path/(mode+'.bad');bad.write_bytes(events[:400]+bytes([255,0,0,0]))
  bout=tmp_path/(mode+'.badout');btail=tmp_path/(mode+'.badtail')
  assert subprocess.run([str(exe),str(bad),str(bout),str(btail),mode],timeout=10).returncode!=0
  assert bout.read_bytes()==expected[:468]


def test_native_preparer_sourcefree_current_labels_and_integer_features(tmp_path):
 import hashlib,numpy as np
 from autorole.data.wear_perception import prepare_wear_file
 from autorole.data.wear_logical import WEAR_DECLARED_HEADER
 exe=tmp_path/'readout'
 subprocess.run(['cc','-std=c11','-O2','-Wall','-Wextra','-Werror',str(ROOT/'src/autorole/models/wear_readout.c'),'-o',str(exe)],check=True,timeout=10)
 rows=[]
 for t in range(200):
  values=[str(((37*t+19*a+11)%255-127)*8/127) for a in range(12)]
  rows.append(','.join(['17']+values+['jogging' if t<150 else 'null']))
 body=(','.join(WEAR_DECLARED_HEADER)+'\n'+'\n'.join(rows)+'\n').encode()
 source=tmp_path/'sbj_17.csv';source.write_bytes(body);digest=hashlib.sha256(body).hexdigest()
 before=tmp_path/'before'
 with pytest.raises(ValueError,match='SHA-256'):prepare_wear_file(source,17,'0'*64,len(body),before,exe)
 assert not before.exists()
 out=tmp_path/'prepared';report=prepare_wear_file(source,17,digest,len(body),out,exe)
 assert report['complete'] and report['readouts']==3
 with np.load(out/'features.npz',allow_pickle=False) as f:
  assert f['q'].shape==(3,2,4,18) and f['q'].dtype==np.int8
  assert f['y'].tolist()==[0,0,18] and f['global_rows'].tolist()==[99,149,199]
  assert (f['q'][:,:,:,16]==0).all() and (f['q'][:,0,:,15]==127).all() and (f['q'][:,1,:,15]==13).all()
  first=f['q'].copy()
 poisoned=body.replace(b'jogging',b'burpees').replace(b'null',b'bench-dips')
 source2=tmp_path/'poison.csv';source2.write_bytes(poisoned)
 out2=tmp_path/'poisoned_prepared';prepare_wear_file(source2,17,hashlib.sha256(poisoned).hexdigest(),len(poisoned),out2,exe)
 with np.load(out2/'features.npz',allow_pickle=False) as f:assert np.array_equal(first,f['q']) and f['y'].tolist()==[14,14,17]
 with pytest.raises(FileExistsError):prepare_wear_file(source,17,digest,len(body),out,exe)

def test_preparer_rejects_path_replacement_during_authenticated_decode(tmp_path,monkeypatch):
 import hashlib
 import autorole.data.wear_perception as producer
 from autorole.data.wear_logical import WEAR_DECLARED_HEADER
 body=(','.join(WEAR_DECLARED_HEADER)+'\n'+(('17,'+','.join(['0']*12)+',jogging\n')*100)).encode()
 source=tmp_path/'source.csv';source.write_bytes(body)
 replacement=tmp_path/'replacement.csv';replacement.write_bytes(body.replace(b'jogging',b'burpees'))
 old=producer.quantize_raw_g;changed=False
 def replace(value):
  nonlocal changed
  if not changed:replacement.replace(source);changed=True
  return old(value)
 monkeypatch.setattr(producer,'quantize_raw_g',replace)
 out=tmp_path/'replaced'
 with pytest.raises(ValueError,match='source changed'):
  producer.prepare_wear_file(source,17,hashlib.sha256(body).hexdigest(),len(body),out,Path('/bin/true'))
 assert changed and not (out/'features.npz').exists()
