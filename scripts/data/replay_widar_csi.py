#!/usr/bin/env python3
"""Run the independent C11 first-frame CSI replay against retained primary JSON."""
from __future__ import annotations
import argparse,hashlib,json,subprocess,yaml
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/tasks/widar_csi_semantics_v1.yaml'
PREFIXES={
 'r1':ROOT/'outputs/p1r_activity/widar_user_archive_headers_v3/members/r1/prefix.bin',
 'r2':ROOT/'outputs/p1r_activity/widar_user_archive_headers_v3/members/r2/prefix.bin'}
KEYS=('shape','perm_one_based','raw_pairs','canonical_pairs','padding_bits','record_length_bytes')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def evidence(p,purpose):
 p=Path(p);return {'path':str(p),'size_bytes':p.stat().st_size,'sha256':sha(p),'purpose':purpose}
def first_frame(raw):
 if len(raw)<3:raise ValueError('prefix frame')
 length=int.from_bytes(raw[:2],'big');end=2+length
 if not 1<=length<=4096 or end>len(raw) or raw[2]!=187:raise ValueError('first exact code187 frame')
 return raw[:end]
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--base',type=Path,required=True);ap.add_argument('--binary',type=Path,required=True);a=ap.parse_args();out=a.base/'replay'
 if out.exists():raise FileExistsError('append-only replay')
 cfg=yaml.safe_load(CONFIG.read_text());expected_hashes={rx:cfg['inputs'][rx+'_sha256'] for rx in PREFIXES}
 if cfg.get('schema')!='autorole.widar-csi-semantics.v1':raise ValueError('frozen config schema')
 primary_path=a.base/'primary'/'result.json';primary=json.loads(primary_path.read_text());receivers=primary['receivers'];out.mkdir();bindings=[evidence(CONFIG,'frozen CSI semantics config'),evidence(a.binary,'independent C11 decoder binary'),evidence(primary_path,'primary first-record arrays')];got={}
 for rx,path in PREFIXES.items():
  raw=path.read_bytes()
  if hashlib.sha256(raw).hexdigest()!=expected_hashes[rx]:raise ValueError(rx+' frozen prefix SHA')
  frame=first_frame(raw);sub=out/rx;sub.mkdir();record=sub/'record.bin';record.write_bytes(frame);bindings.append(evidence(path,'hash-verified retained parent prefix'));bindings.append(evidence(record,'first exact framed code187 record'))
  parsed=json.loads(subprocess.check_output([str(a.binary),str(record)],text=True));expected=receivers[rx]
  if set(parsed)!=set(KEYS) or any(parsed[k]!=expected[k] for k in KEYS):raise ValueError(rx+' independent decoder mismatch')
  got[rx]=parsed
 report={'schema':'autorole.widar-csi-semantics-replay.v1','complete':True,'config_sha256':sha(CONFIG),'binary_sha256':sha(a.binary),'input_bindings':bindings,'receivers':got,'scope':'two fixed first-record integer semantics only; no scaling, model, quality, synchronization, or channel-comparability claim'}
 (out/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'complete':True,'receivers':list(got)}))
if __name__=='__main__':main()
