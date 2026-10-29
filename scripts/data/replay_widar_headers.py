#!/usr/bin/env python3
"""Independent literal replay of retained Intel CSI Tool record headers only."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path


def _sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def _binding(path,purpose):return {'path':str(path),'size_bytes':path.stat().st_size,'sha256':_sha(path),'purpose':purpose}
def _u(raw,offset,width,signed=False):return int.from_bytes(raw[offset:offset+width],'little',signed=signed)


def replay_prefix(raw:bytes)->dict:
    """Parse at most 64 complete frames without interpreting CSI sample bytes."""
    if not isinstance(raw,bytes):raise ValueError('raw bytes')
    rows=[];pos=0
    while len(rows)<64 and pos+3<=len(raw):
        length=int.from_bytes(raw[pos:pos+2],'big')
        if not 1<=length<=4096:raise ValueError('field length')
        end=pos+2+length
        if end>len(raw):break
        code=raw[pos+2];row={'index':len(rows),'offset':pos,'field_length':length,'code':code}
        if code==187:
            body=raw[pos+3:end]
            if len(body)<20:raise ValueError('short code187 metadata')
            nrx,ntx=body[8],body[9]
            if not 1<=nrx<=3 or not 1<=ntx<=3:raise ValueError('CSI dimensions')
            csi=_u(body,16,2);expected=(30*(nrx*ntx*16+3)+7)//8
            if csi!=expected or len(body)!=20+csi:raise ValueError('CSI body length')
            row.update(timestamp_low=_u(body,0,4),bfee_count=_u(body,4,2),Nrx=nrx,Ntx=ntx,
                       rssi_a=body[10],rssi_b=body[11],rssi_c=body[12],noise=_u(body,13,1,True),
                       agc=body[14],antenna_sel=body[15],csi_length=csi,rate_n_flags=_u(body,18,2))
        rows.append(row);pos=end
    return {'records':rows,'complete_records':len(rows),'consumed_bytes':pos,'trailing_prefix_bytes':len(raw)-pos}


def _deltas(records):
    rows=[];previous=None
    for row in records:
        if row.get('code')!=187:continue
        if previous is not None:
            rows.append({'from_index':previous['index'],'to_index':row['index'],
                         'timestamp_low_delta_modulo':(row['timestamp_low']-previous['timestamp_low'])&0xffffffff,
                         'timestamp_low_wrap':row['timestamp_low']<previous['timestamp_low'],
                         'bfee_count_delta_modulo':(row['bfee_count']-previous['bfee_count'])&0xffff,
                         'bfee_count_wrap':row['bfee_count']<previous['bfee_count']})
        previous=row
    return rows


def _frames(report):
    value=report.get('frames',report)
    if not isinstance(value,dict) or set(value)!={'records','complete_records','consumed_bytes','trailing_prefix_bytes'}:raise ValueError('primary frame schema')
    return value


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--base',type=Path,required=True);args=ap.parse_args();base=args.base
    out=base/'replay';
    if out.exists():raise FileExistsError('append-only replay output')
    members=base/'members';results={};bindings=[];retained={}
    for name in ('r1','r2'):
        directory=members/name;raw=(directory/'prefix.bin').read_bytes();primary_path=directory/'result.json';primary=json.loads(primary_path.read_text())
        actual=replay_prefix(raw);expected=_frames(primary)
        if actual!=expected:raise ValueError(name+' literal frame mismatch')
        if actual['complete_records']!=64 or not any(row.get('code')==187 and row.get('Nrx') for row in actual['records']):raise ValueError(name+' requires 64 records and code187')
        bindings.extend((_binding(directory/'prefix.bin','opaque retained compressed-prefix framing input'),_binding(primary_path,'primary retained header frame report')))
        results[name]={'frames':actual,'modular_deltas':_deltas(actual['records'])}
        retained[name]={'config':primary.get('config'),'config_sha256':primary.get('config_sha256'),'source_bindings':primary.get('input_bindings',primary.get('source_bindings',[]))}
    out.mkdir();report={'schema':'autorole.widar-raw-header-replay.v1','complete':True,'base':str(base),'module':str(Path(__file__)),'module_sha256':_sha(Path(__file__)),'input_bindings':bindings,'retained_primary_config_and_sources':retained,'receivers':results,'interpretation':'raw integer timestamp/counter deltas only; no units, shared packet identity, synchronization, CSI payload decode, or performance claim'}
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'complete':True,'receivers':list(results)}))


if __name__=='__main__':raise SystemExit(main())
