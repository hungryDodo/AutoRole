"""Authenticate the frozen generated execution anchor through its Git index."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

_FROZEN='62c3ba03b8c501ee5d743b406a8410a785ce63e0'
_ID='autorole-p1r-gas-joined-byte-cost-preflight-v1-20261101'


def _evidence(root,entry):
    path=(root/entry['path']).resolve()
    if not path.is_relative_to(root/'outputs/p1r_spatial'):raise ValueError('owner reference path outside generated evidence')
    raw=path.read_bytes()
    if len(raw)!=entry['size_bytes']or hashlib.sha256(raw).hexdigest()!=entry['sha256']:raise ValueError('owner reference file hash differs')
    return raw


def load_owner_reference(seed,index):
    """Read only indexed generated JSON evidence; no native archive access."""
    if type(seed)is not int or seed not in range(3)or type(index)is not int or index not in range(10):raise ValueError('unqualified owner reference unit')
    root=Path(__file__).resolve().parents[3]
    raw=subprocess.check_output(['git','show',_FROZEN+':EXPERIMENT_INDEX.jsonl'],cwd=root)
    matches=[json.loads(line)for line in raw.splitlines()if ('"id":"'+_ID+'"').encode()in line]
    if len(matches)!=1:raise ValueError('frozen owner reference index entry differs')
    entry=matches[0];path=root/entry['raw_result']
    if str(path.relative_to(root))!='outputs/p1r_spatial/gas_joined_byte_cost_preflight_v1/result.json':raise ValueError('owner reference parent differs')
    parent_raw=path.read_bytes()
    if hashlib.sha256(parent_raw).hexdigest()!=entry['raw_result_sha256']:raise ValueError('indexed parent result hash differs')
    parent=json.loads(parent_raw)
    rows=[r for r in parent['qualified_rows']if r['seed']==seed and r['index']==index]
    if len(rows)!=1:raise ValueError('owner reference qualification unit differs')
    row=rows[0];core=json.loads(gzip.decompress(_evidence(root,row['data'])))
    legacy=json.loads(gzip.decompress(_evidence(root,row['legacy'])))['report']
    if legacy['binding']['seed']!=seed or core['frontend']['expected_width']!=92 or core['frontend']['mode']!=legacy['raw_rollout_counters']['mode']:raise ValueError('owner reference mode/seed/width differs')
    proof=dict(frozen_index_commit=_FROZEN,index_entry=_ID,parent_sha256=entry['raw_result_sha256'],
               seed=seed,index=index,mode=core['frontend']['mode'],data=row['data'],legacy=row['legacy'])
    return core,legacy,proof
