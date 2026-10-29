#!/usr/bin/env python3
"""Independent bounded verifier for a group of frozen paid-peer forecast arms."""
from __future__ import annotations
import argparse, csv, hashlib, json, os, struct, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[_key] = "1"
import numpy as np
import yaml
import audit_sensorscope_metadata as caps
from autorole.data.pems_hdf import inspect_metadata
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state, verify_file_evidence, write_exclusive_json

CONFIG="configs/tasks/metr_paid_peer_opportunity_v1.yaml"; ROWS=34272; NODES=207; STOP=12096
ARMS={"local":["local"],"p1":["age_p1","self_p1","peer_p1"],"p12":["age_p12","self_p12","peer_p12"]}
OWN=("scripts/data/replay_metr_paid_peer.py","src/autorole/data/pems_hdf.py","src/autorole/utils/provenance.py","src/autorole/utils/q7.py","scripts/data/audit_sensorscope_metadata.py",CONFIG)
WIRE=np.dtype([("sender","<u2"),("receiver","<u2"),("tick","<u4"),("sequence","<u2"),("q","u1"),("valid","u1")])

def sha(raw): return hashlib.sha256(raw).hexdigest()
def historical(commit,path): return subprocess.check_output(["git","show",f"{commit}:{path}"],cwd=ROOT)
def rnd(x): x=np.asarray(x,dtype=np.float64); return np.copysign(np.floor(np.abs(x)+.5),x)
def anchors(start,stop): return np.arange(start+11,stop-3,dtype=np.int64)
def quant(raw):
 f=np.isfinite(raw); v=f&(raw!=0); r=rnd(np.where(f,raw,0.)); return np.where(v,np.clip(r,0,127),0).astype(np.int8),v
def require_q(q,v):
 if q.dtype!=np.int8 or q.ndim!=2 or v.dtype!=np.bool_ or q.shape!=v.shape or np.any(q<0): raise ValueError("invalid prepared q/mask")

def peers_scalar(coords):
    x=np.asarray(coords,dtype=float)
    if x.shape!=(NODES,2) or not np.isfinite(x).all(): raise ValueError("invalid coordinates")
    output=np.empty(NODES,dtype=np.intp)
    for receiver in range(NODES):
        best=(float("inf"),NODES)
        lat1,lon1=np.deg2rad(x[receiver])
        for sender in range(NODES):
            if sender==receiver: continue
            lat2,lon2=np.deg2rad(x[sender]); a=np.sin((lat1-lat2)/2)**2+np.cos(lat1)*np.cos(lat2)*np.sin((lon1-lon2)/2)**2
            candidate=(6371000.*2.*np.arcsin(np.sqrt(min(1.,max(0.,a)))),sender)
            if candidate<best: best=candidate
        output[receiver]=best[1]
    return output

def ema(q,v):
    state=np.full((NODES,2),59,dtype=np.int16); out=np.empty((len(q),NODES,2),dtype=np.int8)
    for t in range(len(q)):
        yes=v[t]; value=q[t].astype(np.int16)
        state[yes,0]=(7*state[yes,0]+value[yes]+4)//8; state[yes,1]=(31*state[yes,1]+value[yes]+16)//32; out[t]=state
    return out

def features(q,v,selected,peer,period,mode,start,states):
    require_q(q,v); selected=np.asarray(selected)
    if selected.ndim!=1 or selected.dtype.kind not in "iu" or np.any(selected<11)|np.any(selected>=len(q)): raise ValueError("invalid anchors")
    offsets=np.arange(12); own=q[selected[:,None]-offsets].transpose(0,2,1); masks=np.where(v[selected[:,None]-offsets],127,0).astype(np.int8).transpose(0,2,1)
    global_tick=start+selected; clock=np.zeros((len(selected),55),dtype=np.int8); clock[np.arange(len(selected)),(global_tick%288)//6]=127; clock[np.arange(len(selected)),48+(global_tick//288)%7]=127
    base=np.concatenate((own,masks,np.broadcast_to(clock[:,None],(len(selected),NODES,55)),states[selected]),axis=2)
    if mode=="local": extra=np.zeros((len(selected),NODES,3),dtype=np.int8)
    else:
        send=((global_tick-1)//period)*period; available=send>=start; local=send-start; age=np.broadcast_to(np.where(available[:,None],np.minimum(global_tick[:,None]-send[:,None],127),127),(len(selected),NODES)).astype(np.int8)
        if mode=="age": extra=np.stack((np.zeros_like(age),np.zeros_like(age),age),axis=2)
        else:
            payload=np.zeros((len(selected),NODES),dtype=np.int8); pmask=np.zeros_like(payload)
            rows=np.flatnonzero(available)
            if len(rows):
                if mode=="peer": payload[rows]=q[local[rows]][:,peer]; pmask[rows]=np.where(v[local[rows]][:,peer],127,0)
                else: payload[rows]=q[local[rows]]; pmask[rows]=np.where(v[local[rows]],127,0)
            extra=np.stack((payload,pmask,age),axis=2)
    return np.concatenate((base,extra),axis=2).astype(np.int8)

def wire_audit(q,v,peer,start,period,stop):
    digest=hashlib.sha256();count=delivered=0;first=last=None;first_raw=last_raw=None
    for local in range(len(q)):
        tick=start+local
        if tick%period: continue
        seq=(tick//period)%65536
        records=np.empty(NODES,dtype=WIRE);records['sender']=peer;records['receiver']=np.arange(NODES);records['tick']=tick;records['sequence']=seq;records['q']=q[local,peer];records['valid']=v[local,peer]
        raw=records.tobytes();digest.update(raw);count+=NODES;delivered+=NODES if tick+1<stop else 0
        if first is None:first=struct.unpack('<HHIHBB',raw[:12]);first_raw=raw[:12]
        last=struct.unpack('<HHIHBB',raw[-12:]);last_raw=raw[-12:]
        assert struct.pack('<HHIHBB',*last)==raw[-12:]
    asdict=lambda record:{key:value for key,value in zip(("sender","receiver","tick","sequence","q","valid"),record)}
    return {"packet_bytes":12,"packet_count":count,"tx_bytes":12*count,"delivered_packets":delivered,"rx_bytes":12*delivered,"sha256":digest.hexdigest(),"first_packet":None if first is None else asdict(first),"last_packet":None if last is None else asdict(last),"first_packet_hex":None if first_raw is None else first_raw.hex(),"last_packet_hex":None if last_raw is None else last_raw.hex()}
def audit_match(observed,retained):
    aliases={"delivered_count":"delivered_packets","delivered_packets":"delivered_count","TX_bytes":"tx_bytes","RX_bytes":"rx_bytes"}
    for key,value in retained.items():
        actual=observed.get(key,observed.get(aliases.get(key,"")))
        if actual!=value: return False
    return all(key in retained or aliases.get(key) in retained for key in observed)

def metrics(pred,target,eligible,rows):
    out={}
    def summary(error,select):
        x=error[eligible&select]; return {"eligible_cells":int(x.size),"mae_rawunits":None if not len(x) else float(np.mean(abs(x))),"rmse_rawunits":None if not len(x) else float(np.sqrt(np.mean(x*x)))}
    for name,value in pred.items():
        error=np.asarray(value,dtype=float)-target; out[name]={"pooled":summary(error,np.ones((len(rows),1),bool)),"weeks":[summary(error,((rows<10080) if week==0 else (rows>=10080))[:,None]) for week in range(2)],"days":[{"index_day":day,**summary(error,(rows//288==day)[:,None])} for day in range(28,42)],"nodes":[{"node_column":node,**summary(error,(np.arange(NODES)==node)[None])} for node in range(NODES)]}
    return out
def mdiff(a,b):
    if isinstance(a,dict) and isinstance(b,dict): return float("inf") if set(a)!=set(b) else max((mdiff(a[k],b[k]) for k in a),default=0.)
    if isinstance(a,list) and isinstance(b,list): return float("inf") if len(a)!=len(b) else max((mdiff(x,y) for x,y in zip(a,b,strict=True)),default=0.)
    if a is None or b is None: return 0. if a is b else float("inf")
    if isinstance(a,(int,float)) and not isinstance(a,bool) and isinstance(b,(int,float)) and not isinstance(b,bool): return abs(float(a)-float(b))
    return 0. if a==b else float("inf")
def qmodel(theta):
    for shift in range(14,-1,-1):
        w=rnd(theta[1:]*(1<<shift)); bias=rnd(np.asarray(127*theta[0]*(1<<shift))).item(); bound=abs(int(bias))+int(np.sum(abs(w.astype(np.int64))*127))
        if np.all(abs(w)<=127) and np.iinfo(np.int32).min<=bias<=np.iinfo(np.int32).max and bound<=np.iinfo(np.int32).max:return w.astype(np.int8),np.int32(bias),shift
    raise ValueError("unrepresentable model")
def ipredict(x,w,b,s):
    a=x.astype(np.int64)@w.astype(np.int64)+int(b); return np.clip(np.sign(a)*((abs(a)+(1<<s)//2)//(1<<s)),0,127).astype(np.int8)
def arraydiff(a,b): return float(np.max(abs(np.asarray(a,dtype=float)-np.asarray(b,dtype=float)))) if np.size(a) else 0.

def raw_values(source,ids):
    meta=inspect_metadata(source,ids); layout=meta["datasets"]["block0_values"]
    if meta["rows"]!=ROWS or meta["stations"]!=NODES or meta["expected_to_hdf_permutation"]!=list(range(NODES)) or layout["shape"]!=[ROWS,NODES] or layout["dtype"]!="<f8" or layout["chunks"] is not None or layout["filters"]!=[]: raise ValueError("HDF metadata differs")
    import h5py
    with h5py.File(source,"r") as h: offset=h["df/block0_values"].id.get_offset()
    if not isinstance(offset,int) or offset<=0: raise ValueError("no contiguous values offset")
    with source.open("rb") as stream: stream.seek(offset); raw=np.fromfile(stream,dtype="<f8",count=STOP*NODES)
    if raw.size!=STOP*NODES: raise ValueError("short raw prefix")
    return raw.reshape(STOP,NODES)

def cost(data,mode,period):
    degree=np.bincount(data["peers"],minlength=NODES); paid=mode!="local"; send=len(np.arange(8064,12096)[np.arange(8064,12096)%period==0])*NODES if paid else 0; delivered=len(np.arange(8064,12095)[np.arange(8064,12095)%period==0])*NODES if paid else 0
    return {"DEV_sensing_values":834624,"DEV_frontend_checks":834624,"DEV_history_value_mask_writes":1669248,"DEV_valid_EMA_updates":int(data["dev_valid"].sum())*2,"DEV_EMA_integer_mul_add_round_each":int(data["dev_valid"].sum())*2,"DEV_inference_calls":831726,"DEV_prediction_MAC":831726*84,"DEV_clock_zero_writes":831726*55,"DEV_clock_onehot_set_writes":831726*2,"model_bytes_each_node":90,"history_bytes_each_node":24,"EMA_bytes_each_node":2,"rawtick_bytes_each_node":4,"receiver_cache_bytes_each_node":10 if paid else 0,"packet_working_fields_bytes_each_node":24 if paid else 0,"logical_route_bytes_per_node":((4+2*degree) if paid else np.zeros(NODES,int)).tolist(),"sender_inflight_bytes_per_node":((12*degree) if paid else np.zeros(NODES,int)).tolist(),"inference_working_fields_bytes_each_node":97,"wire_packet_bytes":12,"sent_packets":send,"delivered_packets":delivered,"TX_bytes":send*12,"RX_bytes":delivered*12,"packet_serialize_calls":send,"packet_parse_calls":delivered,"cache_updates":delivered,"logical_link_delay_ticks":1 if paid else 0,"allnodes_always_sense":True,"scope":"logical payload fields and operations only; no full peak RAM, physical energy/latency/radio claim"}

def evidence(path):
    report=json.loads((path/"result.json").read_text());
    if not report.get("complete"): raise ValueError("incomplete input result")
    for item in report.get("input_bindings",[]): verify_file_evidence(item)
    for item in report.get("output_artifacts",[]): verify_file_evidence(item)
    return report
def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--prepared",type=Path,required=True); parser.add_argument("--models",type=Path,required=True); parser.add_argument("--group",choices=ARMS,required=True); parser.add_argument("--output",type=Path,required=True); args=parser.parse_args(); caps.establish_resources(); args.output.mkdir(parents=True,exist_ok=False)
    try:
        started=time.monotonic(); gate=caps.resource_gate(); head,dirty=repository_state(ROOT); own={p:sha(committed_bytes(ROOT/p,ROOT,head)) for p in OWN}; cfgraw=committed_bytes(ROOT/CONFIG,ROOT,head); cfg=yaml.safe_load(cfgraw)
        if cfg.get("schema")!="autorole.metr-paid-peer-opportunity.v1" or [cfg["partitions"][k] for k in ("FIT","DEV","RESERVED")]!=[[0,8064],[8064,12096],[12096,34272]] or cfg["source"].get("sha256")!="64784b76d6fb8ec9bff4b6decafb354da2bb37840468fdccee5044e511277c05": raise ValueError("task boundaries differ")
        prepared=evidence(args.prepared)
        if prepared.get("schema")!="autorole.metr-peer-prepared.v1" or prepared.get("reserved_unopened")!=[12096,34272]: raise ValueError("prepared boundary differs")
        prepared_prov=prepared.get("provenance",{})
        if not isinstance(prepared_prov,dict) or sha(historical(prepared_prov.get("commit",""),prepared_prov.get("config","")))!=prepared_prov.get("config_sha256"): raise ValueError("prepared historical config differs")
        parent=ROOT/cfg["parent"]["result"]
        if sha(parent.read_bytes())!=cfg["parent"]["sha256"] or not json.loads(parent.read_text()).get("complete"): raise ValueError("parent pin differs")
        for path,digest in prepared.get("provenance",{}).get("module_sha256",{}).items():
            if sha(historical(prepared["provenance"]["commit"],path))!=digest: raise ValueError("prepared historical module differs")
        with np.load(args.prepared/"data.npz",allow_pickle=False) as saved: data={k:saved[k] for k in saved.files}
        if set(data)!={"fit_q","fit_valid","dev_q","dev_valid","target","eligible","target_rows","peers","coordinates"}: raise ValueError("prepared data fields differ")
        ids_path=ROOT/cfg["source"]["ordered_ids"]; idsraw=ids_path.read_bytes()
        if sha(idsraw)!=cfg["source"]["ordered_ids_sha256"]: raise ValueError("roster ID pin differs")
        roster_path=ROOT/cfg["source"]["roster"]
        if sha(roster_path.read_bytes())!=cfg["source"]["roster_sha256"]: raise ValueError("roster pin differs")
        coordinates=np.array([[float(row["latitude"]),float(row["longitude"])] for row in csv.DictReader(roster_path.read_text().splitlines())])
        if coordinates.shape!=(NODES,2) or not np.array_equal(coordinates,data["coordinates"]): raise ValueError("prepared coordinates differ from roster")
        source=ROOT/cfg["source"]["path"]
        assert any(Path(item['path']).resolve()==source.resolve() and item['sha256']==cfg['source']['sha256'] for item in prepared['input_bindings'])
        write_exclusive_json(args.output/'exposure.json',{'authorized_rows':{'FIT':[0,8064],'DEV':[8064,12096]},'reserved_unopened':[12096,34272],'raw_value_read':'contiguous byteoffset first12096 only','commit':head,'command':sys.argv})
        raw=raw_values(source,idsraw.decode("ascii").replace(","," ").split()); fq,fv=quant(raw[:8064]); dq,dv=quant(raw[8064:]); selected=anchors(0,4032); prepared_exact=all(np.array_equal(data[k],v) for k,v in {"fit_q":fq,"fit_valid":fv,"dev_q":dq,"dev_valid":dv,"target":raw[8064:][selected+3],"eligible":dv[selected+3],"target_rows":selected+8067}.items())
        graph_exact=np.array_equal(data["peers"],peers_scalar(data["coordinates"]))
        audits=json.loads((args.prepared/"wire_audits.json").read_text()); wire={}
        for label,q,v,start,stop in (("FIT",fq,fv,0,8064),("DEV",dq,dv,8064,12096)):
            for period in (1,12): wire[f"{label}_p{period}"]=wire_audit(q,v,data["peers"],start,period,stop)
        wire_exact={key:audit_match(value,audits.get(key,{})) for key,value in wire.items()}
        report={"schema":"autorole.metr-paid-peer-replay.v1","complete":False,"group":args.group,"resources":gate,"replay_provenance":{"commit":head,"git_status":dirty.splitlines(),"committed_input_sha256":own},"prepared":file_evidence(args.prepared/"result.json",purpose="prepared_input"),"input_bindings":[file_evidence(args.prepared/"result.json",purpose="prepared_input")],"proofs":{"prepared_raw_exact":prepared_exact,"graph_exact":bool(graph_exact),"eligibility_count_exact":int(data["eligible"].sum())==744931,"wire_exact":wire_exact,"no_reserved_reads":True},"arms":{},"wire_audits":wire}
        for arm in ARMS[args.group]:
            result=evidence(args.models/arm); modelpath=args.models/arm/"model.npz"; predpath=args.models/arm/"predictions.npz"
            report['input_bindings'].append(file_evidence(args.models/arm/'result.json',purpose='primary_arm_result'))
            if result.get("schema")!="autorole.metr-peer-model.v1" or result.get("arm")!=arm: raise ValueError("model result identity differs")
            result_prov=result.get("provenance",{})
            if not isinstance(result_prov,dict) or sha(historical(result_prov.get("commit",""),result_prov.get("config","")))!=result_prov.get("config_sha256"): raise ValueError("model historical config differs")
            for path,digest in result.get("provenance",{}).get("module_sha256",{}).items():
                if sha(historical(result["provenance"]["commit"],path))!=digest: raise ValueError("model historical module differs")
            with np.load(modelpath,allow_pickle=False) as saved: model={k:saved[k] for k in saved.files}
            with np.load(predpath,allow_pickle=False) as saved: prediction={k:saved[k] for k in saved.files}
            mode,period=("local",12) if arm=="local" else (arm.split("_p")[0],int(arm.split("_p")[1])); state=ema(fq,fv); gram=np.zeros((85,85)); cross=np.zeros(85); count=0
            for off in range(0,len(anchors(0,8064)),576):
                rows=anchors(0,8064)[off:off+576]; x=features(fq,fv,rows,data["peers"],period,mode,0,state).reshape(-1,84); ok=fv[rows+3].reshape(-1); design=np.column_stack((np.ones(ok.sum()),x[ok].astype(float)/127)); y=fq[rows+3].reshape(-1)[ok].astype(float)/127; gram+=design.T@design; cross+=design.T@y; count+=len(y)
            theta,_,rank,_=np.linalg.lstsq(gram+np.diag([0.]+[count*.001]*84),cross,rcond=None); w,b,s=qmodel(theta); state=ema(dq,dv); integer=np.empty((4018,NODES),np.int8); floating=np.empty((4018,NODES),np.float32); dev=anchors(0,4032)
            for off in range(0,len(dev),576):
                rows=dev[off:off+576]; x=features(dq,dv,rows,data["peers"],period,mode,8064,state).reshape(-1,84); shape=(len(rows),NODES); integer[off:off+len(rows)]=ipredict(x,w,b,s).reshape(shape); floating[off:off+len(rows)]=np.clip(127*theta[0]+x@theta[1:],0,127).reshape(shape).astype(np.float32)
            retained={"integer":integer,"float":prediction["floating"]}; score=metrics(retained,data["target"],data["eligible"],data["target_rows"])
            proof={"rank_full":rank==85,"theta_max_abs_diff":arraydiff(theta,model["theta"]),"gram_max_abs_diff":arraydiff(gram,model["gram"]),"cross_max_abs_diff":arraydiff(cross,model["cross"]),"count_exact":count==int(model["count"]),"weights_exact":np.array_equal(w,model["W"]),"bias_exact":b==model["bias"],"shift_exact":s==int(model["shift"]),"integer_exact":np.array_equal(integer,prediction["integer"]),"float_max_abs_diff":arraydiff(floating,prediction["floating"]),"metrics_max_abs_diff":mdiff(score,result.get("metrics")),"cost_exact":cost(data,mode,period)==result.get("costs")}
            proof["statistics_within_tolerance"]=proof["theta_max_abs_diff"]<=1e-9 and proof["gram_max_abs_diff"]<=1e-7 and proof["cross_max_abs_diff"]<=1e-7; proof["float_within_tolerance"]=proof["float_max_abs_diff"]<=1e-5; proof["metrics_within_tolerance"]=proof["metrics_max_abs_diff"]<=1e-10
            proof={key:value.item() if isinstance(value,np.generic) else value for key,value in proof.items()}
            report["arms"][arm]={"proofs":proof,"metrics":score,"integer_minus_float_MAE_rawunits":score["integer"]["pooled"]["mae_rawunits"]-score["float"]["pooled"]["mae_rawunits"]}
        checks=[report["proofs"]["prepared_raw_exact"],report["proofs"]["graph_exact"],report["proofs"]["eligibility_count_exact"],all(wire_exact.values()),report["proofs"]["no_reserved_reads"]]+[value for arm in report["arms"].values() for value in arm["proofs"].values() if isinstance(value,bool)]; report["complete"]=bool(all(checks)); report["elapsed_seconds"]=time.monotonic()-started; report["output_artifacts"]=[file_evidence(args.output/'exposure.json',purpose='replay_exposure')];report['versions']={'numpy':np.__version__,'python':sys.version};report['command']=sys.argv
        if len(json.dumps(report,allow_nan=False).encode())>8<<20: raise ValueError("output budget exceeded")
        write_exclusive_json(args.output/"result.json",report); print(json.dumps({"complete":report["complete"],"group":args.group},sort_keys=True))
        if not report['complete']:raise SystemExit(1)
    except Exception as error:
        write_exclusive_json(args.output/"failure.json",{"complete":False,"error":f"{type(error).__name__}: {error}","partial_artifacts_preserved":True,"command":sys.argv}); raise
if __name__=="__main__": main()
