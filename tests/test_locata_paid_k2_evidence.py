import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def test_locata_paid_k2_independent_replay() -> None:
    """Numerically replay all K=2 trajectories from frozen MLP posteriors, not its runner."""
    import ast
    import io
    import subprocess
    import numpy as np
    import pytest

    directory = ROOT / "outputs/p1r_spatial/locata_paid_k2_v1"
    result, archive, table = directory / "analysis.json", directory / "trajectories.npz", directory / "summary.csv"
    if not all(path.is_file() for path in (result, archive, table)):
        pytest.skip("paid K2 artifacts not retained yet")
    def load(item):
        path=Path(item["path"]); path=path if path.is_absolute() else ROOT/path; value=path.read_bytes()
        assert len(value)==item["size_bytes"] and hashlib.sha256(value).hexdigest()==item["sha256"]; return value
    def historic(path, sha, provenance):
        local=ROOT/path
        if local.is_file() and hashlib.sha256(local.read_bytes()).hexdigest()==sha: return True
        try: value=subprocess.check_output(["git","show",f"{provenance['head']}:{path}"],cwd=ROOT,stderr=subprocess.DEVNULL,timeout=5)
        except (OSError, KeyError, subprocess.SubprocessError): return False
        return hashlib.sha256(value).hexdigest()==sha
    def metrics(y,q):
        conf=np.bincount(3*y.astype(np.int64)+q.astype(np.int64),minlength=9).reshape(3,3); den=conf.sum(0)+conf.sum(1); f=np.divide(2*np.diag(conf),den,out=np.zeros(3),where=den!=0)
        return {"accuracy":float((y==q).mean()),"macro_f1":float(f.mean()),"per_class_f1":f.tolist(),"confusion":conf.tolist(),"errors":int(np.count_nonzero(y!=q)),"class_counts":np.bincount(y,minlength=3).tolist()}
    pairs=np.asarray(list(__import__("itertools").combinations(range(15),2)),np.int8); pair_id={tuple(x):i for i,x in enumerate(pairs.tolist())}
    def costs(nodes, ready, emit, readout, switches, compiled, dedup=False):
        active=nodes>=0; width=int(active[0].sum()); calls=int(ready.sum()); reports=int(emit.sum()); readout_calls=2975+reports if dedup else 2975
        readout_macs=12*readout_calls if readout=="stationary_linear" else 0; control=4*width+(0 if compiled else 4*switches)
        return {"sample_values":width*(12000+960*2974),"frontend_calls":calls,"classifier_calls":calls,"classifier_macs":23264*calls,"readout_calls":readout_calls,"readout_macs":readout_macs,"total_declared_macs":23264*calls+readout_macs,"posterior_bytes":12*reports,"control_bytes":control,"total_declared_payload_bytes":12*reports+control,"activation_events":width+switches,"switches":switches,"cold_node_steps":int((active&~ready).sum()),"calibration_parameter_bytes":184*((2 if dedup else 1) if readout=="stationary_linear" else 0),"sender_class_cache_bytes":int(dedup)}
    def pair_run(single, pair, states, readout, compiled):
        nodes=np.repeat(pairs[states],50,axis=0)[:2975]; age=np.empty((2975,2),np.uint8); ready=np.empty((2975,2),bool); prediction=np.empty(2975,np.uint8); ages={}; previous=set(); switches=0
        if np.all(states==states[0]):
            age.fill(10); ready.fill(True); emit=ready.copy(); prediction[:]=pair[:,int(states[0])]
            return nodes,age,ready,emit,prediction,costs(nodes,ready,emit,readout,0,compiled)
        for t,current in enumerate(nodes):
            now=set(map(int,current))
            if t and now!=previous: assert len(now&previous)==1; switches+=1
            ages={node:10 if t==0 else min(10,ages[node]+1) if node in ages else 1 for node in now}
            age[t]=[ages[int(node)] for node in current]; ready[t]=age[t]>=10
            prediction[t]=pair[t,int(states[t//50])] if ready[t].sum()==2 else single[t,int(current[ready[t]][0])]
            previous=now
        emit=ready.copy(); return nodes,age,ready,emit,prediction,costs(nodes,ready,emit,readout,switches,compiled)
    def single_run(single,node,readout,dedup):
        prediction=single[:,node].copy(); nodes=np.full((2975,2),-1,np.int8); nodes[:,0]=node; age=np.zeros((2975,2),np.uint8); age[:,0]=10; ready=nodes>=0; emit=ready.copy()
        if dedup: emit[1:,0]=prediction[1:]!=prediction[:-1]
        return nodes,age,ready,emit,prediction,costs(nodes,ready,emit,readout,0,True,dedup)
    def oracle_tables(single,pair,y):
        blocks=[(s,min(2975,s+50)) for s in range(0,2975,50)]; initial=np.empty((105,3),np.int64); end=blocks[0][1]; initial[:,0]=(pair[:end]!=y[:end,None]).sum(0); initial[:,1]=24*end+8; initial[:,2]=0
        edge=np.full((len(blocks)-1,105,105,3),(-1,0,0),np.int64)
        for b,(start,end) in enumerate(blocks[1:]):
            cold=min(9,end-start)
            for old,oldpair in enumerate(pairs):
                for new,newpair in enumerate(pairs):
                    overlap=set(map(int,oldpair))&set(map(int,newpair))
                    if old==new or len(overlap)==1:
                        change=old!=new; retain=next(iter(overlap)) if change else 0
                        errors=((single[start:start+cold,retain]!=y[start:start+cold]).sum()+(pair[start+cold:end,new]!=y[start+cold:end]).sum()) if change else (pair[start:end,new]!=y[start:end]).sum()
                        edge[b,old,new]=(errors,12*(2*(end-start)-cold)+4 if change else 24*(end-start),int(change))
        return initial,edge
    def oracle_backward_objective(initial,edges):
        """Independent backward tuple recursion; no producer forward-DP reuse."""
        future=np.zeros((105,3),np.int64)
        for edge in edges[::-1]:
            prior=np.full((105,3),np.iinfo(np.int64).max,np.int64)
            for source in range(105):
                choices=[tuple((edge[source,destination]+future[destination]).tolist()) for destination in range(105) if edge[source,destination,0]>=0]
                prior[source]=min(choices)
            future=prior
        best=min(tuple((initial[state]+future[state]).tolist()) for state in range(105))
        return {"errors":int(best[0]),"tx_bytes":int(best[1]),"switches":int(best[2])}

    report=json.loads(result.read_bytes()); assert report["complete"] and report["schema"]=="autorole.locata_paid_k2.v1"
    assert report["source_pcm_opened"] is False and report["recording2_opened"] is False and report["recording3_opened"] is False and report["model_training"] is False and report["provenance_before"]==report["provenance_after"]
    modules={"runner":"scripts/data/run_locata_paid_k2.py","oracle":"scripts/data/locata_k2_oracle.py","linear":"scripts/data/run_locata_linear_convergence.py","learned":"scripts/data/run_locata_learned_fusion.py","paid_runner":"scripts/data/run_locata_paid_k1.py","paid_pilot":"scripts/data/run_locata_activity_pilot.py","paid_fusion":"scripts/data/analyze_locata_fusion.py","paid_source":"src/autorole/data/locata_audio_source.py","paid_oracle":"scripts/data/locata_k1_oracle.py"}
    for key,path in modules.items(): assert report["module_sha256_before"][key]==report["module_sha256_after"][key] and historic(path,report["module_sha256_before"][key],report["provenance_before"])
    ledger={row["id"]:row for row in (json.loads(line) for line in (ROOT/"EXPERIMENT_INDEX.jsonl").read_text().splitlines())}; entry=ledger["autorole-p1r-locata-paid-k2-v1-20261025"]
    for item in entry["artifacts"]: load(item)
    assert entry["raw_result"]==str(result.relative_to(ROOT)) and entry["raw_result_sha256"]==hashlib.sha256(result.read_bytes()).hexdigest()
    assert report["npz_artifact"]=={"path":str(archive.absolute()),"sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),"size_bytes":archive.stat().st_size}
    assert report["csv_artifact"]=={"path":str(table.absolute()),"sha256":hashlib.sha256(table.read_bytes()).hexdigest(),"size_bytes":table.stat().st_size}
    inp=report["input"]; manifest_path=Path(inp["manifest"]); manifest_path=manifest_path if manifest_path.is_absolute() else ROOT/manifest_path
    assert inp["sha256"]=="05e46fb3e1bfea9f6b8b1835fa50925ba55720a39acd1bcdb3e8375191093803" and hashlib.sha256(manifest_path.read_bytes()).hexdigest()==inp["sha256"]
    manifest=json.loads(manifest_path.read_bytes()); assert manifest["complete"] and inp["chunks"]==manifest["chunks"]
    labels=[]; cuts=[]; pp=[]; first=None
    for index,chunk in enumerate(inp["chunks"]):
        trace=json.loads(load(chunk["report"])); assert trace["complete"] and trace["npz_artifact"]==chunk["npz_artifact"]
        if first is None: first=trace
        else:
            assert trace["previous_binding"]["sha256"]==inp["chunks"][index-1]["report"]["sha256"] and trace["previous_binding"]["npz_artifact"]==inp["chunks"][index-1]["npz_artifact"]
            for key in ("input","source_verification","model_bindings","semantic_bindings"): assert trace[key]==first[key]
        with np.load(io.BytesIO(load(chunk["npz_artifact"])),allow_pickle=False) as z: labels.append(z["labels"]); cuts.append(z["cuts"]); pp.append(z["mlp_posterior"])
    labels=np.concatenate(labels); cuts=np.concatenate(cuts); p=np.concatenate(pp); assert inp["identity"]=={k:first[k] for k in ("input","source_verification","model_bindings","semantic_bindings")} and np.array_equal(cuts,12000+960*np.arange(2975))
    assert labels.shape==(2975,) and labels.dtype==np.uint8 and np.all(labels<3) and p.shape==(2975,15,3) and p.dtype==np.float32 and np.isfinite(p).all()
    np.testing.assert_allclose(p.astype(np.float64).sum(axis=-1),1.,atol=1e-6,rtol=0)
    binding=report["linear_binding"]; assert binding["sha256"]=="be267f44fc65f7b2d9cc3575302d9f5f239cfd4d2550d39c6bdab0ccc8980fdf" and binding["npz_artifact"]["sha256"]=="19f3f04ac4999809cf9134e6fdfab1efe0c9f219467358e3ddaf1fc2bb7411f5"
    fit=json.loads(load({"path":binding["report"],"sha256":binding["sha256"],"size_bytes":Path(binding["report"]).stat().st_size})); assert fit["complete"] and binding["fit_provenance"]==fit["provenance_before"] and binding["optimizer"]==fit["optimizer"]
    assert fit["model_training"] is True and fit["optimizer"]["success"] is True and fit["optimizer"]["gradient_infinity"]<=1e-5
    assert binding["npz_artifact"]==fit["npz_artifact"]
    for key,path in (("runner","scripts/data/run_locata_linear_convergence.py"),("learned","scripts/data/run_locata_learned_fusion.py"),("fusion","scripts/data/analyze_locata_fusion.py")):
        assert fit[f"{key}_sha256_before"]==fit[f"{key}_sha256_after"] and historic(path,fit[f"{key}_sha256_before"],fit["provenance_before"])
    with np.load(io.BytesIO(load(binding["npz_artifact"])),allow_pickle=False) as z: model={k:z[k] for k in z.files}
    for key,shape in (("mean",(4,)),("std",(4,)),("parameter_0",(4,3)),("parameter_1",(3,))): assert model[key].shape==shape and model[key].dtype==np.float64 and np.isfinite(model[key]).all()
    assert np.all(model["std"]>0)
    raw_single=np.empty((2975,15),np.uint8); raw_pair=np.empty((2975,105),np.uint8); lin_single=np.empty_like(raw_single); lin_pair=np.empty_like(raw_pair)
    for nodes in [*(tuple([i]) for i in range(15)),*(tuple(x) for x in pairs.tolist())]:
        active=p[:,nodes,:]; kind,index=("single",nodes[0]) if len(nodes)==1 else ("pair",pair_id[nodes]); raw=(active.astype(np.float64).mean(1)).argmax(1).astype(np.uint8); feature=np.column_stack((active.astype(np.float64).mean(1),np.full(len(p),np.log(len(nodes))/np.log(15))))
        linear=(((feature-model["mean"])/model["std"])@model["parameter_0"]+model["parameter_1"]).argmax(1).astype(np.uint8)
        (raw_single if kind=="single" else raw_pair)[:,index]=raw; (lin_single if kind=="single" else lin_pair)[:,index]=linear
    with np.load(archive,allow_pickle=False) as z: saved={k:z[k] for k in z.files}
    assert len(saved)==1389
    actual_cuts,actual_labels,actual_pairs=saved.pop("cuts"),saved.pop("labels"),saved.pop("pairs")
    assert actual_cuts.dtype==np.int64 and actual_labels.dtype==np.uint8 and actual_pairs.dtype==np.int8
    np.testing.assert_array_equal(actual_cuts,cuts); np.testing.assert_array_equal(actual_labels,labels); np.testing.assert_array_equal(actual_pairs,pairs)
    tables={"raw_mean":(raw_single,raw_pair),"stationary_linear":(lin_single,lin_pair)}; summaries={(r["readout"],r["policy"]):r for r in report["summaries"]}; assert len(summaries)==276
    compiled=np.asarray([pair_id[0,1+i%14] for i in range(60)],np.int16); direct=[pair_id[0,1]]; cursor=2
    for start in range(50,2975,50):
        old=pairs[direct[-1]].tolist(); keep=min(old,key=lambda n:(-float(p[start-1,n].max()),n))
        while cursor in old: cursor=(cursor+1)%15
        scout,cursor=cursor,(cursor+1)%15; direct.append(pair_id[tuple(sorted((keep,scout)))])
    direct=np.asarray(direct,np.int16); expected_bounds={}
    for readout,(single,pair) in tables.items():
        for suffix,value,dtype,shape in (("single_table",single,np.uint8,(2975,15)),("pair_table",pair,np.uint8,(2975,105))): actual=saved.pop(readout+"__"+suffix); assert actual.dtype==dtype and actual.shape==shape; np.testing.assert_array_equal(actual,value)
        initial,edges=oracle_tables(single,pair,labels); objective=oracle_backward_objective(initial,edges); states=saved.pop(readout+"__oracle_states"); assert states.dtype==np.int16 and states.shape==(60,) and np.all((states>=0)&(states<105))
        for policy,run in [(f"static_pair_n{a}_n{b}",pair_run(single,pair,np.full(60,i,np.int16),readout,True)) for i,(a,b) in enumerate(pairs)]+[(f"static_single_{kind}_n{node}",single_run(single,node,readout,kind=="dedup")) for node in range(15) for kind in ("full","dedup")]+[("compiled_anchor",pair_run(single,pair,compiled,readout,True)),("direct_retention",pair_run(single,pair,direct,readout,False)),("hindsight_pair",pair_run(single,pair,states,readout,False))]:
            nodes,age,ready,emit,prediction,cost=run; prefix=readout+"__"+policy+"__"
            for name,value,dtype in (("nodes",nodes,np.int8),("age",age,np.uint8),("ready",ready,bool),("emit",emit,bool),("prediction",prediction,np.uint8)):
                observed=saved.pop(prefix+name); assert observed.dtype==dtype and observed.shape==value.shape; np.testing.assert_array_equal(observed,value)
            row=summaries[readout,policy]; family=("static_pair" if policy.startswith("static_pair") else "static_single_dedup" if "dedup" in policy else "static_single_full" if policy.startswith("static_single") else policy)
            assert row=={"readout":readout,"policy":policy,"family":family,"initial_nodes":[int(x) for x in nodes[0] if x>=0],**metrics(labels,prediction),**cost, "legal_utility_flag":row["legal_utility_flag"]}
        oracle_row=summaries[readout,"hindsight_pair"]; assert {"errors":oracle_row["errors"],"tx_bytes":oracle_row["total_declared_payload_bytes"],"switches":oracle_row["switches"]}==objective
        min_static=min(summaries[readout,f"static_pair_n{a}_n{b}"]["errors"] for a,b in pairs); expected_bounds[readout]={"min_fixed_pair_errors":min_static,**objective,"error_gain":min_static-objective["errors"],"byte_optimality_only_explicit_commands":True}
    assert not saved and report["oracle_bounds"]==expected_bounds
    axes=("sample_values","frontend_calls","total_declared_macs","total_declared_payload_bytes","activation_events","calibration_parameter_bytes")
    for row in report["summaries"]:
        assert row["sample_values"]<=5734080 and row["frontend_calls"]<=5950 and row["classifier_calls"]<=5950
        assert row["total_declared_macs"]<=138456500 and row["total_declared_payload_bytes"]<=71408
    static=[row for row in report["summaries"] if row["family"] in {"static_pair","static_single_full","static_single_dedup"}]
    best=min(static,key=lambda r:(-r["macro_f1"],-r["accuracy"],-r["per_class_f1"][1],tuple(r["initial_nodes"]),("raw_mean","stationary_linear").index(r["readout"]),int(r["family"]=="static_single_dedup"),r["policy"]))
    legal=[row for row in report["summaries"] if row["family"]!="hindsight_pair"]; eligible=[]
    for row in report["summaries"]:
        qualifies=row["family"] in {"compiled_anchor","direct_retention"} and row["macro_f1"]>best["macro_f1"]+.01 and row["accuracy"]>=best["accuracy"] and row["per_class_f1"][1]>=best["per_class_f1"][1]
        dominated=any(other is not row and all(a>=b for a,b in zip((other["macro_f1"],other["accuracy"],other["per_class_f1"][1]),(row["macro_f1"],row["accuracy"],row["per_class_f1"][1]))) and all(other[key]<=row[key] for key in axes) and (any(a>b for a,b in zip((other["macro_f1"],other["accuracy"],other["per_class_f1"][1]),(row["macro_f1"],row["accuracy"],row["per_class_f1"][1]))) or any(other[key]<row[key] for key in axes)) for other in legal)
        assert row["legal_utility_flag"] is bool(qualifies and not dominated)
        if row["legal_utility_flag"]: eligible.append(f"{row['readout']}:{row['policy']}")
    assert report["gate"]=={"best_static":{key:best[key] for key in ("readout","policy","macro_f1","accuracy","per_class_f1")},"eligible":eligible,"legal_information_utility":bool(eligible),"macro_f1_is_not_oracle_objective":True,"compiled_positive_is_not_role_necessity":True}
    assert report["contract"]=={"lease_steps":50,"history_intervals":10,"initial_samples_per_active_node":12000,"action_before_current_outcome":True,"inactive_buffers_discarded":True,"base_posterior_bytes":12,"activation_command_bytes_per_node":4,"sender_receiver_linear_macs_per_call":12,"environment_tables_not_free_controller_input":True,"k1_dedup_class_only_not_confidence":True,"ideal_zero_delay_reliable_payload_proxy_not_physical_energy":True,"readout_cost_sums_sender_and_receiver":True,"pareto_cost_axes":list(axes)}
    with table.open(newline="") as f: csvrows=list(csv.DictReader(f))
    with table.open(newline="") as f: header=next(csv.reader(f))
    assert len(csvrows)==276 and len(set(header))==len(header)
    for text in csvrows:
        row=summaries[text["readout"],text["policy"]]
        for key,value in row.items(): assert ast.literal_eval(text[key])==value if not isinstance(value,str) else text[key]==value
