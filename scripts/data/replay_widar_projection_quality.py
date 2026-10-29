#!/usr/bin/env python3
"""Independent arithmetic replay of each frozen matched Widar projection-quality head."""
from __future__ import annotations

import argparse, json, resource, sys, time
from pathlib import Path
import numpy as np
from autorole.utils.provenance import file_evidence, repository_state, verify_file_evidence, write_exclusive_json
from fit_widar_projection_quality import CONFIG, BASE, MODES, ARMS, load_sources

ROOT = Path(__file__).resolve().parents[2]
CASES = tuple(f"{f}_{a}" for f in ("f12", "f21") for a in ARMS)
VALUE = np.asarray((6, 7, 8, 12)); COUNT = np.asarray((3, 4, 5, 0))

def req(ok, message):
    if not ok: raise ValueError(message)

def plain(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, dict): return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [plain(v) for v in x]
    return x

def close(a, b, label):
    if isinstance(a, dict):
        req(isinstance(b, dict) and set(a) == set(b), label + " keys")
        for k in a: close(a[k], b[k], label + "." + str(k))
    elif isinstance(a, (list, tuple)):
        req(isinstance(b, (list, tuple)) and len(a) == len(b), label + " length")
        for x, y in zip(a, b): close(x, y, label + "[]")
    elif isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        req(abs(float(a) - float(b)) <= 1e-12, label)
    else: req(a == b, label)

def softmax(x):
    z = x - x.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def objective(theta, phi, y, weights, ridge):
    design = np.column_stack((phi, np.ones(len(phi))))
    logits = design @ theta; z = logits - logits.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    loss = float(-np.mean(weights[y] * logp[np.arange(len(y)), y]) + .5 * ridge * np.sum(theta * theta))
    residual = np.exp(logp); residual[np.arange(len(y)), y] -= 1
    return loss, design.T @ (residual * weights[y, None] / len(y)) + ridge * theta

def quantize(theta, phi):
    W = theta[:-1]; maximum = float(np.abs(W).max()); ws = maximum / 127 if maximum else 1 / 127; ins = 1 / 127
    qx = np.rint(np.clip(phi, -1, 1) / ins).astype(np.int8)
    qW = np.clip(np.rint(W / ws), -127, 127).astype(np.int8)
    scaled_bias=theta[-1]/(ins*ws)
    req(np.isfinite(scaled_bias).all() and np.all((scaled_bias>=np.iinfo(np.int32).min)&(scaled_bias<=np.iinfo(np.int32).max)),"int32 bias before cast")
    bias = np.rint(scaled_bias).astype(np.int32)
    bound = np.abs(bias.astype(np.int64)) + 127 * np.abs(qW.astype(np.int64)).sum(0)
    req(np.all(bound <= np.iinfo(np.int32).max), "int32 accumulator bound")
    value = qx.astype(np.int64) @ qW.astype(np.int64) + bias.astype(np.int64)
    req(np.all((value >= np.iinfo(np.int32).min) & (value <= np.iinfo(np.int32).max)), "int32 accumulation")
    return qx, qW, bias, ins, ws, value.astype(np.int32)

def score(y, p, trials):
    req(y.shape == trials.shape and p.shape == (len(y), 6), "metric shapes")
    req(np.isfinite(p).all() and np.all(p>=0) and np.allclose(p.sum(1),1,rtol=0,atol=1e-12),"metric probabilities")
    cm = np.zeros((6, 6)); values = []; per = {}
    for name in sorted(set(trials.tolist())):
        ix = trials == name; label = y[ix]; probability = p[ix]
        req(len(np.unique(label)) == 1, "one class per node trial")
        nll = float(-np.log(np.maximum(probability[np.arange(len(label)), label], 1e-12)).mean())
        values.append(nll); np.add.at(cm, (label, probability.argmax(1)), 1 / len(label))
        per[str(name)] = dict(NLL_nats=nll, rows=int(ix.sum()), label=int(label[0]))
    den = cm.sum(0) + cm.sum(1); f1 = np.divide(2 * np.diag(cm), den, out=np.zeros(6), where=den > 0)
    return dict(trial_NLL_nats=float(np.mean(values)), macroF1=float(f1.mean()), confusion=cm.tolist(), node_trials=len(values), per_node_trial=per)

def rows(group, fold, arm, split):
    req(split in ("train", "assess") and fold in ("f12", "f21") and arm in ARMS, "fixed case")
    rep = (1 if fold == "f12" else 2) if split == "train" else (2 if fold == "f12" else 1)
    mode = {"incoherent": 0, "uniform": 1, "pca": 2 if fold == "f12" else 3}.get(arm)
    X=[]; y=[]; reps=[]; rec=[]; trials=[]; whole=[]; ends=[]
    for i, meta in enumerate(group["units"]):
        req(meta["repetition"] == rep and 1 <= meta["gesture"] <= 6 and meta["receiver"] in (1, 2), "unit metadata")
        cheap = group["cheap"][i]; heavy = None if arm == "cheap" else group["heavy"][mode, i]
        req(cheap.dtype == np.int32 and cheap.shape == (10, 13) and (heavy is None or (heavy.dtype == np.int8 and heavy.shape == (10, 16))), "cache shape")
        step = cheap.astype(np.float64) if heavy is None else np.concatenate((cheap, heavy), 1).astype(np.float64)
        ref = cheap[0, VALUE].astype(np.float64); flags = (cheap[0, COUNT] > 0).astype(np.float64)
        unit = np.asarray([np.concatenate((step[e-3:e+1].reshape(-1), ref, flags)) for e in range(3, 10)])
        if split == "assess": unit = unit[-1:]; chosen = [10]
        else: chosen = list(range(4, 11))
        X.append(unit); n=len(unit); y += [meta["gesture"] - 1] * n; reps += [rep] * n; rec += [meta["receiver"]] * n
        trials += [meta["trial_id"] + "_r" + str(meta["receiver"])] * n; whole += [meta["trial_id"]] * n; ends += [e * 100000 for e in chosen]
    result = dict(X=np.vstack(X), labels=np.asarray(y, np.int64), repetitions=np.asarray(reps, np.int8), receivers=np.asarray(rec, np.int8), trials=np.asarray(trials), whole_trials=np.asarray(whole), window_ends_us=np.asarray(ends, np.int64))
    req(result["X"].shape == ((84 if split == "train" else 12), 60 if arm == "cheap" else 124), "fixed row layout")
    return result

def static_rows(group, fold, arm):
    mode = {"incoherent": 0, "uniform": 1, "pca": 2 if fold == "f12" else 3}.get(arm); out=[]
    for i, cheap in enumerate(group["cheap"]):
        step = cheap[-4:] if arm == "cheap" else np.concatenate((cheap[-4:], group["heavy"][mode, i, -4:]), 1)
        out.append(np.concatenate((step.ravel(), cheap[0, VALUE], (cheap[0, COUNT] > 0).astype(np.uint8))))
    return np.asarray(out, np.float64)

def binding(path, purpose, into):
    item=file_evidence(path, purpose=purpose); into.append(item); return item

def fit_artifacts(case, bindings):
    folder=BASE / "fits" / case; report=json.loads((folder / "result.json").read_text()); binding(folder / "result.json", "completed matched quality fit", bindings)
    req(report.get("complete") is True and report.get("case") == case and report.get("config", {}).get("sha256") == file_evidence(CONFIG, purpose="config")["sha256"], "completed fixed fit")
    req(report.get("optimization_gate") and report.get("C_accumulator_parity") and report.get("static_endpoint_parity"), "producer numerical gates")
    for item in report.get("artifacts", []): verify_file_evidence(item)
    names={Path(x["path"]).name for x in report.get("artifacts", [])}; req({"float_model.npz", "quantized_model.npz", "arrays.npz", "optimization.json", "cacc.bin"} <= names, "required artifacts")
    return folder, report

def replay(data, case, bindings):
    fold, arm=case.split("_"); folder, saved=fit_artifacts(case, bindings)
    def archive(name):
        binding(folder/name, "saved "+name, bindings)
        with np.load(folder/name, allow_pickle=False) as z: return {k:z[k].copy() for k in z.files}
    model=archive("float_model.npz"); qmodel=archive("quantized_model.npz"); stored=archive("arrays.npz")
    binding(folder/"optimization.json", "saved optimizer diagnostics", bindings); opt=json.loads((folder/"optimization.json").read_text())
    binding(folder/"cacc.bin", "saved C accumulators", bindings)
    req(opt['success'] and opt['basis']=='linear' and opt['n_classes']==6 and opt['ridge']==.001,"fixed successful optimizer")
    req((folder/'kernel.c').read_bytes()==(ROOT/'src/autorole/models/int8_head.c').read_bytes(),"retained C source identity")
    trainrep=data["config"]["folds"][fold]["train_repetition"]; assessrep=3-trainrep
    a=rows(data["repetitions"][trainrep], fold, arm, "train"); b=rows(data["repetitions"][assessrep], fold, arm, "assess")
    X=np.vstack((a["X"],b["X"])); y=np.concatenate((a["labels"],b["labels"])); mask=np.arange(96)<84
    meta={k:np.concatenate((a[k], b[k])) for k in ("repetitions", "receivers", "trials", "whole_trials", "window_ends_us")}
    static=static_rows(data["repetitions"][assessrep], fold, arm)
    for k,v in dict(rawX=X,labels=y,static_qx=stored["static_qx"],static_acc=stored["static_acc"],**meta).items():
        if k not in ("static_qx", "static_acc"): req(k in stored and np.array_equal(v,stored[k]), "reconstructed "+k)
    theta=model["theta"].astype(np.float64); mean=model["mean"].astype(np.float64); std=model["std"].astype(np.float64); weights=model["class_weights"].astype(np.float64)
    counts=np.bincount(y[mask],minlength=6); req(theta.shape==(X.shape[1]+1,6) and np.array_equal(mean,a["X"].mean(0)) and np.array_equal(std,np.maximum(a["X"].std(0),1e-6)) and np.array_equal(weights,84/(6*counts)), "training-only scalers and weights")
    phi=np.clip((X-mean)/std,-6,6)/6; loss,grad=objective(theta,phi[mask],y[mask],weights,data["config"]["models"]["ridge"]); gap=float(np.sum(grad*grad)/(2*data["config"]["models"]["ridge"]))
    close(loss,opt["final_objective"],"objective"); close(float(np.linalg.norm(grad)),opt["gradient_norm"],"gradient"); close(gap,saved["gap_upper_bound"],"gap"); req(gap<=1e-8,"optimizer diagnostic gate")
    qx,W,bias,ins,ws,acc=quantize(theta,phi); pfloat=softmax(np.column_stack((phi,np.ones(96)))@theta); pint8=softmax(acc.astype(np.float64)*ins*ws)
    sq,sW,sbias,sins,sws,sa=quantize(theta,np.clip((static-mean)/std,-6,6)/6)
    req(np.array_equal(W,sW) and np.array_equal(bias,sbias) and ins==sins and ws==sws and np.array_equal(static,b["X"]),"static suffix construction")
    req(np.array_equal(qx,stored["qx"]) and np.array_equal(acc,stored["acc"]) and np.array_equal(sq,stored["static_qx"]) and np.array_equal(sa,stored["static_acc"]),"all quantized arrays")
    req(np.array_equal(W,qmodel["W"]) and np.array_equal(bias,qmodel["bias"]) and float(qmodel["input_scale"])==ins and float(qmodel["weight_scale"])==ws,"quantized tensors")
    req(np.allclose(pfloat,stored["pfloat"],rtol=0,atol=1e-12) and np.allclose(pint8,stored["pint8"],rtol=0,atol=1e-12),"probabilities")
    req((folder/"cacc.bin").read_bytes()==acc.astype("<i4").tobytes(),"every C accumulator byte")
    metrics={}
    for role,ix in (("TRAIN",mask),("ASSESS",~mask)):
        metrics[role]={kind:score(y[ix],p[ix],meta["trials"][ix]) for kind,p in (("float",pfloat),("int8",pint8),("uniform",np.full_like(pfloat,1/6)))}
        metrics[role]["per_receiver"]={str(r):{kind:score(y[ix&(meta["receivers"]==r)],p[ix&(meta["receivers"]==r)],meta["trials"][ix&(meta["receivers"]==r)]) for kind,p in (("float",pfloat),("int8",pint8))} for r in (1,2)}
    guard=dict(NLL_increase_nats=metrics["ASSESS"]["int8"]["trial_NLL_nats"]-metrics["ASSESS"]["float"]["trial_NLL_nats"],macroF1_loss=metrics["ASSESS"]["float"]["macroF1"]-metrics["ASSESS"]["int8"]["macroF1"]); guard["passed"]=bool(guard["NLL_increase_nats"]<=.01 and guard["macroF1_loss"]<=.01)
    close(metrics,saved["metrics"],"metrics"); close(guard,saved["int8_guard"],"guard")
    return dict(case=case,fold=fold,arm=arm,complete=True,classifier_fits=0,dimension=int(X.shape[1]),train_rows=84,assess_rows=12,train_node_trials=12,assess_node_trials=12,train_whole_trials=6,assess_whole_trials=6,train_repetition=trainrep,assess_repetition=assessrep,optimization=dict(objective=loss,gradient_norm=float(np.linalg.norm(grad)),gap_upper_bound=gap),int8_guard=guard,metrics=metrics,flags=dict(rows_exact=True,train_only_scalers=True,objective_gradient_gap_exact=True,quantized_tensors_RNE_int32_exact=True,all_C_accumulator_bytes_exact=True,static_suffix_endpoint_parity=True,metrics_exact=True),source_bindings=data["input_bindings"]+[x for x in bindings if x not in data["input_bindings"]])

def review(bindings):
    folds={}; allguards=[]
    for fold in ("f12","f21"):
        reports={}
        for arm in ARMS:
            p=BASE/"replay"/(fold+"_"+arm)/"result.json"; binding(p,"independent case replay",bindings); r=json.loads(p.read_text()); req(r.get("complete") and r.get("all_required_proofs_complete") and all(r['flags'].values()) and r.get("case")==fold+"_"+arm,"completed replay case"); reports[arm]=r; allguards.append(r["int8_guard"]["passed"])
        arms={a:r["metrics"]["ASSESS"]["int8"] for a,r in reports.items()}; pca=arms["pca"]; flags={"PCA_macroF1":pca["macroF1"]>=.4}; contrasts={}
        for arm in ("cheap","incoherent","uniform"):
            c=arms[arm]; gain=c["trial_NLL_nats"]-pca["trial_NLL_nats"]; f1loss=c["macroF1"]-pca["macroF1"]; pairs=[]
            ids=sorted(t.rsplit("_r",1)[0] for t in pca["per_node_trial"] if t.endswith("_r1")); req(len(ids)==6,"six whole trial pairs")
            for trial in ids:
                cn=float(np.mean([c["per_node_trial"][trial+"_r"+str(r)]["NLL_nats"] for r in (1,2)])); pn=float(np.mean([pca["per_node_trial"][trial+"_r"+str(r)]["NLL_nats"] for r in (1,2)])); pairs.append(dict(whole_trial=trial,control_NLL_nats=cn,pca_NLL_nats=pn,gain_nats=cn-pn))
            req(abs(np.mean([x["gain_nats"] for x in pairs])-gain)<=1e-12,"paired contrast mean")
            contrasts[arm]=dict(NLL_gain_nats=gain,macroF1_loss=f1loss,paired_whole_trials=pairs); flags[arm+"_NLL_gain"]=gain>=.05; flags[arm+"_F1_loss"]=f1loss<=.02
        folds[fold]=dict(arms=arms,contrasts=contrasts,flags=flags)
    support=all(all(x["flags"].values()) for x in folds.values()) and all(allguards)
    result=dict(folds=folds,classifier_fits=0,all8_int8_guard=all(allguards),primary_support=support,assessment_node_trials_per_fold=12,assessment_whole_trials_per_fold=6,independent_population_confirmation=False,decision="EXPLORATORY_SUPPORT_ONLY_SEPARATE_DEVELOPMENT_JUSTIFICATION_REQUIRED" if support else "CLOSE_THIS_COHERENT_PROJECTION_QUALITY_OPPORTUNITY_NO_RESCUE",limitations="Same consumed12wholetrials onecontext, no populationCI or newheldout; uniform success cannot rescue failed PCA.")
    path=BASE/'review/result.json';binding(path,'producer decision to verify',bindings);producer=json.loads(path.read_text());req(producer['complete'],'complete producer review')
    for key in ('folds','all8_int8_guard','primary_support','assessment_node_trials_per_fold','assessment_whole_trials_per_fold','independent_population_confirmation','decision'):
        close(result[key],producer[key],'producer review.'+key)
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__); sub=ap.add_subparsers(dest="stage",required=True); p=sub.add_parser("case"); p.add_argument("fold",choices=("f12","f21")); p.add_argument("arm",choices=ARMS); sub.add_parser("review"); args=ap.parse_args()
    case=args.fold+"_"+args.arm if args.stage=="case" else None; out=BASE/"replay"/(case if case else "review"); req(not out.exists(),"append-only replay output"); out.mkdir(parents=True)
    started=time.monotonic(); head,dirty=repository_state(ROOT); bindings=[]; result=dict(schema="autorole.widar-projection-quality-independent-replay.v1",stage=args.stage,case=case,complete=False,all_required_proofs_complete=False,provenance=dict(commit=head,git_status=dirty.splitlines(),argv=sys.argv),new_network_requests=0,new_raw_CSI_decodes=0,old_classifier_parameter_archives_opened=0,original_DEV_or_challenge_NPZ_opened=0,source_bindings=bindings)
    try:
        if case: result.update(replay(load_sources(),case,bindings)); result["all_required_proofs_complete"]=result["complete"]
        else: result.update(review(bindings)); result["all_required_proofs_complete"]=True; result["complete"]=True
    except Exception as error: result["terminal_error"]=type(error).__name__+": "+str(error)
    result["elapsed_seconds"]=time.monotonic()-started; result["peak_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if result["elapsed_seconds"]>25: result.update(complete=False,all_required_proofs_complete=False,terminal_error="StageBudgetExceeded")
    write_exclusive_json(out/"result.json",plain(result)); print(json.dumps({k:result.get(k) for k in ("complete","case","primary_support","terminal_error")})); return 0 if result["complete"] else 1

if __name__=="__main__": raise SystemExit(main())
