"""Causal per-trial histories and equal node-trial classification scoring."""
from __future__ import annotations
import numpy as np

def history_rows(cheap,heavy=None,width=4):
    cheap=np.asarray(cheap);heavy=None if heavy is None else np.asarray(heavy)
    if type(width) is not int or width<1 or cheap.ndim!=2 or len(cheap)<width or not np.isfinite(cheap).all():
        raise ValueError('window arrays or history width')
    if heavy is not None and (heavy.ndim!=2 or len(heavy)!=len(cheap) or not np.isfinite(heavy).all()):
        raise ValueError('heavy window arrays')
    step=cheap if heavy is None else np.concatenate((cheap,heavy),axis=1)
    return np.asarray([step[i-width+1:i+1].reshape(-1) for i in range(width-1,len(step))],np.float64)

def history_metadata(ends,width=4):
    ends=np.asarray(ends)
    if ends.ndim!=1 or len(ends)<width or not np.array_equal(ends,np.arange(1,len(ends)+1)*100000):
        raise ValueError('contiguous local closed window ends')
    return ends[width-1:].copy()

def trial_weights(labels):
    labels=np.asarray(labels)
    if labels.ndim!=1 or not len(labels):raise ValueError('labels')
    return np.ones(len(labels),np.float64)/len(labels)

def confusion(y,p,n_classes=6,weights=None):
    y=np.asarray(y);p=np.asarray(p);w=trial_weights(y) if weights is None else np.asarray(weights,float)
    if y.dtype.kind not in 'iu' or p.shape!=(len(y),n_classes) or not len(y) or np.any((y<0)|(y>=n_classes)):
        raise ValueError('classification arrays')
    if not np.isfinite(p).all() or np.any(p<0) or not np.allclose(p.sum(1),1,atol=1e-12,rtol=0) or w.shape!=y.shape or not np.isfinite(w).all() or np.any(w<0):
        raise ValueError('probabilities or weights')
    cm=np.zeros((n_classes,n_classes),float);np.add.at(cm,(y,p.argmax(1)),w);return cm

def macro_f1(cm):
    den=cm.sum(0)+cm.sum(1)
    return float(np.mean(np.divide(2*np.diag(cm),den,out=np.zeros(len(cm)),where=den>0)))

def trial_nll(y,p,floor=1e-12,*,n_classes=6):
    confusion(y,p,n_classes=n_classes)
    return float(-np.log(np.maximum(p[np.arange(len(y)),y],floor)).mean())

def score(y,p,trials,*,n_classes=6):
    y=np.asarray(y);p=np.asarray(p);trials=np.asarray(trials)
    if isinstance(n_classes,(bool,np.bool_)) or not isinstance(n_classes,(int,np.integer)) or not 2<=n_classes<=32:raise ValueError('class count')
    if trials.shape!=y.shape:raise ValueError('node-trial row identities')
    values=[];cm=np.zeros((n_classes,n_classes));units={}
    for t in sorted(set(trials.tolist())):
        z=trials==t
        if len(np.unique(y[z]))!=1:raise ValueError('trial gesture must be constant')
        nll=trial_nll(y[z],p[z],n_classes=n_classes);values.append(nll);cm+=confusion(y[z],p[z],n_classes=n_classes)
        units[str(t)]=dict(NLL_nats=nll,rows=int(z.sum()),label=int(y[z][0]))
    if not values:raise ValueError('empty evaluation')
    return dict(trial_NLL_nats=float(np.mean(values)),macroF1=macro_f1(cm),
                confusion=cm.tolist(),node_trials=len(values),per_node_trial=units)
