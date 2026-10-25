"""Pure deterministic LOCATA future-local-error forecast primitives; no I/O or actors."""
import numpy as np

PAST, FUTURE, STRIDE, MODEL_HISTORY, CLASSES = 5, 10, 960, 9600, 3


def eligible_centers(total):
    if total < PAST + FUTURE + 1: raise ValueError("too few endpoints")
    return np.arange(PAST - 1, total - FUTURE, dtype=np.int64)


def _feature_centers(p, node, centers, past):
    original = np.asarray(centers)
    if (p.ndim != 3 or p.shape[2] != CLASSES or not isinstance(node, (int, np.integer))
            or not 0 <= node < p.shape[1] or original.ndim != 1 or not len(original)
            or not np.issubdtype(original.dtype, np.integer)):
        raise ValueError("posterior/node/centers")
    c = original.astype(np.int64)
    if np.any(c < past-1) or np.any(c >= len(p)):
        raise ValueError("insufficient causal history or endpoint bounds")
    return c


def current_features(posteriors, node, centers):
    p = posteriors; c = _feature_centers(p, node, centers, 1)
    x = p[c, node, :2].astype(np.float64); a, b = x[:, 0], x[:, 1]
    aa, ab, bb = a*a, a*b, b*b
    return np.column_stack((a,b,aa,ab,bb,aa*a,aa*b,ab*b,bb*b))


def history_features(posteriors, node, centers):
    p = posteriors; c = _feature_centers(p, node, centers, PAST)
    rows = []
    for t in c:
        local = p[t-4:t+1, node, :2].astype(np.float64)
        mean = local.mean(0); centered = local - mean; variance = (centered*centered).mean(0)
        delta = local[-1] - local[0]
        rows.append((local[-1,0],local[-1,1],mean[0],mean[1],variance[0],variance[1],
                     (centered[:,0]*centered[:,1]).mean(),delta[0],delta[1]))
    return np.asarray(rows, np.float64)


def future_targets(predictions, labels, node, centers):
    q, y, c = np.asarray(predictions), np.asarray(labels), np.asarray(centers, np.int64)
    if (q.ndim != 2 or y.shape != (len(q),) or c.ndim != 1 or not len(c)
            or not 0 <= node < q.shape[1] or np.any(c < 0) or np.any(c + FUTURE >= len(y))):
        raise ValueError("target bounds")
    return np.asarray([(q[t+1:t+FUTURE+1,node] != y[t+1:t+FUTURE+1]).mean() for t in c], np.float64)


def split_support(centers, held):
    c, h = np.asarray(centers,np.int64), np.asarray(held,np.int64)
    if (c.ndim != 1 or not len(c) or not len(h) or np.any(np.diff(c) <= 0)
            or np.any(np.diff(h) != 1) or not np.isin(h, c).all()):
        raise ValueError("noncontiguous or invalid split centers")
    lo, hi = int(h.min()), int(h.max())
    cut = lambda x: 12000 + STRIDE*x
    held_bounds = (cut(lo)-13439, cut(hi)+9600)
    starts, ends = cut(c)-13439, cut(c)+9600
    allowed = (ends < held_bounds[0]) | (starts > held_bounds[1])
    train = c[allowed]; bounds = np.column_stack((starts[allowed], ends[allowed]))
    if any(not (b[1] < held_bounds[0] or b[0] > held_bounds[1]) for b in bounds): raise ValueError("support leak")
    return {"train":train,"held":h,"purged":c[~allowed & ~np.isin(c,h)],
            "held_support":held_bounds,"train_support":bounds,"bounds":(lo,hi)}


def folds(centers):
    return [split_support(centers, part) for part in np.array_split(np.asarray(centers,np.int64),4)]


def fit_ridge(x, y):
    x, y = np.asarray(x,np.float64), np.asarray(y,np.float64)
    if x.ndim != 2 or x.shape[1] != 9 or y.shape != (len(x),) or len(x)<10 or not np.isfinite(x).all() or not np.isfinite(y).all(): raise ValueError("fit shape")
    mu=x.mean(0); scale=x.std(0); scale[scale<=1e-12]=1.; z=(x-mu)/scale; ym=y.mean(); yc=y-ym
    gram=z.T@z/len(z); d,v=np.linalg.eigh(gram); largest=float(d[-1]); rank=int(np.count_nonzero(d>1e-12*largest))
    if rank<5: raise ValueError("defined rank below five")
    target=4.; low,high=0.,max(1.,9*largest)
    for _ in range(80):
        mid=(low+high)/2; dof=float(np.sum(d/(d+mid)))
        if dof>target: low=mid
        else: high=mid
    alpha=(low+high)/2; inv=v@np.diag(1/(d+alpha))@v.T; w=inv@(z.T@yc/len(z)); intercept=float(ym)
    grad=(z.T@(z@w-yc)/len(z)+alpha*w); slopes=float(np.sum(d/(d+alpha))); total=1+slopes; resid=float(np.abs(grad).max())
    if abs(total-5)>1e-10 or resid>1e-8: raise ValueError("ridge contract")
    return {"mu":mu,"scale":scale,"weights":w,"intercept":intercept,"alpha":alpha,"eigenvalues":d,"defined_rank":rank,"effective_df":total,"slopes_df":slopes,"coeff_count":10,"objective":"mse_plus_alpha_l2_slopes","objective_value":float(np.mean((z@w+ym-y)**2)+alpha*(w@w)),"normal_equation_residual_gradInf":resid}


def predict(model,x):
    raw=((np.asarray(x,np.float64)-model["mu"])/model["scale"])@model["weights"]+model["intercept"]
    return raw,np.clip(raw,0,1)


def metrics(y, raw, pred):
    y=np.asarray(y,np.float64); raw=np.asarray(raw,np.float64); pred=np.asarray(pred,np.float64)
    if (y.shape != raw.shape or y.shape != pred.shape or not y.size or not np.isfinite(y).all()
            or not np.isfinite(raw).all() or not np.isfinite(pred).all()
            or np.any((y<0)|(y>1)) or np.any((pred<0)|(pred>1))):
        raise ValueError("invalid forecast metrics")
    y, raw, pred = y.ravel(), raw.ravel(), pred.ravel()
    bins=np.minimum((pred*10).astype(int),9)
    cal=[]
    for b in range(10):
        m=bins==b; cal.append({"count":int(m.sum()),"mean_prediction":float(pred[m].mean()) if m.any() else None,"mean_future_error":float(y[m].mean()) if m.any() else None})
    return {"mse":float(np.mean((pred-y)**2)),"mae":float(np.mean(abs(pred-y))),"mean_bias":float(np.mean(pred-y)),"clipfraction":float(np.mean(raw!=pred)),"calibration":cal,"weighted_abs_bin_bias":float(sum(r["count"]*abs(r["mean_prediction"]-r["mean_future_error"]) for r in cal if r["count"])/len(y))}


def gate(history, prior, confidence, current, fold_history, fold_current):
    if len(fold_history)!=4 or len(fold_current)!=4:
        raise ValueError("gate requires four folds")
    return bool(history["mse"]<=.95*min(prior["mse"],confidence["mse"],current["mse"]) and history["mae"]<=current["mae"] and sum(a<b for a,b in zip(fold_history,fold_current))>=3)
