"""Shared endpoint scores fitted to signed pair differences, without node IDs."""
from dataclasses import dataclass
import numpy as np


def expand(x, representation):
    if representation == 'linear11': return x
    if representation != 'quadratic77': raise ValueError('unknown representation')
    a, b = np.triu_indices(11)
    return np.concatenate((x, x[..., a]*x[..., b]), axis=-1)


@dataclass(frozen=True)
class PairScore:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    representation: str

    def predict(self, features):
        x = np.asarray(features, float)
        if x.shape[-1:] != (11,) or not np.isfinite(x).all(): raise ValueError('invalid endpoint features')
        y = expand((x-self.mean)/self.scale, self.representation) @ self.weights
        if not np.isfinite(y).all(): raise ValueError('nonfinite endpoint score')
        # The actual protocol compares separately serialized endpoint scores.
        wire = y.astype(np.float32)
        if not np.isfinite(wire).all(): raise ValueError('nonfinite wire score')
        return wire.astype(float)

    def to_dict(self):
        return dict(mean=self.mean.tolist(), scale=self.scale.tolist(), weights=self.weights.tolist(),
                    representation=self.representation)


def fit_pair_score(donor, recipient, target, *, representation, alpha):
    a,b,y = map(lambda x:np.asarray(x,float), (donor,recipient,target))
    if (a.ndim != 2 or a.shape[1] != 11 or b.shape != a.shape or len(a)<2
            or y.shape != (len(a),) or not all(np.isfinite(x).all() for x in (a,b,y))
            or not np.isfinite(alpha) or alpha<=0): raise ValueError('invalid pair training rows')
    endpoints = np.concatenate((a,b)); mean=endpoints.mean(0); scale=endpoints.std(0)
    scale[scale<1e-12] = 1.
    delta=expand((b-mean)/scale,representation)-expand((a-mean)/scale,representation)
    weights=np.linalg.solve(delta.T@delta/len(a)+alpha*np.eye(delta.shape[1]),delta.T@y/len(a))
    if not np.isfinite(weights).all(): raise ValueError('nonfinite pair model')
    return PairScore(mean,scale,weights,representation)
