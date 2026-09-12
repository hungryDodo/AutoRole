"""Shared donor/recipient utility regression; not the scalar-message protocol."""
from dataclasses import dataclass
import numpy as np


def features(a, b, representation):
    parts = [np.ones(a.shape[:-1]+(1,)), a, b]
    if representation == 'linear22':
        return np.concatenate(parts, axis=-1)
    if representation not in ('additive154', 'joint275'):
        raise ValueError('unknown joint representation')
    i,j = np.triu_indices(11)
    parts.extend((a[...,i]*a[...,j], b[...,i]*b[...,j]))
    if representation == 'joint275':
        parts.append((a[..., :, None]*b[..., None, :]).reshape(a.shape[:-1]+(121,)))
    return np.concatenate(parts, axis=-1)


def wire(x):
    x = np.asarray(x, dtype=np.float32).astype(float)
    if x.shape[-1:] != (11,) or not np.isfinite(x).all():
        raise ValueError('invalid wire endpoint features')
    return x


@dataclass(frozen=True)
class JointPairScore:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    representation: str

    def predict_pair(self, donor, recipient):
        a,b = wire(donor),wire(recipient)
        if a.shape != b.shape:
            raise ValueError('endpoint shapes differ')
        out = features((a-self.mean)/self.scale, (b-self.mean)/self.scale, self.representation) @ self.weights
        if not np.isfinite(out).all():
            raise ValueError('nonfinite joint prediction')
        return out

    def to_dict(self):
        return dict(mean=self.mean.tolist(), scale=self.scale.tolist(), weights=self.weights.tolist(),
                    representation=self.representation)


def fit_joint_pair(donor, recipient, target, *, representation, alpha):
    a,b = wire(donor),wire(recipient)
    y = np.asarray(target, float)
    if (a.ndim != 2 or b.shape != a.shape or len(a)<2 or y.shape != (len(a),)
            or not np.isfinite(y).all() or not np.isfinite(alpha) or alpha<=0):
        raise ValueError('invalid joint training rows')
    endpoints=np.concatenate((a,b)); mu=endpoints.mean(0); scale=endpoints.std(0)
    scale[scale<1e-12]=1.
    x=features((a-mu)/scale,(b-mu)/scale,representation)
    penalty=np.eye(x.shape[1]);penalty[0,0]=0.
    w=np.linalg.solve(x.T@x/len(a)+alpha*penalty,x.T@y/len(a))
    if not np.isfinite(w).all():raise ValueError('nonfinite joint model')
    return JointPairScore(mu,scale,w,representation)
