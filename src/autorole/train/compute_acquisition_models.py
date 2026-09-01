"""Shared deterministic models for bounded multi-rate compute acquisition."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math

import numpy as np
import torch


class _Classifier(torch.nn.Module):
    def __init__(self, input_dim: int, class_count: int, hidden: int) -> None:
        super().__init__()
        self.network = (
            torch.nn.Linear(input_dim, class_count)
            if hidden == 0
            else torch.nn.Sequential(
                torch.nn.Linear(input_dim, hidden),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden, class_count),
            )
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values)


class _ValueBidder(torch.nn.Module):
    def __init__(self, input_dim: int, hidden: int) -> None:
        super().__init__()
        self.network = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, 1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values).squeeze(1)


def _state_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        array = np.ascontiguousarray(value.detach().cpu().numpy(), dtype="<f4")
        digest.update(name.encode("utf-8"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _finite_float_array(value: object, *, ndim: int, name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be numeric") from error
    if array.ndim != ndim or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite {ndim}-dimensional array")
    return array


@dataclass(frozen=True)
class FittedClassifier:
    model: _Classifier
    mean: np.ndarray
    scale: np.ndarray
    state_sha256: str
    final_train_loss: float
    input_dim: int
    hidden: int
    class_count: int


@dataclass(frozen=True)
class FittedValueBidder:
    model: _ValueBidder
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    target_mean: float
    target_scale: float
    state_sha256: str
    final_train_loss: float


def fit_classifier(
    features: np.ndarray,
    labels: np.ndarray,
    train_indices: np.ndarray,
    *,
    hidden: int,
    class_count: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
) -> FittedClassifier:
    """Fit one shared classifier on node-major rows from selected windows."""

    values = _finite_float_array(features, ndim=3, name="classifier features")
    targets = np.asarray(labels)
    indices = np.asarray(train_indices)
    if (
        targets.shape != (len(values),)
        or not np.issubdtype(targets.dtype, np.integer)
        or indices.ndim != 1
        or not np.issubdtype(indices.dtype, np.integer)
        or not len(indices)
        or np.any((indices < 0) | (indices >= len(values)))
        or hidden < 0
        or class_count <= 1
        or epochs <= 0
        or batch_size <= 0
        or learning_rate <= 0
        or weight_decay < 0
    ):
        raise ValueError("classifier fit contract is invalid")
    node_count = values.shape[1]
    samples = values[indices].transpose(1, 0, 2).reshape(-1, values.shape[2])
    expanded_targets = np.tile(targets[indices], node_count).astype(np.int64)
    if np.any((expanded_targets < 0) | (expanded_targets >= class_count)):
        raise ValueError("classifier labels are outside class support")
    mean = samples.mean(axis=0)
    scale = samples.std(axis=0)
    scale = np.where(scale > 1e-6, scale, 1.0)
    normalized = ((samples - mean) / scale).astype(np.float32)
    counts = np.bincount(expanded_targets, minlength=class_count)
    if np.any(counts == 0):
        raise ValueError("classifier training split lacks a class")
    class_weights = torch.tensor(
        len(expanded_targets) / (class_count * counts), dtype=torch.float32
    )
    x = torch.from_numpy(normalized)
    y = torch.from_numpy(expanded_targets)
    torch.manual_seed(int(seed))
    model = _Classifier(values.shape[2], class_count, hidden)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    generator = torch.Generator().manual_seed(int(seed) + 1)
    final_loss = math.nan
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=generator)
        for start in range(0, len(x), batch_size):
            batch = order[start : start + batch_size]
            loss = torch.nn.functional.cross_entropy(
                model(x[batch]), y[batch], weight=class_weights
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            final_loss = float(loss.detach())
    if not math.isfinite(final_loss):
        raise ValueError("classifier training became non-finite")
    model.eval()
    return FittedClassifier(
        model=model,
        mean=mean,
        scale=scale,
        state_sha256=_state_sha256(model),
        final_train_loss=final_loss,
        input_dim=values.shape[2],
        hidden=hidden,
        class_count=class_count,
    )


def predict_log_probabilities(
    fitted: FittedClassifier, features: np.ndarray
) -> np.ndarray:
    values = _finite_float_array(features, ndim=3, name="classifier prediction features")
    if values.shape[2] != fitted.input_dim:
        raise ValueError("classifier prediction feature width changed")
    windows, nodes, width = values.shape
    flat = values.transpose(1, 0, 2).reshape(-1, width)
    normalized = ((flat - fitted.mean) / fitted.scale).astype(np.float32)
    with torch.no_grad():
        output = torch.log_softmax(
            fitted.model(torch.from_numpy(normalized)), dim=1
        ).numpy()
    return output.reshape(nodes, windows, -1).transpose(1, 0, 2)


def counterfactual_action_log_probabilities(
    tiny_logp: np.ndarray, rich_logp: np.ndarray
) -> np.ndarray:
    """Return normalized fused log-probabilities for every exact-K1 action."""

    tiny = _finite_float_array(tiny_logp, ndim=3, name="tiny log probabilities")
    rich = _finite_float_array(rich_logp, ndim=3, name="rich log probabilities")
    if tiny.shape != rich.shape or tiny.shape[1] < 2 or tiny.shape[2] < 2:
        raise ValueError("tiny and rich log-probabilities must share [window,node,class]")
    fused = tiny.sum(axis=1)[:, None, :] - tiny + rich
    maximum = fused.max(axis=2, keepdims=True)
    log_normalizer = maximum + np.log(
        np.exp(fused - maximum).sum(axis=2, keepdims=True)
    )
    return fused - log_normalizer


def true_action_utilities(action_logp: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Extract fit-only per-action log likelihoods without exposing labels at inference."""

    values = _finite_float_array(
        action_logp, ndim=3, name="counterfactual action log probabilities"
    )
    targets = np.asarray(labels)
    if (
        targets.shape != (len(values),)
        or not np.issubdtype(targets.dtype, np.integer)
        or np.any((targets < 0) | (targets >= values.shape[2]))
    ):
        raise ValueError("utility labels are outside counterfactual class support")
    indices = np.broadcast_to(
        targets.astype(np.int64)[:, None, None], (len(values), values.shape[1], 1)
    )
    return np.take_along_axis(values, indices, axis=2).squeeze(2)


def local_bidder_features(
    tiny_features: np.ndarray,
    tiny_logp: np.ndarray,
    window_phase: np.ndarray,
) -> np.ndarray:
    """Build per-node features without peer values, rich output, or labels."""

    moments = _finite_float_array(tiny_features, ndim=3, name="tiny moments")
    logp = _finite_float_array(tiny_logp, ndim=3, name="tiny log probabilities")
    phase = _finite_float_array(window_phase, ndim=1, name="window phase")
    if moments.shape[:2] != logp.shape[:2] or phase.shape != (len(moments),):
        raise ValueError("local bidder feature axes disagree")
    probability = np.exp(logp)
    entropy = -np.sum(probability * logp, axis=2, keepdims=True)
    ordered = np.sort(probability, axis=2)
    margin = (ordered[:, :, -1] - ordered[:, :, -2])[:, :, None]
    phase_values = np.broadcast_to(phase[:, None, None], (*moments.shape[:2], 1))
    return np.concatenate((moments, logp, entropy, margin, phase_values), axis=2)


def _subject_class_weights(subjects: np.ndarray, labels: np.ndarray) -> np.ndarray:
    subject_values = np.asarray(subjects)
    label_values = np.asarray(labels)
    if (
        subject_values.ndim != 1
        or label_values.shape != subject_values.shape
        or not np.issubdtype(subject_values.dtype, np.integer)
        or not np.issubdtype(label_values.dtype, np.integer)
        or not len(subject_values)
    ):
        raise ValueError("bidder subject/label rows are invalid")
    weights = np.zeros(len(subject_values), dtype=np.float64)
    unique_subjects = np.unique(subject_values)
    for subject in unique_subjects:
        subject_rows = subject_values == subject
        classes, counts = np.unique(label_values[subject_rows], return_counts=True)
        for label, count in zip(classes, counts, strict=True):
            weights[subject_rows & (label_values == label)] = 1.0 / (
                len(unique_subjects) * len(classes) * int(count)
            )
    if not np.isclose(weights.sum(), 1.0) or np.any(weights <= 0):
        raise ValueError("bidder subject-class weights are invalid")
    return weights


def fit_value_bidder(
    features: np.ndarray,
    utilities: np.ndarray,
    subjects: np.ndarray,
    labels: np.ndarray,
    *,
    hidden: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
) -> FittedValueBidder:
    """Fit one shared local bidder to nested-OOF counterfactual utility."""

    x_rows = _finite_float_array(features, ndim=3, name="bidder features")
    targets = _finite_float_array(utilities, ndim=2, name="bidder utilities")
    subject_values = np.asarray(subjects)
    label_values = np.asarray(labels)
    if (
        targets.shape != x_rows.shape[:2]
        or subject_values.shape != (len(x_rows),)
        or label_values.shape != (len(x_rows),)
        or hidden <= 0
        or epochs <= 0
        or batch_size <= 0
        or learning_rate <= 0
        or weight_decay < 0
    ):
        raise ValueError("bidder fit contract is invalid")
    flat = x_rows.reshape(-1, x_rows.shape[2])
    target_flat = targets.reshape(-1)
    feature_mean = flat.mean(axis=0)
    feature_scale = flat.std(axis=0)
    feature_scale = np.where(feature_scale > 1e-6, feature_scale, 1.0)
    target_mean = float(target_flat.mean())
    target_scale = float(target_flat.std())
    if not math.isfinite(target_scale) or target_scale <= 1e-9:
        raise ValueError("bidder utility targets have no variation")
    normalized_x = ((flat - feature_mean) / feature_scale).astype(np.float32)
    normalized_y = ((target_flat - target_mean) / target_scale).astype(np.float32)
    window_weights = _subject_class_weights(subject_values, label_values)
    weights = np.repeat(window_weights, x_rows.shape[1]).astype(np.float32)
    weights /= weights.mean()
    x = torch.from_numpy(normalized_x)
    y = torch.from_numpy(normalized_y)
    w = torch.from_numpy(weights)
    torch.manual_seed(int(seed))
    model = _ValueBidder(x_rows.shape[2], hidden)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    generator = torch.Generator().manual_seed(int(seed) + 1)
    final_loss = math.nan
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=generator)
        for start in range(0, len(x), batch_size):
            batch = order[start : start + batch_size]
            squared = torch.square(model(x[batch]) - y[batch])
            loss = torch.sum(w[batch] * squared) / torch.sum(w[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            final_loss = float(loss.detach())
    if not math.isfinite(final_loss):
        raise ValueError("value bidder training became non-finite")
    model.eval()
    return FittedValueBidder(
        model=model,
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        target_mean=target_mean,
        target_scale=target_scale,
        state_sha256=_state_sha256(model),
        final_train_loss=final_loss,
    )


def predict_value_bids(fitted: FittedValueBidder, features: np.ndarray) -> np.ndarray:
    values = _finite_float_array(features, ndim=3, name="bidder prediction features")
    if values.shape[2] != len(fitted.feature_mean):
        raise ValueError("bidder prediction feature width changed")
    flat = values.reshape(-1, values.shape[2])
    normalized = ((flat - fitted.feature_mean) / fitted.feature_scale).astype(np.float32)
    with torch.no_grad():
        prediction = fitted.model(torch.from_numpy(normalized)).numpy()
    restored = prediction * fitted.target_scale + fitted.target_mean
    return restored.reshape(values.shape[:2])


__all__ = [
    "FittedClassifier",
    "FittedValueBidder",
    "counterfactual_action_log_probabilities",
    "fit_classifier",
    "fit_value_bidder",
    "local_bidder_features",
    "predict_log_probabilities",
    "predict_value_bids",
    "true_action_utilities",
]
