"""Small deterministic GRU for acquisition-conditioned downstream loss prediction."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Sequence

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class LossSequence:
    features: np.ndarray
    losses: np.ndarray
    sample_weights: np.ndarray

    def validate(self, feature_dim: int) -> None:
        if (
            self.features.ndim != 2
            or self.features.shape[1] != feature_dim
            or self.losses.shape != (len(self.features), 3)
            or self.sample_weights.shape != (len(self.features),)
            or not len(self.features)
            or not np.all(np.isfinite(self.features))
            or not np.all(np.isfinite(self.losses))
            or not np.all(np.isfinite(self.sample_weights))
            or np.any(self.sample_weights <= 0)
        ):
            raise ValueError("invalid recurrent acquisition sequence")


class _LossGRU(nn.Module):
    def __init__(self, feature_dim: int, hidden_size: int) -> None:
        super().__init__()
        self.gru = nn.GRU(feature_dim, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 3)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        output, _ = self.gru(values)
        return self.head(output)


@dataclass(frozen=True)
class FittedRecurrentLossModel:
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    loss_mean: np.ndarray
    loss_scale: np.ndarray
    model: _LossGRU
    seed: int
    epochs: int
    final_weighted_mse: float
    model_sha256: str


def _padded(
    sequences: Sequence[LossSequence], feature_dim: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    maximum = max(len(row.features) for row in sequences)
    count = len(sequences)
    features = torch.zeros((count, maximum, feature_dim), dtype=torch.float32)
    losses = torch.zeros((count, maximum, 3), dtype=torch.float32)
    weights = torch.zeros((count, maximum), dtype=torch.float32)
    mask = torch.zeros((count, maximum), dtype=torch.float32)
    for index, row in enumerate(sequences):
        length = len(row.features)
        features[index, :length] = torch.from_numpy(row.features.astype(np.float32))
        losses[index, :length] = torch.from_numpy(row.losses.astype(np.float32))
        weights[index, :length] = torch.from_numpy(row.sample_weights.astype(np.float32))
        mask[index, :length] = 1.0
    return features, losses, weights, mask


def _model_hash(
    model: _LossGRU,
    arrays: Sequence[np.ndarray],
    *,
    seed: int,
    epochs: int,
) -> str:
    digest = hashlib.sha256()
    digest.update(f"autorole-recurrent-loss-v1|{seed}|{epochs}".encode())
    for values in arrays:
        array = np.ascontiguousarray(values, dtype="<f8")
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    for name, value in sorted(model.state_dict().items()):
        array = np.ascontiguousarray(value.detach().cpu().numpy(), dtype="<f4")
        digest.update(name.encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def fit_recurrent_loss_model(
    rows: Sequence[LossSequence],
    *,
    feature_dim: int,
    hidden_size: int,
    seed: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    gradient_clip_norm: float,
) -> FittedRecurrentLossModel:
    if (
        not rows
        or hidden_size != 16
        or seed not in (9701, 9719, 9733)
        or epochs != 60
        or (learning_rate, weight_decay, gradient_clip_norm) != (0.003, 0.0001, 1.0)
    ):
        raise ValueError("recurrent acquisition training recipe changed")
    for row in rows:
        row.validate(feature_dim)
    all_features = np.concatenate([row.features for row in rows])
    all_losses = np.concatenate([row.losses for row in rows])
    feature_mean = all_features.mean(axis=0)
    feature_scale = all_features.std(axis=0)
    feature_scale = np.where(feature_scale > 1e-8, feature_scale, 1.0)
    loss_mean = all_losses.mean(axis=0)
    loss_scale = all_losses.std(axis=0)
    loss_scale = np.where(loss_scale > 1e-8, loss_scale, 1.0)
    normalized = tuple(
        LossSequence(
            (row.features - feature_mean) / feature_scale,
            (row.losses - loss_mean) / loss_scale,
            row.sample_weights,
        )
        for row in rows
    )
    x, y, weights, mask = _padded(normalized, feature_dim)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = _LossGRU(feature_dim, hidden_size)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    denominator = torch.sum(weights * mask) * 3.0
    if not math.isfinite(float(denominator)) or float(denominator) <= 0:
        raise ValueError("invalid recurrent loss denominator")
    final = float("nan")
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        prediction = model(x)
        squared = torch.square(prediction - y)
        loss = torch.sum(squared * weights[:, :, None] * mask[:, :, None]) / denominator
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
        optimizer.step()
        final = float(loss.detach())
    if not math.isfinite(final):
        raise ValueError("nonfinite recurrent training loss")
    model.eval()
    digest = _model_hash(
        model, (feature_mean, feature_scale, loss_mean, loss_scale), seed=seed, epochs=epochs
    )
    return FittedRecurrentLossModel(
        feature_mean, feature_scale, loss_mean, loss_scale, model, seed, epochs, final, digest
    )


def predict_recurrent_losses(
    fitted: FittedRecurrentLossModel,
    features: np.ndarray,
    *,
    reset_each_step: bool = False,
) -> np.ndarray:
    values = np.asarray(features, dtype=np.float64)
    if (
        values.ndim != 2
        or values.shape[1] != len(fitted.feature_mean)
        or not len(values)
        or not np.all(np.isfinite(values))
    ):
        raise ValueError("invalid recurrent acquisition query")
    normalized = ((values - fitted.feature_mean) / fitted.feature_scale).astype(np.float32)
    with torch.no_grad():
        if reset_each_step:
            tensor = torch.from_numpy(normalized)[:, None, :]
            output = fitted.model(tensor)[:, 0, :]
        else:
            tensor = torch.from_numpy(normalized)[None, :, :]
            output = fitted.model(tensor)[0]
    result = output.cpu().numpy().astype(np.float64) * fitted.loss_scale + fitted.loss_mean
    if result.shape != (len(values), 3) or not np.all(np.isfinite(result)):
        raise ValueError("invalid recurrent acquisition prediction")
    return result


__all__ = [
    "FittedRecurrentLossModel", "LossSequence", "fit_recurrent_loss_model",
    "predict_recurrent_losses",
]
