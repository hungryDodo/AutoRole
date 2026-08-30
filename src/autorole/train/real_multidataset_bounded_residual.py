"""Bounded 96-parameter residual controls for heterogeneous pretraining."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import numpy as np
import torch
from torch import nn

from autorole.train.real_multidataset_smoke import (
    MaterializedBatches,
    SharedBackbonePretrainer,
    _evaluate,
    _pair_loss,
)


def _shared_bases(embedded: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return (
        embedded,
        embedded.square(),
        torch.tanh(2.0 * embedded),
        embedded.pow(3),
        torch.sin((math.pi / 2.0) * embedded),
        torch.cos((math.pi / 2.0) * embedded) - 1.0,
    )


class _BoundedResidualBase(SharedBackbonePretrainer):
    def _residual(self, dataset_id: str, embedded: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(
        self,
        dataset_id: str,
        inputs: torch.Tensor,
        input_mask: torch.Tensor,
        reset_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if dataset_id not in self.adapters:
            raise KeyError(f"model has no adapter for {dataset_id!r}")
        batch, steps, nodes, _ = inputs.shape
        hidden = inputs.new_zeros((batch * nodes, self.hidden_dim))
        reconstructions: list[torch.Tensor] = []
        forecasts: list[torch.Tensor] = []
        for step in range(steps):
            keep = (~reset_mask[:, step]).to(inputs.dtype)
            keep = keep[:, None].expand(batch, nodes).reshape(-1, 1)
            hidden = hidden * keep
            values = inputs[:, step] * input_mask[:, step]
            features = torch.cat((values, input_mask[:, step]), dim=-1)
            embedded = self.adapters[dataset_id](features.reshape(batch * nodes, -1))
            hidden = self.backbone(embedded, hidden) + self._residual(dataset_id, embedded)
            reconstructions.append(
                self.reconstruction_heads[dataset_id](hidden).reshape(batch, nodes, -1)
            )
            forecasts.append(
                self.forecast_heads[dataset_id](hidden).reshape(batch, nodes, -1)
            )
        return torch.stack(reconstructions, dim=1), torch.stack(forecasts, dim=1)


class BoundedCombinedResidualPretrainer(_BoundedResidualBase):
    """48 shared plus 48 dataset-private parameters."""

    def __init__(self, channels: Mapping[str, int], hidden_dim: int) -> None:
        super().__init__(channels, hidden_dim)
        self.shared_residual_scales = nn.Parameter(torch.zeros(3, hidden_dim))
        self.dataset_residual_scale = nn.ParameterDict(
            {name: nn.Parameter(torch.zeros(hidden_dim)) for name in sorted(channels)}
        )

    def _residual(self, dataset_id: str, embedded: torch.Tensor) -> torch.Tensor:
        bases = _shared_bases(embedded)
        shared = sum(self.shared_residual_scales[index] * bases[index] for index in range(3))
        private = self.dataset_residual_scale[dataset_id] * embedded
        return torch.tanh(shared + private)


class BoundedSharedOnlyResidualPretrainer(_BoundedResidualBase):
    """Exactly 96 dataset-independent residual parameters."""

    def __init__(self, channels: Mapping[str, int], hidden_dim: int) -> None:
        super().__init__(channels, hidden_dim)
        self.shared_residual_scales = nn.Parameter(torch.zeros(6, hidden_dim))

    def _residual(self, dataset_id: str, embedded: torch.Tensor) -> torch.Tensor:
        del dataset_id
        bases = _shared_bases(embedded)
        raw = sum(self.shared_residual_scales[index] * basis for index, basis in enumerate(bases))
        return torch.tanh(raw)


def _run(
    batches: MaterializedBatches,
    *,
    model_type: type[_BoundedResidualBase],
    method: str,
    hidden_dim: int,
    learning_rate: float,
    seed: int,
    device: str,
) -> dict[str, object]:
    torch.manual_seed(seed)
    model = model_type(batches.channels, hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    updates = len(next(iter(batches.train.values())))
    for update in range(updates):
        model.train()
        optimizer.zero_grad()
        losses = [
            _pair_loss(model, batches.train[name][update], device=device)[0]
            for name in batches.train
        ]
        torch.stack(losses).mean().backward()
        optimizer.step()
    baseline = SharedBackbonePretrainer(batches.channels, hidden_dim)
    base_names = {name for name, _ in baseline.named_parameters()}
    added = sum(
        value.numel()
        for name, value in model.named_parameters()
        if name not in base_names
    )
    return {
        "method": method,
        "optimizer_updates": updates,
        "extra_parameters": added,
        "validation": _evaluate(model, batches.validation, device=device),
    }


def run_bounded_combined(batches: MaterializedBatches, **kwargs: object) -> dict[str, object]:
    return _run(
        batches,
        model_type=BoundedCombinedResidualPretrainer,
        method="bounded_shared48_plus_dataset_private48",
        **kwargs,
    )


def run_bounded_shared_only(
    batches: MaterializedBatches, **kwargs: object
) -> dict[str, object]:
    return _run(
        batches,
        model_type=BoundedSharedOnlyResidualPretrainer,
        method="bounded_shared_only96",
        **kwargs,
    )


def summarize_bounded_residuals(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    if not rows:
        raise ValueError("bounded residual rows cannot be empty")
    datasets = tuple(rows[0]["single_validation"])
    result: dict[str, object] = {}
    for dataset_id in datasets:
        values = {
            name: np.asarray(
                [row[f"{name}_validation"][dataset_id]["combined"] for row in rows],
                dtype=np.float64,
            )
            for name in ("single", "naive", "combined", "shared_only")
        }
        result[dataset_id] = {
            **{f"{name}_mean_mse": float(value.mean()) for name, value in values.items()},
            "combined_vs_naive_percent": float(
                100.0 * ((values["naive"] - values["combined"]) / values["naive"]).mean()
            ),
            "shared_only_vs_naive_percent": float(
                100.0 * ((values["naive"] - values["shared_only"]) / values["naive"]).mean()
            ),
            "combined_vs_shared_only_percent": float(
                100.0
                * ((values["shared_only"] - values["combined"]) / values["shared_only"]).mean()
            ),
            "combined_beats_shared_only_seeds": int(
                np.sum(values["combined"] < values["shared_only"])
            ),
            "combined_beats_naive_seeds": int(np.sum(values["combined"] < values["naive"])),
            "combined_beats_single_seeds": int(np.sum(values["combined"] < values["single"])),
            "shared_only_beats_naive_seeds": int(
                np.sum(values["shared_only"] < values["naive"])
            ),
            "shared_only_beats_single_seeds": int(
                np.sum(values["shared_only"] < values["single"])
            ),
            "seed_count": len(rows),
        }
    return result


__all__ = [
    "BoundedCombinedResidualPretrainer",
    "BoundedSharedOnlyResidualPretrainer",
    "run_bounded_combined",
    "run_bounded_shared_only",
    "summarize_bounded_residuals",
]
