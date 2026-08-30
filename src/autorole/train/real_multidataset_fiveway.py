"""Five-real-dataset exact-96 shared-heavy exploratory diagnostic."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import torch
from torch import nn

from autorole.train.real_multidataset_bounded_residual import (
    _BoundedResidualBase,
    _shared_bases,
)
from autorole.train.real_multidataset_smoke import MaterializedBatches, _evaluate, _pair_loss


EXPECTED_DATASETS = frozenset(
    {"opportunity", "intel_lab", "metropt3", "pamap2", "uci_hydraulic"}
)


class FiveDatasetSharedHeavyPretrainer(_BoundedResidualBase):
    """Exact shared81/private15 residual: three private scalars per dataset."""

    def __init__(self, channels: Mapping[str, int], hidden_dim: int) -> None:
        if hidden_dim != 16:
            raise ValueError("five-dataset shared-heavy requires hidden_dim=16")
        if set(channels) != EXPECTED_DATASETS:
            raise ValueError("five-dataset shared-heavy requires the declared real datasets")
        super().__init__(channels, hidden_dim)
        self.shared_vector_scales = nn.Parameter(torch.zeros(5, hidden_dim))
        self.shared_scalar_scale = nn.Parameter(torch.zeros(()))
        self.dataset_basis_scales = nn.ParameterDict(
            {name: nn.Parameter(torch.zeros(3)) for name in sorted(channels)}
        )

    def _residual(self, dataset_id: str, embedded: torch.Tensor) -> torch.Tensor:
        bases = _shared_bases(embedded)
        shared = sum(self.shared_vector_scales[index] * bases[index] for index in range(5))
        shared = shared + self.shared_scalar_scale * bases[5]
        coefficients = self.dataset_basis_scales[dataset_id]
        private = sum(coefficients[index] * bases[index] for index in range(3))
        return torch.tanh(shared + private)


def run_five_dataset_shared_heavy(
    batches: MaterializedBatches,
    *,
    hidden_dim: int,
    learning_rate: float,
    seed: int,
    device: str = "cpu",
) -> dict[str, object]:
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    torch.manual_seed(seed)
    model = FiveDatasetSharedHeavyPretrainer(batches.channels, hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    updates = len(next(iter(batches.train.values())))
    if any(len(rows) != updates for rows in batches.train.values()):
        raise ValueError("all datasets must have matched update counts")
    for update in range(updates):
        optimizer.zero_grad()
        losses = [
            _pair_loss(model, batches.train[name][update], device=device)[0]
            for name in batches.train
        ]
        torch.stack(losses).mean().backward()
        optimizer.step()
    shared = model.shared_vector_scales.numel() + model.shared_scalar_scale.numel()
    private = sum(value.numel() for value in model.dataset_basis_scales.parameters())
    return {
        "method": "bounded_five_dataset_shared81_private15",
        "optimizer_updates": updates,
        "shared_extra_parameters": shared,
        "private_extra_parameters": private,
        "private_parameters_per_dataset": private // len(batches.channels),
        "validation": _evaluate(model, batches.validation, device=device),
    }


def summarize_five_dataset(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    if not rows:
        raise ValueError("five-dataset rows cannot be empty")
    datasets = tuple(rows[0]["single_validation"])
    if set(datasets) != EXPECTED_DATASETS:
        raise ValueError("summary datasets differ from the declared five-way roster")
    result: dict[str, object] = {}
    for dataset_id in datasets:
        values = {
            name: np.asarray(
                [row[f"{name}_validation"][dataset_id]["combined"] for row in rows],
                dtype=np.float64,
            )
            for name in ("single", "naive", "conditional")
        }
        result[dataset_id] = {
            **{f"{name}_mean_mse": float(value.mean()) for name, value in values.items()},
            "conditional_vs_naive_percent": float(
                100.0 * ((values["naive"] - values["conditional"]) / values["naive"]).mean()
            ),
            "conditional_vs_single_percent": float(
                100.0 * ((values["single"] - values["conditional"]) / values["single"]).mean()
            ),
            "conditional_beats_naive_seeds": int(
                np.sum(values["conditional"] < values["naive"])
            ),
            "conditional_beats_single_seeds": int(
                np.sum(values["conditional"] < values["single"])
            ),
            "naive_beats_single_seeds": int(np.sum(values["naive"] < values["single"])),
            "seed_count": len(rows),
        }
    return result


__all__ = [
    "EXPECTED_DATASETS",
    "FiveDatasetSharedHeavyPretrainer",
    "run_five_dataset_shared_heavy",
    "summarize_five_dataset",
]
