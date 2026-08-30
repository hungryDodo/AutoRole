"""Real-data matched-update smoke for heterogeneous sensor pretraining.

The implementation is intentionally small: it materializes only short windows
from the repository's official processed datasets, keeps dataset-specific input
and output layers, and shares one recurrent backbone.  It is an exploratory
single-seed diagnostic, not a confirmatory pretraining result.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import nn

from autorole.data.types import SensorGraphData, load_sensor_graph
from autorole.train.multidataset_batch import MultiDatasetBatch, TemporalTaskBatch


DEFAULT_REAL_SOURCES: Mapping[str, Path] = {
    "opportunity": Path("data/processed/official/opportunity_upper_body_imu"),
    "intel_lab": Path("data/processed/official/intel_full"),
    "metropt3": Path("data/processed/official/metropt3_apu_semantics_q7_v1"),
}


@dataclass(frozen=True)
class MaterializedBatches:
    train: Mapping[str, tuple[MultiDatasetBatch, ...]]
    validation: Mapping[str, tuple[MultiDatasetBatch, ...]]
    channels: Mapping[str, int]
    source_stats: Mapping[str, dict[str, object]]


class SharedBackbonePretrainer(nn.Module):
    """One shared GRU with dataset-specific adapters and two task heads."""

    def __init__(self, channels: Mapping[str, int], hidden_dim: int) -> None:
        super().__init__()
        if hidden_dim <= 0 or not channels:
            raise ValueError("hidden_dim and channels must be positive")
        self.hidden_dim = int(hidden_dim)
        self.backbone = nn.GRUCell(self.hidden_dim, self.hidden_dim)
        self.adapters = nn.ModuleDict(
            {
                name: nn.Sequential(nn.Linear(2 * count, self.hidden_dim), nn.Tanh())
                for name, count in sorted(channels.items())
            }
        )
        self.reconstruction_heads = nn.ModuleDict(
            {
                name: nn.Linear(self.hidden_dim, count)
                for name, count in sorted(channels.items())
            }
        )
        self.forecast_heads = nn.ModuleDict(
            {
                name: nn.Linear(self.hidden_dim, count)
                for name, count in sorted(channels.items())
            }
        )

    def forward(
        self,
        dataset_id: str,
        inputs: torch.Tensor,
        input_mask: torch.Tensor,
        reset_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if dataset_id not in self.adapters:
            raise KeyError(f"model has no adapter for {dataset_id!r}")
        if inputs.ndim != 4 or input_mask.shape != inputs.shape:
            raise ValueError("inputs and masks must have [batch,time,node,channel] shape")
        batch, steps, nodes, _ = inputs.shape
        if reset_mask.shape != (batch, steps):
            raise ValueError("reset_mask shape mismatch")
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
            hidden = self.backbone(embedded, hidden)
            reconstructions.append(
                self.reconstruction_heads[dataset_id](hidden).reshape(batch, nodes, -1)
            )
            forecasts.append(
                self.forecast_heads[dataset_id](hidden).reshape(batch, nodes, -1)
            )
        return torch.stack(reconstructions, dim=1), torch.stack(forecasts, dim=1)


def _contiguous_runs(data: SensorGraphData, split_name: str) -> list[tuple[int, int]]:
    if data.split is None:
        raise ValueError("processed data must carry official split arrays")
    indices = np.asarray(getattr(data.split, split_name), dtype=np.int64)
    if not len(indices):
        raise ValueError(f"split {split_name!r} is empty")
    resets = {int(value) for value in data.metadata.get("sequence_reset_indices", [])}
    starts = [int(indices[0])]
    stops: list[int] = []
    for previous, current in zip(indices[:-1], indices[1:]):
        if int(current) != int(previous) + 1 or int(current) in resets:
            stops.append(int(previous) + 1)
            starts.append(int(current))
    stops.append(int(indices[-1]) + 1)
    return list(zip(starts, stops))


def _draw_starts(
    runs: Sequence[tuple[int, int]],
    *,
    sequence_length: int,
    batch_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    required = sequence_length + 1
    counts = np.asarray(
        [max(0, stop - start - required + 1) for start, stop in runs], dtype=np.int64
    )
    total = int(counts.sum())
    if total <= 0:
        raise ValueError(f"no contiguous split span can provide {required} samples")
    offsets = rng.integers(0, total, size=batch_size)
    cumulative = np.cumsum(counts)
    run_ids = np.searchsorted(cumulative, offsets, side="right")
    previous = np.where(run_ids == 0, 0, cumulative[run_ids - 1])
    return np.asarray(
        [runs[int(run_id)][0] + int(offset - base) for run_id, offset, base in zip(run_ids, offsets, previous)],
        dtype=np.int64,
    )


def sample_pretraining_tasks(
    data: SensorGraphData,
    dataset_id: str,
    *,
    split_name: str,
    sequence_length: int,
    batch_size: int,
    mask_ratio: float,
    rng: np.random.Generator,
    source: str,
) -> MultiDatasetBatch:
    """Sample a reset-safe masked-reconstruction and forecast task pair."""

    if sequence_length <= 0 or batch_size <= 0 or not 0.0 < mask_ratio < 1.0:
        raise ValueError("sequence_length/batch_size/mask_ratio are invalid")
    runs = _contiguous_runs(data, split_name)
    selected_starts: list[int] = []
    for _ in range(batch_size):
        for attempt in range(64):
            candidate = int(
                _draw_starts(
                    runs,
                    sequence_length=sequence_length,
                    batch_size=1,
                    rng=rng,
                )[0]
            )
            if np.any(data.mask[candidate : candidate + sequence_length]):
                selected_starts.append(candidate)
                break
        else:
            raise ValueError(
                "could not sample a sequence with an observed reconstruction target "
                f"from {dataset_id}/{split_name} after {attempt + 1} attempts"
            )
    starts = np.asarray(selected_starts, dtype=np.int64)
    full_x = np.stack(
        [data.x[start : start + sequence_length + 1] for start in starts]
    ).astype(np.float32)
    full_mask = np.stack(
        [data.mask[start : start + sequence_length + 1] for start in starts]
    ).astype(np.float32)
    observed = full_mask[:, :-1].astype(bool)
    hidden = observed & (rng.random(observed.shape) < mask_ratio)
    for batch_index in range(batch_size):
        if not np.any(hidden[batch_index]):
            candidates = np.flatnonzero(observed[batch_index])
            if not len(candidates):
                raise ValueError("sampled sequence has no observed reconstruction target")
            hidden[batch_index].flat[int(candidates[0])] = True
    visible = observed & ~hidden
    inputs = np.where(visible, full_x[:, :-1], 0.0).astype(np.float32)
    input_mask = visible.astype(np.float32)
    reset_mask = np.zeros((batch_size, sequence_length), dtype=bool)
    reset_mask[:, 0] = True
    common_metadata = {
        "source": source,
        "split": split_name,
        "raw_starts": [int(value) for value in starts],
        "forecast_horizon": 1,
        "normalization": "official_train_only_processed_transform",
    }
    source_groups = []
    for start in starts:
        stop = int(start) + sequence_length + 1
        matches = [
            group
            for group in data.metadata.get("group_ranges", [])
            if int(group["start"]) <= int(start) and stop <= int(group["stop"])
        ]
        if len(matches) == 1:
            source_groups.append(
                {
                    key: matches[0][key]
                    for key in ("group_id", "subject", "file_name", "split")
                    if key in matches[0]
                }
            )
    if len(source_groups) == len(starts):
        common_metadata["source_groups"] = source_groups
    reconstruction = TemporalTaskBatch(
        dataset_id=dataset_id,
        task="masked_reconstruction",
        inputs=inputs,
        input_mask=input_mask,
        targets=full_x[:, :-1],
        target_mask=hidden.astype(np.float32),
        reset_mask=reset_mask,
        metadata=common_metadata,
    )
    forecast = TemporalTaskBatch(
        dataset_id=dataset_id,
        task="next_window_forecast",
        inputs=inputs,
        input_mask=input_mask,
        targets=full_x[:, 1:],
        target_mask=full_mask[:, 1:],
        reset_mask=reset_mask,
        metadata=common_metadata,
    )
    return MultiDatasetBatch((reconstruction, forecast))


def materialize_real_batches(
    sources: Mapping[str, str | Path],
    *,
    updates: int,
    validation_batches: int,
    sequence_length: int,
    batch_size: int,
    mask_ratio: float,
    seed: int,
    pamap2_max_rows_per_subject: int | None = None,
) -> MaterializedBatches:
    if updates <= 0 or validation_batches <= 0:
        raise ValueError("updates and validation_batches must be positive")
    train: dict[str, tuple[MultiDatasetBatch, ...]] = {}
    validation: dict[str, tuple[MultiDatasetBatch, ...]] = {}
    channels: dict[str, int] = {}
    stats: dict[str, dict[str, object]] = {}
    for dataset_index, (dataset_id, source_value) in enumerate(sources.items()):
        source = Path(source_value)
        if dataset_id == "pamap2":
            from autorole.data.pamap2 import ARCHIVE_NAME, load_pamap2_archive

            candidates = (
                source if source.is_file() else source / "_downloads" / ARCHIVE_NAME,
                source / "pamap2" / "_downloads" / ARCHIVE_NAME,
            )
            archive = next((candidate for candidate in candidates if candidate.is_file()), None)
            if archive is None:
                raise FileNotFoundError(
                    f"missing official PAMAP2 inner archive under source: {source}"
                )
            data = load_pamap2_archive(
                archive, max_rows_per_subject=pamap2_max_rows_per_subject
            ).normalized_copy()
        else:
            if not (source / "data.npz").is_file():
                raise FileNotFoundError(
                    f"missing official processed dataset: {source}/data.npz"
                )
            data = load_sensor_graph(source, normalize=True)
        channels[dataset_id] = int(data.x.shape[-1])
        rng = np.random.default_rng(seed + 1009 * dataset_index)
        train[dataset_id] = tuple(
            sample_pretraining_tasks(
                data,
                dataset_id,
                split_name="train",
                sequence_length=sequence_length,
                batch_size=batch_size,
                mask_ratio=mask_ratio,
                rng=rng,
                source=str(source),
            )
            for _ in range(updates)
        )
        validation[dataset_id] = tuple(
            sample_pretraining_tasks(
                data,
                dataset_id,
                split_name="val",
                sequence_length=sequence_length,
                batch_size=batch_size,
                mask_ratio=mask_ratio,
                rng=rng,
                source=str(source),
            )
            for _ in range(validation_batches)
        )
        normalization = data.normalization.contract if data.normalization else {}
        stats[dataset_id] = {
            "source": str(source),
            "shape": [int(value) for value in data.x.shape],
            "split_steps": {
                name: int(len(getattr(data.split, name)))
                for name in ("train", "val", "test")
            },
            "observed_fraction": float(data.mask.mean()),
            "normalization_method": normalization.get("method"),
            "normalization_profile": normalization.get("profile"),
            "sequence_resets": len(data.metadata.get("sequence_reset_indices", [])),
            "split_subjects": data.metadata.get("split_subjects"),
            "source_partition": data.metadata.get("source_partition"),
            "physical_topology_provenance": data.metadata.get(
                "physical_topology_provenance"
            ),
            "topology_claim": data.metadata.get("topology_claim"),
        }
        del data
        gc.collect()
    return MaterializedBatches(train, validation, channels, stats)


def _pair_loss(
    model: SharedBackbonePretrainer,
    batch: MultiDatasetBatch,
    *,
    device: str,
) -> tuple[torch.Tensor, dict[str, float]]:
    if len(batch.microbatches) != 2:
        raise ValueError("each dataset batch must contain exactly the two pretraining tasks")
    by_task = {item.task: item for item in batch.microbatches}
    reconstruction = by_task["masked_reconstruction"]
    forecast = by_task["next_window_forecast"]
    tensors = reconstruction.to_torch(device=device)
    reconstruction_pred, forecast_pred = model(
        reconstruction.dataset_id,
        tensors["inputs"],
        tensors["input_mask"],
        tensors["reset_mask"],
    )

    def masked_mse(prediction: torch.Tensor, task: TemporalTaskBatch) -> torch.Tensor:
        target = torch.as_tensor(task.targets, dtype=torch.float32, device=device)
        mask = torch.as_tensor(task.target_mask, dtype=torch.float32, device=device)
        return ((prediction - target).square() * mask).sum() / mask.sum().clamp_min(1.0)

    reconstruction_loss = masked_mse(reconstruction_pred, reconstruction)
    forecast_loss = masked_mse(forecast_pred, forecast)
    total = 0.5 * (reconstruction_loss + forecast_loss)
    return total, {
        "masked_reconstruction": float(reconstruction_loss.detach()),
        "next_window_forecast": float(forecast_loss.detach()),
        "combined": float(total.detach()),
    }


def _evaluate(
    model: SharedBackbonePretrainer,
    batches: Mapping[str, tuple[MultiDatasetBatch, ...]],
    *,
    device: str,
) -> dict[str, dict[str, float]]:
    model.eval()
    report: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for dataset_id, dataset_batches in batches.items():
            rows = [_pair_loss(model, batch, device=device)[1] for batch in dataset_batches]
            report[dataset_id] = {
                key: float(np.mean([row[key] for row in rows]))
                for key in ("masked_reconstruction", "next_window_forecast", "combined")
            }
    return report


def run_matched_update_analysis(
    batches: MaterializedBatches,
    *,
    hidden_dim: int,
    learning_rate: float,
    seed: int,
    device: str = "cpu",
) -> dict[str, object]:
    """Train three single models and one joint model from identical initialization."""

    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    torch.manual_seed(seed)
    template = SharedBackbonePretrainer(batches.channels, hidden_dim).to(device)
    initial = {name: value.detach().clone() for name, value in template.state_dict().items()}
    updates = len(next(iter(batches.train.values())))

    def fresh_model() -> SharedBackbonePretrainer:
        model = SharedBackbonePretrainer(batches.channels, hidden_dim).to(device)
        model.load_state_dict(initial)
        return model

    single_models: dict[str, SharedBackbonePretrainer] = {}
    single_tail: dict[str, float] = {}
    for dataset_id, dataset_batches in batches.train.items():
        model = fresh_model()
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        losses: list[float] = []
        model.train()
        for batch in dataset_batches:
            optimizer.zero_grad()
            loss, _ = _pair_loss(model, batch, device=device)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        single_models[dataset_id] = model
        single_tail[dataset_id] = float(np.mean(losses[-min(4, len(losses)) :]))

    joint = fresh_model()
    optimizer = torch.optim.Adam(joint.parameters(), lr=learning_rate)
    joint_tail: list[float] = []
    for update in range(updates):
        joint.train()
        optimizer.zero_grad()
        losses = [
            _pair_loss(joint, batches.train[dataset_id][update], device=device)[0]
            for dataset_id in batches.train
        ]
        loss = torch.stack(losses).mean()
        loss.backward()
        optimizer.step()
        joint_tail.append(float(loss.detach()))

    single_validation = {
        dataset_id: _evaluate(
            model, {dataset_id: batches.validation[dataset_id]}, device=device
        )[dataset_id]
        for dataset_id, model in single_models.items()
    }
    joint_validation = _evaluate(joint, batches.validation, device=device)
    comparison = {
        dataset_id: {
            "single_combined_mse": single_validation[dataset_id]["combined"],
            "joint_combined_mse": joint_validation[dataset_id]["combined"],
            "joint_improvement_percent": 100.0
            * (
                single_validation[dataset_id]["combined"]
                - joint_validation[dataset_id]["combined"]
            )
            / max(single_validation[dataset_id]["combined"], 1e-12),
        }
        for dataset_id in batches.train
    }
    return {
        "analysis_scope": "exploratory_real_data_single_seed_smoke",
        "matched_update_contract": {
            "optimizer_updates_per_model": updates,
            "dataset_microbatches_per_dataset": updates,
            "joint_datasets_per_update": len(batches.train),
            "single_datasets_per_update": 1,
            "matched": ["initial_state", "optimizer_updates", "per_dataset_microbatches"],
            "not_matched": ["total_examples_and_compute_per_optimizer_update"],
        },
        "parameter_counts": {
            "total": sum(parameter.numel() for parameter in template.parameters()),
            "shared_backbone": sum(parameter.numel() for parameter in template.backbone.parameters()),
        },
        "single_train_tail": single_tail,
        "joint_train_tail": float(np.mean(joint_tail[-min(4, len(joint_tail)) :])),
        "single_validation": single_validation,
        "joint_validation": joint_validation,
        "comparison": comparison,
    }


__all__ = [
    "DEFAULT_REAL_SOURCES",
    "MaterializedBatches",
    "SharedBackbonePretrainer",
    "materialize_real_batches",
    "run_matched_update_analysis",
    "sample_pretraining_tasks",
]
