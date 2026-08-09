"""Reset-safe masked-reconstruction batches for the parallel environment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from autorole.data.types import SensorGraphData
from autorole.graph.topology import edge_index_to_topology
from autorole.sim.data_replay import build_replay_segments
from autorole.tasks.temporal_multitask import build_temporal_multitask


@dataclass
class ReconstructionReplayBatch:
    x: np.ndarray
    mask: np.ndarray
    positions: np.ndarray
    event_region: np.ndarray
    event_center: np.ndarray
    task_score_mask: np.ndarray
    source_indices: np.ndarray
    coordinate_provenance: str
    replay_info: dict[str, Any]


def _dataset_topology(data: SensorGraphData):
    edges = np.asarray(data.edge_index) if data.edge_index is not None else np.empty((2, 0))
    if edges.ndim != 2 or edges.shape[0] != 2 or not edges.size:
        raise ValueError("reconstruction replay requires a non-empty dataset edge_index")
    destinations = edges[1].astype(np.int64)
    slots = max(1, int(np.bincount(destinations, minlength=len(data.node_ids)).max()))
    return edge_index_to_topology(edges, len(data.node_ids), slots, data.edge_weight)


class ReconstructionReplayFactory:
    """Create deterministic train/validation windows without exposing targets to actors."""

    def __init__(
        self,
        data: SensorGraphData,
        *,
        split: str,
        episode_steps: int,
        mask_seed: int,
        selection_seed: int,
        mask_ratio: float = 0.25,
        block_length: int = 8,
        mask_channel: int = 0,
        coordinate_seed: int = 23,
    ):
        if split not in {"train", "val"}:
            raise ValueError("reconstruction replay permits only train or val")
        if episode_steps <= 0:
            raise ValueError("episode_steps must be positive")
        if not 0 <= mask_channel < data.x.shape[2]:
            raise ValueError("mask_channel is out of range")
        self.data = data
        self.split = split
        self.episode_steps = int(episode_steps)
        self.mask_seed = int(mask_seed)
        self.selection_seed = int(selection_seed)
        self.mask_ratio = float(mask_ratio)
        self.block_length = int(block_length)
        self.mask_channel = int(mask_channel)
        self.coordinate_seed = int(coordinate_seed)
        self.topology = _dataset_topology(data)
        self.topology_provenance = str(
            data.metadata.get("graph_provenance", "dataset_edge_index")
        )
        self.task = build_temporal_multitask(
            data,
            split=split,
            topology=self.topology,
            topology_provenance=self.topology_provenance,
            mask_ratio=self.mask_ratio,
            mask_mode="node_block",
            block_length=self.block_length,
            forecast_horizon=1,
            mask_channels=(self.mask_channel,),
            seed=self.mask_seed,
        )
        offset_by_source = {
            int(source): offset for offset, source in enumerate(self.task.source_indices)
        }
        self.segment_offsets = tuple(
            np.asarray([offset_by_source[index] for index in segment.indices], dtype=np.int64)
            for segment in build_replay_segments(data, split=split)
            if len(segment.indices) >= self.episode_steps
        )
        if not self.segment_offsets:
            raise ValueError("no reset-safe reconstruction segment can satisfy episode_steps")

    def _positions(self) -> tuple[np.ndarray, str]:
        if self.data.coords is not None:
            values = np.asarray(self.data.coords, dtype=np.float32)
            if values.ndim != 2 or values.shape[0] != len(self.data.node_ids) or values.shape[1] < 2:
                raise ValueError("coords must have shape [nodes, >=2]")
            return values[:, :2].copy(), str(
                self.data.metadata.get("coordinate_provenance", "dataset_coordinates")
            )
        rng = np.random.default_rng(self.coordinate_seed)
        return (
            rng.uniform(0.0, 4.0, size=(len(self.data.node_ids), 2)).astype(np.float32),
            f"seeded_virtual:random_uniform:seed={self.coordinate_seed}:area_m=4x4",
        )

    def _window_offsets(self, seed: int) -> np.ndarray:
        rng = np.random.default_rng(
            np.random.SeedSequence([self.selection_seed, int(seed)])
        )
        segment = self.segment_offsets[int(rng.integers(0, len(self.segment_offsets)))]
        maximum = len(segment) - self.episode_steps
        start = int(rng.integers(0, maximum + 1)) if maximum else 0
        return segment[start : start + self.episode_steps]

    def __call__(self, cfg: Mapping[str, Any], seed: int) -> ReconstructionReplayBatch:
        nodes, channels = self.data.x.shape[1:]
        if int(cfg["data"]["num_nodes"]) != nodes:
            raise ValueError("config node count differs from reconstruction data")
        if int(cfg["model"]["sensor_dim"]) != channels:
            raise ValueError("config sensor_dim differs from reconstruction data")
        offsets = self._window_offsets(seed)
        sources = self.task.source_indices[offsets]
        positions, coordinate_provenance = self._positions()
        score_mask = self.task.reconstruction_mask[offsets, :, self.mask_channel] > 0
        if not np.any(score_mask):
            raise ValueError("selected reconstruction window has no masked targets")
        return ReconstructionReplayBatch(
            x=np.asarray(self.task.input[offsets], dtype=np.float32).copy(),
            mask=np.asarray(self.task.input_mask[offsets], dtype=np.float32).copy(),
            positions=positions,
            event_region=np.asarray(
                self.task.reconstruction_target[offsets, :, self.mask_channel],
                dtype=np.float32,
            ).copy(),
            event_center=np.full((len(offsets), 2), np.nan, dtype=np.float32),
            task_score_mask=np.asarray(score_mask, dtype=bool),
            source_indices=np.asarray(sources, dtype=np.int64),
            coordinate_provenance=coordinate_provenance,
            replay_info={
                "replay_kind": "masked_reconstruction_causal",
                "split": self.split,
                "held_out_test_consulted": False,
                "source_start": int(sources[0]),
                "source_stop": int(sources[-1]) + 1,
                "source_length": int(len(sources)),
                "mask_seed": self.mask_seed,
                "mask_mode": "node_block",
                "mask_ratio": self.mask_ratio,
                "block_length": self.block_length,
                "mask_channel": self.mask_channel,
                "topology_provenance": self.topology_provenance,
            },
        )

    def describe(self) -> dict[str, Any]:
        return {
            "dataset": self.data.metadata.get("dataset", "unknown"),
            "split": self.split,
            "held_out_test_consulted": False,
            "segments": len(self.segment_offsets),
            "episode_steps": self.episode_steps,
            "mask_seed": self.mask_seed,
            "mask_mode": "node_block",
            "mask_ratio": self.mask_ratio,
            "block_length": self.block_length,
            "mask_channel": self.mask_channel,
            "topology_provenance": self.topology_provenance,
        }


__all__ = ["ReconstructionReplayBatch", "ReconstructionReplayFactory"]
