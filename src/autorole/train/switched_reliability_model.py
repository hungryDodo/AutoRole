"""Causal five-node switched-link traces for a synthetic mechanism gate."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import combinations, combinations_with_replacement

import numpy as np


TRANSFORMS = np.asarray(
    [
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
        [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
        [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
        [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
    ],
    dtype=np.float64,
)
PAIR_CYCLE = ((0, 1), (0, 2), (0, 3), (1, 3), (2, 3), (1, 2))
SPLIT_EPISODE_IDS = {
    "train": frozenset(range(32)),
    "design_spike": frozenset(range(32, 48)),
    "validation": frozenset(range(64, 80)),
}
RESERVED_TEST_EPISODE_IDS = frozenset(range(80, 96))


@dataclass(frozen=True)
class ReliabilityGeneratorConfig:
    global_seed: int = 20_260_809
    episode_steps: int = 160
    target_history_steps: int = 32
    dropout_start: int = 64
    dropout_steps: int = 64
    latent_phi: tuple[float, ...] = (0.97, 0.94, 0.90)
    sensor_noise_std: float = 0.05
    p_good: float = 0.85
    p_bad: float = 0.60
    regime_dwell_steps: int = 16
    reporter_count: int = 2

    def validate(self) -> None:
        if self != type(self)():
            raise ValueError("switched-reliability generator must match frozen v1")


@dataclass(frozen=True)
class ReporterLocalTrace:
    sensor: np.ndarray
    heartbeat_success: np.ndarray
    target_node: int


@dataclass(frozen=True)
class PrivateScoringTrace:
    target_truth: np.ndarray
    target_observation: np.ndarray
    delivery_probability: np.ndarray
    payload_success: np.ndarray
    hidden_good: np.ndarray
    switch_indices: tuple[int, ...]


@dataclass(frozen=True)
class ReliabilityEpisode:
    episode_id: int
    split: str
    local: ReporterLocalTrace
    private: PrivateScoringTrace


def reporter_nodes(target: int) -> tuple[int, ...]:
    return tuple(node for node in range(5) if node != int(target))


def reporter_pairs(target: int) -> tuple[tuple[int, int], ...]:
    return tuple(combinations(reporter_nodes(target), 2))


def _rng(config: ReliabilityGeneratorConfig, split: str, episode: int, stream: int):
    split_code = {"train": 11, "design_spike": 17, "validation": 23}.get(split)
    if split_code is None:
        raise ValueError("test reliability namespace must never be instantiated")
    return np.random.default_rng(
        np.random.SeedSequence([config.global_seed, split_code, int(episode), stream])
    )


def _balanced_offsets(config: ReliabilityGeneratorConfig, split: str, ids: tuple[int, ...]):
    rng = _rng(config, split, 0, 101)
    result = {}
    for target in range(5):
        target_ids = tuple(episode for episode in ids if episode % 5 == target)
        if not target_ids:
            continue
        contributions = []
        for offset in range(len(PAIR_CYCLE)):
            hidden, _, _ = _hidden_schedule(config, target, offset)
            contributions.append(hidden[64:128].sum(axis=0))
        best = None
        for offsets in combinations_with_replacement(
            range(len(PAIR_CYCLE)), len(target_ids)
        ):
            counts = np.sum([contributions[offset] for offset in offsets], axis=0)
            key = (int(counts.max() - counts.min()), tuple(counts), offsets)
            if best is None or key < best[0]:
                best = (key, offsets)
        assert best is not None
        assigned = rng.permutation(np.asarray(best[1], dtype=np.int64))
        result.update(
            (episode, int(offset)) for episode, offset in zip(target_ids, assigned)
        )
    return result


def _hidden_schedule(
    config: ReliabilityGeneratorConfig, target: int, offset: int
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    candidates = reporter_nodes(target)
    hidden = np.zeros((config.episode_steps, 4), dtype=bool)
    probabilities = np.full((config.episode_steps, 4), config.p_bad, dtype=np.float64)
    switches = []
    first = config.dropout_start - config.regime_dwell_steps
    starts = (first,) + tuple(
        config.dropout_start + index * config.regime_dwell_steps
        for index in range(1, 4)
    )
    stops = tuple(
        config.dropout_start + index * config.regime_dwell_steps
        for index in range(1, 5)
    )
    for regime, (start, stop) in enumerate(zip(starts, stops)):
        local_pair = PAIR_CYCLE[(offset + regime) % len(PAIR_CYCLE)]
        hidden[start:stop, list(local_pair)] = True
        probabilities[start:stop, list(local_pair)] = config.p_good
        if start > config.dropout_start:
            switches.append(start)
    hidden[:first] = hidden[first]
    probabilities[:first] = probabilities[first]
    final = config.dropout_start + config.dropout_steps
    hidden[final:] = hidden[final - 1]
    probabilities[final:] = probabilities[final - 1]
    if any(len(set(PAIR_CYCLE[index]) & set(PAIR_CYCLE[(index + 1) % 6])) != 1 for index in range(6)):
        raise AssertionError("reliability pair cycle must retain exactly one reporter")
    return hidden, probabilities, tuple(switches)


def generate_reliability_split(
    config: ReliabilityGeneratorConfig, split: str, episode_ids: tuple[int, ...]
) -> tuple[ReliabilityEpisode, ...]:
    config.validate()
    requested = tuple(int(value) for value in episode_ids)
    allowed = SPLIT_EPISODE_IDS.get(split)
    if (
        allowed is None
        or not requested
        or len(set(requested)) != len(requested)
        or not set(requested).issubset(allowed)
        or set(requested) & RESERVED_TEST_EPISODE_IDS
    ):
        raise ValueError("reliability episode IDs are not allowed for this split")
    offsets = _balanced_offsets(config, split, episode_ids)
    episodes = []
    phi = np.asarray(config.latent_phi, dtype=np.float64)
    innovation = np.sqrt(1.0 - np.square(phi))
    for episode_id in episode_ids:
        target = int(episode_id % 5)
        latent_rng = _rng(config, split, episode_id, 1)
        noise_rng = _rng(config, split, episode_id, 2)
        heartbeat_rng = _rng(config, split, episode_id, 3)
        payload_rng = _rng(config, split, episode_id, 4)
        latent = np.empty((config.episode_steps, 3), dtype=np.float64)
        latent[0] = latent_rng.standard_normal(3)
        for step in range(1, config.episode_steps):
            latent[step] = phi * latent[step - 1] + innovation * latent_rng.standard_normal(3)
        observed = np.einsum("nij,tj->tni", TRANSFORMS, latent)
        observed += config.sensor_noise_std * noise_rng.standard_normal(observed.shape)
        candidates = reporter_nodes(target)
        hidden, probability, switches = _hidden_schedule(config, target, offsets[episode_id])
        heartbeat = heartbeat_rng.random(probability.shape) < probability
        payload = payload_rng.random(probability.shape) < probability
        episodes.append(
            ReliabilityEpisode(
                episode_id=int(episode_id),
                split=split,
                local=ReporterLocalTrace(
                    sensor=observed[:, candidates].copy(),
                    heartbeat_success=heartbeat,
                    target_node=target,
                ),
                private=PrivateScoringTrace(
                    target_truth=(latent @ TRANSFORMS[target].T),
                    target_observation=observed[:, target].copy(),
                    delivery_probability=probability,
                    payload_success=payload,
                    hidden_good=hidden,
                    switch_indices=switches,
                ),
            )
        )
    return tuple(episodes)


def prior_ack_history(heartbeat: np.ndarray, step: int, history_steps: int) -> np.ndarray:
    if step < history_steps:
        raise ValueError("reliability bidder has insufficient causal ACK history")
    return np.asarray(heartbeat[step - history_steps : step], dtype=np.float64)


def bidder_feature(
    episode: ReliabilityEpisode, step: int, reporter_slot: int, history_steps: int
) -> np.ndarray:
    ack = prior_ack_history(episode.local.heartbeat_success, step, history_steps)
    sensor = episode.local.sensor[step - history_steps : step, reporter_slot]
    target = np.zeros(5, dtype=np.float64)
    target[episode.local.target_node] = 1.0
    age = (step - 64 + 1) / 64.0
    return np.concatenate((ack[:, reporter_slot], sensor.reshape(-1), target, [age]))


def episode_trace_sha256(episode: ReliabilityEpisode) -> str:
    digest = hashlib.sha256()
    digest.update(f"{episode.split}:{episode.episode_id}:{episode.local.target_node}".encode())
    arrays = (
        episode.local.sensor,
        episode.local.heartbeat_success,
        episode.private.target_truth,
        episode.private.target_observation,
        episode.private.delivery_probability,
        episode.private.payload_success,
        episode.private.hidden_good,
    )
    for array in arrays:
        values = np.ascontiguousarray(array)
        digest.update(str(values.shape).encode("ascii"))
        digest.update(values.dtype.str.encode("ascii"))
        digest.update(values.tobytes())
    digest.update(str(episode.private.switch_indices).encode("ascii"))
    return digest.hexdigest()


def local_feature(episode: ReliabilityEpisode, step: int) -> np.ndarray:
    start = 64 - 32
    history = episode.private.target_observation[start:64]
    target = np.zeros(5, dtype=np.float64)
    target[episode.local.target_node] = 1.0
    return np.concatenate((history.reshape(-1), target, [(step - 64 + 1) / 64.0]))


__all__ = [
    "ReliabilityEpisode",
    "ReliabilityGeneratorConfig",
    "ReporterLocalTrace",
    "PrivateScoringTrace",
    "TRANSFORMS",
    "RESERVED_TEST_EPISODE_IDS",
    "SPLIT_EPISODE_IDS",
    "bidder_feature",
    "episode_trace_sha256",
    "generate_reliability_split",
    "local_feature",
    "prior_ack_history",
    "reporter_nodes",
    "reporter_pairs",
]
