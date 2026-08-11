"""Pure local two-dimensional pair-interaction mathematics for OPPORTUNITY.

Each reporter maps its allowed 62-value local feature to two scalars.  The
target evaluates all six unordered K=2 pairs with one target-specific symmetric
bilinear form plus the already frozen target/pair bias.  This module owns no
dataset, label, split, counterfactual evaluation, artifact, or file I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from autorole.train.opportunity_information_model import NODE_COUNT, reporter_pairs
from autorole.train.opportunity_residual_model import PairBias, PairScores
from autorole.train.opportunity_selector_model import (
    BID_FEATURE_DIM,
    REPORTER_ID_SLICE,
    TARGET_ID_SLICE,
)


EMBEDDING_DIM = 2
INTERACTION_SHAPE = (NODE_COUNT, EMBEDDING_DIM, EMBEDDING_DIM)
INTERACTION_UNIQUE_PER_TARGET = 3
INTERACTION_UNIQUE_CONSTANT_COUNT = NODE_COUNT * INTERACTION_UNIQUE_PER_TARGET
PAIR_COUNT = 6


def _integer(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _node(value: object, name: str) -> int:
    node = _integer(value, name)
    if not 0 <= node < NODE_COUNT:
        raise ValueError(f"{name} is outside the five-node contract")
    return node


def _one_hot(node: int) -> np.ndarray:
    values = np.zeros(NODE_COUNT, dtype=np.float64)
    values[node] = 1.0
    return values


def _permutation(value: Mapping[int, int]) -> dict[int, int]:
    if not isinstance(value, Mapping):
        raise ValueError("node permutation must be a mapping")
    parsed: dict[int, int] = {}
    for raw_source, raw_destination in value.items():
        source = _node(raw_source, "permutation source")
        destination = _node(raw_destination, "permutation destination")
        if source in parsed:
            raise ValueError("permutation sources must be unique")
        parsed[source] = destination
    nodes = set(range(NODE_COUNT))
    if set(parsed) != nodes or set(parsed.values()) != nodes:
        raise ValueError("node permutation must be a five-node bijection")
    return parsed


@dataclass(frozen=True)
class LocalEmbeddingModel:
    """One shared no-intercept linear map from local features to two scalars."""

    weights: np.ndarray

    def __post_init__(self) -> None:
        try:
            values = np.asarray(self.weights, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError("local embedding weights must be numeric") from error
        if values.shape != (BID_FEATURE_DIM, EMBEDDING_DIM):
            raise ValueError(
                "local embedding weights must have shape "
                f"({BID_FEATURE_DIM}, {EMBEDDING_DIM})"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("local embedding weights must be finite")
        object.__setattr__(self, "weights", values.copy())

    def predict(self, features: np.ndarray) -> np.ndarray:
        rows = np.asarray(features, dtype=np.float64)
        single = rows.ndim == 1
        if single:
            rows = rows[None, :]
        if (
            rows.ndim != 2
            or rows.shape[1] != BID_FEATURE_DIM
            or not np.all(np.isfinite(rows))
        ):
            raise ValueError("local embedding features must be finite 62-value rows")
        result = rows @ self.weights
        return result[0] if single else result


@dataclass(frozen=True)
class SymmetricBilinearInteraction:
    """Five target-specific symmetric 2x2 interaction matrices."""

    matrices: np.ndarray

    def __post_init__(self) -> None:
        try:
            values = np.asarray(self.matrices, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError("interaction matrices must be numeric") from error
        if values.shape != INTERACTION_SHAPE:
            raise ValueError(f"interaction matrices must have shape {INTERACTION_SHAPE}")
        if not np.all(np.isfinite(values)):
            raise ValueError("interaction matrices must be finite")
        if not np.array_equal(values, values.transpose(0, 2, 1)):
            raise ValueError("interaction matrices must be exactly symmetric")
        object.__setattr__(self, "matrices", values.copy())


def interaction_from_unique_parameters(
    parameters: np.ndarray,
) -> SymmetricBilinearInteraction:
    """Expand five ``[m00, m01, m11]`` rows into symmetric matrices."""

    values = np.asarray(parameters, dtype=np.float64)
    if values.shape != (NODE_COUNT, INTERACTION_UNIQUE_PER_TARGET):
        raise ValueError("interaction parameters must have shape (5, 3)")
    if not np.all(np.isfinite(values)):
        raise ValueError("interaction parameters must be finite")
    matrices = np.zeros(INTERACTION_SHAPE, dtype=np.float64)
    matrices[:, 0, 0] = values[:, 0]
    matrices[:, 0, 1] = values[:, 1]
    matrices[:, 1, 0] = values[:, 1]
    matrices[:, 1, 1] = values[:, 2]
    return SymmetricBilinearInteraction(matrices)


def symmetric_pair_design(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Linearize ``left.T @ [[a,b],[b,c]] @ right`` as three features."""

    lhs = np.asarray(left, dtype=np.float64)
    rhs = np.asarray(right, dtype=np.float64)
    if (
        lhs.shape != rhs.shape
        or lhs.ndim < 1
        or lhs.shape[-1] != EMBEDDING_DIM
        or not np.all(np.isfinite(lhs))
        or not np.all(np.isfinite(rhs))
    ):
        raise ValueError("pair embeddings must have equal finite [..., 2] shapes")
    return np.stack(
        (
            lhs[..., 0] * rhs[..., 0],
            lhs[..., 0] * rhs[..., 1] + lhs[..., 1] * rhs[..., 0],
            lhs[..., 1] * rhs[..., 1],
        ),
        axis=-1,
    )


def embed_reporters(
    model: LocalEmbeddingModel,
    features_by_reporter: Mapping[int, np.ndarray],
    *,
    target: int,
) -> dict[int, np.ndarray]:
    """Embed exactly four correctly identified non-target local feature rows."""

    if not isinstance(model, LocalEmbeddingModel):
        raise ValueError("model must be a LocalEmbeddingModel")
    target_node = _node(target, "target")
    if not isinstance(features_by_reporter, Mapping):
        raise ValueError("reporter features must be a mapping")
    expected = set(range(NODE_COUNT)) - {target_node}
    features: dict[int, np.ndarray] = {}
    for raw_reporter, raw_feature in features_by_reporter.items():
        reporter = _node(raw_reporter, "reporter")
        if reporter in features:
            raise ValueError("reporter feature identities must be unique")
        feature = np.asarray(raw_feature, dtype=np.float64)
        if feature.shape != (BID_FEATURE_DIM,) or not np.all(np.isfinite(feature)):
            raise ValueError("each reporter feature must be one finite 62-value row")
        if not np.array_equal(feature[TARGET_ID_SLICE], _one_hot(target_node)):
            raise ValueError("feature target identity disagrees with requested target")
        if not np.array_equal(feature[REPORTER_ID_SLICE], _one_hot(reporter)):
            raise ValueError("feature reporter identity disagrees with mapping key")
        features[reporter] = feature
    if set(features) != expected:
        raise ValueError("reporter features must contain exactly four non-target nodes")
    return {
        reporter: np.asarray(model.predict(features[reporter]), dtype=np.float64)
        for reporter in sorted(features)
    }


def _validated_embeddings(
    embeddings_by_reporter: Mapping[int, np.ndarray], *, target: int
) -> tuple[dict[int, np.ndarray], int]:
    target_node = _node(target, "target")
    if not isinstance(embeddings_by_reporter, Mapping):
        raise ValueError("reporter embeddings must be a mapping")
    expected = set(range(NODE_COUNT)) - {target_node}
    embeddings: dict[int, np.ndarray] = {}
    for raw_reporter, raw_embedding in embeddings_by_reporter.items():
        reporter = _node(raw_reporter, "reporter")
        if reporter in embeddings:
            raise ValueError("reporter embedding identities must be unique")
        embedding = np.asarray(raw_embedding, dtype=np.float64)
        if embedding.shape != (EMBEDDING_DIM,) or not np.all(np.isfinite(embedding)):
            raise ValueError("each reporter embedding must contain two finite scalars")
        embeddings[reporter] = embedding
    if set(embeddings) != expected:
        raise ValueError("reporter embeddings must contain exactly four non-target nodes")
    return embeddings, target_node


def score_bilinear_pairs(
    embeddings_by_reporter: Mapping[int, np.ndarray],
    pair_bias: PairBias,
    interaction: SymmetricBilinearInteraction,
    *,
    target: int,
) -> PairScores:
    """Score all six edges as frozen bias plus one symmetric bilinear term."""

    if not isinstance(pair_bias, PairBias):
        raise ValueError("pair_bias must be a PairBias")
    if not isinstance(interaction, SymmetricBilinearInteraction):
        raise ValueError("interaction must be a SymmetricBilinearInteraction")
    embeddings, target_node = _validated_embeddings(
        embeddings_by_reporter, target=target
    )
    pairs = reporter_pairs(target_node)
    matrix = interaction.matrices[target_node]
    scores = np.asarray(
        [
            pair_bias.values[target_node, index]
            + embeddings[left] @ matrix @ embeddings[right]
            for index, (left, right) in enumerate(pairs)
        ],
        dtype=np.float64,
    )
    return PairScores(target=target_node, pairs=pairs, scores=scores)


@dataclass(frozen=True)
class StaticAnchoredBilinearModel:
    """Frozen static bias plus a shared local embedder and target interaction."""

    pair_bias: PairBias
    embedding_model: LocalEmbeddingModel
    interaction: SymmetricBilinearInteraction

    def __post_init__(self) -> None:
        if not isinstance(self.pair_bias, PairBias):
            raise ValueError("pair_bias must be a PairBias")
        if not isinstance(self.embedding_model, LocalEmbeddingModel):
            raise ValueError("embedding_model must be a LocalEmbeddingModel")
        if not isinstance(self.interaction, SymmetricBilinearInteraction):
            raise ValueError("interaction must be a SymmetricBilinearInteraction")

    def score(
        self, features_by_reporter: Mapping[int, np.ndarray], *, target: int
    ) -> PairScores:
        embeddings = embed_reporters(
            self.embedding_model, features_by_reporter, target=target
        )
        return score_bilinear_pairs(
            embeddings, self.pair_bias, self.interaction, target=target
        )

    def select(
        self, features_by_reporter: Mapping[int, np.ndarray], *, target: int
    ) -> tuple[int, int]:
        return self.score(features_by_reporter, target=target).best_pair()


def permute_interaction_targets(
    interaction: SymmetricBilinearInteraction,
    permutation: Mapping[int, int],
) -> SymmetricBilinearInteraction:
    """Relabel target rows while preserving the shared reporter embedding basis."""

    if not isinstance(interaction, SymmetricBilinearInteraction):
        raise ValueError("interaction must be a SymmetricBilinearInteraction")
    parsed = _permutation(permutation)
    matrices = np.empty(INTERACTION_SHAPE, dtype=np.float64)
    for source, destination in parsed.items():
        matrices[destination] = interaction.matrices[source]
    return SymmetricBilinearInteraction(matrices)


__all__ = [
    "EMBEDDING_DIM",
    "INTERACTION_SHAPE",
    "INTERACTION_UNIQUE_CONSTANT_COUNT",
    "LocalEmbeddingModel",
    "StaticAnchoredBilinearModel",
    "SymmetricBilinearInteraction",
    "embed_reporters",
    "interaction_from_unique_parameters",
    "permute_interaction_targets",
    "score_bilinear_pairs",
    "symmetric_pair_design",
]
