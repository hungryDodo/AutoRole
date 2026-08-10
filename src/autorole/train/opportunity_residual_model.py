"""Pure static-anchored residual bidder mathematics for OPPORTUNITY.

The actor scores all six exact-K2 reporter pairs as one frozen target/pair
bias plus two reporter-local residual bids.  This module owns no dataset,
split, labels, counterfactual evaluation, artifact, or file I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from autorole.train.opportunity_information_model import NODE_COUNT, reporter_pairs
from autorole.train.opportunity_selector_model import (
    ScalarBidderModel,
    predict_individual_bids,
)


PAIR_COUNT = 6
PAIR_BIAS_SHAPE = (NODE_COUNT, PAIR_COUNT)
PAIR_BIAS_CONSTANT_COUNT = NODE_COUNT * PAIR_COUNT
EDGE_EVALUATIONS_PER_TARGET = PAIR_COUNT


def _integer(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _node(value: object, name: str) -> int:
    node = _integer(value, name)
    if not 0 <= node < NODE_COUNT:
        raise ValueError(f"{name} is outside the five-node contract")
    return node


def _pair(value: object, *, target: int, name: str) -> tuple[int, int]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must contain exactly two integer reporter nodes")
    if len(value) != 2:
        raise ValueError(f"{name} must contain exactly two integer reporter nodes")
    left = _node(value[0], f"{name} left reporter")
    right = _node(value[1], f"{name} right reporter")
    pair = tuple(sorted((left, right)))
    if pair not in reporter_pairs(target):
        raise ValueError(f"{name} must be one canonical non-target reporter pair")
    return pair


@dataclass(frozen=True)
class PairBias:
    """The 30 frozen target/pair constants used by the residual selector."""

    values: np.ndarray

    def __post_init__(self) -> None:
        try:
            values = np.asarray(self.values, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError("pair bias must be numeric") from error
        if values.shape != PAIR_BIAS_SHAPE:
            raise ValueError(f"pair bias must have shape {PAIR_BIAS_SHAPE}")
        if not np.all(np.isfinite(values)):
            raise ValueError("pair bias must be finite")
        object.__setattr__(self, "values", values.copy())


@dataclass(frozen=True)
class PairScores:
    """Canonical six-edge scores for one target."""

    target: int
    pairs: tuple[tuple[int, int], ...]
    scores: np.ndarray

    def __post_init__(self) -> None:
        target = _node(self.target, "target")
        canonical = reporter_pairs(target)
        values = np.asarray(self.scores, dtype=np.float64)
        if self.pairs != canonical:
            raise ValueError("scored pairs must use canonical lexicographic order")
        if values.shape != (PAIR_COUNT,) or not np.all(np.isfinite(values)):
            raise ValueError("pair scores must contain six finite edge values")
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "scores", values.copy())

    def best_pair(self) -> tuple[int, int]:
        """Return the greatest score; canonical pair order breaks exact ties."""

        return self.pairs[int(np.argmax(self.scores))]


def bias_from_static_pairs(
    static_pairs_by_target: Mapping[int, Sequence[int]],
) -> PairBias:
    """Encode each frozen static pair as the unique unit-bias winner.

    The one-hot construction is intentionally auditable: every target row has
    one value of 1 and five values of 0.  Therefore an exactly zero residual
    bidder reproduces the supplied static selector for every target.
    """

    if not isinstance(static_pairs_by_target, Mapping):
        raise ValueError("static pairs must be a mapping")
    parsed: dict[int, tuple[int, int]] = {}
    for raw_target, raw_pair in static_pairs_by_target.items():
        target = _node(raw_target, "static target")
        if target in parsed:
            raise ValueError("static target identities must be unique")
        parsed[target] = _pair(raw_pair, target=target, name="static pair")
    if set(parsed) != set(range(NODE_COUNT)):
        raise ValueError("static pairs must cover exactly all five targets")

    values = np.zeros(PAIR_BIAS_SHAPE, dtype=np.float64)
    for target in range(NODE_COUNT):
        index = reporter_pairs(target).index(parsed[target])
        values[target, index] = 1.0
    return PairBias(values)


def _validated_bids(
    bids_by_reporter: Mapping[int, float], *, target: int
) -> tuple[dict[int, float], int]:
    target_node = _node(target, "target")
    if not isinstance(bids_by_reporter, Mapping):
        raise ValueError("reporter bids must be a mapping")
    bids: dict[int, float] = {}
    for raw_reporter, raw_bid in bids_by_reporter.items():
        reporter = _node(raw_reporter, "reporter")
        if reporter in bids:
            raise ValueError("reporter bid identities must be unique")
        bid_array = np.asarray(raw_bid)
        if bid_array.ndim != 0:
            raise ValueError("each reporter bid must be one finite scalar")
        try:
            bid = float(raw_bid)
        except (TypeError, ValueError) as error:
            raise ValueError("each reporter bid must be one finite scalar") from error
        if not np.isfinite(bid):
            raise ValueError("reporter bids must be finite")
        bids[reporter] = bid
    expected = set(range(NODE_COUNT)) - {target_node}
    if set(bids) != expected:
        raise ValueError("reporter bids must contain exactly four non-target nodes")
    return bids, target_node


def score_residual_pairs(
    bids_by_reporter: Mapping[int, float],
    pair_bias: PairBias,
    *,
    target: int,
) -> PairScores:
    """Evaluate all six edges as bias[target, edge] + bid[left] + bid[right]."""

    if not isinstance(pair_bias, PairBias):
        raise ValueError("pair_bias must be a PairBias")
    bids, target_node = _validated_bids(bids_by_reporter, target=target)
    pairs = reporter_pairs(target_node)
    scores = np.asarray(
        [
            pair_bias.values[target_node, index] + bids[left] + bids[right]
            for index, (left, right) in enumerate(pairs)
        ],
        dtype=np.float64,
    )
    return PairScores(target=target_node, pairs=pairs, scores=scores)


def residual_training_targets(
    original_utilities: np.ndarray | Sequence[float],
    pair_bias: PairBias,
    *,
    target: int,
) -> np.ndarray:
    """Return the explicit residual objective: original_utility - pair_bias."""

    if not isinstance(pair_bias, PairBias):
        raise ValueError("pair_bias must be a PairBias")
    target_node = _node(target, "target")
    utilities = np.asarray(original_utilities, dtype=np.float64)
    if (
        utilities.ndim < 1
        or utilities.shape[-1] != PAIR_COUNT
        or not utilities.size
        or not np.all(np.isfinite(utilities))
    ):
        raise ValueError("original utilities must end in six finite pair values")
    return utilities - pair_bias.values[target_node]


@dataclass(frozen=True)
class StaticAnchoredResidualModel:
    """Frozen static pair bias plus one shared reporter-local residual bidder."""

    pair_bias: PairBias
    residual_bidder: ScalarBidderModel

    def __post_init__(self) -> None:
        if not isinstance(self.pair_bias, PairBias):
            raise ValueError("pair_bias must be a PairBias")
        if not isinstance(self.residual_bidder, ScalarBidderModel):
            raise ValueError("residual_bidder must be a ScalarBidderModel")

    def score(
        self, features_by_reporter: Mapping[int, np.ndarray], *, target: int
    ) -> PairScores:
        bids = predict_individual_bids(
            self.residual_bidder, features_by_reporter, target=target
        )
        return score_residual_pairs(bids, self.pair_bias, target=target)

    def select(
        self, features_by_reporter: Mapping[int, np.ndarray], *, target: int
    ) -> tuple[int, int]:
        return self.score(features_by_reporter, target=target).best_pair()


def permute_pair_bias(pair_bias: PairBias, permutation: Mapping[int, int]) -> PairBias:
    """Relabel targets/reporters while preserving every edge-associated constant."""

    if not isinstance(pair_bias, PairBias):
        raise ValueError("pair_bias must be a PairBias")
    if not isinstance(permutation, Mapping):
        raise ValueError("node permutation must be a mapping")
    parsed: dict[int, int] = {}
    for raw_source, raw_destination in permutation.items():
        source = _node(raw_source, "permutation source")
        destination = _node(raw_destination, "permutation destination")
        if source in parsed:
            raise ValueError("permutation sources must be unique")
        parsed[source] = destination
    nodes = set(range(NODE_COUNT))
    if set(parsed) != nodes or set(parsed.values()) != nodes:
        raise ValueError("node permutation must be a five-node bijection")

    values = np.empty(PAIR_BIAS_SHAPE, dtype=np.float64)
    for old_target in range(NODE_COUNT):
        new_target = parsed[old_target]
        new_pairs = reporter_pairs(new_target)
        for old_index, (left, right) in enumerate(reporter_pairs(old_target)):
            new_pair = tuple(sorted((parsed[left], parsed[right])))
            new_index = new_pairs.index(new_pair)
            values[new_target, new_index] = pair_bias.values[old_target, old_index]
    return PairBias(values)


__all__ = [
    "EDGE_EVALUATIONS_PER_TARGET",
    "PAIR_BIAS_CONSTANT_COUNT",
    "PAIR_BIAS_SHAPE",
    "PairBias",
    "PairScores",
    "StaticAnchoredResidualModel",
    "bias_from_static_pairs",
    "permute_pair_bias",
    "residual_training_targets",
    "score_residual_pairs",
]
