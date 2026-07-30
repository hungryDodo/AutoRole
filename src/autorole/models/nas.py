from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import random


@dataclass
class Candidate:
    hidden_dim: int
    message_dim: int
    max_neighbors: int
    communication_rounds: int
    block: str = "mlp"
    depth: int = 2
    heads: int = 1
    residual: bool = False
    buffer_reuse: bool = True

    @property
    def approx_params(self) -> int:
        # Rough sizing for the current AutoRole Cell family.
        h, msg, m = self.hidden_dim, self.message_dim, self.max_neighbors
        block_factor = {
            "linear": 1.0,
            "mlp": float(max(self.depth, 1)),
            "conv1d": 0.8,
            "depthwise_conv1d": 0.35,
            "recurrent": 3.0,
        }.get(self.block, 1.0)
        trunk = (h + 32) * h * block_factor
        heads = h * (5 + msg + 2) * self.heads
        residual = h * h if self.residual else 0
        return int(trunk + heads + residual + msg * 32 + m * msg)


def search_space() -> List[Candidate]:
    out = []
    for block in ["linear", "mlp", "conv1d", "depthwise_conv1d", "recurrent"]:
        for h in [8, 16, 32, 48, 64]:
            for msg in [4, 8, 16]:
                for depth in [1, 2, 3]:
                    for heads in [1, 2]:
                        for k in [1, 2, 3]:
                            out.append(
                                Candidate(
                                    h,
                                    msg,
                                    6,
                                    k,
                                    block=block,
                                    depth=depth,
                                    heads=heads,
                                    residual=depth > 1,
                                    buffer_reuse=True,
                                )
                            )
    return out


def filter_by_budget(candidates: Iterable[Candidate], max_params: int = 30000, max_msg: int = 16) -> List[Candidate]:
    return [c for c in candidates if c.approx_params <= max_params and c.message_dim <= max_msg]


def select_candidates(
    candidates: Iterable[Candidate],
    max_trials: int,
    strategy: str = "random",
    seed: int = 0,
) -> List[Candidate]:
    candidates = list(candidates)
    if strategy == "random":
        random.Random(seed).shuffle(candidates)
    elif strategy == "largest_first":
        candidates.sort(key=lambda candidate: candidate.approx_params, reverse=True)
    elif strategy != "grid":
        raise ValueError(f"unknown search strategy: {strategy}")
    return candidates[: int(max_trials)]
