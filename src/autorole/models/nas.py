from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List


@dataclass
class Candidate:
    hidden_dim: int
    message_dim: int
    max_neighbors: int
    communication_rounds: int

    @property
    def approx_params(self) -> int:
        # Rough sizing for the current AutoRole Cell family.
        h, msg, m = self.hidden_dim, self.message_dim, self.max_neighbors
        return int((h + 32) * 2 * h + h * (5 + msg + 2) + msg * 32 + m * msg)


def search_space() -> List[Candidate]:
    out = []
    for h in [8, 16, 32, 48]:
        for msg in [4, 8, 16]:
            for deg in [4, 6]:
                for k in [1, 2, 3]:
                    out.append(Candidate(h, msg, deg, k))
    return out


def filter_by_budget(candidates: Iterable[Candidate], max_params: int = 30000, max_msg: int = 16) -> List[Candidate]:
    return [c for c in candidates if c.approx_params <= max_params and c.message_dim <= max_msg]
