"""Rule-based scoring for model profiles.

Multi-objective cost model combining:
- Accuracy (positive contribution)
- Latency penalty (per ms)
- Arena penalty (per KB)
- Binary size penalty (per KB)
- Communication cost penalty (per byte)
"""

from typing import Dict, List, Optional, Tuple, Any


def default_weights() -> dict:
    """Return default weight dictionary for score computation."""
    return {
        "accuracy_weight": 1.0,
        "latency_penalty": 0.001,      # per ms
        "arena_penalty": 0.01,          # per KB
        "binary_penalty": 0.001,        # per KB
        "communication_penalty": 0.1,   # per byte
    }


def score_profile(row: dict, weights: Optional[dict] = None) -> Optional[float]:
    """
    Score a model profile row using multi-objective cost model.

    Score = accuracy_weight * accuracy
           - latency_penalty * latency_ms
           - arena_penalty * arena_kb
           - binary_penalty * binary_kb
           - communication_penalty * comm_bytes

    Args:
        row: Dictionary with model profile fields (accuracy, latency_ms,
             arena_kb, binary_kb, comm_bytes)
        weights: Optional weight dictionary. Uses defaults if None.

    Returns:
        Composite score, or None if critical field (accuracy) is missing.
    """
    if weights is None:
        weights = default_weights()

    # Accuracy is required; other fields default to 0 if missing
    if "accuracy" not in row or row["accuracy"] is None:
        return None

    accuracy = float(row["accuracy"])
    latency_ms = float(row.get("latency_ms", 0) or 0)
    arena_kb = float(row.get("arena_kb", 0) or 0)
    binary_kb = float(row.get("binary_kb", 0) or 0)
    comm_bytes = float(row.get("comm_bytes", 0) or 0)

    score = (
        weights["accuracy_weight"] * accuracy
        - weights["latency_penalty"] * latency_ms
        - weights["arena_penalty"] * arena_kb
        - weights["binary_penalty"] * binary_kb
        - weights["communication_penalty"] * comm_bytes
    )
    return score


def pareto_front(
    profiles: List[dict],
    metric1: str,
    metric2: str,
) -> List[dict]:
    """
    Identify non-dominated candidates on a 2D Pareto front.

    A candidate is dominated if there exists another candidate that is
    better or equal in both metrics and strictly better in at least one.

    Args:
        profiles: List of model profile dictionaries
        metric1: Primary metric name (higher is better, e.g., "accuracy")
        metric2: Secondary metric name (higher is better, e.g., "accuracy")

    Returns:
        List of non-dominated candidate profiles.
    """
    pareto = []
    for candidate in profiles:
        if metric1 not in candidate or metric2 not in candidate:
            continue
        v1 = candidate[metric1]
        v2 = candidate[metric2]
        if v1 is None or v2 is None:
            continue

        is_dominated = False
        for other in profiles:
            if other is candidate:
                continue
            if metric1 not in other or metric2 not in other:
                continue
            o1 = other[metric1]
            o2 = other[metric2]
            if o1 is None or o2 is None:
                continue

            # other dominates candidate if it is >= in both and > in at least one
            if o1 >= v1 and o2 >= v2 and (o1 > v1 or o2 > v2):
                is_dominated = True
                break

        if not is_dominated:
            pareto.append(candidate)

    return pareto


def pareto_front_multi(
    profiles: List[dict],
    objectives: List[str],
) -> List[dict]:
    """
    Identify non-dominated candidates across multiple objectives.

    All objectives are treated as "higher is better".

    Args:
        profiles: List of model profile dictionaries
        objectives: List of metric names to consider

    Returns:
        List of non-dominated candidate profiles.
    """
    pareto = []
    for candidate in profiles:
        values = []
        for obj in objectives:
            v = candidate.get(obj)
            if v is None:
                values = None
                break
            values.append(v)

        if values is None:
            continue

        is_dominated = False
        for other in profiles:
            if other is candidate:
                continue
            other_values = []
            for obj in objectives:
                v = other.get(obj)
                if v is None:
                    other_values = None
                    break
                other_values.append(v)

            if other_values is None:
                continue

            # other dominates candidate if >= in all and > in at least one
            all_ge = all(o >= v for o, v in zip(other_values, values))
            any_gt = any(o > v for o, v in zip(other_values, values))
            if all_ge and any_gt:
                is_dominated = True
                break

        if not is_dominated:
            pareto.append(candidate)

    return pareto