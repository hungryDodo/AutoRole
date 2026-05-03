"""Candidate generation and filtering for NAS search.

This module handles random sampling of candidates from the search space,
applying hard constraints, and scoring them with zero-shot proxies.
"""

from __future__ import annotations

import random
from typing import List, Dict, Any, Tuple, Optional, Callable
import itertools

from swarm_sense.search.search_space import (
    ArchitectureConfig,
    SEARCH_SPACE,
    is_valid_config,
    random_sample_config,
)
from swarm_sense.search.zero_shot_proxy import (
    zero_shot_score,
    score_candidate,
    compare_to_baseline,
)


def sample_candidates(
    num_samples: int,
    seed: Optional[int] = None,
    max_attempts: int = 10000,
) -> List[ArchitectureConfig]:
    """Sample random valid candidates from the search space.

    Args:
        num_samples: Number of valid candidates to return
        seed: Random seed for reproducibility
        max_attempts: Maximum random samples before raising an error

    Returns:
        List of valid ArchitectureConfig objects
    """
    rng = random.Random(seed)
    candidates = []
    attempts = 0

    while len(candidates) < num_samples and attempts < max_attempts:
        config = random_sample_config(rng)
        valid, _ = is_valid_config(config)
        if valid:
            # Avoid duplicates using hash
            if config not in candidates:
                candidates.append(config)
        attempts += 1

    if len(candidates) < num_samples:
        raise RuntimeError(
            f"Could not sample {num_samples} valid candidates after {max_attempts} attempts. "
            f"Only found {len(candidates)}. The search space may be too constrained."
        )

    return candidates


def filter_candidates(
    candidates: List[ArchitectureConfig],
    blocked: bool = False,
) -> List[ArchitectureConfig]:
    """Filter candidates by memory blocking status.

    Args:
        candidates: List of candidate configurations
        blocked: If True, return only memory-blocked candidates.
                 If False, return only non-blocked candidates.

    Returns:
        Filtered list of candidates
    """
    filtered = []
    for config in candidates:
        result = zero_shot_score(config)
        if result.memory_blocked == blocked:
            filtered.append(config)
    return filtered


def score_and_rank_candidates(
    candidates: List[ArchitectureConfig],
) -> List[Tuple[ArchitectureConfig, float, Dict[str, Any]]]:
    """Score all candidates and return ranked list.

    Args:
        candidates: List of candidate configurations

    Returns:
        List of (config, score, details) tuples sorted by score descending
    """
    scored = []
    for config in candidates:
        score, blocked, details = score_candidate(config)
        details["config"] = config.to_dict()
        details["family"] = config.architecture_family
        scored.append((config, score, details))

    # Sort by score descending
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def generate_search_results(
    num_samples: int,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Generate and score candidates, returning comprehensive results.

    Args:
        num_samples: Number of candidates to sample
        seed: Random seed for reproducibility

    Returns:
        Dictionary with search results including all metrics
    """
    # Sample candidates
    candidates = sample_candidates(num_samples, seed=seed)

    # Score and rank
    ranked = score_and_rank_candidates(candidates)

    # Separate blocked and non-blocked
    memory_blocked = [c for c, score, details in ranked if details.get("memory_blocked")]
    feasible = [c for c, score, details in ranked if not details.get("memory_blocked")]

    # Family distribution for all sampled
    family_dist = {}
    for config in candidates:
        fam = config.architecture_family
        family_dist[fam] = family_dist.get(fam, 0) + 1

    # Family distribution for top feasible
    top_feasible = feasible[:50] if len(feasible) >= 50 else feasible
    top_family_dist = {}
    for config in top_feasible:
        fam = config.architecture_family
        top_family_dist[fam] = top_family_dist.get(fam, 0) + 1

    # Compare top candidates to baseline
    baseline_comparisons = []
    for config, score, details in ranked[:10]:
        comparison = compare_to_baseline(config)
        baseline_comparisons.append({
            "config": config.to_dict(),
            "score": score,
            "beats_baseline": comparison["beats_baseline"],
            "improvement_ratio": comparison["improvement_ratio"],
        })

    return {
        "sampled_count": len(candidates),
        "memory_blocked_count": len(memory_blocked),
        "feasible_count": len(feasible),
        "family_distribution": family_dist,
        "top_family_distribution": top_family_dist,
        "top_10_candidates": [
            {
                "rank": i + 1,
                "config": config.to_dict(),
                "score": score,
                "details": details,
            }
            for i, (config, score, details) in enumerate(ranked[:10])
        ],
        "top_50_candidates": [
            {
                "rank": i + 1,
                "config": config.to_dict(),
                "score": score,
                "details": details,
            }
            for i, (config, score, details) in enumerate(ranked[:50])
        ],
        "baseline_comparisons": baseline_comparisons,
        "any_beats_baseline": any(c["beats_baseline"] for c in baseline_comparisons),
    }
