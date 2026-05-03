"""Robust NAS scoring that penalizes high variance across subjects.

Phase 4.12: Update NAS objective to optimize cross-subject robustness.
Old objective: maximize val F1 on random split from training subjects (leaky).
New objective: optimize for LOSO mean F1 - alpha * std F1 - memory_penalty.

This module provides scoring functions that incorporate cross-subject robustness
into candidate ranking, rather than relying solely on zero-shot proxies.
"""

import csv
from typing import Dict, Optional, Any, List


def _get_candidate_id(row: Dict[str, str]) -> str:
    """Get candidate ID from row, falling back to rank if not present."""
    return row.get("candidate_id") or row.get("rank") or f"unknown_{id(row)}"


def compute_robust_score(
    candidate_row: Dict[str, str],
    loso_results: Optional[Dict[str, Dict[str, float]]] = None,
    alpha: float = 0.5,
) -> float:
    """
    Compute robust score for a NAS candidate.

    robust_score = mean_f1 - alpha * std_f1 - memory_penalty - latency_penalty

    For candidates without LOSO results, use zero-shot proxy + variance penalty.

    Args:
        candidate_row: Dict from the candidate CSV (with zero_shot_score, peak_kb fields).
        loso_results: Optional dict mapping candidate_id -> {mean_f1, std_f1, ...}.
        alpha: Penalty coefficient for cross-subject variance (default 0.5).

    Returns:
        Robust score (higher is better).
    """
    zero_shot_score = float(candidate_row.get("score", candidate_row.get("zero_shot_score", 0.5)))
    peak_kb = float(candidate_row.get("peak_kb", 100))
    candidate_id = _get_candidate_id(candidate_row)

    # Memory penalty: candidates > 64KB get penalized
    # 10% penalty per 64KB over the limit
    memory_penalty = max(0, peak_kb - 64) / 64 * 0.1

    # Latency surrogate penalty (if available)
    latency_surrogate = float(candidate_row.get("latency_surrogate", 0))
    # Normalize latency to similar scale as F1 scores (0-1 range)
    # Higher latency surrogate means more compute, so penalize
    latency_penalty = 0.0
    if latency_surrogate > 0:
        # Rough normalization: 10M ops -> 0.1 penalty
        latency_penalty = min(latency_surrogate / 100_000_000 * 0.05, 0.1)

    # For candidates with LOSO results
    if loso_results and candidate_id in loso_results:
        loso = loso_results[candidate_id]
        mean_f1 = loso["mean_f1"]
        std_f1 = loso["std_f1"]
        robust_score = mean_f1 - alpha * std_f1 - memory_penalty - latency_penalty
    else:
        # Use zero-shot as proxy, add conservative variance penalty
        # High zero-shot doesn't guarantee low cross-subject variance
        robust_score = zero_shot_score - 0.05 - memory_penalty - latency_penalty

    return robust_score


def rank_candidates_by_robustness(
    csv_path: str,
    loso_results: Optional[Dict[str, Dict[str, float]]] = None,
    alpha: float = 0.5,
) -> List[Dict[str, Any]]:
    """
    Rank candidates by robust score.

    Args:
        csv_path: Path to the candidate CSV file.
        loso_results: Optional LOSO results dict.
        alpha: Variance penalty coefficient.

    Returns:
        List of candidate rows sorted by robust_score descending.
    """
    rows = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            score = compute_robust_score(row, loso_results, alpha)
            row["robust_score"] = score
            # Compute memory penalty for the output
            peak_kb = float(row.get("peak_kb", 100))
            row["memory_penalty"] = max(0, peak_kb - 64) / 64 * 0.1
            rows.append(row)

    # Sort by robust score descending
    rows.sort(key=lambda r: r["robust_score"], reverse=True)
    return rows


def get_candidates_above_threshold(
    rows: List[Dict[str, Any]],
    threshold: float = 0.0,
) -> List[Dict[str, Any]]:
    """Filter candidates with robust_score above a threshold."""
    return [r for r in rows if r.get("robust_score", -999) > threshold]


def format_row(row: Dict[str, Any]) -> str:
    """Format a candidate row for display."""
    return (
        f"candidate_id={row.get('candidate_id', 'unknown')}, "
        f"robust_score={row.get('robust_score', 0):.4f}, "
        f"zero_shot_score={row.get('zero_shot_score', 'N/A')}, "
        f"peak_kb={row.get('peak_kb', 'N/A')}, "
        f"memory_penalty={row.get('memory_penalty', 0):.4f}"
    )


if __name__ == "__main__":
    import sys

    csv_path = sys.argv[1] if len(sys.argv) > 1 else (
        "/home/appuser/projects/AutoRole/docs/planning/phase4_11_workstreams/"
        "nas_shape_fix/phase4_11_top50_candidates.csv"
    )
    ranked = rank_candidates_by_robustness(csv_path)

    print("Top 10 robust candidates:")
    for r in ranked[:10]:
        print(f"  {format_row(r)}")

    print(f"\nTotal candidates ranked: {len(ranked)}")

    # Show top candidates with memory warnings
    print("\nCandidates with memory warnings (>64KB peak):")
    for r in ranked:
        if float(r.get("peak_kb", 0)) > 64:
            print(f"  {format_row(r)}")
