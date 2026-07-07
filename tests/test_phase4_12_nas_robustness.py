"""Phase 4.12 NAS robustness tests."""
import os
import sys

sys.path.insert(0, "/home/appuser/projects/AutoRole")


def test_robust_scoring_imports():
    """Test that robust_nas_scoring module imports correctly."""
    from swarm_sense.search.robust_nas_scoring import (
        compute_robust_score,
        rank_candidates_by_robustness,
        get_candidates_above_threshold,
    )
    print("Robust scoring imports OK")


def test_robust_score_computes():
    """Test that robust score computes correctly."""
    from swarm_sense.search.robust_nas_scoring import compute_robust_score

    # Test row with small memory footprint
    row = {
        "candidate_id": "test",
        "score": "0.9",
        "peak_kb": "50",
        "latency_surrogate": "800000",
        "risk_level": "low",
        "memory_blocked": "False",
    }
    score = compute_robust_score(row, loso_results=None, alpha=0.5)
    assert score > 0, f"Expected positive score, got {score}"
    print(f"Test score (small mem): {score:.4f}")

    # Test row with high memory
    row_high_mem = {
        "candidate_id": "test2",
        "score": "0.9",
        "peak_kb": "128",
        "latency_surrogate": "800000",
        "risk_level": "low",
        "memory_blocked": "False",
    }
    score_high_mem = compute_robust_score(row_high_mem, loso_results=None, alpha=0.5)
    assert score_high_mem < score, f"Expected lower score for high memory, got {score_high_mem}"
    print(f"Test score (high mem): {score_high_mem:.4f}")

    # Test with LOSO results
    loso_results = {
        "test3": {"mean_f1": 0.7, "std_f1": 0.1},
    }
    row_loso = {
        "candidate_id": "test3",
        "score": "0.9",
        "peak_kb": "50",
        "latency_surrogate": "800000",
        "risk_level": "low",
        "memory_blocked": "False",
    }
    score_loso = compute_robust_score(row_loso, loso_results=loso_results, alpha=0.5)
    # Should be: 0.7 - 0.5*0.1 - memory_penalty - latency_penalty
    # memory_penalty = 0 (50 < 64), latency_penalty ~= 0.04
    expected = 0.7 - 0.5 * 0.1 - 0.0
    assert abs(score_loso - expected) < 0.1, f"Expected ~{expected}, got {score_loso}"
    print(f"Test score (LOSO): {score_loso:.4f}")


def test_candidate_csv_exists():
    """Test that the Phase 4.11 candidate CSV exists."""
    path = (
        "/home/appuser/projects/AutoRole/docs/planning/phase4_11_workstreams/"
        "nas_shape_fix/phase4_11_top50_candidates.csv"
    )
    assert os.path.exists(path), f"Candidate CSV not found: {path}"


def test_ranking_produces_output():
    """Test that ranking produces correctly ordered output."""
    from swarm_sense.search.robust_nas_scoring import rank_candidates_by_robustness

    csv_path = (
        "/home/appuser/projects/AutoRole/docs/planning/phase4_11_workstreams/"
        "nas_shape_fix/phase4_11_top50_candidates.csv"
    )
    ranked = rank_candidates_by_robustness(csv_path)

    assert len(ranked) > 0, "Expected ranked candidates"
    assert len(ranked) == 50, f"Expected 50 candidates, got {len(ranked)}"

    # Check that scores are in descending order
    scores = [r["robust_score"] for r in ranked]
    assert scores == sorted(scores, reverse=True), "Scores should be descending"

    # Check that all candidates have robust_score
    for r in ranked:
        assert "robust_score" in r, f"Missing robust_score in {r}"
        assert "peak_kb" in r, f"Missing peak_kb in {r}"
        assert "memory_penalty" in r, f"Missing memory_penalty in {r}"

    print(f"Ranked {len(ranked)} candidates correctly")


def test_shortlist_csv_exists():
    """Test that the Phase 4.12 shortlist CSV was generated."""
    path = (
        "/home/appuser/projects/AutoRole/docs/planning/phase4_12_workstreams/"
        "nas_robustness/phase4_12_robust_candidate_shortlist.csv"
    )
    assert os.path.exists(path), f"Shortlist CSV not found: {path}"

    # Check it has the expected columns
    import csv

    with open(path) as f:
        reader = csv.DictReader(f)
        row = next(reader)
        expected_cols = ["candidate_id", "family", "robust_score", "zero_shot_score", "peak_kb", "memory_penalty", "notes"]
        for col in expected_cols:
            assert col in row, f"Missing column: {col}"

    print("Shortlist CSV validated")


def test_summary_doc_exists():
    """Test that the Phase 4.12 summary doc exists."""
    path = (
        "/home/appuser/projects/AutoRole/docs/planning/phase4_12_workstreams/"
        "nas_robustness/phase4_12_nas_robustness_summary.md"
    )
    assert os.path.exists(path), f"Summary doc not found: {path}"


if __name__ == "__main__":
    test_robust_scoring_imports()
    test_robust_score_computes()
    test_candidate_csv_exists()
    test_ranking_produces_output()
    test_shortlist_csv_exists()
    test_summary_doc_exists()
    print("\nAll NAS robustness tests passed")
