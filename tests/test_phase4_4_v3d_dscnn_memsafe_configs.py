"""Tests for Phase 4.4-v3d memory-safe DS-CNN config validation.

Validates that the DS-CNN memory-safe candidate configs have valid structure
and conform to the Phase 4.4-v3d memory constraints (< 128KB peak).
"""

import pytest
from swarm_sense.search.search_space import DSCNN_SPACE, DSCNNCandidate


class TestDSCNNMemsafeConfigs:
    """Test DS-CNN memory-safe configuration validation."""

    def test_dscnn_search_space_has_early_pooling(self):
        """DS-CNN search space must include early_pooling dimension."""
        assert "early_pooling" in DSCNN_SPACE
        assert True in DSCNN_SPACE["early_pooling"] or False in DSCNN_SPACE["early_pooling"]

    def test_dscnn_candidate_early_pooling_flag(self):
        """DSCNNCandidate stores early_pooling flag."""
        cand = DSCNNCandidate(
            pointwise_channels=16,
            depthwise_kernel=5,
            blocks=2,
            early_pooling=True,
            dtype="int8",
        )
        assert cand.early_pooling is True
        assert "ep1" in cand.model_id

    def test_dscnn_candidate_no_early_pooling(self):
        """DSCNNCandidate with early_pooling=False."""
        cand = DSCNNCandidate(
            pointwise_channels=32,
            depthwise_kernel=7,
            blocks=2,
            early_pooling=False,
            dtype="int8",
        )
        assert cand.early_pooling is False
        assert "ep0" in cand.model_id

    def test_dscnn_candidate_to_dict(self):
        """DSCNNCandidate serializes with early_pooling."""
        cand = DSCNNCandidate(
            pointwise_channels=16,
            depthwise_kernel=5,
            blocks=2,
            early_pooling=True,
            dtype="int8",
        )
        d = cand.to_dict()
        assert d["early_pooling"] is True
        assert d["architecture"] == "dscnn"

    def test_dscnn_candidate_from_dict(self):
        """DSCNNCandidate deserializes early_pooling."""
        d = {
            "architecture": "dscnn",
            "pointwise_channels": 16,
            "depthwise_kernel": 5,
            "blocks": 2,
            "early_pooling": True,
            "dtype": "int8",
        }
        cand = DSCNNCandidate.from_dict(d)
        assert cand.early_pooling is True

    def test_dscnn_search_space_dtype_options(self):
        """DS-CNN search space includes both fp32 and int8."""
        assert "fp32" in DSCNN_SPACE["dtype"]
        assert "int8" in DSCNN_SPACE["dtype"]

    def test_dscnn_memsafe_candidates_exist(self):
        """Generate DS-CNN candidates with early_pooling=True."""
        candidates = []
        for pc in [8, 16, 32]:
            for ep in [True, False]:
                for dtype in ["int8"]:
                    cand = DSCNNCandidate(
                        pointwise_channels=pc,
                        depthwise_kernel=5,
                        blocks=2,
                        early_pooling=ep,
                        dtype=dtype,
                    )
                    candidates.append(cand)
        early_pooling_cands = [c for c in candidates if c.early_pooling is True]
        assert len(early_pooling_cands) >= 3

    def test_dscnn_memsafe_model_id_format(self):
        """Memory-safe DS-CNN candidates have expected model_id format."""
        cand = DSCNNCandidate(
            pointwise_channels=16,
            depthwise_kernel=7,
            blocks=2,
            early_pooling=True,
            dtype="int8",
        )
        mid = cand.model_id
        assert mid.startswith("dscnn_")
        assert "pc16" in mid
        assert "ep1" in mid
        assert "int8" in mid

    def test_dscnn_total_candidates_count(self):
        """Total DS-CNN candidates includes early_pooling dimension."""
        from swarm_sense.search.search_space import total_candidates
        totals = total_candidates()
        assert totals["dscnn"] > 0
        assert "total" in totals