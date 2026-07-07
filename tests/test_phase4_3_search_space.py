"""Tests for Phase 4.3 search space and candidate generation."""

import pytest

from swarm_sense.search.search_space import (
    CNN1D_SPACE,
    DSCNN_SPACE,
    MLP_SPACE,
    CNN1DCandidate,
    DSCNNCandidate,
    MLPCandidate,
    CNN1DConfig,
    DSCNNConfig,
    MLPConfig,
    TCNConfig,
    total_candidates,
)
from swarm_sense.search.generate_candidates import (
    generate_cnn1d_grid,
    generate_dscnn_grid,
    generate_mlp_grid,
    generate_all,
    filter_by_params,
    filter_by_dtype,
    estimate_params,
)


class TestCNN1DGrid:
    """Test CNN1D grid generation."""

    def test_cnn1d_grid_count(self):
        candidates = generate_cnn1d_grid()
        expected = (
            len(CNN1D_SPACE["channels"])
            * len(CNN1D_SPACE["kernel_size"])
            * len(CNN1D_SPACE["blocks"])
            * len(CNN1D_SPACE["pooling_stride"])
            * len(CNN1D_SPACE["depthwise"])
            * len(CNN1D_SPACE["pool"])
            * len(CNN1D_SPACE["dtype"])
        )
        assert len(candidates) == expected

    def test_cnn1d_candidate_has_model_id(self):
        candidates = generate_cnn1d_grid()
        for c in candidates:
            assert hasattr(c, "model_id")
            assert c.model_id.startswith("cnn1d_")
            assert "_fp32" in c.model_id or "_int8" in c.model_id

    def test_cnn1d_unique_model_ids(self):
        candidates = generate_cnn1d_grid()
        model_ids = [c.model_id for c in candidates]
        assert len(model_ids) == len(set(model_ids))


class TestDSCNNGrid:
    """Test DS-CNN grid generation."""

    def test_dscnn_grid_count(self):
        candidates = generate_dscnn_grid()
        expected = (
            len(DSCNN_SPACE["pointwise_channels"])
            * len(DSCNN_SPACE["depthwise_kernel"])
            * len(DSCNN_SPACE["blocks"])
            * len(DSCNN_SPACE["early_pooling"])
            * len(DSCNN_SPACE["dtype"])
        )
        assert len(candidates) == expected

    def test_dscnn_candidate_has_model_id(self):
        candidates = generate_dscnn_grid()
        for c in candidates:
            assert hasattr(c, "model_id")
            assert c.model_id.startswith("dscnn_")

    def test_dscnn_unique_model_ids(self):
        candidates = generate_dscnn_grid()
        model_ids = [c.model_id for c in candidates]
        assert len(model_ids) == len(set(model_ids))


class TestMLPGrid:
    """Test MLP grid generation."""

    def test_mlp_grid_count(self):
        candidates = generate_mlp_grid()
        expected = (
            len(MLP_SPACE["hidden_size"])
            * len(MLP_SPACE["layers"])
            * len(MLP_SPACE["pool"])
            * len(MLP_SPACE["dtype"])
        )
        assert len(candidates) == expected

    def test_mlp_all_int8(self):
        """MLP search space is int8-only."""
        candidates = generate_mlp_grid()
        for c in candidates:
            assert c.dtype == "int8"


class TestGenerateAll:
    """Test combined candidate generation."""

    def test_generate_all_includes_all_families(self):
        candidates = generate_all()
        architectures = set(type(c).__name__ for c in candidates)
        assert "CNN1DConfig" in architectures
        assert "DSCNNConfig" in architectures
        assert "MLPConfig" in architectures
        assert "TCNConfig" in architectures

    def test_generate_all_total_matches_sum(self):
        totals = total_candidates()
        candidates = generate_all()
        assert len(candidates) == totals["total"]


class TestFilterByParams:
    """Test parameter filtering."""

    def test_filter_by_params_no_filter(self):
        candidates = generate_cnn1d_grid()
        filtered = filter_by_params(candidates)
        assert len(filtered) == len(candidates)

    def test_filter_by_params_respects_max(self):
        candidates = generate_cnn1d_grid()
        # Filter to candidates with <= 1000 params
        filtered = filter_by_params(candidates, max_params=1000)
        for c in filtered:
            params = estimate_params(c)
            assert params is not None
            assert params <= 1000

    def test_filter_by_params_none_for_unknown_type(self):
        """filter_by_params handles candidates with no estimate."""
        class UnknownCandidate:
            pass
        # Should not raise, just pass through
        filtered = filter_by_params([UnknownCandidate()], max_params=1000)
        assert len(filtered) == 0


class TestFilterByDtype:
    """Test dtype filtering."""

    def test_filter_by_dtype_fp32(self):
        candidates = generate_all()
        fp32_candidates = filter_by_dtype(candidates, "fp32")
        for c in fp32_candidates:
            assert c.dtype == "fp32"

    def test_filter_by_dtype_int8(self):
        candidates = generate_all()
        int8_candidates = filter_by_dtype(candidates, "int8")
        for c in int8_candidates:
            assert c.dtype == "int8"

    def test_filter_by_dtype_returns_empty_for_no_match(self):
        candidates = generate_all()
        filtered = filter_by_dtype(candidates, "bfloat16")
        assert len(filtered) == 0


class TestUniqueModelId:
    """Test unique model_id generation across all candidates."""

    def test_all_model_ids_unique(self):
        """Every candidate should have a unique model_id."""
        candidates = generate_all()
        model_ids = [c.model_id for c in candidates]
        assert len(model_ids) == len(set(model_ids)), "Duplicate model_id found"

    def test_model_id_contains_dtype(self):
        """model_id should reflect the dtype."""
        candidates = generate_all()
        for c in candidates:
            assert c.dtype in c.model_id
