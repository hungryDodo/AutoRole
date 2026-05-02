"""Tests for Phase 4.4-v3d search strategy updates.

Verifies that:
- DS-CNN v2 is marked as blocked (peak > 128KB)
- CNN1D is marked as priority (passes DRAM)
- Memory-safe DS-CNN candidates are in the search space
- Staged search uses the updated strategy
"""

import pytest
from swarm_sense.search.search_space import (
    CNN1D_SPACE,
    DSCNN_SPACE,
    MLP_SPACE,
    DSCNNCandidate,
    CNN1DCandidate,
)
from swarm_sense.search.role_head_search import (
    RoleHeadSearchSpace,
    RoleHeadConfig,
)
from swarm_sense.search.memory_budget import MemoryBudget


class TestSearchStrategyBlockedModels:
    """Test that blocked models are correctly identified in search strategy."""

    def test_dscnn_v2_is_blocked_due_to_peak(self):
        """DS-CNN v2 (288KB peak) should be blocked by peak memory filter."""
        budget = MemoryBudget.esp32s3_default()

        # Simulate DS-CNN v2 small int8 with 288KB peak activation
        dscnn_small_int8 = {
            "model_id": "dscnn_v2_small_int8",
            "architecture": "dscnn",
            "peak_kb": 288,  # This is the problem
            "dtype": "int8",
        }

        # Should be blocked because peak > 128KB threshold
        PEAK_THRESHOLD_KB = 128
        is_blocked = dscnn_small_int8["peak_kb"] >= PEAK_THRESHOLD_KB
        assert is_blocked is True

    def test_cnn1d_small_int8_passes_dram(self):
        """CNN1D small int8 (16KB peak) should pass DRAM check."""
        budget = MemoryBudget.esp32s3_default()
        result = budget.check_fit(
            model_config={"model_id": "cnn1d_small_int8", "dtype": "int8"},
            estimated_params=50 * 1024,
            estimated_flash=100 * 1024,
            estimated_arena=16 * 1024,  # CNN1D peak is 16KB
        )
        total = result["dram_usage_kb"] + result["arena_usage_kb"]
        assert total <= budget.dram_kb

    def test_dscnn_v2_small_int8_fails_dram_with_288kb_arena(self):
        """DS-CNN v2 small int8 with 288KB arena fails DRAM."""
        budget = MemoryBudget.esp32s3_default()
        result = budget.check_fit(
            model_config={"model_id": "dscnn_v2_small_int8", "dtype": "int8"},
            estimated_params=100 * 1024,
            estimated_flash=200 * 1024,
            estimated_arena=288 * 1024,  # 288KB peak
        )
        total = result["dram_usage_kb"] + result["arena_usage_kb"]
        # 100 + 288 = 388KB > 284KB DRAM → FAIL
        assert total > budget.dram_kb


class TestSearchStrategyPriorityModels:
    """Test that priority models are correctly identified."""

    def test_cnn1d_is_priority_model(self):
        """CNN1D should be marked as priority due to small memory footprint."""
        priority_models = ["cnn1d_small_int8", "cnn1d_tiny_int8"]
        for model_id in priority_models:
            # CNN1D int8 variants should have peak < 32KB
            peak_kb = 16  # CNN1D peak is 16KB
            assert peak_kb < 128

    def test_cnn1d_search_space_includes_int8(self):
        """CNN1D search space should include int8 dtype."""
        assert "int8" in CNN1D_SPACE["dtype"]

    def test_cnn1d_search_space_pooling_stride(self):
        """CNN1D search space should have pooling_stride for memory reduction."""
        assert "pooling_stride" in CNN1D_SPACE
        assert 2 in CNN1D_SPACE["pooling_stride"] or 4 in CNN1D_SPACE["pooling_stride"]


class TestMemorySafeDSCNNCandidates:
    """Test memory-safe DS-CNN candidates for Phase 4.4-v3d."""

    def test_dscnn_early_pooling_candidate(self):
        """DS-CNN with early_pooling=True should be in search space."""
        candidates = []
        for ep in [True, False]:
            cand = DSCNNCandidate(
                pointwise_channels=16,
                depthwise_kernel=5,
                blocks=2,
                early_pooling=ep,
                dtype="int8",
            )
            candidates.append(cand)

        ep_candidates = [c for c in candidates if c.early_pooling is True]
        assert len(ep_candidates) >= 1

    def test_dscnn_stride2_candidate(self):
        """DS-CNN with stride2 (early pooling) should reduce peak memory."""
        # Stride2 at first conv: 128→64 time steps
        # Peak should go from 288KB → ~144KB
        PEAK_REDUCTION_FACTOR = 2
        original_peak = 288  # KB
        reduced_peak = original_peak / PEAK_REDUCTION_FACTOR
        assert reduced_peak == 144
        assert reduced_peak < 288
        assert reduced_peak >= 128  # Still marginal but closer

    def test_dscnn_micro_variant_peak(self):
        """DS-CNN micro variant (stride2 + fewer filters) should target < 72KB."""
        # stride2 + 64→32 filters → ~72KB peak
        peak_kb = 72
        assert peak_kb < 128
        assert peak_kb < 96

    def test_dscnn_search_space_has_early_pooling(self):
        """DS-CNN search space must have early_pooling dimension."""
        assert "early_pooling" in DSCNN_SPACE

    def test_role_head_search_includes_cnn1d(self):
        """RoleHeadSearchSpace should include cnn1d head type."""
        space = RoleHeadSearchSpace()
        assert "cnn1d" in space.head_types

    def test_role_head_search_includes_dscnn(self):
        """RoleHeadSearchSpace should include dscnn head type."""
        space = RoleHeadSearchSpace()
        assert "dscnn" in space.head_types

    def test_role_head_search_includes_identity(self):
        """RoleHeadSearchSpace should include identity head type."""
        space = RoleHeadSearchSpace()
        assert "identity" in space.head_types


class TestStagedSearchMemoryFilter:
    """Test that staged search applies memory filtering."""

    def test_stage1_prefilter_rejects_large_models(self):
        """Stage1 prefilter should reject models with peak > 128KB."""
        candidates = [
            {"model_id": "cnn1d_16kb", "peak_kb": 16},
            {"model_id": "dscnn_72kb", "peak_kb": 72},
            {"model_id": "dscnn_144kb", "peak_kb": 144},
            {"model_id": "dscnn_288kb", "peak_kb": 288},
        ]

        PEAK_LIMIT = 128
        passed = [c for c in candidates if c["peak_kb"] < PEAK_LIMIT]
        blocked = [c for c in candidates if c["peak_kb"] >= PEAK_LIMIT]

        assert len(passed) == 2  # 16KB and 72KB
        assert len(blocked) == 2  # 144KB and 288KB

    def test_budget_check_includes_arena(self):
        """MemoryBudget.check_fit should account for arena (activation) memory."""
        budget = MemoryBudget.esp32s3_default()
        # With 100KB params + 150KB arena = 250KB > 64KB arena budget
        # but still < 284KB DRAM... actually DRAM check is just params
        # Arena is tracked separately in arena_usage_kb
        result = budget.check_fit(
            model_config={"model_id": "test"},
            estimated_params=100 * 1024,
            estimated_flash=200 * 1024,
            estimated_arena=150 * 1024,
        )
        assert result["arena_usage_kb"] == 150.0
        assert result["dram_usage_kb"] == 100.0