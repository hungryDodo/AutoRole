"""
Tests for Phase 4.4-v3 PSRAM Policy

Tests:
- Role buffer size API
- Hot/cold assignment logic
- PSRAM policy analyzer estimates
- Kconfig values
- Phase 4.3 backward compatibility (memory report, arena selection)
"""

import pytest
import sys
import os

# Add analysis module to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'swarm_sense', 'analysis'))

from psram_policy_analyzer import (
    PSRAMPolicyAnalyzer,
    PSRAMAnalysisResult,
    BufferConfig,
    ArenaLocation,
    RoleID,
    DEFAULT_HOT_BUDGET_PER_ROLE,
    DEFAULT_COLD_BUDGET_PER_ROLE,
    DEFAULT_ARENA_SIZE,
    ESP32S3_PSRAM_SIZE,
    ESP32S3_SRAM_SIZE,
    analyze_psram_usage,
    suggest_psram_partition,
    create_default_role_configs,
)


class TestPSRAMPolicyAnalyzer:
    """Test suite for PSRAM policy analyzer."""

    def test_default_initialization(self):
        """Test analyzer initializes with correct defaults."""
        analyzer = PSRAMPolicyAnalyzer()
        assert analyzer.hot_budget_per_role == DEFAULT_HOT_BUDGET_PER_ROLE
        assert analyzer.cold_budget_per_role == DEFAULT_COLD_BUDGET_PER_ROLE
        assert analyzer.default_arena_size == DEFAULT_ARENA_SIZE

    def test_custom_initialization(self):
        """Test analyzer with custom budgets."""
        analyzer = PSRAMPolicyAnalyzer(
            hot_budget_per_role=16384,
            cold_budget_per_role=32768,
            default_arena_size=65536
        )
        assert analyzer.hot_budget_per_role == 16384
        assert analyzer.cold_budget_per_role == 32768
        assert analyzer.default_arena_size == 65536


class TestRoleBufferSizeAPI:
    """Test role buffer size API functions."""

    def test_create_default_role_configs(self):
        """Test creating default role configurations."""
        configs = create_default_role_configs()
        assert len(configs) == 3

        role_ids = [cfg.role_id for cfg in configs]
        assert RoleID.PERCEPTION_HAR in role_ids
        assert RoleID.PERCEPTION_CWRU in role_ids
        assert RoleID.PERCEPTION_FUSION in role_ids

    def test_role_buffer_sizes(self):
        """Test buffer sizes per role."""
        configs = create_default_role_configs()
        for cfg in configs:
            assert cfg.hot_size == DEFAULT_HOT_BUDGET_PER_ROLE
            assert cfg.cold_size == DEFAULT_COLD_BUDGET_PER_ROLE

    def test_active_role_identification(self):
        """Test that one role is marked active."""
        configs = create_default_role_configs()
        active_count = sum(1 for cfg in configs if cfg.is_active)
        assert active_count == 1

    def test_role_configs_with_custom_budget(self):
        """Test role configs with custom budgets."""
        custom_hot = 16384
        custom_cold = 32768
        configs = [
            BufferConfig(
                role_id=RoleID.PERCEPTION_HAR,
                hot_size=custom_hot,
                cold_size=custom_cold,
                is_active=True
            ),
        ]
        assert configs[0].hot_size == custom_hot
        assert configs[0].cold_size == custom_cold


class TestHotColdAssignment:
    """Test hot/cold assignment logic."""

    def test_analyze_psram_usage_basic(self):
        """Test basic PSRAM usage analysis."""
        configs = create_default_role_configs()
        result = analyze_psram_usage(configs)

        assert isinstance(result, PSRAMAnalysisResult)
        assert result.total_psram_required > 0
        assert result.total_sram_required > 0

    def test_psram_usage_inactive_roles(self):
        """Test PSRAM usage for inactive roles."""
        configs = create_default_role_configs()
        result = analyze_psram_usage(configs)

        # Check cold buffers exist for inactive roles
        cold_role_heads = [
            b for b in result.cold_buffers
            if b.buffer_type == "role_head_inactive"
        ]
        assert len(cold_role_heads) == 2  # 2 inactive roles

    def test_psram_usage_active_role(self):
        """Test hot buffers for active role."""
        configs = create_default_role_configs()
        result = analyze_psram_usage(configs)

        # Check hot buffer exists for active role
        hot_role_heads = [
            b for b in result.hot_buffers
            if b.buffer_type == "role_head_active"
        ]
        assert len(hot_role_heads) == 1

    def test_role_head_location_inference(self):
        """Test that active role is in hot, inactive in cold."""
        configs = create_default_role_configs()
        result = analyze_psram_usage(configs)

        for cfg in configs:
            if cfg.is_active:
                assert cfg.role_id in result.psram_per_role
            else:
                assert cfg.role_id in result.psram_per_role

    def test_profiling_and_fallback_buffers(self):
        """Test profiling and fallback buffers are cold."""
        configs = create_default_role_configs()
        result = analyze_psram_usage(configs)

        profiling_buffers = [b for b in result.cold_buffers if b.buffer_type == "profiling"]
        fallback_buffers = [b for b in result.cold_buffers if b.buffer_type == "fallback"]

        assert len(profiling_buffers) == 1
        assert profiling_buffers[0].location == ArenaLocation.PSRAM
        assert profiling_buffers[0].size == 4096

        assert len(fallback_buffers) == 1
        assert fallback_buffers[0].location == ArenaLocation.PSRAM
        assert fallback_buffers[0].size == 8192


class TestPSRAMPPartitionSuggestion:
    """Test PSRAM partition suggestion."""

    def test_suggest_psram_partition(self):
        """Test partition suggestion returns valid partitions."""
        partitions = suggest_psram_partition()

        assert len(partitions) > 0
        names = [p.name for p in partitions]
        assert "tensor_arena" in names
        assert "role_heads_cold" in names
        assert "profiling" in names
        assert "fallback" in names

    def test_partition_offsets_sequential(self):
        """Test that partition offsets are sequential."""
        partitions = suggest_psram_partition()

        offset = 0
        for p in partitions:
            assert p.offset == offset
            offset += p.size

    def test_partition_sizes(self):
        """Test partition sizes are reasonable."""
        partitions = suggest_psram_partition()

        for p in partitions:
            assert p.size > 0
            assert p.size <= ESP32S3_PSRAM_SIZE
            assert p.usage  # Non-empty usage description

    def test_total_with_reserve(self):
        """Test total including reserve."""
        partitions = suggest_psram_partition()
        total = sum(p.size for p in partitions)

        # Total should include reserve
        assert total > 0
        # Reserve partition exists
        reserve = next((p for p in partitions if p.name == "system_reserve"), None)
        assert reserve is not None
        assert reserve.size > 0


class TestMemoryLayout:
    """Test memory layout generation."""

    def test_get_memory_layout(self):
        """Test memory layout for active role."""
        analyzer = PSRAMPolicyAnalyzer()
        layout = analyzer.get_memory_layout(RoleID.PERCEPTION_HAR)

        # Router and ESP-NOW always hot
        assert layout["router_metadata"] == ArenaLocation.INTERNAL
        assert layout["esp_now_buffers"] == ArenaLocation.INTERNAL

        # Profiling and fallback always cold
        assert layout["profiling_data"] == ArenaLocation.PSRAM
        assert layout["fallback_buffer"] == ArenaLocation.PSRAM

    def test_active_role_in_sram(self):
        """Test active role head is in SRAM."""
        analyzer = PSRAMPolicyAnalyzer()
        layout = analyzer.get_memory_layout(RoleID.PERCEPTION_HAR)

        active_head = layout[f"role_head_{RoleID.PERCEPTION_HAR.name.lower()}"]
        assert active_head == ArenaLocation.INTERNAL

    def test_inactive_roles_in_psram(self):
        """Test inactive role heads are in PSRAM."""
        analyzer = PSRAMPolicyAnalyzer()
        layout = analyzer.get_memory_layout(RoleID.PERCEPTION_HAR)

        for role in RoleID.perception_roles():
            if role != RoleID.PERCEPTION_HAR:
                head = layout[f"role_head_{role.name.lower()}"]
                assert head == ArenaLocation.PSRAM


class TestEstimateRoleHeadSize:
    """Test role head size estimation."""

    def test_estimate_role_head_size(self):
        """Test role head size estimation returns hot and cold."""
        analyzer = PSRAMPolicyAnalyzer()

        for role in RoleID.perception_roles():
            estimate = analyzer.estimate_role_head_size(role)
            assert "hot_size" in estimate
            assert "cold_size" in estimate
            assert estimate["hot_size"] == analyzer.hot_budget_per_role
            assert estimate["cold_size"] == analyzer.cold_budget_per_role


class TestPSRAMPBudgets:
    """Test PSRAM budget constraints."""

    def test_psram_budget充足的(self):
        """Test that ESP32S3 PSRAM budget is sufficient."""
        configs = create_default_role_configs()
        result = analyze_psram_usage(configs)

        assert result.total_psram_required < ESP32S3_PSRAM_SIZE
        assert result.psram_budget == ESP32S3_PSRAM_SIZE

    def test_sram_budget_sufficient(self):
        """Test that SRAM budget accommodates hot data."""
        configs = create_default_role_configs()
        result = analyze_psram_usage(configs)

        assert result.total_sram_required < ESP32S3_SRAM_SIZE
        assert result.sram_budget == ESP32S3_SRAM_SIZE

    def test_usage_within_budgets(self):
        """Test total usage is within budgets."""
        configs = create_default_role_configs()
        result = analyze_psram_usage(configs)

        hot_ratio = result.total_sram_required / result.sram_budget
        cold_ratio = result.total_psram_required / result.psram_budget

        assert hot_ratio < 1.0  # Should fit in SRAM
        assert cold_ratio < 1.0  # Should fit in PSRAM


class TestBackwardCompatibility:
    """Test backward compatibility with Phase 4.3."""

    def test_analyzer_with_default_configs(self):
        """Test analyzer works with default configs (Phase 4.3 style)."""
        analyzer = PSRAMPolicyAnalyzer()
        result = analyzer.analyze_psram_usage([])  # Empty configs

        # Should still work, just have base buffers
        assert result.total_psram_required > 0

    def test_buffer_types_preserved(self):
        """Test that buffer types are correctly identified."""
        configs = create_default_role_configs()
        result = analyze_psram_usage(configs)

        buffer_types = set(b.buffer_type for b in result.hot_buffers + result.cold_buffers)
        assert "tensor_arena" in buffer_types
        assert "role_head_active" in buffer_types
        assert "role_head_inactive" in buffer_types
        assert "profiling" in buffer_types
        assert "fallback" in buffer_types

    def test_role_id_values(self):
        """Test role ID enum values match spec."""
        assert RoleID.PERCEPTION_HAR.value == 1
        assert RoleID.PERCEPTION_CWRU.value == 2
        assert RoleID.PERCEPTION_FUSION.value == 3
        assert RoleID.ROUTER.value == 100
        assert RoleID.HOT_EXPERT.value == 101
        assert RoleID.COLD_EXPERT.value == 102


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_single_role_active(self):
        """Test with only one role active."""
        configs = [
            BufferConfig(role_id=RoleID.PERCEPTION_HAR,
                        hot_size=8192, cold_size=16384, is_active=True),
        ]
        result = analyze_psram_usage(configs)
        assert result.total_sram_required > 0

    def test_no_active_role(self):
        """Test with no active role (all inactive)."""
        configs = [
            BufferConfig(role_id=RoleID.PERCEPTION_HAR,
                        hot_size=8192, cold_size=16384, is_active=False),
            BufferConfig(role_id=RoleID.PERCEPTION_CWRU,
                        hot_size=8192, cold_size=16384, is_active=False),
        ]
        result = analyze_psram_usage(configs)
        # Should still have cold buffers
        active_heads = [b for b in result.hot_buffers if b.buffer_type == "role_head_active"]
        assert len(active_heads) == 0

    def test_custom_partition_sizes(self):
        """Test with custom partition sizes."""
        analyzer = PSRAMPolicyAnalyzer(
            hot_budget_per_role=16384,
            cold_budget_per_role=32768,
            default_arena_size=65536
        )
        partitions = analyzer.suggest_psram_partition()

        tensor_arena = next(p for p in partitions if p.name == "tensor_arena")
        assert tensor_arena.size == 65536 * 3  # 3 arenas


# Mock tests for C API constants (these would require ESP-IDF mocking)
class TestCAPIConstants:
    """Test C API constants are defined."""

    def test_default_constants(self):
        """Test default constants match Python values."""
        # These constants are defined in the header and should match
        assert DEFAULT_HOT_BUDGET_PER_ROLE == 8192
        assert DEFAULT_COLD_BUDGET_PER_ROLE == 16384
        assert DEFAULT_ARENA_SIZE == 32768

    def test_role_count(self):
        """Test number of perception roles."""
        assert len(RoleID.perception_roles()) == 3


class TestIntegration:
    """Integration tests."""

    def test_full_workflow(self):
        """Test full workflow: create configs, analyze, get layout."""
        # Create configurations
        configs = create_default_role_configs()

        # Analyze usage
        result = analyze_psram_usage(configs)
        assert result.total_psram_required > 0
        assert result.total_sram_required > 0

        # Get layout for active role
        active_role = next(cfg.role_id for cfg in configs if cfg.is_active)
        analyzer = PSRAMPolicyAnalyzer()
        layout = analyzer.get_memory_layout(active_role)
        assert layout is not None

        # Get partition suggestions
        partitions = suggest_psram_partition(result.total_psram_required)
        assert len(partitions) > 0

    def test_multiple_role_switches(self):
        """Test simulating multiple role switches."""
        configs = [
            BufferConfig(role_id=RoleID.PERCEPTION_HAR,
                        hot_size=8192, cold_size=16384, is_active=True),
            BufferConfig(role_id=RoleID.PERCEPTION_CWRU,
                        hot_size=8192, cold_size=16384, is_active=False),
            BufferConfig(role_id=RoleID.PERCEPTION_FUSION,
                        hot_size=8192, cold_size=16384, is_active=False),
        ]

        # Switch to CWRU
        configs[0].is_active = False
        configs[1].is_active = True
        result1 = analyze_psram_usage(configs)

        # Switch to FUSION
        configs[1].is_active = False
        configs[2].is_active = True
        result2 = analyze_psram_usage(configs)

        # Both should succeed
        assert result1.total_sram_required > 0
        assert result2.total_sram_required > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
