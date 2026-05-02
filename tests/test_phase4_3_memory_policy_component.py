"""Tests for Phase 4.3 memory policy component skeleton."""

import os
from pathlib import Path

import pytest


# Base path for the memory policy component
MEMORY_POLICY_COMPONENT = Path("firmware/esp32s3_swarmsense/components/swarmsense_memory_policy")


class TestMemoryPolicyComponentFiles:
    """Test that memory policy component files exist."""

    def test_cmake_lists_exists(self):
        path = MEMORY_POLICY_COMPONENT / "CMakeLists.txt"
        assert path.exists(), f"Missing: {path}"

    def test_header_exists(self):
        path = MEMORY_POLICY_COMPONENT / "include" / "swarmsense_memory_policy.h"
        assert path.exists(), f"Missing: {path}"

    def test_implementation_exists(self):
        path = MEMORY_POLICY_COMPONENT / "swarmsense_memory_policy.c"
        assert path.exists(), f"Missing: {path}"

    def test_kconfig_exists(self):
        path = MEMORY_POLICY_COMPONENT / "Kconfig.projbuild"
        assert path.exists(), f"Missing: {path}"


class TestMemoryPolicyAPI:
    """Test that memory policy header declares expected API."""

    def test_header_has_includes(self):
        path = MEMORY_POLICY_COMPONENT / "include" / "swarmsense_memory_policy.h"
        content = path.read_text()
        assert "#ifndef SWARMSENSE_MEMORY_POLICY_H" in content
        assert "#define SWARMSENSE_MEMORY_POLICY_H" in content
        assert "#ifdef __cplusplus" in content
        assert 'extern "C"' in content

    def test_header_declares_init(self):
        path = MEMORY_POLICY_COMPONENT / "include" / "swarmsense_memory_policy.h"
        content = path.read_text()
        assert "swarmsense_memory_policy_init" in content
        assert "esp_err_t" in content

    def test_header_declares_alloc_hot(self):
        path = MEMORY_POLICY_COMPONENT / "include" / "swarmsense_memory_policy.h"
        content = path.read_text()
        assert "swarmsense_alloc_hot" in content
        assert "void*" in content

    def test_header_declares_alloc_cold(self):
        path = MEMORY_POLICY_COMPONENT / "include" / "swarmsense_memory_policy.h"
        content = path.read_text()
        assert "swarmsense_alloc_cold" in content
        assert "void*" in content

    def test_header_declares_memory_report(self):
        path = MEMORY_POLICY_COMPONENT / "include" / "swarmsense_memory_policy.h"
        content = path.read_text()
        assert "swarmsense_get_memory_report" in content

    def test_header_declares_select_arena(self):
        path = MEMORY_POLICY_COMPONENT / "include" / "swarmsense_memory_policy.h"
        content = path.read_text()
        assert "swarmsense_select_arena_location" in content

    def test_header_has_arena_location_enum(self):
        path = MEMORY_POLICY_COMPONENT / "include" / "swarmsense_memory_policy.h"
        content = path.read_text()
        assert "ARENA_INTERNAL" in content
        assert "ARENA_PSRAM" in content
        assert "ARENA_AUTO" in content

    def test_header_has_memory_policy_config_t(self):
        path = MEMORY_POLICY_COMPONENT / "include" / "swarmsense_memory_policy.h"
        content = path.read_text()
        assert "memory_policy_config_t" in content

    def test_header_has_memory_report_t(self):
        path = MEMORY_POLICY_COMPONENT / "include" / "swarmsense_memory_policy.h"
        content = path.read_text()
        assert "memory_report_t" in content


class TestMemoryPolicyImplementation:
    """Test that memory policy implementation is non-empty."""

    def test_impl_is_non_empty(self):
        path = MEMORY_POLICY_COMPONENT / "swarmsense_memory_policy.c"
        content = path.read_text()
        assert len(content) > 1000, "Implementation file too small"
        assert "swarmsense_memory_policy_init" in content
        assert "swarmsense_alloc_hot" in content
        assert "swarmsense_alloc_cold" in content

    def test_impl_uses_heap_caps(self):
        path = MEMORY_POLICY_COMPONENT / "swarmsense_memory_policy.c"
        content = path.read_text()
        assert "heap_caps_malloc" in content
        assert "heap_caps_get_free_size" in content

    def test_impl_has_psram_threshold(self):
        path = MEMORY_POLICY_COMPONENT / "swarmsense_memory_policy.c"
        content = path.read_text()
        assert "COLD_ALLOC_PSRAM_THRESHOLD" in content
        assert "64 * 1024" in content
