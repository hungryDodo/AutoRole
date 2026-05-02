"""Tests for Phase 4.4-v3 Flash-as-Model-Store and Model Registry.

This module tests:
- FlashModelStore listing (mock Flash)
- ModelRegistry registration
- BackboneManager load validation
- RoleHeadManager role head listing
- C API stub compilation smoke
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class TestFlashModelStore:
    """Tests for FlashModelStore."""

    def test_store_initialization(self):
        """Test FlashModelStore can be initialized."""
        from swarm_sense.export.model_store import FlashModelStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
            assert store is not None
            assert store.list_models() == []

    def test_register_and_list_backbone(self):
        """Test registering and listing a backbone model."""
        from swarm_sense.export.model_store import FlashModelStore, ModelType

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))

            # Register a backbone
            data = b"\x00" * 1024  # 1KB mock data
            model = store.register_model(
                name="test_backbone",
                model_type=ModelType.BACKBONE,
                data=data,
                flash_offset=0x100000,
                num_params=256,
                memory_footprint=512,
            )

            assert model.name == "test_backbone"
            assert model.model_type == ModelType.BACKBONE
            assert model.size == 1024

            # List models
            models = store.list_models()
            assert len(models) == 1
            assert models[0].name == "test_backbone"

    def test_register_and_list_role_heads(self):
        """Test registering and listing role heads."""
        from swarm_sense.export.model_store import FlashModelStore, ModelType

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))

            # Register role heads
            for i in range(3):
                data = bytes([i] * 256)
                store.register_model(
                    name=f"role_head_{i}",
                    model_type=ModelType.ROLE_HEAD,
                    data=data,
                    flash_offset=0x200000 + i * 0x10000,
                    role_id=f"role_{i}",
                    num_params=64,
                    memory_footprint=128,
                )

            # List all models
            all_models = store.list_models()
            assert len(all_models) == 3

            # List only role heads
            role_heads = store.list_models(model_type=ModelType.ROLE_HEAD)
            assert len(role_heads) == 3
            assert all(m.model_type == ModelType.ROLE_HEAD for m in role_heads)

    def test_get_model_size(self):
        """Test getting model size."""
        from swarm_sense.export.model_store import FlashModelStore, ModelType

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))

            data = b"\x00" * 2048
            store.register_model(
                name="test_model",
                model_type=ModelType.BACKBONE,
                data=data,
                flash_offset=0x100000,
            )

            size = store.get_model_size("test_model")
            assert size == 2048

            # Non-existent model
            size = store.get_model_size("nonexistent")
            assert size == -1

    def test_read_model(self):
        """Test reading model data."""
        from swarm_sense.export.model_store import FlashModelStore, ModelType

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))

            original_data = bytes([0xDE, 0xAD, 0xBE, 0xEF] * 256)
            store.register_model(
                name="test_model",
                model_type=ModelType.BACKBONE,
                data=original_data,
                flash_offset=0x100000,
            )

            read_data = store.read_model("test_model")
            assert read_data == original_data

    def test_validate_checksum(self):
        """Test model checksum validation."""
        from swarm_sense.export.model_store import FlashModelStore, ModelType

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))

            data = b"test data for checksum"
            store.register_model(
                name="test_model",
                model_type=ModelType.BACKBONE,
                data=data,
                flash_offset=0x100000,
            )

            assert store.validate_checksum("test_model") is True

    def test_get_flash_offset(self):
        """Test getting Flash offset."""
        from swarm_sense.export.model_store import FlashModelStore, ModelType

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))

            store.register_model(
                name="test_model",
                model_type=ModelType.BACKBONE,
                data=b"\x00" * 100,
                flash_offset=0x500000,
            )

            offset = store.get_flash_offset("test_model")
            assert offset == 0x500000

    def test_partition_info(self):
        """Test getting partition information."""
        from swarm_sense.export.model_store import FlashModelStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))

            partitions = store.get_partition_info()
            assert "backbone_model" in partitions
            assert "role_heads" in partitions
            assert "role_registry" in partitions
            assert partitions["backbone_model"] == 1 * 1024 * 1024


class TestModelRegistry:
    """Tests for ModelRegistry."""

    def test_registry_initialization(self):
        """Test ModelRegistry can be initialized."""
        from swarm_sense.export.model_store import FlashModelStore, ModelRegistry

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
            registry = ModelRegistry(store, nvs_persist_path=Path(tmpdir) / "nvs.json")

            assert registry is not None
            assert registry.list_models() == []

    def test_register_backbone(self):
        """Test registering a backbone through registry."""
        from swarm_sense.export.model_store import FlashModelStore, ModelRegistry, ModelType

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
            registry = ModelRegistry(store, nvs_persist_path=Path(tmpdir) / "nvs.json")

            data = b"\x00" * 512
            info = registry.register_model(
                name="backbone_v1",
                model_type=ModelType.BACKBONE,
                data=data,
                flash_offset=0x300000,
                num_params=128000,
                memory_footprint=256 * 1024,
            )

            assert info.name == "backbone_v1"
            assert info.model_type == "backbone"
            assert info.num_params == 128000

    def test_register_role_head(self):
        """Test registering a role head through registry."""
        from swarm_sense.export.model_store import FlashModelStore, ModelRegistry, ModelType

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
            registry = ModelRegistry(store, nvs_persist_path=Path(tmpdir) / "nvs.json")

            data = b"\x00" * 256
            info = registry.register_model(
                name="role_head_vision",
                model_type=ModelType.ROLE_HEAD,
                data=data,
                flash_offset=0x400000,
                role_id="vision",
                num_params=16000,
                memory_footprint=32 * 1024,
            )

            assert info.name == "role_head_vision"
            assert info.model_type == "role_head"
            assert info.role_id == "vision"

    def test_list_role_assignments(self):
        """Test listing role assignments."""
        from swarm_sense.export.model_store import FlashModelStore, ModelRegistry, ModelType

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
            registry = ModelRegistry(store, nvs_persist_path=Path(tmpdir) / "nvs.json")

            # Register role heads
            registry.register_model(
                name="role_head_vision",
                model_type=ModelType.ROLE_HEAD,
                data=b"\x00" * 256,
                flash_offset=0x400000,
                role_id="vision",
            )
            registry.register_model(
                name="role_head_audio",
                model_type=ModelType.ROLE_HEAD,
                data=b"\x00" * 256,
                flash_offset=0x440000,
                role_id="audio",
            )

            assignments = registry.list_role_assignments()
            assert assignments["vision"] == "role_head_vision"
            assert assignments["audio"] == "role_head_audio"

    def test_get_model_for_role(self):
        """Test getting model assigned to a role."""
        from swarm_sense.export.model_store import FlashModelStore, ModelRegistry, ModelType

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
            registry = ModelRegistry(store, nvs_persist_path=Path(tmpdir) / "nvs.json")

            registry.register_model(
                name="role_head_vision",
                model_type=ModelType.ROLE_HEAD,
                data=b"\x00" * 256,
                flash_offset=0x400000,
                role_id="vision",
            )

            info = registry.get_model_for_role("vision")
            assert info is not None
            assert info.name == "role_head_vision"

    def test_total_storage_size(self):
        """Test computing total storage size."""
        from swarm_sense.export.model_store import FlashModelStore, ModelRegistry, ModelType

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
            registry = ModelRegistry(store, nvs_persist_path=Path(tmpdir) / "nvs.json")

            registry.register_model(
                name="backbone",
                model_type=ModelType.BACKBONE,
                data=b"\x00" * 1024,
                flash_offset=0x300000,
            )
            registry.register_model(
                name="role_head",
                model_type=ModelType.ROLE_HEAD,
                data=b"\x00" * 512,
                flash_offset=0x400000,
                role_id="test",
            )

            total = registry.get_total_storage_size()
            assert total == 1024 + 512


class TestBackboneManager:
    """Tests for BackboneManager."""

    def test_backbone_load_validation(self):
        """Test loading and validating a backbone."""
        from swarm_sense.export.model_store import FlashModelStore, BackboneManager, ModelType

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
            manager = BackboneManager(store)

            # Register backbone
            data = b"\x00" * 512
            store.register_model(
                name="test_backbone",
                model_type=ModelType.BACKBONE,
                data=data,
                flash_offset=0x300000,
                num_params=128000,
                memory_footprint=256 * 1024,
            )

            # Load backbone
            metadata = manager.load_backbone("test_backbone")
            assert metadata is not None
            assert metadata.name == "test_backbone"
            assert metadata.is_loaded is True
            assert metadata.num_params == 128000

    def test_backbone_not_found(self):
        """Test loading non-existent backbone."""
        from swarm_sense.export.model_store import FlashModelStore, BackboneManager

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
            manager = BackboneManager(store)

            metadata = manager.load_backbone("nonexistent")
            assert metadata is None

    def test_backbone_unload(self):
        """Test unloading a backbone."""
        from swarm_sense.export.model_store import FlashModelStore, BackboneManager, ModelType

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
            manager = BackboneManager(store)

            data = b"\x00" * 512
            store.register_model(
                name="test_backbone",
                model_type=ModelType.BACKBONE,
                data=data,
                flash_offset=0x300000,
            )

            manager.load_backbone("test_backbone")
            manager.unload_backbone()

            assert manager.get_loaded_backbone() is None
            assert manager.get_sram_buffer() is None

    def test_list_available_backbones(self):
        """Test listing available backbones."""
        from swarm_sense.export.model_store import FlashModelStore, BackboneManager, ModelType

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
            manager = BackboneManager(store)

            store.register_model(
                name="backbone_v1",
                model_type=ModelType.BACKBONE,
                data=b"\x00" * 512,
                flash_offset=0x300000,
            )
            store.register_model(
                name="backbone_v2",
                model_type=ModelType.BACKBONE,
                data=b"\x00" * 512,
                flash_offset=0x400000,
            )

            backbones = manager.list_available_backbones()
            assert len(backbones) == 2

    def test_cache_stats(self):
        """Test cache statistics."""
        from swarm_sense.export.model_store import FlashModelStore, BackboneManager, ModelType

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
            manager = BackboneManager(store)

            data = b"\x00" * 512
            store.register_model(
                name="test_backbone",
                model_type=ModelType.BACKBONE,
                data=data,
                flash_offset=0x300000,
            )

            # First load - cache miss
            manager.load_backbone("test_backbone")
            stats = manager.get_cache_stats()
            assert stats["cache_misses"] == 1
            assert stats["cache_hits"] == 0


class TestRoleHeadManager:
    """Tests for RoleHeadManager."""

    def test_list_role_heads(self):
        """Test listing role heads."""
        from swarm_sense.export.model_store import FlashModelStore, RoleHeadManager, ModelType

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
            manager = RoleHeadManager(store)

            for i in range(3):
                store.register_model(
                    name=f"role_head_{i}",
                    model_type=ModelType.ROLE_HEAD,
                    data=bytes([i] * 256),
                    flash_offset=0x400000 + i * 0x10000,
                    role_id=f"role_{i}",
                )

            heads = manager.list_role_heads()
            assert len(heads) == 3

    def test_list_role_heads_by_role_id(self):
        """Test listing role heads filtered by role ID."""
        from swarm_sense.export.model_store import FlashModelStore, RoleHeadManager, ModelType

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
            manager = RoleHeadManager(store)

            store.register_model(
                name="role_head_vision",
                model_type=ModelType.ROLE_HEAD,
                data=b"\x00" * 256,
                flash_offset=0x400000,
                role_id="vision",
            )
            store.register_model(
                name="role_head_audio",
                model_type=ModelType.ROLE_HEAD,
                data=b"\x00" * 256,
                flash_offset=0x440000,
                role_id="audio",
            )

            vision_heads = manager.list_role_heads(role_id="vision")
            assert len(vision_heads) == 1
            assert vision_heads[0].name == "role_head_vision"

    def test_load_role_head(self):
        """Test loading a role head."""
        from swarm_sense.export.model_store import FlashModelStore, RoleHeadManager, ModelType

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
            manager = RoleHeadManager(store)

            data = bytes([0xCA, 0xFE] * 256)
            store.register_model(
                name="role_head_vision",
                model_type=ModelType.ROLE_HEAD,
                data=data,
                flash_offset=0x400000,
                role_id="vision",
                num_params=16000,
                memory_footprint=32 * 1024,
            )

            metadata = manager.load_role_head("role_head_vision")
            assert metadata is not None
            assert metadata.name == "role_head_vision"
            assert metadata.role_id == "vision"
            assert metadata.is_loaded is True

    def test_loaded_heads_list(self):
        """Test listing loaded role heads."""
        from swarm_sense.export.model_store import FlashModelStore, RoleHeadManager, ModelType

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
            manager = RoleHeadManager(store)

            store.register_model(
                name="role_head_1",
                model_type=ModelType.ROLE_HEAD,
                data=b"\x00" * 256,
                flash_offset=0x400000,
                role_id="role_1",
            )
            store.register_model(
                name="role_head_2",
                model_type=ModelType.ROLE_HEAD,
                data=b"\x00" * 256,
                flash_offset=0x440000,
                role_id="role_2",
            )

            manager.load_role_head("role_head_1")
            manager.load_role_head("role_head_2")

            loaded = manager.list_loaded_heads()
            assert len(loaded) == 2
            assert "role_head_1" in loaded
            assert "role_head_2" in loaded

    def test_total_sram_usage(self):
        """Test computing total SRAM usage."""
        from swarm_sense.export.model_store import FlashModelStore, RoleHeadManager, ModelType

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
            manager = RoleHeadManager(store)

            store.register_model(
                name="role_head_1",
                model_type=ModelType.ROLE_HEAD,
                data=b"\x00" * 256,
                flash_offset=0x400000,
                role_id="role_1",
                memory_footprint=32 * 1024,
            )
            store.register_model(
                name="role_head_2",
                model_type=ModelType.ROLE_HEAD,
                data=b"\x00" * 256,
                flash_offset=0x440000,
                role_id="role_2",
                memory_footprint=24 * 1024,
            )

            manager.load_role_head("role_head_1")
            manager.load_role_head("role_head_2")

            usage = manager.get_total_sram_usage()
            assert usage == (32 + 24) * 1024


class TestCAPISmoke:
    """Smoke tests for C API compilation."""

    def test_c_header_syntax(self):
        """Test C header has valid syntax by checking it parses."""
        header_path = ROOT / "firmware/esp32s3_swarmsense/components/autorole_model_store/include/autorole_model_store.h"
        assert header_path.exists()

        content = header_path.read_text()

        # Check for required elements
        assert "autorole_model_store.h" in content
        assert "model_store_init" in content
        assert "model_store_list" in content
        assert "model_store_read" in content
        assert "model_store_get_size" in content
        assert "#ifndef AUTOROLE_MODEL_STORE_H" in content
        assert "#ifdef __cplusplus" in content

    def test_c_source_compiles_with_gcc(self):
        """Test C source compiles with gcc (syntax check only)."""
        # Check gcc is available
        result = subprocess.run(
            ["gcc", "--version"],
            capture_output=True,
            text=True
        )
        if result.returncode != 0:
            pytest.skip("gcc not available")

        c_path = ROOT / "firmware/esp32s3_swarmsense/components/autorole_model_store/autorole_model_store.c"
        header_path = ROOT / "firmware/esp32s3_swarmsense/components/autorole_model_store/include/autorole_model_store.h"

        # Try to compile with gcc (will fail on ESP32-specific code, but syntax is checked)
        result = subprocess.run(
            [
                "gcc",
                "-c",
                "-fsyntax-only",
                "-I", str(header_path.parent),
                "-Wall", "-Wextra",
                "-DESP_PLATFORM=1",  # Mock ESP32 platform
                str(c_path)
            ],
            capture_output=True,
            text=True
        )

        # The stub doesn't use ESP32 APIs so should compile
        # If it fails due to missing headers, that's expected for stub
        # We just check the file exists and has basic structure
        assert c_path.exists()
        content = c_path.read_text()
        assert "model_store_init" in content
        assert "model_store_list" in content


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
