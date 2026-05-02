"""End-to-end integration tests for Phase 4.4-v3 AutoRole.

Tests all Phase 4.4-v3 modules can be imported and used together.
"""

import pytest
from pathlib import Path


class TestModuleImports:
    """Smoke test all Phase 4.4-v3 module imports."""

    def test_import_flash_model_store(self):
        """FlashModelStore can be imported."""
        from swarm_sense.export.model_store import FlashModelStore
        store = FlashModelStore()
        assert store is not None

    def test_import_backbone_manager(self):
        """BackboneManager can be imported."""
        from swarm_sense.export.model_store import BackboneManager, FlashModelStore
        store = FlashModelStore()
        manager = BackboneManager(store)
        assert manager is not None

    def test_import_role_head_manager(self):
        """RoleHeadManager can be imported."""
        from swarm_sense.export.model_store import RoleHeadManager, FlashModelStore
        store = FlashModelStore()
        manager = RoleHeadManager(store)
        assert manager is not None

    def test_import_role_head_search(self):
        """RoleHeadSearchSpace can be imported."""
        from swarm_sense.search.role_head_search import RoleHeadSearchSpace, RoleHeadConfig
        space = RoleHeadSearchSpace()
        assert space is not None
        assert len(space) > 0

    def test_import_search_space(self):
        """CNN1D, DS-CNN, MLP search spaces can be imported."""
        from swarm_sense.search.search_space import (
            CNN1DCandidate,
            DSCNNCandidate,
            MLPCandidate,
            total_candidates,
        )
        cnn1d = CNN1DCandidate()
        assert cnn1d.architecture == "cnn1d"
        dscnn = DSCNNCandidate()
        assert dscnn.architecture == "dscnn"
        mlp = MLPCandidate()
        assert mlp.architecture == "mlp"
        totals = total_candidates()
        assert totals["total"] > 0

    def test_import_cwru_parser(self):
        """CWRU parser can be imported."""
        from swarm_sense.datasets.parsers import parse_cwru, CWRU_LABEL_MAP, window_cwru_data
        assert CWRU_LABEL_MAP is not None
        assert callable(parse_cwru)
        assert callable(window_cwru_data)

    def test_import_pamap2_parser(self):
        """PAMAP2 parser can be imported."""
        from swarm_sense.datasets.parsers import parse_pamap2, PAMAP2_LABEL_MAP
        assert PAMAP2_LABEL_MAP is not None
        assert callable(parse_pamap2)


class TestFlashModelStoreAPI:
    """Test FlashModelStore basic API."""

    def test_store_initialization(self):
        """FlashModelStore initializes with correct partition sizes."""
        from swarm_sense.export.model_store import FlashModelStore
        store = FlashModelStore()
        partitions = store.get_partition_info()
        assert partitions["backbone_model"] == 1024 * 1024  # 1MB
        assert partitions["role_heads"] == 1024 * 1024  # 1MB
        assert partitions["role_registry"] == 64 * 1024  # 64KB

    def test_register_backbone_model(self):
        """Can register a backbone model."""
        from swarm_sense.export.model_store import FlashModelStore, ModelType
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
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

    def test_register_role_head_model(self):
        """Can register a role head model."""
        from swarm_sense.export.model_store import FlashModelStore, ModelType
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
            data = b"\x00" * 512  # 512B mock data
            model = store.register_model(
                name="test_role_head",
                model_type=ModelType.ROLE_HEAD,
                data=data,
                flash_offset=0x200000,
                role_id="har_chest",
                num_params=128,
                memory_footprint=256,
            )
            assert model.name == "test_role_head"
            assert model.model_type == ModelType.ROLE_HEAD
            assert model.role_id == "har_chest"

    def test_list_models_filtered(self):
        """Can list models filtered by type."""
        from swarm_sense.export.model_store import FlashModelStore, ModelType
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
            # Register one of each
            store.register_model("backbone1", ModelType.BACKBONE, b"x", 0x100000)
            store.register_model("head1", ModelType.ROLE_HEAD, b"y", 0x200000, role_id="r1")
            store.register_model("head2", ModelType.ROLE_HEAD, b"z", 0x210000, role_id="r2")

            backbones = store.list_models(ModelType.BACKBONE)
            heads = store.list_models(ModelType.ROLE_HEAD)
            all_models = store.list_models()

            assert len(backbones) == 1
            assert len(heads) == 2
            assert len(all_models) == 3


class TestBackboneManagerAPI:
    """Test BackboneManager API."""

    def test_register_and_load_backbone(self):
        """Can register and load a backbone."""
        from swarm_sense.export.model_store import FlashModelStore
        from swarm_sense.export.model_store import BackboneManager
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
            manager = BackboneManager(store)

            data = b"A" * 2048
            manager.register_backbone(
                name="test_backbone",
                data=data,
                flash_offset=0x100000,
                num_params=512,
                memory_footprint=1024,
            )

            metadata = manager.load_backbone("test_backbone")
            assert metadata is not None
            assert metadata.name == "test_backbone"
            assert metadata.is_loaded is True
            assert metadata.num_params == 512

    def test_unload_backbone(self):
        """Can unload a backbone."""
        from swarm_sense.export.model_store import FlashModelStore
        from swarm_sense.export.model_store import BackboneManager
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
            manager = BackboneManager(store)

            data = b"B" * 1024
            manager.register_backbone(name="unload_test", data=data, flash_offset=0x100000)
            manager.load_backbone("unload_test")
            manager.unload_backbone()

            assert manager.get_loaded_backbone() is None


class TestRoleHeadManagerAPI:
    """Test RoleHeadManager API."""

    def test_register_and_load_role_head(self):
        """Can register and load a role head."""
        from swarm_sense.export.model_store import FlashModelStore
        from swarm_sense.export.model_store import RoleHeadManager
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
            manager = RoleHeadManager(store)

            data = b"C" * 512
            manager.register_role_head(
                name="test_head",
                role_id="har_hand",
                data=data,
                flash_offset=0x200000,
                num_params=128,
                memory_footprint=256,
            )

            metadata = manager.load_role_head("test_head")
            assert metadata is not None
            assert metadata.role_id == "har_hand"
            assert metadata.is_loaded is True

    def test_list_role_heads_by_role_id(self):
        """Can list role heads filtered by role_id."""
        from swarm_sense.export.model_store import FlashModelStore
        from swarm_sense.export.model_store import RoleHeadManager
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
            manager = RoleHeadManager(store)

            manager.register_role_head("head_a", role_id="sensor_0", data=b"x", flash_offset=0x10)
            manager.register_role_head("head_b", role_id="sensor_1", data=b"y", flash_offset=0x20)
            manager.register_role_head("head_c", role_id="sensor_0", data=b"z", flash_offset=0x30)

            sensor_0_heads = manager.list_role_heads(role_id="sensor_0")
            all_heads = manager.list_role_heads()

            assert len(sensor_0_heads) == 2
            assert len(all_heads) == 3

    def test_total_sram_usage(self):
        """Can calculate total SRAM usage."""
        from swarm_sense.export.model_store import FlashModelStore
        from swarm_sense.export.model_store import RoleHeadManager
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FlashModelStore(mock_flash_path=Path(tmpdir))
            manager = RoleHeadManager(store)

            manager.register_role_head("head_1", role_id="r1", data=b"x", flash_offset=0x10,
                                       memory_footprint=100)
            manager.register_role_head("head_2", role_id="r2", data=b"y", flash_offset=0x20,
                                       memory_footprint=200)

            manager.load_role_head("head_1")
            manager.load_role_head("head_2")

            assert manager.get_total_sram_usage() == 300


class TestRoleHeadSearchSpace:
    """Test RoleHeadSearchSpace API."""

    def test_enumerate_candidates(self):
        """Can enumerate all search space candidates."""
        from swarm_sense.search.role_head_search import RoleHeadSearchSpace
        space = RoleHeadSearchSpace()
        candidates = space.enumerate()
        assert len(candidates) > 0
        assert all(hasattr(c, "model_id") for c in candidates)

    def test_random_sample(self):
        """Can sample random candidate."""
        from swarm_sense.search.role_head_search import RoleHeadSearchSpace
        space = RoleHeadSearchSpace()
        candidate = space.sample_random()
        assert candidate is not None
        assert hasattr(candidate, "model_id")

    def test_estimate_params(self):
        """Can estimate role head parameters."""
        from swarm_sense.search.role_head_search import RoleHeadConfig, estimate_role_head_params
        config = RoleHeadConfig()
        params = estimate_role_head_params(config)
        assert params > 0

    def test_estimate_flash_size(self):
        """Can estimate flash size."""
        from swarm_sense.search.role_head_search import RoleHeadConfig, estimate_flash_size
        config = RoleHeadConfig(dtype="int8")
        flash_size = estimate_flash_size(config)
        assert flash_size > 0


class TestCWRUParser:
    """Test CWRU parser."""

    def test_parse_cwru_returns_correct_schema(self):
        """parse_cwru returns dict with correct keys and shapes."""
        from swarm_sense.datasets.parsers import parse_cwru
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            data = parse_cwru(Path(tmpdir))

        required_keys = ["X", "y", "subject_id", "node_id", "sensor_name",
                         "timestamp", "window_id", "split"]
        for key in required_keys:
            assert key in data, f"Missing key: {key}"

        # Check shapes
        assert len(data["X"].shape) == 3  # (N, window_size, channels)
        assert data["X"].shape[-1] == 9  # 9 channels for CWRU
        assert data["y"].ndim == 1
        assert len(data["X"]) == len(data["y"])

    def test_cwru_label_map(self):
        """CWRU has 4 classes."""
        from swarm_sense.datasets.parsers import CWRU_LABEL_MAP
        assert len(CWRU_LABEL_MAP) == 4
        assert CWRU_LABEL_MAP[0] == 0  # normal
        assert CWRU_LABEL_MAP[1] == 1  # inner_ring_fault
        assert CWRU_LABEL_MAP[2] == 2  # outer_ring_fault
        assert CWRU_LABEL_MAP[3] == 3  # ball_fault

    def test_cwru_windowing(self):
        """Window parameters are correct."""
        from swarm_sense.datasets.parsers import parse_cwru
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            data = parse_cwru(Path(tmpdir), window_sec=0.1, stride_sec=0.05)

        # 0.1s at 1kHz = 100 samples
        assert data["X"].shape[1] == 100
        # Check strides produce overlapping windows (every 50 samples)


class TestPAMAP2Parser:
    """Test PAMAP2 parser still works after CWRU addition."""

    def test_pamap2_label_map(self):
        """PAMAP2 has 12 classes."""
        from swarm_sense.datasets.parsers import PAMAP2_LABEL_MAP
        assert len(PAMAP2_LABEL_MAP) == 12
        assert PAMAP2_LABEL_MAP[1] == 0  # lying
        assert PAMAP2_LABEL_MAP[12] == 11  # rope jumping


class TestPartitionFiles:
    """Test AutoRole partition files exist and are valid."""

    def test_autorole_partition_exists(self):
        """AutoRole profiler partition file exists."""
        firmware_dir = Path(__file__).parent.parent / "firmware" / "esp32s3_swarmsense"
        partition_file = firmware_dir / "partitions_autorole.csv"
        assert partition_file.exists()

    def test_autorole_release_partition_exists(self):
        """AutoRole release partition file exists."""
        firmware_dir = Path(__file__).parent.parent / "firmware" / "esp32s3_swarmsense"
        partition_file = firmware_dir / "partitions_autorole_release.csv"
        assert partition_file.exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
