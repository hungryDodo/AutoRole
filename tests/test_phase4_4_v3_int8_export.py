"""Tests for Phase 4.4-v3 INT8 export components.

These tests validate the export infrastructure without requiring
TensorFlow (mock-based testing).
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import yaml


# Test data
SUPPORTED_MODELS = ["cnn1d_small", "cnn1d_tiny", "dscnn_v2_small", "dscnn_v2_tiny"]
SUPPORTED_QUANTIZATION = ["int8", "float32"]


class TestModelExportCLI:
    """Tests for model_export_cli.py."""

    def test_cli_entry_point_exists(self):
        """Verify CLI module can be imported."""
        import swarm_sense.export.model_export_cli as cli

        assert hasattr(cli, "main")
        assert hasattr(cli, "export_model")
        assert hasattr(cli, "SUPPORTED_MODELS")
        assert hasattr(cli, "SUPPORTED_QUANTIZATION")

    def test_supported_models_list(self):
        """Verify all expected models are supported."""
        from swarm_sense.export.model_export_cli import SUPPORTED_MODELS

        assert "cnn1d_small" in SUPPORTED_MODELS
        assert "cnn1d_tiny" in SUPPORTED_MODELS
        assert "dscnn_v2_small" in SUPPORTED_MODELS
        assert "dscnn_v2_tiny" in SUPPORTED_MODELS
        assert len(SUPPORTED_MODELS) == 4

    def test_supported_quantization_list(self):
        """Verify quantization options."""
        from swarm_sense.export.model_export_cli import SUPPORTED_QUANTIZATION

        assert "int8" in SUPPORTED_QUANTIZATION
        assert "float32" in SUPPORTED_QUANTIZATION
        assert len(SUPPORTED_QUANTIZATION) == 2

    def test_export_model_with_valid_args(self, tmp_path):
        """Test export with valid arguments."""
        from swarm_sense.export.model_export_cli import export_model

        metadata = export_model(
            model_name="cnn1d_small",
            quantization="int8",
            output_dir=tmp_path,
        )

        assert metadata["model_name"] == "cnn1d_small"
        assert metadata["quantization"] == "int8"
        assert "tflite_file" in metadata

    def test_export_model_int8_creates_files(self, tmp_path):
        """Test that INT8 export creates both tflite and metadata files."""
        from swarm_sense.export.model_export_cli import export_model

        metadata = export_model(
            model_name="cnn1d_tiny",
            quantization="int8",
            output_dir=tmp_path,
        )

        tflite_path = tmp_path / metadata["tflite_file"]
        metadata_path = tmp_path / "cnn1d_tiny_int8_metadata.json"

        assert tflite_path.exists()
        assert metadata_path.exists()

    def test_export_model_float32_creates_files(self, tmp_path):
        """Test that float32 export creates both tflite and metadata files."""
        from swarm_sense.export.model_export_cli import export_model

        metadata = export_model(
            model_name="dscnn_v2_small",
            quantization="float32",
            output_dir=tmp_path,
        )

        tflite_path = tmp_path / metadata["tflite_file"]
        metadata_path = tmp_path / "dscnn_v2_small_fp32_metadata.json"

        assert tflite_path.exists()
        assert metadata_path.exists()

    def test_export_model_invalid_model_raises(self, tmp_path):
        """Test that invalid model name raises ValueError."""
        from swarm_sense.export.model_export_cli import export_model

        with pytest.raises(ValueError, match="Unsupported model"):
            export_model(
                model_name="invalid_model",
                quantization="int8",
                output_dir=tmp_path,
            )

    def test_export_model_invalid_quant_raises(self, tmp_path):
        """Test that invalid quantization raises ValueError."""
        from swarm_sense.export.model_export_cli import export_model

        with pytest.raises(ValueError, match="Unsupported quantization"):
            export_model(
                model_name="cnn1d_small",
                quantization="float16",
                output_dir=tmp_path,
            )

    def test_export_model_with_config(self, tmp_path):
        """Test export with a model config YAML."""
        from swarm_sense.export.model_export_cli import export_model

        # Create a minimal config
        config = {
            "cnn1d_small": {
                "arena_size_kb": 64,
                "expected_invoke_ms": 87,
            }
        }
        config_path = tmp_path / "config.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config, f)

        metadata = export_model(
            model_name="cnn1d_small",
            quantization="int8",
            output_dir=tmp_path / "out",
            config_path=config_path,
        )

        assert metadata["model_name"] == "cnn1d_small"
        assert "config" in metadata

    def test_export_model_missing_config_raises(self, tmp_path):
        """Test that missing config file raises FileNotFoundError."""
        from swarm_sense.export.model_export_cli import export_model

        with pytest.raises(FileNotFoundError):
            export_model(
                model_name="cnn1d_small",
                quantization="int8",
                output_dir=tmp_path,
                config_path=tmp_path / "nonexistent.yaml",
            )

    def test_metadata_json_valid(self, tmp_path):
        """Test that metadata JSON is valid and parseable."""
        from swarm_sense.export.model_export_cli import export_model

        export_model(
            model_name="dscnn_v2_tiny",
            quantization="int8",
            output_dir=tmp_path,
        )

        metadata_path = tmp_path / "dscnn_v2_tiny_int8_metadata.json"
        with open(metadata_path) as f:
            data = json.load(f)

        assert data["model_name"] == "dscnn_v2_tiny"
        assert data["quantization"] == "int8"
        assert "tflite_file" in data


class TestEsp32ModelConfig:
    """Tests for esp32_model_config.yaml validation."""

    @pytest.fixture
    def config_path(self):
        """Path to the config file."""
        return Path(__file__).parent.parent / "swarm_sense" / "export" / "esp32_model_config.yaml"

    def test_config_file_exists(self, config_path):
        """Verify config file exists."""
        assert config_path.exists()

    def test_config_valid_yaml(self, config_path):
        """Verify config is valid YAML."""
        with open(config_path) as f:
            config = yaml.safe_load(f)
        assert config is not None

    def test_config_has_models_section(self, config_path):
        """Verify config has models section."""
        with open(config_path) as f:
            config = yaml.safe_load(f)
        assert "models" in config
        assert len(config["models"]) == 4

    def test_all_models_have_required_fields(self, config_path):
        """Verify all models have required fields."""
        with open(config_path) as f:
            config = yaml.safe_load(f)

        required_fields = [
            "display_name",
            "quantization",
            "input_shape",
            "output_classes",
            "arena_size_kb",
            "expected_invoke_ms",
        ]

        for model_name, model_config in config["models"].items():
            for field in required_fields:
                assert field in model_config, f"{model_name} missing {field}"

    def test_cnn1d_small_arena_64kb(self, config_path):
        """Verify CNN1D small has 64KB arena."""
        with open(config_path) as f:
            config = yaml.safe_load(f)
        assert config["models"]["cnn1d_small"]["arena_size_kb"] == 64
        assert config["models"]["cnn1d_small"]["expected_invoke_ms"] == 87

    def test_cnn1d_tiny_arena_32kb(self, config_path):
        """Verify CNN1D tiny has 32KB arena."""
        with open(config_path) as f:
            config = yaml.safe_load(f)
        assert config["models"]["cnn1d_tiny"]["arena_size_kb"] == 32
        assert config["models"]["cnn1d_tiny"]["expected_invoke_ms"] == 50

    def test_dscnn_v2_small_arena_128kb(self, config_path):
        """Verify DS-CNN v2 small has 128KB arena."""
        with open(config_path) as f:
            config = yaml.safe_load(f)
        assert config["models"]["dscnn_v2_small"]["arena_size_kb"] == 128
        assert config["models"]["dscnn_v2_small"]["expected_invoke_ms"] == 120

    def test_dscnn_v2_tiny_arena_64kb(self, config_path):
        """Verify DS-CNN v2 tiny has 64KB arena."""
        with open(config_path) as f:
            config = yaml.safe_load(f)
        assert config["models"]["dscnn_v2_tiny"]["arena_size_kb"] == 64
        assert config["models"]["dscnn_v2_tiny"]["expected_invoke_ms"] == 80

    def test_all_models_int8_quantization(self, config_path):
        """Verify all models use int8 quantization."""
        with open(config_path) as f:
            config = yaml.safe_load(f)
        for model_config in config["models"].values():
            assert model_config["quantization"] == "int8"

    def test_esp32s3_global_settings(self, config_path):
        """Verify ESP32-S3 global settings present."""
        with open(config_path) as f:
            config = yaml.safe_load(f)
        assert "esp32s3" in config
        assert config["esp32s3"]["target"] == "esp32s3"
        assert "max_arena_size_kb" in config["esp32s3"]


class TestInt8ExportModule:
    """Tests for int8_export.py."""

    def test_module_imports(self):
        """Verify int8_export module can be imported."""
        from swarm_sense.export.model import int8_export

        assert hasattr(int8_export, "export_int8_model")
        assert hasattr(int8_export, "export_float32_model")
        assert hasattr(int8_export, "generate_representative_dataset")
        assert hasattr(int8_export, "ModelExportResult")
        assert hasattr(int8_export, "TensorMetadata")

    def test_get_model_input_spec(self):
        """Test getting input spec for models."""
        from swarm_sense.export.model.int8_export import get_model_input_spec

        cnn1d_spec = get_model_input_spec("cnn1d_small")
        assert cnn1d_spec["shape"] == (1, 128, 9)
        assert cnn1d_spec["dtype"] == np.float32

        dscnn_spec = get_model_input_spec("dscnn_v2_tiny")
        assert dscnn_spec["shape"] == (1, 64, 9)

    def test_generate_representative_dataset(self):
        """Test representative dataset generation."""
        from swarm_sense.export.model.int8_export import generate_representative_dataset

        dataset_fn = generate_representative_dataset("cnn1d_small", num_samples=10)
        samples = list(dataset_fn())

        assert len(samples) == 10
        assert samples[0].shape == (1, 128, 9)
        assert samples[0].dtype == np.float32

    def test_export_int8_model_requires_repr_dataset(self, tmp_path):
        """Test that INT8 export requires representative dataset."""
        from swarm_sense.export.model.int8_export import export_int8_model

        mock_concrete_func = MagicMock()

        with pytest.raises(ValueError, match="representative_dataset"):
            export_int8_model(
                model_name="cnn1d_small",
                concrete_func=mock_concrete_func,
                output_dir=tmp_path,
                representative_dataset=None,
            )

    def test_export_int8_model_creates_files(self, tmp_path):
        """Test INT8 export creates expected files."""
        from swarm_sense.export.model.int8_export import export_int8_model

        mock_concrete_func = MagicMock()
        mock_dataset = lambda: [MagicMock()]

        result = export_int8_model(
            model_name="cnn1d_tiny",
            concrete_func=mock_concrete_func,
            output_dir=tmp_path,
            representative_dataset=mock_dataset,
        )

        assert result.tflite_path.exists()
        assert result.model_size_bytes > 0

    def test_export_float32_model(self, tmp_path):
        """Test float32 export works without representative dataset."""
        from swarm_sense.export.model.int8_export import export_float32_model

        mock_concrete_func = MagicMock()

        result = export_float32_model(
            model_name="cnn1d_small",
            concrete_func=mock_concrete_func,
            output_dir=tmp_path,
        )

        assert result.tflite_path.exists()
        assert result.quantization_info["type"] == "float32"


class TestFirmwareModelDataInt8:
    """Tests for firmware model_data_int8 directory."""

    def test_directory_exists(self):
        """Verify the model_data_int8 directory exists."""
        model_data_path = (
            Path(__file__).parent.parent
            / "firmware"
            / "esp32s3_swarmsense"
            / "components"
            / "swarmsense_model"
            / "model_data_int8"
        )
        assert model_data_path.exists()

    def test_readme_exists(self):
        """Verify README.md exists in model_data_int8."""
        readme_path = (
            Path(__file__).parent.parent
            / "firmware"
            / "esp32s3_swarmsense"
            / "components"
            / "swarmsense_model"
            / "model_data_int8"
            / "README.md"
        )
        assert readme_path.exists()

    def test_readme_documents_workflow(self):
        """Verify README documents the export workflow."""
        readme_path = (
            Path(__file__).parent.parent
            / "firmware"
            / "esp32s3_swarmsense"
            / "components"
            / "swarmsense_model"
            / "model_data_int8"
            / "README.md"
        )
        with open(readme_path) as f:
            content = f.read()

        assert "TensorFlow" in content
        assert "model_export_cli.py" in content
        assert "arena" in content.lower()
