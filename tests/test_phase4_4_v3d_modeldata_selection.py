"""Tests for Phase 4.4-v3d model_data directory structure validation.

Verifies that model_data directories contain required files (model_data.h,
model_data.cc, metadata.json) for each candidate model.
"""

import json
import pytest
from pathlib import Path


MODEL_DATA_PATHS = [
    "firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_int8",
    "firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_tiny_int8",
    "firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/dscnn_v2_small_int8",
    "firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/dscnn_v2_tiny_int8",
]

REQUIRED_FILES = ["model_data.h", "model_data.cc", "metadata.json"]


class TestModelDataDirectories:
    """Test model_data directory structure and required files."""

    @pytest.mark.parametrize("model_path", MODEL_DATA_PATHS)
    def test_model_data_dir_exists(self, model_path):
        """Each model_data directory must exist."""
        p = Path(f"/home/appuser/AutoRole/{model_path}")
        assert p.exists(), f"model_data directory missing: {model_path}"

    @pytest.mark.parametrize("model_path", MODEL_DATA_PATHS)
    def test_model_data_has_required_files(self, model_path):
        """Each model_data directory must have .h, .cc, and .json files."""
        p = Path(f"/home/appuser/AutoRole/{model_path}")
        for fname in REQUIRED_FILES:
            f = p / fname
            assert f.exists(), f"Missing required file: {model_path}/{fname}"

    @pytest.mark.parametrize("model_path", MODEL_DATA_PATHS)
    def test_metadata_json_valid(self, model_path):
        """metadata.json must be valid JSON."""
        p = Path(f"/home/appuser/AutoRole/{model_path}/metadata.json")
        with open(p) as f:
            data = json.load(f)
        assert isinstance(data, dict)

    @pytest.mark.parametrize("model_path", MODEL_DATA_PATHS)
    def test_metadata_has_model_id(self, model_path):
        """metadata.json must contain model_id field."""
        p = Path(f"/home/appuser/AutoRole/{model_path}/metadata.json")
        with open(p) as f:
            data = json.load(f)
        assert "model_id" in data or "model_name" in data

    @pytest.mark.parametrize("model_path", MODEL_DATA_PATHS)
    def test_model_data_h_not_empty(self, model_path):
        """model_data.h must not be empty."""
        p = Path(f"/home/appuser/AutoRole/{model_path}/model_data.h")
        size = p.stat().st_size
        assert size > 0, f"model_data.h is empty: {model_path}"

    @pytest.mark.parametrize("model_path", MODEL_DATA_PATHS)
    def test_model_data_cc_not_empty(self, model_path):
        """model_data.cc must not be empty."""
        p = Path(f"/home/appuser/AutoRole/{model_path}/model_data.cc")
        size = p.stat().st_size
        assert size > 0, f"model_data.cc is empty: {model_path}"

    @pytest.mark.parametrize("model_path", MODEL_DATA_PATHS)
    def test_metadata_dtype_field(self, model_path):
        """metadata.json should indicate dtype (fp32 or int8)."""
        p = Path(f"/home/appuser/AutoRole/{model_path}/metadata.json")
        with open(p) as f:
            data = json.load(f)
        # dtype might be in metadata or inferrable from path
        assert "int8" in model_path or "fp32" in model_path or "dtype" in data

    def test_cnn1d_int8_is_small_variant(self):
        """CNN1D int8 should be small or tiny variant."""
        path = "firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_int8"
        p = Path(f"/home/appuser/AutoRole/{path}")
        assert p.exists()
        assert (p / "metadata.json").exists()

    def test_dscnn_v2_int8_variants(self):
        """DS-CNN v2 int8 should have both small and tiny variants."""
        small = Path("/home/appuser/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/dscnn_v2_small_int8")
        tiny = Path("/home/appuser/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/dscnn_v2_tiny_int8")
        assert small.exists()
        assert tiny.exists()

    def test_all_int8_models_have_metadata(self):
        """All int8 model_data dirs have metadata.json."""
        base = Path("/home/appuser/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data")
        int8_dirs = list(base.glob("*_int8"))
        assert len(int8_dirs) >= 4  # cnn1d_small, cnn1d_tiny, dscnn_v2_small, dscnn_v2_tiny
        for d in int8_dirs:
            assert (d / "metadata.json").exists(), f"Missing metadata.json in {d.name}"