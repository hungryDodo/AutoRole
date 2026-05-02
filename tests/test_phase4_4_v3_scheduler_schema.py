"""Tests for Phase 4.4-v3 role-aware scheduler schema.

Tests RoleAwareProfileSchema field validation, RuntimeCharacterizer
black-box interface, schema CSV template parsing, and ensures backward
compatibility with Phase 4.3 schema tests.
"""

import csv
import os
import tempfile
from pathlib import Path

import pytest

from swarm_sense.analysis.role_aware_profile_schema import (
    create_schema_csv,
    append_profile,
    load_profiles,
    validate_profile,
    validate_role_aware_fields,
    FIELDS,
    REQUIRED_FIELDS,
    ROLE_TYPES,
)
from swarm_sense.analysis.runtime_characterization_v3 import (
    RuntimeCharacterizer,
    RuntimeProfile,
    RoleAwareProfile,
)
from swarm_sense.analysis.model_profile_schema import (
    create_schema_csv as base_create_schema_csv,
    append_profile as base_append_profile,
    load_profiles as base_load_profiles,
    validate_profile as base_validate_profile,
    FIELDS as BASE_FIELDS,
    REQUIRED_FIELDS as BASE_REQUIRED_FIELDS,
)


class TestRoleAwareSchemaCreation:
    """Test schema CSV creation for role-aware schema."""

    def test_create_schema_csv_creates_file(self, tmp_path):
        path = tmp_path / "test_schema.csv"
        create_schema_csv(path)
        assert path.exists()

    def test_create_schema_csv_has_header(self, tmp_path):
        path = tmp_path / "test_schema.csv"
        create_schema_csv(path)
        with open(path, "r") as f:
            reader = csv.reader(f)
            header = next(reader)
        assert header == FIELDS

    def test_create_schema_csv_overwrites_existing(self, tmp_path):
        path = tmp_path / "test_schema.csv"
        path.write_text("existing,data\n")
        create_schema_csv(path)
        with open(path, "r") as f:
            reader = csv.reader(f)
            header = next(reader)
        assert header == FIELDS

    def test_schema_has_role_aware_fields(self):
        """Verify role-aware fields are present in FIELDS."""
        role_aware_fields = [
            "role_id",
            "role_type",
            "backbone_inference_us",
            "role_head_inference_us",
            "total_inference_us",
            "arena_peak_bytes",
            "flash_read_bytes",
            "role_switch_overhead_us",
            "flash_model_load_us",
        ]
        for field in role_aware_fields:
            assert field in FIELDS, f"Missing role-aware field: {field}"

    def test_schema_extends_phase_43(self):
        """Verify role-aware schema extends Phase 4.3 schema."""
        # All Phase 4.3 fields should be in the role-aware schema
        for field in BASE_FIELDS:
            assert field in FIELDS, f"Phase 4.3 field missing: {field}"
        # Role-aware schema should have more fields
        assert len(FIELDS) > len(BASE_FIELDS)


class TestRoleAwareAppendProfile:
    """Test appending profiles to CSV."""

    def test_append_profile_adds_row(self, tmp_path):
        path = tmp_path / "profiles.csv"
        create_schema_csv(path)

        row = {
            "model_id": "test_model",
            "architecture": "CNN1D",
            "num_classes": 13,
            "role_id": "role_classifier_01",
            "role_type": "classifier",
        }
        append_profile(path, row)

        with open(path, "r") as f:
            lines = f.readlines()
        assert len(lines) == 2  # header + 1 data row

    def test_append_profile_required_field_missing(self, tmp_path):
        path = tmp_path / "profiles.csv"
        create_schema_csv(path)

        row = {"architecture": "CNN1D"}  # missing model_id, num_classes, role_id, role_type
        with pytest.raises(ValueError, match="Missing required field"):
            append_profile(path, row)

    def test_append_profile_role_id_missing(self, tmp_path):
        path = tmp_path / "profiles.csv"
        create_schema_csv(path)

        row = {
            "model_id": "test_model",
            "architecture": "CNN1D",
            "num_classes": 13,
            "role_type": "classifier",
            # missing role_id
        }
        with pytest.raises(ValueError, match="Missing required field"):
            append_profile(path, row)

    def test_append_profile_creates_file_if_missing(self, tmp_path):
        path = tmp_path / "new_profiles.csv"
        assert not path.exists()

        row = {
            "model_id": "test_model",
            "architecture": "CNN1D",
            "num_classes": 13,
            "role_id": "role_classifier_01",
            "role_type": "classifier",
        }
        append_profile(path, row)
        assert path.exists()


class TestRoleAwareLoadProfiles:
    """Test loading profiles from CSV."""

    def test_load_profiles_empty_file(self, tmp_path):
        path = tmp_path / "empty.csv"
        create_schema_csv(path)
        profiles = load_profiles(path)
        assert profiles == []

    def test_load_profiles_nonexistent_file(self):
        profiles = load_profiles("/nonexistent/file.csv")
        assert profiles == []

    def test_load_profiles_with_data(self, tmp_path):
        path = tmp_path / "profiles.csv"
        create_schema_csv(path)

        rows = [
            {
                "model_id": "cnn1d_small",
                "architecture": "CNN1D",
                "num_classes": 13,
                "dtype": "fp32",
                "params": 3880,
                "tflite_size": 19.5,
                "tflm_invoke_us": 86606.0,
                "role_id": "role_classifier_01",
                "role_type": "classifier",
                "backbone_inference_us": 69300.0,
                "role_head_inference_us": 17300.0,
                "total_inference_us": 86600.0,
            },
            {
                "model_id": "dscnn_small",
                "architecture": "DS-CNN",
                "num_classes": 13,
                "dtype": "int8",
                "params": 10284,
                "tflite_size": 42.5,
                "role_id": "role_detector_01",
                "role_type": "detector",
                "backbone_inference_us": 34000.0,
                "role_head_inference_us": 8500.0,
                "total_inference_us": 42500.0,
            },
        ]
        for row in rows:
            append_profile(path, row)

        profiles = load_profiles(path)
        assert len(profiles) == 2
        assert profiles[0]["model_id"] == "cnn1d_small"
        assert profiles[0]["role_id"] == "role_classifier_01"
        assert profiles[0]["backbone_inference_us"] == 69300.0
        assert profiles[1]["model_id"] == "dscnn_small"
        assert profiles[1]["role_type"] == "detector"

    def test_load_profiles_boolean_deserialization(self, tmp_path):
        path = tmp_path / "profiles.csv"
        create_schema_csv(path)

        row = {
            "model_id": "test_model",
            "architecture": "CNN1D",
            "num_classes": 13,
            "tflm_allocate_success": True,
            "role_id": "role_classifier_01",
            "role_type": "classifier",
        }
        append_profile(path, row)

        profiles = load_profiles(path)
        assert profiles[0]["tflm_allocate_success"] is True


class TestRoleAwareValidateProfile:
    """Test profile validation."""

    def test_validate_profile_valid(self):
        row = {
            "model_id": "test_model",
            "architecture": "CNN1D",
            "num_classes": 13,
            "role_id": "role_classifier_01",
            "role_type": "classifier",
        }
        is_valid, errors = validate_profile(row)
        assert is_valid is True
        assert errors == []

    def test_validate_profile_missing_required(self):
        row = {"architecture": "CNN1D"}  # missing multiple required fields
        is_valid, errors = validate_profile(row)
        assert is_valid is False
        assert len(errors) >= 3  # model_id, num_classes, role_id, role_type

    def test_validate_profile_none_values(self):
        row = {
            "model_id": None,
            "architecture": "CNN1D",
            "num_classes": None,
            "role_id": None,
            "role_type": None,
        }
        is_valid, errors = validate_profile(row)
        assert is_valid is False

    def test_validate_profile_empty_string(self):
        row = {
            "model_id": "",
            "architecture": "CNN1D",
            "num_classes": 13,
            "role_id": "role_classifier_01",
            "role_type": "classifier",
        }
        is_valid, errors = validate_profile(row)
        assert is_valid is False

    def test_validate_profile_invalid_role_type(self):
        row = {
            "model_id": "test_model",
            "architecture": "CNN1D",
            "num_classes": 13,
            "role_id": "role_classifier_01",
            "role_type": "invalid_type",  # not in ROLE_TYPES
        }
        is_valid, errors = validate_profile(row)
        assert is_valid is False
        assert any("Invalid role_type" in e for e in errors)


class TestValidateRoleAwareFields:
    """Test role-aware specific field validation."""

    def test_validate_role_aware_fields_valid(self):
        row = {
            "backbone_inference_us": 80000.0,
            "role_head_inference_us": 20000.0,
            "total_inference_us": 100000.0,
        }
        is_valid, errors = validate_role_aware_fields(row)
        assert is_valid is True
        assert errors == []

    def test_validate_role_aware_fields_mismatch(self):
        row = {
            "backbone_inference_us": 80000.0,
            "role_head_inference_us": 20000.0,
            "total_inference_us": 90000.0,  # should be 100000.0
        }
        is_valid, errors = validate_role_aware_fields(row)
        assert is_valid is False
        assert len(errors) == 1

    def test_validate_role_aware_fields_partial(self):
        row = {
            "backbone_inference_us": 80000.0,
            # role_head_inference_us missing
            # total_inference_us missing
        }
        is_valid, errors = validate_role_aware_fields(row)
        assert is_valid is True  # should pass since not all present


class TestRuntimeCharacterizer:
    """Test RuntimeCharacterizer black-box interface."""

    def test_init_valid_runtime(self):
        char = RuntimeCharacterizer(runtime="TFLM+ESP-NN")
        assert char.runtime == "TFLM+ESP-NN"

    def test_init_invalid_runtime(self):
        with pytest.raises(ValueError, match="Unsupported runtime"):
            RuntimeCharacterizer(runtime="INVALID")

    def test_init_with_seed(self):
        char1 = RuntimeCharacterizer(runtime="TFLM+ESP-NN", seed=42)
        char2 = RuntimeCharacterizer(runtime="TFLM+ESP-NN", seed=42)
        # Same seed should produce same results (for future stochastic profiling)
        assert char1._seed == char2._seed == 42

    def test_profile_model_basic(self):
        char = RuntimeCharacterizer(runtime="TFLM+ESP-NN")
        profile = char.profile_model(
            model_id="test_model",
            model_config={"channels": 64, "blocks": 2, "kernel_size": 7},
        )
        assert isinstance(profile, RuntimeProfile)
        assert profile.model_id == "test_model"
        assert profile.runtime == "TFLM+ESP-NN"
        assert profile.arena_peak_bytes > 0
        assert profile.invoke_latency_p50 > 0
        assert profile.invoke_latency_p95 >= profile.invoke_latency_p50
        assert profile.invoke_latency_p99 >= profile.invoke_latency_p95

    def test_profile_model_role_aware(self):
        char = RuntimeCharacterizer(runtime="TFLM+ESP-NN")
        profile = char.profile_model(
            model_id="test_model",
            model_config={"channels": 64, "blocks": 2, "kernel_size": 7},
            role_ids=["role_classifier_01", "role_detector_01"],
            role_types=["classifier", "detector"],
        )
        assert len(profile.role_profiles) == 2
        assert profile.role_profiles[0].role_id == "role_classifier_01"
        assert profile.role_profiles[0].role_type == "classifier"
        assert profile.role_profiles[1].role_id == "role_detector_01"
        assert profile.role_profiles[1].role_type == "detector"

    def test_profile_role_single_role(self):
        char = RuntimeCharacterizer(runtime="ESP-DL+ESP-PPQ")
        role_profile = char.profile_role(
            role_id="role_classifier_01",
            role_type="classifier",
            model_config={"channels": 32, "blocks": 1, "kernel_size": 5},
        )
        assert isinstance(role_profile, RoleAwareProfile)
        assert role_profile.role_id == "role_classifier_01"
        assert role_profile.role_type == "classifier"
        assert role_profile.backbone_inference_us > 0
        assert role_profile.role_head_inference_us > 0
        assert role_profile.total_inference_us > 0

    def test_profile_batch(self):
        char = RuntimeCharacterizer(runtime="TFLM+ESP-NN")
        configs = [
            ("model_1", {"channels": 32, "blocks": 1, "kernel_size": 3}),
            ("model_2", {"channels": 64, "blocks": 2, "kernel_size": 5}),
        ]
        profiles = char.profile_batch(configs)
        assert len(profiles) == 2
        assert profiles[0].model_id == "model_1"
        assert profiles[1].model_id == "model_2"

    def test_op_support_matrix(self):
        char = RuntimeCharacterizer(runtime="TFLM+ESP-NN")
        profile = char.profile_model(
            model_id="test_model",
            model_config={"channels": 64, "blocks": 2, "kernel_size": 7},
        )
        assert isinstance(profile.op_support_matrix, dict)
        assert "CONV_2D" in profile.op_support_matrix
        assert "SOFTMAX" in profile.op_support_matrix

    def test_esp_dl_large_channels_no_conv(self):
        """Test that ESP-DL marks CONV_2D unsupported for large channels."""
        char = RuntimeCharacterizer(runtime="ESP-DL+ESP-PPQ")
        profile = char.profile_model(
            model_id="large_model",
            model_config={"channels": 256, "blocks": 2, "kernel_size": 7},
        )
        assert profile.op_support_matrix["CONV_2D"] is False

    def test_role_switch_overhead(self):
        char_tflm = RuntimeCharacterizer(runtime="TFLM+ESP-NN")
        char_espdl = RuntimeCharacterizer(runtime="ESP-DL+ESP-PPQ")
        assert char_tflm._estimate_role_switch_overhead() == 500.0
        assert char_espdl._estimate_role_switch_overhead() == 800.0


class TestBackwardCompatibility:
    """Test that Phase 4.3 schema tests still pass."""

    def test_base_schema_fields_unchanged(self):
        """Verify Phase 4.3 base fields are unchanged."""
        assert BASE_FIELDS == [
            "model_id",
            "architecture",
            "variant",
            "input_shape",
            "num_classes",
            "dtype",
            "quantization",
            "params",
            "tflite_size",
            "espdl_size",
            "c_array_size",
            "binary_size",
            "op_list",
            "largest_tensor",
            "estimated_peak_activation",
            "tflm_min_arena",
            "tflm_allocate_success",
            "tflm_invoke_us",
            "espdl_internal_ram",
            "espdl_psram",
            "espdl_invoke_us",
            "free_heap",
            "psram_used",
            "protocol_bytes",
            "accuracy",
            "macro_f1",
            "notes",
        ]

    def test_base_required_fields_unchanged(self):
        """Verify Phase 4.3 required fields are unchanged."""
        assert BASE_REQUIRED_FIELDS == [
            "model_id",
            "architecture",
            "num_classes",
        ]

    def test_base_append_profile_still_works(self, tmp_path):
        """Test that Phase 4.3 append_profile still works."""
        path = tmp_path / "base_profiles.csv"
        base_create_schema_csv(path)

        row = {
            "model_id": "test_model",
            "architecture": "CNN1D",
            "num_classes": 13,
        }
        base_append_profile(path, row)

        with open(path, "r") as f:
            lines = f.readlines()
        assert len(lines) == 2

    def test_base_load_profiles_still_works(self, tmp_path):
        """Test that Phase 4.3 load_profiles still works."""
        path = tmp_path / "base_profiles.csv"
        base_create_schema_csv(path)

        row = {
            "model_id": "test_model",
            "architecture": "CNN1D",
            "num_classes": 13,
            "tflm_invoke_us": 86606.0,
        }
        base_append_profile(path, row)

        profiles = base_load_profiles(path)
        assert len(profiles) == 1
        assert profiles[0]["model_id"] == "test_model"
        assert profiles[0]["tflm_invoke_us"] == 86606.0

    def test_base_validate_profile_still_works(self):
        """Test that Phase 4.3 validate_profile still works."""
        row = {
            "model_id": "test_model",
            "architecture": "CNN1D",
            "num_classes": 13,
        }
        is_valid, errors = base_validate_profile(row)
        assert is_valid is True
        assert errors == []


class TestCSVTemplate:
    """Test CSV template parsing and format."""

    def test_template_exists(self):
        template_path = Path("/home/appuser/AutoRole/docs/planning/templates/role_aware_profile_schema.csv")
        assert template_path.exists()

    def test_template_has_correct_header(self):
        template_path = Path("/home/appuser/AutoRole/docs/planning/templates/role_aware_profile_schema.csv")
        with open(template_path, "r") as f:
            reader = csv.reader(f)
            header = next(reader)
        assert header == FIELDS

    def test_template_header_matches_schema(self):
        template_path = Path("/home/appuser/AutoRole/docs/planning/templates/role_aware_profile_schema.csv")
        with open(template_path, "r") as f:
            reader = csv.reader(f)
            header = next(reader)
        assert len(header) == len(FIELDS)
        for i, field in enumerate(FIELDS):
            assert header[i] == field, f"Field mismatch at position {i}: {header[i]} != {field}"


class TestRoleTypesEnum:
    """Test role types enumeration."""

    def test_role_types_valid(self):
        assert ROLE_TYPES == ["classifier", "detector", "anomaly", "encoder", "decoder", "fusion"]

    def test_all_role_types_supported(self):
        """Verify all role types are recognized by validate_profile."""
        for role_type in ROLE_TYPES:
            row = {
                "model_id": "test_model",
                "architecture": "CNN1D",
                "num_classes": 13,
                "role_id": f"role_{role_type}_01",
                "role_type": role_type,
            }
            is_valid, errors = validate_profile(row)
            assert is_valid is True, f"Role type {role_type} should be valid: {errors}"