"""Tests for Phase 4.3 model profile schema."""

import csv
import os
import tempfile
from pathlib import Path

import pytest

from swarm_sense.analysis.model_profile_schema import (
    create_schema_csv,
    append_profile,
    load_profiles,
    validate_profile,
    FIELDS,
    REQUIRED_FIELDS,
)


class TestSchemaCreation:
    """Test schema CSV creation."""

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


class TestAppendProfile:
    """Test appending profiles to CSV."""

    def test_append_profile_adds_row(self, tmp_path):
        path = tmp_path / "profiles.csv"
        create_schema_csv(path)

        row = {
            "model_id": "test_model",
            "architecture": "CNN1D",
            "num_classes": 13,
        }
        append_profile(path, row)

        with open(path, "r") as f:
            lines = f.readlines()
        assert len(lines) == 2  # header + 1 data row

    def test_append_profile_required_field_missing(self, tmp_path):
        path = tmp_path / "profiles.csv"
        create_schema_csv(path)

        row = {"architecture": "CNN1D"}  # missing model_id
        with pytest.raises(ValueError, match="Missing required field"):
            append_profile(path, row)

    def test_append_profile_creates_file_if_missing(self, tmp_path):
        path = tmp_path / "new_profiles.csv"
        assert not path.exists()

        row = {
            "model_id": "test_model",
            "architecture": "CNN1D",
            "num_classes": 13,
        }
        append_profile(path, row)
        assert path.exists()


class TestLoadProfiles:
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
            },
            {
                "model_id": "dscnn_small",
                "architecture": "DS-CNN",
                "num_classes": 13,
                "dtype": "int8",
                "params": 10284,
                "tflite_size": 42.5,
            },
        ]
        for row in rows:
            append_profile(path, row)

        profiles = load_profiles(path)
        assert len(profiles) == 2
        assert profiles[0]["model_id"] == "cnn1d_small"
        assert profiles[0]["params"] == 3880
        assert profiles[1]["model_id"] == "dscnn_small"
        assert profiles[1]["dtype"] == "int8"

    def test_load_profiles_boolean_deserialization(self, tmp_path):
        path = tmp_path / "profiles.csv"
        create_schema_csv(path)

        row = {
            "model_id": "test_model",
            "architecture": "CNN1D",
            "num_classes": 13,
            "tflm_allocate_success": True,
        }
        append_profile(path, row)

        profiles = load_profiles(path)
        assert profiles[0]["tflm_allocate_success"] is True


class TestValidateProfile:
    """Test profile validation."""

    def test_validate_profile_valid(self):
        row = {
            "model_id": "test_model",
            "architecture": "CNN1D",
            "num_classes": 13,
        }
        is_valid, errors = validate_profile(row)
        assert is_valid is True
        assert errors == []

    def test_validate_profile_missing_required(self):
        row = {"architecture": "CNN1D"}  # missing model_id and num_classes
        is_valid, errors = validate_profile(row)
        assert is_valid is False
        assert len(errors) == 2

    def test_validate_profile_none_values(self):
        row = {
            "model_id": None,
            "architecture": "CNN1D",
            "num_classes": None,
        }
        is_valid, errors = validate_profile(row)
        assert is_valid is False

    def test_validate_profile_empty_string(self):
        row = {
            "model_id": "",
            "architecture": "CNN1D",
            "num_classes": 13,
        }
        is_valid, errors = validate_profile(row)
        assert is_valid is False
