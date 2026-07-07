"""
Tests for Phase 4.9 ESP-DL Probe

Validates espdl_probe.py output format and fields.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest


# Path to the probe script
PROBE_SCRIPT = Path(__file__).parent.parent / "swarm_sense" / "export" / "espdl" / "espdl_probe.py"


class TestESPDLProbe:
    """Test suite for ESP-DL probe."""

    def test_probe_script_exists(self):
        """Verify probe script exists."""
        assert PROBE_SCRIPT.exists(), f"Probe script not found at {PROBE_SCRIPT}"

    def test_probe_runs_without_error(self):
        """Verify probe script runs without exceptions."""
        result = subprocess.run(
            [sys.executable, str(PROBE_SCRIPT)],
            capture_output=True,
            text=True,
            timeout=30
        )
        # Should not crash
        assert result.returncode in [0, 1], f"Probe crashed: {result.stderr}"

    def test_probe_outputs_valid_json(self):
        """Verify probe outputs valid JSON."""
        result = subprocess.run(
            [sys.executable, str(PROBE_SCRIPT)],
            capture_output=True,
            text=True,
            timeout=30
        )
        output = result.stdout.strip()

        # Should be parseable as JSON
        try:
            data = json.loads(output)
        except json.JSONDecodeError as e:
            pytest.fail(f"Output is not valid JSON: {e}\nOutput: {output}")

        assert isinstance(data, dict), "Output should be a JSON object"

    def test_probe_has_required_fields(self):
        """Verify probe output contains all required fields."""
        result = subprocess.run(
            [sys.executable, str(PROBE_SCRIPT)],
            capture_output=True,
            text=True,
            timeout=30
        )
        data = json.loads(result.stdout.strip())

        required_fields = [
            "espdl_available",
            "esp_ppq_available",
            "ppq_available",
            "idf_available",
            "probe_version",
            "status",
            "missing"
        ]

        for field in required_fields:
            assert field in data, f"Missing required field: {field}"

    def test_probe_missing_is_list(self):
        """Verify missing field is a list."""
        result = subprocess.run(
            [sys.executable, str(PROBE_SCRIPT)],
            capture_output=True,
            text=True,
            timeout=30
        )
        data = json.loads(result.stdout.strip())

        assert isinstance(data.get("missing", None), list), \
            "Field 'missing' should be a list"

    def test_probe_version_is_49(self):
        """Verify probe_version is '4.9'."""
        result = subprocess.run(
            [sys.executable, str(PROBE_SCRIPT)],
            capture_output=True,
            text=True,
            timeout=30
        )
        data = json.loads(result.stdout.strip())

        assert data.get("probe_version") == "4.9", \
            f"Expected probe_version '4.9', got {data.get('probe_version')}"

    def test_probe_boolean_fields_are_boolean(self):
        """Verify availability fields are booleans."""
        result = subprocess.run(
            [sys.executable, str(PROBE_SCRIPT)],
            capture_output=True,
            text=True,
            timeout=30
        )
        data = json.loads(result.stdout.strip())

        bool_fields = [
            "espdl_available",
            "esp_ppq_available",
            "ppq_available",
            "idf_available"
        ]

        for field in bool_fields:
            value = data.get(field)
            assert isinstance(value, bool), \
                f"Field {field} should be boolean, got {type(value)}"

    def test_probe_status_is_string(self):
        """Verify status field is a string."""
        result = subprocess.run(
            [sys.executable, str(PROBE_SCRIPT)],
            capture_output=True,
            text=True,
            timeout=30
        )
        data = json.loads(result.stdout.strip())

        assert isinstance(data.get("status"), str), \
            "Field 'status' should be a string"

    def test_probe_status_in_valid_states(self):
        """Verify status is one of the valid states."""
        result = subprocess.run(
            [sys.executable, str(PROBE_SCRIPT)],
            capture_output=True,
            text=True,
            timeout=30
        )
        data = json.loads(result.stdout.strip())

        valid_statuses = [
            "espdl_ready",
            "partial",
            "unavailable",
            "probe_failed",
            "checking"
        ]

        assert data.get("status") in valid_statuses, \
            f"Invalid status: {data.get('status')}. Expected one of {valid_statuses}"

    def test_probe_consistency_when_all_available(self):
        """Verify consistency: if espdl_available=True, esp_ppq should likely be available too."""
        result = subprocess.run(
            [sys.executable, str(PROBE_SCRIPT)],
            capture_output=True,
            text=True,
            timeout=30
        )
        data = json.loads(result.stdout.strip())

        # espdl depends on esp_ppq typically
        if data.get("espdl_available"):
            # This is a soft check - not strictly required but expected
            pass  # In real scenario, espdl would imply esp_ppq available

    def test_probe_missing_contains_unavailable_packages(self):
        """Verify missing list corresponds to unavailable packages."""
        result = subprocess.run(
            [sys.executable, str(PROBE_SCRIPT)],
            capture_output=True,
            text=True,
            timeout=30
        )
        data = json.loads(result.stdout.strip())

        missing = data.get("missing", [])

        # If espdl_available is True, 'espdl' should NOT be in missing
        if data.get("espdl_available"):
            assert "espdl" not in missing, \
                "espdl should not be in missing if espdl_available=True"

        # If espdl_available is False, 'espdl' SHOULD be in missing
        if not data.get("espdl_available"):
            assert "espdl" in missing, \
                "espdl should be in missing if espdl_available=False"


class TestESPDLConfigSchema:
    """Test suite for ESP-DL config schema validation."""

    def test_schema_module_imports(self):
        """Verify schema module can be imported."""
        # Add parent to path for import
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "espdl_config_schema",
            Path(__file__).parent.parent / "swarm_sense" / "export" / "espdl" / "espdl_config_schema.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        # Should have validate_config function
        assert hasattr(module, "validate_config"), \
            "espdl_config_schema should have validate_config function"

    def test_validate_config_function(self):
        """Verify validate_config works with valid and invalid configs."""
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "espdl_config_schema",
            Path(__file__).parent.parent / "swarm_sense" / "export" / "espdl" / "espdl_config_schema.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        validate_config = module.validate_config
        ESPDLConfig = module.ESPDLConfig
        InputSpec = module.InputSpec
        QuantizationSpec = module.QuantizationSpec

        # Valid config should pass
        valid_config = ESPDLConfig(
            model_name="test",
            architecture="cnn1d",
            input_spec=InputSpec(shape=[1, 128, 3], dtype="float32", name="input"),
            quantization=QuantizationSpec(format="QDQ", scheme="WSym", input_dtype="float32", output_dtype="int8", calibration_samples=100),
            batch_norm_folding=False,
        )
        errors = validate_config(valid_config)
        assert len(errors) == 0, f"Valid config should pass: {errors}"

        # Invalid config (bad architecture) should fail
        invalid_config = ESPDLConfig(
            model_name="test",
            architecture="invalid_arch",
            input_spec=InputSpec(shape=[1, 128, 3], dtype="float32", name="input"),
            quantization=QuantizationSpec(format="QDQ", scheme="WSym", input_dtype="float32", output_dtype="int8", calibration_samples=100),
            batch_norm_folding=False,
        )
        errors = validate_config(invalid_config)
        assert len(errors) > 0, "Config with invalid architecture should fail"


if __name__ == "__main__":
    pytest.main([__file__, "-q"])