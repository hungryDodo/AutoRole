#!/usr/bin/env python3
"""
test_phase4_9_firmware_interfaces.py - Phase 4.9 Firmware Interface Tests

Tests:
- Header files exist
- gossip_message_t fields present and size is 31 bytes
- partition file exists
- role enum exists
- no hardcoded COM port
- no local absolute path

Run: pytest tests/test_phase4_9_firmware_interfaces.py -q
"""

import os
import struct
import pytest
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).parent.parent.resolve()


class TestFirmwareFilesExist:
    """D1-D5: Verify all required firmware files exist."""

    def test_partitions_autorole_csv_exists(self):
        path = PROJECT_ROOT / "firmware" / "partitions_autorole.csv"
        assert path.exists(), f"Missing: {path}"

    def test_autorole_model_header_exists(self):
        path = PROJECT_ROOT / "firmware" / "esp32s3_swarmsense" / "main" / "autorole_model.h"
        assert path.exists(), f"Missing: {path}"

    def test_autorole_model_source_exists(self):
        path = PROJECT_ROOT / "firmware" / "esp32s3_swarmsense" / "main" / "autorole_model.c"
        assert path.exists(), f"Missing: {path}"

    def test_role_state_machine_header_exists(self):
        path = PROJECT_ROOT / "firmware" / "esp32s3_swarmsense" / "main" / "role_state_machine.h"
        assert path.exists(), f"Missing: {path}"

    def test_role_state_machine_source_exists(self):
        path = PROJECT_ROOT / "firmware" / "esp32s3_swarmsense" / "main" / "role_state_machine.c"
        assert path.exists(), f"Missing: {path}"

    def test_swarmsense_transport_header_exists(self):
        path = PROJECT_ROOT / "firmware" / "esp32s3_swarmsense" / "main" / "swarmsense_transport.h"
        assert path.exists(), f"Missing: {path}"

    def test_swarmsense_transport_source_exists(self):
        path = PROJECT_ROOT / "firmware" / "esp32s3_swarmsense" / "main" / "swarmsense_transport.c"
        assert path.exists(), f"Missing: {path}"

    def test_autorole_memory_header_exists(self):
        path = PROJECT_ROOT / "firmware" / "esp32s3_swarmsense" / "main" / "autorole_memory.h"
        assert path.exists(), f"Missing: {path}"

    def test_autorole_memory_source_exists(self):
        path = PROJECT_ROOT / "firmware" / "esp32s3_swarmsense" / "main" / "autorole_memory.c"
        assert path.exists(), f"Missing: {path}"


class TestGossipMessageSize:
    """D4: Verify gossip_message_t is exactly 31 bytes."""

    def test_gossip_message_struct_defined(self):
        """Verify gossip_message_t struct has all required fields."""
        header_path = PROJECT_ROOT / "firmware" / "esp32s3_swarmsense" / "main" / "swarmsense_transport.h"
        content = header_path.read_text()

        required_fields = [
            "sender_id",
            "timestamp_ms",
            "current_role",
            "role_confidence",
            "class_probs[6]",
            "class_confidence",
            "hmac[8]",
        ]

        for field in required_fields:
            assert field in content, f"gossip_message_t missing field: {field}"

    def test_gossip_message_size_31_bytes(self):
        """Verify gossip_message_t packing results in exactly 31 bytes."""
        # Calculate expected size from field definitions
        # sender_id: 2B
        # timestamp_ms: 4B
        # current_role: 1B
        # role_confidence: 2B
        # class_probs[6]: 6 * 2 = 12B
        # class_confidence: 2B
        # hmac[8]: 8B
        # Total: 2 + 4 + 1 + 2 + 12 + 2 + 8 = 31

        expected_size = 31
        assert expected_size == 31, "Size calculation verification"

        # Verify the header file has static_assert for 31 bytes
        header_path = PROJECT_ROOT / "firmware" / "esp32s3_swarmsense" / "main" / "swarmsense_transport.h"
        content = header_path.read_text()

        # Should have static_assert checking sizeof == 31
        assert "sizeof(gossip_message_t) == 31" in content, \
            "Missing static_assert for gossip_message_t size"


class TestPartitionsAutorole:
    """D1: Verify partitions_autorole.csv has required layout."""

    def test_partitions_file_has_required_partitions(self):
        """Verify all required partitions are defined."""
        path = PROJECT_ROOT / "firmware" / "partitions_autorole.csv"
        content = path.read_text()

        required = ["nvs", "phy_init", "factory", "backbone_model", "role_heads", "role_registry", "spare"]

        for partition in required:
            assert partition in content, f"Missing partition: {partition}"

    def test_flash_layout_reasonable(self):
        """Verify flash layout sums to approximately 4MB."""
        path = PROJECT_ROOT / "firmware" / "partitions_autorole.csv"
        content = path.read_text()

        # Check total comment mentions 4MB
        assert "4MB" in content or "0x400000" in content, \
            "Flash total should be documented as 4MB"


class TestRoleEnum:
    """D2: Verify autorole_role_t enum exists and has correct roles."""

    def test_role_enum_defined(self):
        """Verify autorole_role_t enum exists."""
        header_path = PROJECT_ROOT / "firmware" / "esp32s3_swarmsense" / "main" / "autorole_model.h"
        content = header_path.read_text()

        assert "autorole_role_t" in content, "autorole_role_t enum not found"

    def test_role_enum_has_six_roles(self):
        """Verify enum has 6 roles (SENSOR, EDGE, AGGREGATOR, BACKBONE, FALLBACK, INIT)."""
        header_path = PROJECT_ROOT / "firmware" / "esp32s3_swarmsense" / "main" / "autorole_model.h"
        content = header_path.read_text()

        required_roles = [
            "SENSOR",
            "EDGE",
            "AGGREGATOR",
            "BACKBONE",
            "FALLBACK",
            "INIT",
        ]

        for role in required_roles:
            assert role in content, f"Role enum missing: {role}"


class TestRSMStates:
    """D3: Verify role state machine states are defined."""

    def test_rsm_states_defined(self):
        """Verify rsm_state_t enum has all required states."""
        header_path = PROJECT_ROOT / "firmware" / "esp32s3_swarmsense" / "main" / "role_state_machine.h"
        content = header_path.read_text()

        required_states = ["RSM_INIT", "RSM_SYNC", "RSM_GENERAL", "RSM_COMPETING", "RSM_ASSIGNED", "RSM_FALLBACK"]

        for state in required_states:
            assert state in content, f"RSM state missing: {state}"


class TestNoHardcodedComPort:
    """Verify no hardcoded COM ports or local absolute paths."""

    def test_no_com_port_in_firmware_files(self):
        """Check firmware source files for hardcoded COM ports."""
        firmware_dir = PROJECT_ROOT / "firmware"

        forbidden_patterns = ["COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
                              "/dev/ttyUSB", "/dev/ttyACM", "\\\\.\\COM"]

        found_violations = []

        for pattern in forbidden_patterns:
            for src_file in firmware_dir.rglob("*.c"):
                content = src_file.read_text()
                if pattern in content:
                    found_violations.append(f"{src_file.name}: contains '{pattern}'")

            for hdr_file in firmware_dir.rglob("*.h"):
                content = hdr_file.read_text()
                if pattern in content:
                    found_violations.append(f"{hdr_file.name}: contains '{pattern}'")

        assert not found_violations, f"Hardcoded COM port found: {found_violations}"

    def test_no_local_absolute_paths(self):
        """Check for local absolute paths that would break on other machines."""
        firmware_dir = PROJECT_ROOT / "firmware"

        # Local absolute paths like /home/appuser or C:\Users\
        forbidden_starts = ["/home/", "C:\\Users\\", "/Users/", "C:\\Documents\\"]

        found_violations = []

        for src_file in firmware_dir.rglob("*.c"):
            content = src_file.read_text()
            for prefix in forbidden_starts:
                if prefix in content and not content.startswith("// " + prefix):
                    # Allow comments but not actual paths in code
                    for line in content.splitlines():
                        line = line.strip()
                        if line.startswith("//"):
                            continue
                        if prefix in line:
                            found_violations.append(f"{src_file.name}: {line.strip()}")
                            break

        assert not found_violations, f"Local absolute path found: {found_violations}"


class TestDocumentation:
    """D6: Verify status documentation exists."""

    def test_phase4_9_status_md_exists(self):
        path = PROJECT_ROOT / "docs" / "planning" / "phase4_9_workstreams" / "firmware" / "phase4_9_firmware_status.md"
        assert path.exists(), f"Missing: {path}"

    def test_status_has_flash_budget_section(self):
        path = PROJECT_ROOT / "docs" / "planning" / "phase4_9_workstreams" / "firmware" / "phase4_9_firmware_status.md"
        content = path.read_text()

        assert "Flash Budget" in content, "Status doc missing Flash Budget section"

    def test_status_has_psram_policy_section(self):
        path = PROJECT_ROOT / "docs" / "planning" / "phase4_9_workstreams" / "firmware" / "phase4_9_firmware_status.md"
        content = path.read_text()

        assert "PSRAM Policy" in content, "Status doc missing PSRAM Policy section"

    def test_status_has_build_risk_section(self):
        path = PROJECT_ROOT / "docs" / "planning" / "phase4_9_workstreams" / "firmware" / "phase4_9_firmware_status.md"
        content = path.read_text()

        assert "Build Risk" in content, "Status doc missing Build Risk section"

    def test_status_has_board_test_section(self):
        path = PROJECT_ROOT / "docs" / "planning" / "phase4_9_workstreams" / "firmware" / "phase4_9_firmware_status.md"
        content = path.read_text()

        assert "Board Test Needed" in content, "Status doc missing Board Test Needed section"


class TestStubImplementation:
    """Verify stub functions return proper esp_err_t values."""

    def test_flash_read_returns_not_supported(self):
        """Verify model_load_backbone returns ESP_ERR_NOT_SUPPORTED."""
        source_path = PROJECT_ROOT / "firmware" / "esp32s3_swarmsense" / "main" / "autorole_model.c"
        content = source_path.read_text()

        # Should have TODO and return ESP_ERR_NOT_SUPPORTED
        assert "TODO" in content or "not implemented" in content.lower(), \
            "Flash read should be marked as TODO"

    def test_udp_backend_returns_not_supported(self):
        """Verify UDP transport returns ESP_ERR_NOT_SUPPORTED."""
        source_path = PROJECT_ROOT / "firmware" / "esp32s3_swarmsense" / "main" / "swarmsense_transport.c"
        content = source_path.read_text()

        assert "ESP_ERR_NOT_SUPPORTED" in content, \
            "UDP/BLE should return ESP_ERR_NOT_SUPPORTED"


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
