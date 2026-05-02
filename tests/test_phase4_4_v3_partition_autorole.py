"""Tests for AutoRole v3 partition tables.

Phase 4.4-v3: Partition AutoRole Layout
"""
import csv
from pathlib import Path

import pytest

FIRMWARE_DIR = Path(__file__).parent.parent / "firmware" / "esp32s3_swarmsense"
PARTITIONS_AUTOROLE = FIRMWARE_DIR / "partitions_autorole.csv"
PARTITIONS_AUTOROLE_RELEASE = FIRMWARE_DIR / "partitions_autorole_release.csv"


def load_partitions(path: Path) -> dict[str, dict]:
    """Load partition CSV and return dict keyed by partition name."""
    partitions = {}
    with open(path, newline="") as f:
        lines = [line for line in f if not line.strip().startswith("#")]
        reader = csv.DictReader(lines)
        for row in reader:
            # Strip whitespace from all keys and values
            cleaned = {k.strip(): v.strip() for k, v in row.items()}
            name = cleaned["Name"]
            partitions[name] = cleaned
    return partitions


def hex_to_int(hex_str: str) -> int:
    """Convert hex string like '0x300000' to integer."""
    return int(hex_str.strip(), 16)


class TestPartitionFilesExist:
    def test_partitions_autorole_exists(self):
        assert PARTITIONS_AUTOROLE.exists(), (
            f"AutoRole profiler partition table not found at {PARTITIONS_AUTOROLE}"
        )

    def test_partitions_autorole_release_exists(self):
        assert PARTITIONS_AUTOROLE_RELEASE.exists(), (
            f"AutoRole release partition table not found at {PARTITIONS_AUTOROLE_RELEASE}"
        )


class TestFactoryPartitionSize:
    def test_factory_partition_at_least_2mb(self):
        """Release factory must be >= 2MB (0x200000 bytes)."""
        partitions = load_partitions(PARTITIONS_AUTOROLE_RELEASE)
        factory_size = hex_to_int(partitions["factory"]["Size"])
        assert factory_size >= 0x200000, (
            f"Release factory size {hex(factory_size)} is less than 2MB"
        )

    def test_factory_partition_at_least_3mb_for_profiler(self):
        """Profiler factory must be >= 3MB (0x300000 bytes)."""
        partitions = load_partitions(PARTITIONS_AUTOROLE)
        factory_size = hex_to_int(partitions["factory"]["Size"])
        assert factory_size >= 0x300000, (
            f"Profiler factory size {hex(factory_size)} is less than 3MB"
        )


class TestProfilerPartitions:
    def test_profiler_has_nvs_partition(self):
        partitions = load_partitions(PARTITIONS_AUTOROLE)
        assert "nvs" in partitions, "Profiler missing NVS partition"

    def test_profiler_has_backbone_model_partition(self):
        partitions = load_partitions(PARTITIONS_AUTOROLE)
        assert "backbone_model" in partitions, "Profiler missing backbone_model partition"
        assert partitions["backbone_model"]["SubType"].strip() == "fat", (
            "backbone_model should be FAT type"
        )

    def test_profiler_has_role_heads_partition(self):
        partitions = load_partitions(PARTITIONS_AUTOROLE)
        assert "role_heads" in partitions, "Profiler missing role_heads partition"
        assert partitions["role_heads"]["SubType"].strip() == "fat", (
            "role_heads should be FAT type"
        )

    def test_profiler_has_role_registry_partition(self):
        partitions = load_partitions(PARTITIONS_AUTOROLE)
        assert "role_registry" in partitions, "Profiler missing role_registry partition"
        assert partitions["role_registry"]["SubType"].strip() == "nvs", (
            "role_registry should be NVS type"
        )


class TestProfilerVsRelease:
    def test_profiler_factory_larger_than_release(self):
        """Profiler factory (3MB) must be larger than release factory (2MB)."""
        profiler_parts = load_partitions(PARTITIONS_AUTOROLE)
        release_parts = load_partitions(PARTITIONS_AUTOROLE_RELEASE)

        profiler_size = hex_to_int(profiler_parts["factory"]["Size"])
        release_size = hex_to_int(release_parts["factory"]["Size"])

        assert profiler_size > release_size, (
            f"Profiler factory ({hex(profiler_size)}) must be larger than "
            f"release factory ({hex(release_size)})"
        )
