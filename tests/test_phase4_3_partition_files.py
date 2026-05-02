"""Tests for Phase 4.3 partition table files."""

import csv
from pathlib import Path

import pytest


PARTITIONS_DIR = Path("firmware/esp32s3_swarmsense")


def _read_partition_csv(path: Path) -> list[dict]:
    """Read a partition CSV file.

    These CSV files don't have header rows — they use positional columns:
    Name, Type, SubType, Offset, Size, Flags

    We strip comment lines and parse each data line.
    """
    rows = []
    with open(path, "r") as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith("#") or not stripped:
                continue
            # Parse the comma-separated values
            parts = [p.strip() for p in stripped.split(",")]
            if len(parts) >= 5:
                rows.append({
                    "Name": parts[0],
                    "Type": parts[1],
                    "SubType": parts[2],
                    "Offset": parts[3],
                    "Size": parts[4],
                    "Flags": parts[5] if len(parts) > 5 else "",
                })
    return rows


class TestPartitionFilesExist:
    """Test that partition table files exist."""

    def test_partitions_profiler_exists(self):
        path = PARTITIONS_DIR / "partitions_profiler.csv"
        assert path.exists(), f"Missing: {path}"

    def test_partitions_release_exists(self):
        path = PARTITIONS_DIR / "partitions_release.csv"
        assert path.exists(), f"Missing: {path}"


class TestPartitionCSVFormat:
    """Test that partition files have valid CSV format."""

    def test_profiler_has_valid_csv_header(self):
        path = PARTITIONS_DIR / "partitions_profiler.csv"
        rows = _read_partition_csv(path)
        assert len(rows) > 0, "No data rows in partition CSV"
        headers = list(rows[0].keys())
        # Normalize header names (strip whitespace)
        headers = [h.strip() for h in headers]
        assert "Name" in headers
        assert "Type" in headers
        assert "SubType" in headers
        assert "Offset" in headers
        assert "Size" in headers

    def test_release_has_valid_csv_header(self):
        path = PARTITIONS_DIR / "partitions_release.csv"
        rows = _read_partition_csv(path)
        assert len(rows) > 0, "No data rows in partition CSV"
        headers = list(rows[0].keys())
        headers = [h.strip() for h in headers]
        assert "Name" in headers
        assert "Type" in headers
        assert "SubType" in headers
        assert "Offset" in headers
        assert "Size" in headers


class TestPartitionFactorySize:
    """Test factory partition size meets minimum requirements."""

    def test_profiler_factory_at_least_2mb(self):
        """Profiler build factory partition must be >= 2MB for full TFLM + profiler."""
        path = PARTITIONS_DIR / "partitions_profiler.csv"
        rows = _read_partition_csv(path)
        for row in rows:
            if row["Name"].strip() == "factory":
                size_str = row["Size"].strip()
                # Parse hex or decimal size
                if size_str.startswith("0x"):
                    size = int(size_str, 16)
                else:
                    size = int(size_str)
                # 2MB = 0x200000
                assert size >= 0x200000, f"Factory size {size_str} < 2MB"
                return
        pytest.fail("No factory partition found in partitions_profiler.csv")

    def test_profiler_factory_size_increase(self):
        """Profiler factory should be larger than release factory."""
        profiler_path = PARTITIONS_DIR / "partitions_profiler.csv"
        release_path = PARTITIONS_DIR / "partitions_release.csv"

        profiler_factory_size = None
        release_factory_size = None

        profiler_rows = _read_partition_csv(profiler_path)
        for row in profiler_rows:
            if row["Name"].strip() == "factory":
                size_str = row["Size"].strip()
                profiler_factory_size = int(size_str, 16) if size_str.startswith("0x") else int(size_str)
                break

        release_rows = _read_partition_csv(release_path)
        for row in release_rows:
            if row["Name"].strip() == "factory":
                size_str = row["Size"].strip()
                release_factory_size = int(size_str, 16) if size_str.startswith("0x") else int(size_str)
                break

        assert profiler_factory_size is not None, "No factory partition in profiler CSV"
        assert release_factory_size is not None, "No factory partition in release CSV"
        assert profiler_factory_size > release_factory_size, (
            f"Profiler factory ({profiler_factory_size}) should be > release factory ({release_factory_size})"
        )


class TestPartitionEntries:
    """Test partition entries are valid."""

    def test_profiler_has_nvs_partition(self):
        path = PARTITIONS_DIR / "partitions_profiler.csv"
        rows = _read_partition_csv(path)
        names = [row["Name"].strip() for row in rows]
        assert "nvs" in names, "Missing nvs partition in profiler CSV"

    def test_release_has_nvs_partition(self):
        path = PARTITIONS_DIR / "partitions_release.csv"
        rows = _read_partition_csv(path)
        names = [row["Name"].strip() for row in rows]
        assert "nvs" in names, "Missing nvs partition in release CSV"

    def test_profiler_has_phy_init_partition(self):
        path = PARTITIONS_DIR / "partitions_profiler.csv"
        rows = _read_partition_csv(path)
        names = [row["Name"].strip() for row in rows]
        assert "phy_init" in names, "Missing phy_init partition in profiler CSV"

    def test_release_has_phy_init_partition(self):
        path = PARTITIONS_DIR / "partitions_release.csv"
        rows = _read_partition_csv(path)
        names = [row["Name"].strip() for row in rows]
        assert "phy_init" in names, "Missing phy_init partition in release CSV"
