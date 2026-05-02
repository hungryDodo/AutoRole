"""High-level profile table interface for model characterization data.

This module provides a ProfileTable class that wraps the CSV schema
and optionally returns pandas DataFrames when available.

Usage:
    table = ProfileTable("/path/to/profiles.csv")
    table.add({
        "model_id": "dscnn_h32_k7_b1",
        "architecture": "DS-CNN",
        "num_classes": 13,
        ...
    })

    # Get all profiles
    all_profiles = table.get_dataframe()  # or table.get_list()

    # Filter
    success = table.filter(tflm_allocate_success=True)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import pandas as _pandas
    _PANDAS_AVAILABLE = True
except ImportError:
    _Pandas = None  # type: ignore
    _PANDAS_AVAILABLE = False

from swarm_sense.analysis.model_profile_schema import (
    FIELDS,
    REQUIRED_FIELDS,
    append_profile,
    create_schema_csv,
    load_profiles,
    validate_profile,
)


class ProfileTable:
    """Simple profile table for model characterization data.

    Attributes:
        path: Path to the CSV file backing this table.
        schema_fields: All schema fields (from model_profile_schema).
    """

    def __init__(self, path: str | Path):
        """Initialize a ProfileTable.

        Args:
            path: Path to the CSV file. Will be created with header if missing.
        """
        self.path = Path(path)
        self.schema_fields = FIELDS

        # Ensure the CSV file exists with header
        if not self.path.exists():
            create_schema_csv(self.path)

    def add(self, row_dict: dict[str, Any]) -> None:
        """Add a characterization row.

        Args:
            row_dict: Dictionary of field values. Keys must match FIELDS.

        Raises:
            ValueError: If validation fails.
        """
        is_valid, errors = validate_profile(row_dict)
        if not is_valid:
            raise ValueError(f"Profile validation failed: {errors}")

        append_profile(self.path, row_dict)

    def get_list(self) -> list[dict[str, Any]]:
        """Load all profiles as a list of dicts.

        Returns:
            List of profile dictionaries.
        """
        return load_profiles(self.path)

    def get_dataframe(self):
        """Load all profiles as a pandas DataFrame, or list if pandas unavailable.

        Returns:
            If pandas is available: pandas.DataFrame
            Otherwise: list[dict[str, Any]]
        """
        profiles = self.get_list()
        if not profiles:
            return [] if not _PANDAS_AVAILABLE else _pandas.DataFrame(columns=FIELDS)

        if _PANDAS_AVAILABLE:
            df = _pandas.DataFrame(profiles)
            # Preserve field order
            for col in FIELDS:
                if col not in df.columns:
                    df[col] = None
            return df[FIELDS]

        return profiles

    def filter(self, **kwargs) -> list[dict[str, Any]]:
        """Filter profiles by field values.

        Args:
            **kwargs: Field=value pairs to filter on.

        Returns:
            List of matching profile dicts.
        """
        profiles = self.get_list()
        result = profiles

        for key, value in kwargs.items():
            if key not in FIELDS:
                continue
            result = [p for p in result if p.get(key) == value]

        return result

    def __len__(self) -> int:
        """Return the number of profiles in the table."""
        return len(self.get_list())

    def __repr__(self) -> str:
        return f"ProfileTable(path={self.path}, count={len(self)})"
