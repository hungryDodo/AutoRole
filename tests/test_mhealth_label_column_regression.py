"""Regression test for MHEALTH label column bug.

The bug was: activity_ids = data[:, 0] (reading chest accel X as label).
The fix is: activity_ids = data[:, -1] (reading last column as label).

Bug evidence: Col 0 range was -22 to 19 (chest accel X), while valid
activity labels are 0-12 in the last column (col 23).
"""
import numpy as np
import tempfile
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from swarm_sense.datasets.parsers.mhealth import read_mhealth_csv, parse_mhealth_raw


def test_mhealth_label_column_is_last_column():
    """Verify parser uses LAST column as activity label, not FIRST column.

    Creates a synthetic MHEALTH-format file where first column (accel) and
    last column (label) have clearly different values. Asserts parser reads
    the LAST column.
    """
    # Create synthetic file: col 0 = chest accel (~-9.8), col 23 = label (5)
    # 24 columns total (matching real MHEALTH format)
    n_rows = 100
    n_cols = 24

    # All sensor data columns = 0.0, last column = activity label 5
    data = np.zeros((n_rows, n_cols), dtype=np.float64)
    # Col 0: chest acceleration X (~-9.8 m/s^2, typical resting accel)
    data[:, 0] = -9.8
    # Last column: activity label = 5 (sitting)
    data[:, -1] = 5

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".log", delete=False
    ) as f:
        for row in data:
            f.write(",".join(str(v) for v in row) + "\n")
        tmp_path = Path(f.name)

    try:
        sensor_data, activity_ids = read_mhealth_csv(tmp_path)

        # activity_ids MUST be 5 (from last column), NOT -9 (from col 0)
        assert np.all(activity_ids == 5), (
            f"Parser read wrong column! Expected activity_ids=5 (from last col), "
            f"got {np.unique(activity_ids)} (likely read col 0 instead)"
        )
        # Verify sensor data shape is correct (23 sensor columns, not 24)
        assert sensor_data.shape[1] == 23, (
            f"Expected 23 sensor columns, got {sensor_data.shape[1]}"
        )
    finally:
        tmp_path.unlink()


def test_mhealth_parser_reads_last_column_label():
    """End-to-end test: parse_mhealth_raw returns correct activity IDs.

    Uses a synthetic file where first column != last column to definitively
    prove the parser reads the correct (last) column.
    """
    n_cols = 24
    n_rows = 50

    # Col 0 = -9.8 (accel), col 23 = 7 (cycling label)
    data = np.zeros((n_rows, n_cols), dtype=np.float64)
    data[:, 0] = -9.81  # typical chest accel
    data[:, -1] = 7      # cycling activity

    # Write in MHEALTH format (comma-separated)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".log", delete=False
    ) as f:
        for row in data:
            f.write(",".join(str(v) for v in row) + "\n")
        tmp_path = Path(f.name)

    try:
        # Create a temp directory structure expected by parse_mhealth_raw
        with tempfile.TemporaryDirectory() as tmpdir:
            import shutil
            dest = Path(tmpdir) / "mHealth_subject99.log"
            shutil.copy(tmp_path, dest)

            result = parse_mhealth_raw(Path(tmpdir), filter_activities=False)

        # activity_ids should be 7 (from last column), not -9 from col 0
        assert "activity_ids" in result, "Result missing activity_ids"
        unique_labels = np.unique(result["activity_ids"])
        assert len(unique_labels) == 1 and unique_labels[0] == 7, (
            f"Expected activity_id=7 (from last col), got {unique_labels}"
        )
    finally:
        tmp_path.unlink()


if __name__ == "__main__":
    test_mhealth_label_column_is_last_column()
    test_mhealth_parser_reads_last_column_label()
    print("All tests passed!")
