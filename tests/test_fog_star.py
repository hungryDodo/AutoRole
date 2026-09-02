from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.fog_star import (
    HEADER,
    parse_development_csv,
    parse_fit_csv,
    parse_frozen_test_csv,
    profile_fog_star_development,
)


def _row(
    *, subject: int, timestamp: float, fog: int = 0, severity: int = 0,
    activity: int = 1, session: int = 1, task: int = 1,
) -> list[str]:
    sensors = [str(index / 10.0) for index in range(24)]
    return [
        str(timestamp), *sensors, str(activity), str(fog), str(severity),
        str(subject), str(session), str(task),
    ]


def _csv(rows: list[list[str]], header: tuple[str, ...] = HEADER) -> io.StringIO:
    sink = io.StringIO()
    writer = csv.writer(sink, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    sink.seek(0)
    return sink


def test_parser_skips_test_outcomes_before_numeric_decode() -> None:
    test_row = ["DO_NOT_PARSE"] * len(HEADER)
    test_row[28] = "21"
    rows = [
        _row(subject=3, timestamp=0.0),
        test_row,
        _row(subject=3, timestamp=2 / 60, fog=1, severity=2),
        _row(subject=7, timestamp=0.0),
    ]

    data = parse_development_csv(
        _csv(rows), expected_rows=len(rows), require_full_subject_roster=False,
    )

    assert data.source_rows == 4
    assert data.skipped_test_rows == 1
    assert data.subjects.tolist() == [3, 3, 7]
    assert data.splits.tolist() == [0, 0, 1]
    assert data.fog.tolist() == [0, 1, 0]
    assert data.severity.tolist() == [0, 2, 0]
    assert data.segment_ids.tolist() == [0, 1, 2]
    assert data.seen_subjects == (3, 7, 21)


def test_frozen_test_parser_skips_development_outcomes_before_decode() -> None:
    development_poison = ["DO_NOT_PARSE"] * len(HEADER)
    development_poison[28] = "3"
    rows = [
        development_poison,
        _row(subject=21, timestamp=0.0, fog=1, severity=2),
        _row(subject=2, timestamp=0.0),
    ]

    data = parse_frozen_test_csv(
        _csv(rows), expected_rows=len(rows), require_full_subject_roster=False,
    )

    assert data.subjects.tolist() == [21, 2]
    assert data.splits.tolist() == [2, 2]
    assert data.fog.tolist() == [1, 0]
    assert data.skipped_test_rows == 0
    assert data.seen_subjects == (2, 3, 21)


def test_fit_parser_skips_all_nonfit_outcomes_before_decode() -> None:
    tune_poison = ["DO_NOT_PARSE"] * len(HEADER)
    tune_poison[28] = "7"
    test_poison = ["DO_NOT_PARSE"] * len(HEADER)
    test_poison[28] = "21"
    rows = [
        _row(subject=3, timestamp=0.0, fog=1, severity=2),
        tune_poison,
        test_poison,
    ]

    data = parse_fit_csv(
        _csv(rows), expected_rows=len(rows), require_full_subject_roster=False,
    )

    assert data.subjects.tolist() == [3]
    assert data.splits.tolist() == [0]
    assert data.fog.tolist() == [1]
    assert data.seen_subjects == (3, 7, 21)


def test_parser_preserves_native_nan_and_contiguous_reset_semantics() -> None:
    rows = [_row(subject=3, timestamp=index / 60) for index in range(3)]
    rows[1][1] = "nan"
    rows[2][25] = "0"
    data = parse_development_csv(
        _csv(rows), expected_rows=3, require_full_subject_roster=False,
    )

    assert np.isnan(data.values[1, 0, 0])
    assert data.activities.tolist() == [1, 1, 0]
    assert data.segment_ids.tolist() == [0, 0, 0]
    assert data.segment_steps.tolist() == [0, 1, 2]


def test_parser_rejects_header_and_active_missing_severity() -> None:
    changed = ("time", *HEADER[1:])
    with pytest.raises(ValueError, match="header changed"):
        parse_development_csv(
            _csv([_row(subject=3, timestamp=0.0)], changed),
            expected_rows=1, require_full_subject_roster=False,
        )
    row = _row(subject=3, timestamp=0.0, fog=1, severity=1)
    row[27] = "nan"
    with pytest.raises(ValueError, match="active FoG severity"):
        parse_development_csv(
            _csv([row]), expected_rows=1, require_full_subject_roster=False,
        )


def test_profile_reports_full_development_denominators_and_missing_runs() -> None:
    rows = [
        _row(subject=3, timestamp=0.0),
        _row(subject=3, timestamp=1 / 60, fog=1, severity=1),
        _row(subject=7, timestamp=0.0),
        _row(subject=7, timestamp=1 / 60),
    ]
    for row in rows[1:3]:
        row[1:7] = ["nan"] * 6
    data = parse_development_csv(
        _csv(rows), expected_rows=4, require_full_subject_roster=False,
    )
    profile = profile_fog_star_development(data)

    assert profile["decoded_development_rows"] == 4
    assert profile["test_outcomes_opened"] is False
    assert [row["rows"] for row in profile["splits"]] == [2, 2]
    assert profile["splits"][0]["fog_onsets"] == 1
    ankle = profile["nodes"][0]
    assert ankle["unavailable_row_fraction"] == 0.5
    assert ankle["longest_unavailable_run_samples"] == 1


def test_profile_cli_dry_run_does_not_open_source_or_write_output() -> None:
    output = Path("outputs/p1r_fogstar/fogstar_development_profile_v1.json")
    before = (
        (output.stat().st_size, hashlib.sha256(output.read_bytes()).hexdigest())
        if output.exists() else None
    )
    result = subprocess.run(
        [sys.executable, "scripts/data/profile_fogstar_development.py", "--dry-run"],
        text=True, capture_output=True, check=False,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["ready"] is True
    assert payload["opens_source"] is False
    assert payload["writes_output"] is False
    assert payload["test_outcomes_opened"] is False
    after = (
        (output.stat().st_size, hashlib.sha256(output.read_bytes()).hexdigest())
        if output.exists() else None
    )
    assert after == before
