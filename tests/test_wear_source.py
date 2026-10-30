"""Contract tests for the frozen, single-file WEAR source audit."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from autorole.data.wear_logical import WEAR_DECLARED_HEADER
from autorole.data.wear_source import audit_wear_csv


HEADER = list(WEAR_DECLARED_HEADER)


def _write(tmp_path: Path, body: bytes, name: str = "sbj_17.csv") -> tuple[Path, str, int]:
    path = tmp_path / name
    path.write_bytes(body)
    return path, hashlib.sha256(body).hexdigest(), len(body)


def _csv(rows: list[list[str]], header: list[str] = HEADER) -> bytes:
    # This deliberately uses quoted target text to exercise stdlib CSV parsing.
    lines = [",".join(header)]
    lines.extend(",".join(row) for row in rows)
    return ("\n".join(lines) + "\n").encode("utf-8")


def _audit(path: Path, sha256: str, size: int) -> dict:
    result = audit_wear_csv(path, expected_subject=17, expected_sha256=sha256, expected_size=size)
    assert json.loads(json.dumps(result)) == result
    return result


def test_hash_mismatch_precedes_any_utf8_or_csv_decode(tmp_path: Path) -> None:
    path, _, size = _write(tmp_path, b"\xff\xfe\x00not utf8")
    with pytest.raises(ValueError, match="SHA-256"):
        _audit(path, "0" * 64, size)


def test_size_mismatch_precedes_any_utf8_or_csv_decode(tmp_path: Path) -> None:
    path, sha256, size = _write(tmp_path, b"\xff\xfe\x00not utf8")
    with pytest.raises(ValueError, match="size mismatch"):
        _audit(path, sha256, size + 1)


def test_preserves_literal_null_target_token_and_reports_nominal_g(tmp_path: Path) -> None:
    body = _csv([["17", "0", "1", "-1", "2", "-2", "3", "-3", "4", "-4", "5", "-5", "6", '"NULL"']])
    path, sha256, size = _write(tmp_path, body)

    report = _audit(path, sha256, size)

    assert report["row_count"] == 1
    assert report["target_token_counts"] == {"NULL": 1}
    assert report["axis_min_nominal_g"] == {
        name: value for name, value in zip(HEADER[1:-1], [0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0, 5.0, -5.0, 6.0])
    }
    assert report["axis_max_nominal_g"] == report["axis_min_nominal_g"]
    assert report["units"] == "nominal_g_not_physical_calibration"
    assert report["source_sha256"] == sha256
    assert report["source_bytes"] == size


@pytest.mark.parametrize(
    ("body", "match"),
    [
        (_csv([["17"] + ["0"] * 12 + ["walk"]], header=HEADER[:-1] + ["target"]), "header"),
        (_csv([["17.0"] + ["0"] * 12 + ["walk"]]), "subject"),
        (_csv([["18"] + ["0"] * 12 + ["walk"]]), "subject"),
        (_csv([["17"] + ["0"] * 11 + ["walk"]]), "14 columns"),
        (_csv([["17", "nope"] + ["0"] * 11 + ["walk"]]), "finite"),
        (_csv([["17", "nan"] + ["0"] * 11 + ["walk"]]), "finite"),
        (_csv([["17", "inf"] + ["0"] * 11 + ["walk"]]), "finite"),
    ],
)
def test_rejects_schema_id_row_shape_and_nonfinite_values(tmp_path: Path, body: bytes, match: str) -> None:
    path, sha256, size = _write(tmp_path, body)
    with pytest.raises(ValueError, match=match):
        _audit(path, sha256, size)


@pytest.mark.parametrize("body", [b"", _csv([])])
def test_rejects_empty_file_or_header_only_file(tmp_path: Path, body: bytes) -> None:
    path, sha256, size = _write(tmp_path, body)
    with pytest.raises(ValueError, match="empty"):
        _audit(path, sha256, size)


def test_rejects_blank_data_row(tmp_path: Path) -> None:
    body = (",".join(HEADER) + "\n\n" + ",".join(["17"] + ["0"] * 12 + ["walk"]) + "\n").encode("utf-8")
    path, sha256, size = _write(tmp_path, body)
    with pytest.raises(ValueError, match="empty row"):
        _audit(path, sha256, size)


def test_counts_strict_outside_and_exact_bounds_per_axis(tmp_path: Path) -> None:
    first = ["17", "-8", "8", "8.1", "-8.1", "0", "0", "0", "0", "0", "0", "0", "0", "walk"]
    second = ["17", "8", "-8", "-8.1", "8.1", "0", "0", "0", "0", "0", "0", "0", "0", "sit"]
    path, sha256, size = _write(tmp_path, _csv([first, second]))

    report = _audit(path, sha256, size)

    assert report["axis_outside_nominal_g_counts"] == {
        name: value for name, value in zip(HEADER[1:-1], [0, 0, 2, 2] + [0] * 8)
    }
    assert report["axis_at_nominal_g_bound_counts"] == {
        name: value for name, value in zip(HEADER[1:-1], [2, 2] + [0] * 10)
    }
    assert report["target_token_counts"] == {"sit": 1, "walk": 1}


def test_accepts_finite_huge_values_without_clipping_or_physical_claim(tmp_path: Path) -> None:
    huge = "1e308"
    path, sha256, size = _write(tmp_path, _csv([["17", huge] + ["0"] * 11 + ["walk"]]))
    report = _audit(path, sha256, size)
    assert report["axis_max_nominal_g"]["right_arm_acc_x"] == 1e308
    assert report["axis_outside_nominal_g_counts"]["right_arm_acc_x"] == 1


def test_rejects_utf8_after_identity_verification(tmp_path: Path) -> None:
    path, sha256, size = _write(tmp_path, b"sbj_id,\xff\n")
    with pytest.raises(ValueError, match="UTF-8"):
        _audit(path, sha256, size)


def test_stdlib_csv_quoting_is_interpreted_without_target_coercion(tmp_path: Path) -> None:
    row = ["17"] + ["0"] * 12 + ['"up,down"']
    path, sha256, size = _write(tmp_path, _csv([row]))
    assert _audit(path, sha256, size)["target_token_counts"] == {"up,down": 1}


def test_rejects_malformed_csv_quoting(tmp_path: Path) -> None:
    body = (",".join(HEADER) + "\n" + ",".join(["17"] + ["0"] * 12 + ['"unterminated']) + "\n").encode("utf-8")
    path, sha256, size = _write(tmp_path, body)
    with pytest.raises(ValueError, match="malformed CSV"):
        _audit(path, sha256, size)
