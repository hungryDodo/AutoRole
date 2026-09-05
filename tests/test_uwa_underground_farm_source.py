from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.data.uwa_underground_farm_source import (
    SourceFile,
    acquire_files,
    development_plan,
    load_boundary,
)


ROOT = Path(__file__).resolve().parents[1]


def _fixture_file(payload: bytes = b"native-fixture\n") -> SourceFile:
    return SourceFile(
        name="fixture",
        file_id=1,
        filename="fixture.csv",
        url="https://example.invalid/fixture.csv",
        bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        destination="_downloads/fixture.csv",
    )


def test_boundary_pins_only_three_official_development_files() -> None:
    boundary, files = load_boundary()
    assert boundary["scientific_boundary"]["evidence_class"] == "development_source_readiness_only"
    assert boundary["acquisition_boundary"]["sha256_capture_pending"] is False
    assert [row.filename for row in files] == [
        "loggerClean.csv",
        "Rx2measurementClean.csv",
        "Rx2channelClean.csv",
    ]
    assert sum(row.bytes for row in files) == 41_089_145
    assert all(row.url.startswith("https://api.research-repository.uwa.edu.au/") for row in files)
    assert all(len(row.sha256) == 64 for row in files)


def test_default_plan_is_offline_and_nonwriting(tmp_path: Path) -> None:
    plan = development_plan()
    assert plan["uses_network"] is False
    assert plan["writes_output"] is False
    assert plan["opens_source"] is False
    process = subprocess.run(
        [
            sys.executable,
            "scripts/data/fetch_uwa_underground_farm_development.py",
            "--data-root",
            str(tmp_path / "absent"),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(process.stdout)["development_only"] is True
    assert not (tmp_path / "absent").exists()


def test_atomic_acquisition_verifies_and_is_idempotent(tmp_path: Path) -> None:
    payload = b"native-fixture\n"
    source = _fixture_file(payload)
    calls: list[str] = []

    def fetch(url: str) -> bytes:
        calls.append(url)
        return payload

    first = acquire_files((source,), tmp_path, fetch=fetch)
    assert first[0]["status"] == "downloaded"
    assert (tmp_path / source.destination).read_bytes() == payload
    assert not (tmp_path / "_downloads/.fixture.csv.part").exists()
    second = acquire_files((source,), tmp_path, fetch=lambda _: pytest.fail("network reuse"))
    assert second[0]["status"] == "verified_existing"
    assert calls == [source.url]


def test_verify_only_missing_source_does_not_create_or_fetch(tmp_path: Path) -> None:
    process = subprocess.run(
        [
            sys.executable,
            "scripts/data/fetch_uwa_underground_farm_development.py",
            "--data-root",
            str(tmp_path / "absent"),
            "--verify-only",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert process.returncode != 0
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize("mutation", ["bytes", "sha256"])
def test_identity_failure_leaves_no_materialized_or_partial_file(
    tmp_path: Path, mutation: str
) -> None:
    payload = b"native-fixture\n"
    source = _fixture_file(payload)
    if mutation == "bytes":
        source = replace(source, bytes=source.bytes + 1)
    else:
        source = replace(source, sha256="0" * 64)
    with pytest.raises(ValueError, match="identity mismatch"):
        acquire_files((source,), tmp_path, fetch=lambda _: payload)
    assert not (tmp_path / source.destination).exists()
    assert not (tmp_path / "_downloads/.fixture.csv.part").exists()


@pytest.mark.parametrize("destination", ["../escape.csv", "/tmp/escape.csv"])
def test_unsafe_destination_is_rejected_before_fetch(tmp_path: Path, destination: str) -> None:
    source = replace(_fixture_file(), destination=destination)
    with pytest.raises(ValueError, match="unsafe"):
        acquire_files((source,), tmp_path, fetch=lambda _: pytest.fail("network reached"))
