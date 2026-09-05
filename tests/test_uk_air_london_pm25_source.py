from __future__ import annotations

from datetime import date
import hashlib
from pathlib import Path

import pytest

from autorole.data.uk_air_london_pm25_source import (
    DEVELOPMENT_YEARS,
    HELD_YEAR,
    SITE_IDS,
    DevelopmentFile,
    acquire_development,
    acquire_verified_files,
    assert_held_unopened,
    development_plan,
    load_boundary,
    load_source_catalog,
    parse_development_files,
    parse_held_files,
    parse_stations,
)


def test_boundary_pins_five_method_consistent_sites_and_unopened_year() -> None:
    catalog = load_source_catalog()
    boundary = load_boundary()
    stations = parse_stations(boundary)
    development = parse_development_files(boundary)
    held = parse_held_files(boundary)

    assert catalog["access"] == "deferred_selective"
    assert catalog["files"] == []
    assert tuple(row.id for row in stations) == SITE_IDS
    assert tuple(sorted({row.year for row in development})) == DEVELOPMENT_YEARS
    assert len(development) == 15
    assert {row.year for row in held} == {HELD_YEAR}
    assert len(held) == len(SITE_IDS)
    assert boundary["split"]["held_opened"] is False
    assert boundary["source"]["held_2024_values_opened"] is False
    assert all(row.url.endswith(f"{row.site}_{row.year}.csv?v=1") for row in development)


def test_default_plan_is_offline_nonwriting_and_never_lists_held_as_download() -> None:
    boundary = load_boundary()
    plan = development_plan(boundary)

    assert plan == {
        "source": "uk_air_london_pm25",
        "development_files": [row.filename for row in parse_development_files(boundary)],
        "development_file_count": 15,
        "held_year": 2024,
        "held_file_count": 5,
        "opens_held": False,
        "uses_network": False,
        "writes_output": False,
    }
    assert all("2024" not in name for name in plan["development_files"])


def _fixture_file(raw: bytes) -> DevelopmentFile:
    return DevelopmentFile(
        site="BEX",
        year=2021,
        size=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(),
        supplied=date(2022, 3, 31),
    )


def test_atomic_acquisition_verifies_identity_and_is_idempotent(tmp_path: Path) -> None:
    raw = b"small source fixture"
    row = _fixture_file(raw)
    calls: list[str] = []

    def fetch(url: str) -> bytes:
        calls.append(url)
        return raw

    first = acquire_verified_files((row,), root=tmp_path, fetch=fetch)
    second = acquire_verified_files(
        (row,), root=tmp_path, fetch=lambda _: pytest.fail("existing file was fetched again")
    )

    assert first[0]["action"] == "downloaded"
    assert second[0]["action"] == "verified"
    assert calls == [row.url]
    assert (tmp_path / row.destination).read_bytes() == raw
    assert not list(tmp_path.rglob("*.part.*"))


def test_bad_bytes_and_symlinks_never_publish(tmp_path: Path) -> None:
    row = _fixture_file(b"expected")
    with pytest.raises(ValueError, match="identity mismatch"):
        acquire_verified_files((row,), root=tmp_path, fetch=lambda _: b"bad")
    assert not (tmp_path / row.destination).exists()
    assert not list(tmp_path.rglob("*.part.*"))

    outside = tmp_path / "outside"
    outside.write_bytes(b"expected")
    target = tmp_path / row.destination
    target.parent.mkdir(parents=True)
    target.symlink_to(outside)
    with pytest.raises(OSError):
        acquire_verified_files((row,), root=tmp_path, fetch=lambda _: b"expected")


def test_held_materialization_stops_before_any_fetch(tmp_path: Path) -> None:
    boundary = load_boundary()
    target = tmp_path / "_downloads/BEX_2024.csv"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"poison")
    with pytest.raises(ValueError, match="held year"):
        assert_held_unopened(boundary, tmp_path)
    with pytest.raises(ValueError, match="held year"):
        acquire_development(
            boundary,
            root=tmp_path,
            fetch=lambda _: pytest.fail("fetch happened after held-year poison"),
        )


def test_boundary_mutations_fail_closed(tmp_path: Path) -> None:
    source = Path("configs/tasks/uk_air_london_pm25_transfer_boundary.yaml").read_text()
    for old, new, match in (
        ("held_opened: false", "held_opened: true", "boundary changed"),
        ("canonical_unit: ugm-3 (Ref.eq)", "canonical_unit: ugm-3", "boundary changed"),
        ("year: 2024", "year: 2025", "held metadata"),
    ):
        changed = tmp_path / f"changed-{len(list(tmp_path.iterdir()))}.yaml"
        changed.write_text(source.replace(old, new, 1))
        with pytest.raises(ValueError, match=match):
            load_boundary(changed)
