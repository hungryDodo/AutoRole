from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from autorole.data.indoor_spatial_patterns_source import (
    acquire_development,
    development_plan,
    load_boundary,
    load_source_catalog,
    parse_campaigns,
    parse_timestamp_files,
    select_development,
)


EXPECTED_IDENTITIES = {
    "Sample00": (33437813, "3677558bfe8727c653bcfb9dd8e9040aefd1e6322ad6d644171831d666dbc353"),
    "Sample01": (45273258, "3d0d9cc0f6d7ba69591746c20fc828ef94b3838e123d0cd8c35eabf2a126dcd8"),
    "Sample02": (1974597, "5fa6fd2873b783ba164ee4d624c220c7dd44e2c751428a9e3811a92d877644d1"),
    "Sample03": (19140690, "8ae57913db0edf0b4c0483831d3a4cf9f4093c754d9971ad411b09a365c03384"),
    "Sample04": (2284562, "05cb34ed97965b1bfa34f295f1bd362c7fddfaad3dbe247e30ddf88314b72cf6"),
    "Sample05": (30241562, "dc50e1bd29dfc8f5e940035e22e97545e989828898ca1b65339ab510d234da48"),
    "Sample06": (2436559, "97f9f338bb3b29fa0844c530fa3ae47358c233385f6d2cd9a36d9995fcb52abe"),
    "Sample07": (1631279, "5d5908dbd5a3678252f5e2c70b4ac3f0753a30ac959f63fe030022eb60b9d0ff"),
}


def _fixture_boundary() -> tuple[dict, dict[str, bytes]]:
    boundary = load_boundary()
    contents = {
        "Sample00": b"fit-bytes",
        "Time00": b"fit-time",
        "Sample01": b"validation-bytes",
        "Time01": b"validation-time",
    }
    import hashlib

    for row in boundary["campaigns"]:
        if row["id"] in contents:
            data = contents[row["id"]]
            row["bytes"] = len(data)
            row["sha256"] = hashlib.sha256(data).hexdigest()
    for row in boundary["timestamp_files"]:
        identity = f"Time{row['campaign'][-2:]}"
        if identity in contents:
            data = contents[identity]
            row["bytes"] = len(data)
            row["sha256"] = hashlib.sha256(data).hexdigest()
    return boundary, contents


def test_source_catalog_and_campaign_boundary_are_exact_and_deferred() -> None:
    source = load_source_catalog()
    boundary = load_boundary()
    campaigns = parse_campaigns(boundary)
    timestamp_files = parse_timestamp_files(boundary)

    assert source["access"] == "deferred_selective"
    assert source["files"] == []
    assert boundary["source"]["license"] == "CC-BY-4.0"
    assert boundary["source"]["project_outcomes_opened_before_initial_boundary"] is False
    assert boundary["source"]["development_mat_bytes_acquired_after_initial_boundary"] is True
    assert boundary["source"]["development_numeric_values_analyzed"] is True
    assert boundary["source"]["development_timestamp_values_analyzed"] is True
    assert boundary["source"]["held_project_outcomes_opened"] is False
    assert {row.id: (row.size, row.sha256) for row in campaigns} == EXPECTED_IDENTITIES
    assert {row.id: row.size for row in timestamp_files} == {
        "Time00": 3637133,
        "Time01": 4769793,
        "Time02": 205502,
        "Time03": 2063925,
        "Time04": 237852,
        "Time05": 3101708,
    }
    assert [row.id for row in select_development(boundary)] == ["Sample00", "Sample01"]
    assert boundary["split"]["held_deployment"] == [
        "Sample02",
        "Sample03",
        "Sample04",
        "Sample05",
    ]
    assert boundary["development_readiness"]["campaigns"]["Sample00"]["rows"] == 354695
    assert boundary["development_readiness"]["campaigns"]["Sample01"]["rows"] == 466892
    assert boundary["development_readiness"]["campaigns"]["Sample00"]["missing_values_across_three_channels"] == 0
    assert boundary["split"]["held_is_one_indivisible_evaluation"] is True
    assert boundary["scientific_boundary"]["g_radio"] is None


def test_boundary_rejects_held_roster_or_prior_use_mutation(tmp_path: Path) -> None:
    boundary = load_boundary()
    boundary["split"]["held_deployment"] = ["Sample02", "Sample03"]
    changed = tmp_path / "changed.yaml"
    changed.write_text(yaml.safe_dump(boundary, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="campaign split"):
        load_boundary(changed)

    boundary = load_boundary()
    boundary["source"]["project_outcomes_opened_before_initial_boundary"] = True
    changed.write_text(yaml.safe_dump(boundary, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="prior-use"):
        load_boundary(changed)

    boundary = load_boundary()
    boundary["campaigns"][0]["url"] = "https://osf.io/download/qg2ku/"
    with pytest.raises(ValueError, match="noncanonical campaign URL"):
        parse_campaigns(boundary)


def test_development_plan_is_offline_nonwriting_and_excludes_held(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "scripts/data/fetch_indoor_spatial_development.py",
            "--root",
            str(tmp_path / "absent"),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert plan["development_only"] is True
    assert plan["held_opened"] is False
    assert plan["uses_network"] is False
    assert plan["writes_output"] is False
    assert [row["id"] for row in plan["files"]] == [
        "Sample00",
        "Time00",
        "Sample01",
        "Time01",
    ]
    assert plan["total_bytes"] == 87117997
    assert not (tmp_path / "absent").exists()


def test_generic_downloader_cannot_materialize_deferred_source(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "scripts/data/download_datasets.py",
            "--dataset",
            "indoor_spatial_patterns",
            "--root",
            str(tmp_path / "datasets"),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "manual_required"
    assert not (tmp_path / "datasets").exists()


def test_acquisition_fetches_only_development_and_is_idempotent(tmp_path: Path) -> None:
    boundary, contents = _fixture_boundary()
    urls = {
        "https://osf.io/download/ra73v/": contents["Sample00"],
        "https://osf.io/download/3ygax/": contents["Time00"],
        "https://osf.io/download/te24d/": contents["Sample01"],
        "https://osf.io/download/x4p27/": contents["Time01"],
    }
    requested: list[str] = []

    def fetch(url: str) -> bytes:
        requested.append(url)
        return urls[url]

    first = acquire_development(boundary, root=tmp_path, fetch_bytes=fetch)
    assert requested == [
        "https://osf.io/download/ra73v/",
        "https://osf.io/download/3ygax/",
        "https://osf.io/download/te24d/",
        "https://osf.io/download/x4p27/",
    ]
    assert first["held_opened"] is False
    assert first["file_count"] == 4
    assert (tmp_path / "_downloads/Sample00.mat").read_bytes() == contents["Sample00"]
    assert (tmp_path / "_downloads/Time01.xlsx").read_bytes() == contents["Time01"]
    assert not any((tmp_path / "_downloads" / f"Sample0{i}.mat").exists() for i in range(2, 6))

    second = acquire_development(
        boundary,
        root=tmp_path,
        fetch_bytes=lambda _: pytest.fail("idempotent verification attempted a network fetch"),
    )
    assert {row["status"] for row in second["files"]} == {"verified_existing"}


def test_bad_download_is_transactional_and_leaves_no_partial_files(tmp_path: Path) -> None:
    boundary, contents = _fixture_boundary()

    def fetch(url: str) -> bytes:
        return contents["Sample00"] if url.endswith("ra73v/") else b"bad"

    with pytest.raises(ValueError, match="campaign identity mismatch"):
        acquire_development(boundary, root=tmp_path, fetch_bytes=fetch)
    assert not list(tmp_path.rglob("*.mat"))
    assert not list(tmp_path.rglob("*.part"))
    assert not (tmp_path / "development_manifest.json").exists()


def test_existing_held_or_symlink_target_fails_before_fetch(tmp_path: Path) -> None:
    boundary, _ = _fixture_boundary()
    held = tmp_path / "_downloads/Sample02.mat"
    held.parent.mkdir(parents=True)
    held.write_bytes(b"held")
    with pytest.raises(ValueError, match="held campaign"):
        acquire_development(
            boundary,
            root=tmp_path,
            fetch_bytes=lambda _: pytest.fail("held guard ran after fetch"),
        )

    held.unlink()
    outside = tmp_path / "outside"
    outside.write_bytes(b"human")
    (tmp_path / "_downloads/Sample00.mat").symlink_to(outside)
    with pytest.raises(ValueError, match="unsafe existing"):
        acquire_development(
            boundary,
            root=tmp_path,
            fetch_bytes=lambda _: pytest.fail("symlink guard ran after fetch"),
        )
    assert outside.read_bytes() == b"human"


def test_plan_function_never_adds_held_urls() -> None:
    plan = development_plan(load_boundary())
    rendered = json.dumps(plan, sort_keys=True)
    assert all(f"Sample0{i}" not in rendered for i in range(2, 8))
    assert all(file_id not in rendered for file_id in ("qg2ku", "ub8k4", "s9byf", "cax4m"))
