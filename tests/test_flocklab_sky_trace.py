from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from autorole.data.flocklab_sky_trace import (
    DECEMBER_SPEC,
    JULY_OCTOBER_COMMON_NODE_IDS,
    JULY_SPEC,
    NOVEMBER_SPEC,
    OCTOBER_SPEC,
    load_flocklab_sky_trace,
)


DATA_ROOT = Path.home() / "projects/datasets"


def _require(*specs) -> None:
    root = DATA_ROOT / "flocklab_link_quality" / "_downloads"
    if not all((root / spec.archive_name).is_file() for spec in specs):
        pytest.skip("required local FlockLab archives are unavailable")


def test_common_roster_is_source_structural_not_outcome_selected() -> None:
    assert JULY_OCTOBER_COMMON_NODE_IDS == (
        1, 2, 3, 4, 6, 8, 10, 11, 13, 15, 16, 17, 18, 19, 20, 22,
        23, 24, 25, 26, 27, 28, 32, 33,
    )


def test_strict_july_and_october_common_roster_preflight() -> None:
    _require(JULY_SPEC, OCTOBER_SPEC)
    july = load_flocklab_sky_trace(
        DATA_ROOT, JULY_SPEC, JULY_OCTOBER_COMMON_NODE_IDS, expected_retained_tests=223
    )
    october = load_flocklab_sky_trace(
        DATA_ROOT, OCTOBER_SPEC, JULY_OCTOBER_COMMON_NODE_IDS,
        expected_retained_tests=130,
    )
    assert july.prr.shape == (223, 24, 24)
    assert october.prr.shape == (130, 24, 24)
    assert october.audit["raw_tests"] == 131
    assert october.audit["dropped_incomplete_test_ids"] == [74914]
    assert october.audit["partial_rows"] == 21178
    assert october.audit["duplicate_edge_rows"] == 175512
    assert october.audit["stream_total_disagreement_rows"] == 11
    assert np.all(np.diagonal(july.prr, axis1=1, axis2=2) == 1.0)
    assert np.all(np.diagonal(october.prr, axis1=1, axis2=2) == 1.0)
    assert not july.prr.flags.writeable and not october.prr.flags.writeable


def test_strict_november_common_roster_preflight() -> None:
    _require(NOVEMBER_SPEC)
    november = load_flocklab_sky_trace(
        DATA_ROOT, NOVEMBER_SPEC, JULY_OCTOBER_COMMON_NODE_IDS,
        expected_retained_tests=108,
    )
    assert november.prr.shape == (108, 24, 24)
    assert november.audit["raw_tests"] == 109
    assert november.audit["dropped_incomplete_test_ids"] == [77133]
    assert november.audit["partial_rows"] == 11606
    assert november.audit["duplicate_edge_rows"] == 97576
    assert november.audit["stream_total_disagreement_rows"] == 0
    assert not november.prr.flags.writeable


def test_strict_december_prefrozen_roster_preflight() -> None:
    _require(DECEMBER_SPEC)
    december = load_flocklab_sky_trace(
        DATA_ROOT, DECEMBER_SPEC, JULY_OCTOBER_COMMON_NODE_IDS,
        expected_retained_tests=100,
    )
    assert december.prr.shape == (100, 24, 24)
    assert december.audit["raw_tests"] == 101
    assert december.audit["dropped_incomplete_test_ids"] == [80201]
    assert december.audit["partial_rows"] == 80
    assert december.audit["duplicate_edge_rows"] == 103088
    assert december.audit["stream_total_disagreement_rows"] == 0
    assert not december.prr.flags.writeable


def test_october_source_spec_matches_official_archive_identity() -> None:
    assert OCTOBER_SPEC.archive_sha256 == (
        "33ab7b3ade093e5203ede956f695ff1cb2314876f3f5bff4ca7a93d1ad40208b"
    )
    assert OCTOBER_SPEC.archive_bytes == 4_332_269
    assert OCTOBER_SPEC.member_sizes[OCTOBER_SPEC.sky_member] == 40_591_266


def test_december_source_spec_matches_prefrozen_structure_profile() -> None:
    assert DECEMBER_SPEC.archive_sha256 == (
        "ac2eea03abcb8ccfc68827c62856d4d5fed3eef83dcd392d72c12c9918e1fb82"
    )
    assert DECEMBER_SPEC.archive_bytes == 2_820_597
    assert DECEMBER_SPEC.member_sizes[DECEMBER_SPEC.sky_member] == 27_039_277
