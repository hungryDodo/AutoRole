from __future__ import annotations

import numpy as np
import pytest

from autorole.data.kaist_vibration import (
    FEATURE_NAMES,
    _split_contract,
    parse_member_name,
    vibration_features,
)
from autorole.data.types import SplitInfo


def test_kaist_member_parser_normalizes_publisher_typo() -> None:
    record = parse_member_name("2Nm_Unbalalnce_0583mg.mat")
    assert record == {
        "member": "2Nm_Unbalalnce_0583mg.mat",
        "torque_nm": 2,
        "family": "Unbalance",
        "family_id": 4,
        "severity": "0583mg",
    }
    assert parse_member_name("4Nm_Normal.mat")["family_id"] == 0
    with pytest.raises(ValueError, match="unexpected"):
        parse_member_name("unknown.mat")


def test_vibration_features_are_finite_and_preserve_four_native_nodes() -> None:
    time = np.arange(128, dtype=np.float32)
    values = np.stack(
        [np.sin(time * frequency) for frequency in (0.1, 0.2, 0.3, 0.4)], axis=1
    )
    features = vibration_features(values, window_samples=32)
    assert features.shape == (4, 4, len(FEATURE_NAMES))
    assert np.isfinite(features).all()
    assert (features[..., 0] > 0).all()


def _contract_fixture() -> tuple[SplitInfo, np.ndarray, np.ndarray, list[str]]:
    split = SplitInfo(
        train=np.arange(0, 4, dtype=np.int64),
        val=np.arange(4, 8, dtype=np.int64),
        test=np.arange(8, 12, dtype=np.int64),
    )
    event = np.tile(np.asarray([0, 0, 1, 1], dtype=np.int64), 3)
    torque = np.repeat(np.asarray([0, 2, 4], dtype=np.int64), 4)
    groups = [
        f"{torque_nm}Nm_{family}.mat"
        for torque_nm in (0, 2, 4)
        for family in ("Normal", "Normal", "Fault", "Fault")
    ]
    return split, event, torque, groups


def test_kaist_split_contract_records_support_and_disjoint_files() -> None:
    counts, groups = _split_contract(*_contract_fixture())

    assert counts["train"] == {
        "positive": 2,
        "negative": 2,
        "total": 4,
        "positive_groups": 1,
        "negative_groups": 1,
    }
    assert not (set(groups["train"]) & set(groups["val"]))


def test_kaist_split_contract_rejects_file_leakage_and_missing_class() -> None:
    split, event, torque, groups = _contract_fixture()
    groups[4] = groups[0]
    with pytest.raises(ValueError, match="source-file leakage"):
        _split_contract(split, event, torque, groups)

    split, event, torque, groups = _contract_fixture()
    event[split.val] = 1
    with pytest.raises(ValueError, match="normal and fault"):
        _split_contract(split, event, torque, groups)
