"""Source-free contract tests for matched Widar projection-quality rows."""
from __future__ import annotations

import sys
import json
from pathlib import Path

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "data"))
import fit_widar_projection_quality as quality


MODE_ORDER = ("incoherent", "uniform", "f12_pca", "f21_pca")


def _units(repetition: int) -> list[dict[str, int | str]]:
    return [
        {
            "gesture": gesture,
            "receiver": receiver,
            "repetition": repetition,
            "trial_id": f"g{gesture:02d}_d{repetition:02d}",
        }
        for gesture in range(1, 7)
        for receiver in (1, 2)
    ]


def _fixture() -> tuple[np.ndarray, np.ndarray]:
    cheap = np.empty((12, 10, 13), dtype=np.int32)
    heavy = np.empty((4, 12, 10, 16), dtype=np.int8)
    fields = np.arange(13, dtype=np.int32)
    channels = np.arange(16, dtype=np.int16)
    for node in range(12):
        for window in range(10):
            cheap[node, window] = 10_000 * node + 100 * window + fields
            for mode in range(4):
                heavy[mode, node, window] = (
                    -60 + 20 * mode + 3 * node + 2 * window + channels
                )
        # The retained first-window reference has four valid count coordinates.
        cheap[node, 0, [3, 4, 5, 0]] = (13, 14, 15, 16)
    return cheap, heavy


def _expected_row(
    cheap: np.ndarray, heavy: np.ndarray | None, node: int, end: int
) -> np.ndarray:
    if heavy is None:
        history = cheap[node, end - 3 : end + 1]
    else:
        history = np.concatenate(
            (cheap[node, end - 3 : end + 1], heavy[node, end - 3 : end + 1]), axis=1
        )
    values = cheap[node, 0, [6, 7, 8, 12]]
    flags = (cheap[node, 0, [3, 4, 5, 0]] > 0).astype(np.uint8)
    return np.concatenate((history.ravel(), values, flags)).astype(np.float64)


def _rows(
    cheap: np.ndarray,
    heavy: np.ndarray,
    *,
    fold: str = "f12",
    arm: str = "cheap",
    split: str = "train",
) -> dict:
    rep = 1 if (fold == "f12") == (split == "train") else 2
    return quality.build_rows(cheap, heavy, _units(rep), MODE_ORDER, fold, arm, split)


def test_train_and_assessment_rows_have_fixed_causal_layout_and_metadata():
    cheap, heavy = _fixture()
    train = _rows(cheap, heavy, fold="f12", arm="cheap", split="train")
    assess = _rows(cheap, heavy, fold="f12", arm="cheap", split="assess")

    assert train["X"].shape == (84, 60)
    assert np.array_equal(train["ends_us"][:7], np.arange(4, 11) * 100_000)
    assert np.array_equal(train["X"][0], _expected_row(cheap, None, 0, 3))
    assert np.array_equal(train["X"][6], _expected_row(cheap, None, 0, 9))
    assert np.array_equal(train["y"][:7], np.zeros(7, dtype=np.int64))
    assert np.array_equal(train["receivers"][:7], np.ones(7, dtype=np.int8))
    assert np.all(train["repetitions"] == 1)
    assert set(train["whole_trials"]) == {f"g{g:02d}_d01" for g in range(1, 7)}

    assert assess["X"].shape == (12, 60)
    assert np.array_equal(assess["ends_us"], np.full(12, 1_000_000, dtype=np.int64))
    assert np.array_equal(assess["X"][0], _expected_row(cheap, None, 0, 9))
    assert np.all(assess["repetitions"] == 2)
    assert set(assess["whole_trials"]) == {f"g{g:02d}_d02" for g in range(1, 7)}


@pytest.mark.parametrize("fold, mode", (("f12", 2), ("f21", 3)))
@pytest.mark.parametrize("split", ("train", "assess"))
def test_pca_uses_own_fold_operator_for_both_splits(fold: str, mode: int, split: str):
    cheap, heavy = _fixture()
    actual = _rows(cheap, heavy, fold=fold, arm="pca", split=split)
    end = 9 if split == "assess" else 3
    expected_rep = (1 if fold == "f12" else 2) if split == "train" else (2 if fold == "f12" else 1)
    assert actual["X"].shape[1] == 124
    assert actual["X"].shape[0] == (84 if split == "train" else 12)
    assert np.all(actual["repetitions"] == expected_rep)
    assert np.array_equal(actual["X"][0], _expected_row(cheap, heavy[mode], 0, end))


def test_unrelated_projection_mode_cannot_poison_pca_rows():
    cheap, heavy = _fixture()
    f12 = _rows(cheap, heavy, fold="f12", arm="pca", split="assess")
    f21 = _rows(cheap, heavy, fold="f21", arm="pca", split="assess")
    poison = heavy.copy()
    poison[3] = np.int8(-127)
    assert np.array_equal(f12["X"], _rows(cheap, poison, fold="f12", arm="pca", split="assess")["X"])
    poison = heavy.copy()
    poison[2] = np.int8(126)
    assert np.array_equal(f21["X"], _rows(cheap, poison, fold="f21", arm="pca", split="assess")["X"])


def test_endpoint_assessment_uses_only_last_four_windows_and_first_reference():
    cheap, heavy = _fixture()
    baseline = _rows(cheap, heavy, fold="f12", arm="uniform", split="assess")
    poisoned_cheap, poisoned_heavy = cheap.copy(), heavy.copy()
    poisoned_cheap[:, 1:6] = -999_999
    poisoned_heavy[:, :, 1:6] = np.int8(127)
    actual = _rows(poisoned_cheap, poisoned_heavy, fold="f12", arm="uniform", split="assess")
    assert np.array_equal(actual["X"], baseline["X"])
    assert np.array_equal(actual["ends_us"], baseline["ends_us"])


def test_feature_vectors_are_only_history_and_reference_not_labels_or_receivers():
    cheap, heavy = _fixture()
    rows = _rows(cheap, heavy, fold="f21", arm="incoherent", split="train")
    # This literal expected vector has 4*(13+16) numeric samples and only the
    # four values/four flags; gesture, receiver, trial, and repetition are not features.
    expected = _expected_row(cheap, heavy[0], 0, 3)
    assert rows["X"].shape[1] == 124
    assert np.array_equal(rows["X"][0], expected)
    assert rows["y"][0] == 0 and rows["receivers"][0] == 1
    assert rows["trials"][0] == "g01_d02_r1"


def test_rejects_noncanonical_mode_order_shapes_dtypes_and_roster():
    cheap, heavy = _fixture()
    units = _units(1)
    with pytest.raises(ValueError, match="mode order"):
        quality.build_rows(cheap, heavy, units, MODE_ORDER[::-1], "f12", "pca", "train")
    with pytest.raises(ValueError, match="shapes and dtypes"):
        quality.build_rows(cheap[:, :, :-1], heavy, units, MODE_ORDER, "f12", "cheap", "train")
    with pytest.raises(ValueError, match="shapes and dtypes"):
        quality.build_rows(cheap, heavy.astype(np.int16), units, MODE_ORDER, "f12", "cheap", "train")
    duplicate = [dict(row) for row in units]
    duplicate[-1]["gesture"] = 1
    duplicate[-1]["trial_id"] = "g01_d01"
    with pytest.raises(ValueError, match="complete unique"):
        quality.build_rows(cheap, heavy, duplicate, MODE_ORDER, "f12", "cheap", "train")
    wrong_rep = [dict(row) for row in units]
    wrong_rep[0]["repetition"] = 2
    wrong_rep[0]["trial_id"] = "g01_d02"
    with pytest.raises(ValueError, match="canonical"):
        quality.build_rows(cheap, heavy, wrong_rep, MODE_ORDER, "f12", "cheap", "train")


def _review_fixture(tmp_path, monkeypatch, *, failed_guard=False, weak_second_fold=False, strong_uniform=False):
    monkeypatch.setattr(quality, "BASE", tmp_path)
    monkeypatch.setattr(quality, "sha", lambda p: "frozen")
    for fold, rep in (("f12", 2), ("f21", 1)):
        for arm in quality.ARMS:
            nll = 2.8 if arm == "pca" else 3.0
            if weak_second_fold and fold == "f21" and arm == "pca": nll = 2.98
            if strong_uniform and arm == "uniform": nll = 2.0
            per = {f"g{g:02d}_d{rep:02d}_r{r}": {"NLL_nats": nll + (.1 if r == 1 else -.1), "rows": 1, "label": g - 1}
                   for g in range(1, 7) for r in (1, 2)}
            result = dict(complete=True, config={"sha256": "frozen"}, case=fold + "_" + arm,
                          optimization_gate=True, C_accumulator_parity=True, static_endpoint_parity=True,
                          int8_guard={"passed": not (failed_guard and fold == "f21" and arm == "cheap")},
                          metrics={"ASSESS": {"int8": {"trial_NLL_nats": nll, "macroF1": .5, "per_node_trial": per}}})
            path = tmp_path / "fits" / (fold + "_" + arm) / "result.json"
            path.parent.mkdir(parents=True);path.write_text(json.dumps(result))


def test_review_requires_both_folds_all_controls_and_all_eight_quant_guards(tmp_path, monkeypatch):
    _review_fixture(tmp_path, monkeypatch)
    result = quality.review({})
    assert result["primary_support"]
    pair = result["folds"]["f12"]["contrasts"]["cheap"]["paired_whole_trials"][0]
    assert pair["control_NLL_nats"] == pytest.approx(3.0)
    assert pair["pca_NLL_nats"] == pytest.approx(2.8)
    assert pair["gain_nats"] == pytest.approx(.2)


@pytest.mark.parametrize("failure", ("failed_guard", "weak_second_fold", "strong_uniform"))
def test_review_cannot_substitute_one_fold_or_uniform_success_for_pca(tmp_path, monkeypatch, failure):
    _review_fixture(tmp_path, monkeypatch, **{failure: True})
    result = quality.review({})
    assert not result["primary_support"]
    assert result["decision"] == "CLOSE_THIS_COHERENT_PROJECTION_QUALITY_OPPORTUNITY_NO_RESCUE"

