import math

import numpy as np
import pytest

from autorole.data.dsads_window import features, parse_member, select_members


def _names():
    return [f"data/a{a:02d}/p{s}/s{sl:02d}.txt" for s in range(1, 6)
            for a in range(1, 20) for sl in (1, 11, 21, 31, 41, 51)]


def _raw(selected="1"):
    rows = []
    for _ in range(125):
        row = ["poison"] * 45
        for index in tuple(range(9)) + tuple(range(27, 45)):
            row[index] = selected
        rows.append(",".join(row))
    return ("\ufeff" + "\n".join(rows)).encode()


def test_selects_exact_cohort_and_never_returns_reserved_member_before_opening():
    members = _names() + ["data/a01/p6/s01.txt"]
    selected = select_members(members)
    assert len(selected) == 570
    assert [(r["subject"], r["activity"], r["slice"]) for r in selected[:2]] == [(1, 1, 1), (1, 1, 11)]
    assert {r["subject"] for r in selected} == set(range(1, 6))
    assert all("/p6/" not in r["path"] for r in selected)  # simulated caller opens only this list


def test_rootless_member_paths_are_selected_without_rewriting_open_path():
    selected = select_members([name.removeprefix("data/") for name in _names()])
    assert selected[0]["path"] == "a01/p1/s01.txt"


@pytest.mark.parametrize("names", [_names()[:-1], _names() + ["a01/p1/s01.txt"],
                                    _names() + ["../data/a01/p1/s01.txt"], _names() + ["data\\a01/p1/s01.txt"]])
def test_member_selection_rejects_missing_duplicate_and_unsafe_paths(names):
    with pytest.raises(ValueError):
        select_members(names)


def test_parser_decodes_selected_columns_only_and_rejects_bad_selected_rows():
    parsed = parse_member(_raw())
    assert parsed.shape == (125, 3, 9) and parsed.dtype == np.float64
    assert np.all(parsed == 1.)
    with pytest.raises(ValueError): parse_member(_raw("nan"))
    with pytest.raises(ValueError): parse_member(_raw().rsplit(b"\n", 1)[0])
    with pytest.raises(ValueError): parse_member(b"header," * 45)


def _literal_power(x):
    d = x - x[0]
    centered = d - d.mean(axis=0)
    tapered = centered * (.5 - .5 * np.cos(2 * np.pi * np.arange(125) / 124))[:, None]
    return np.array([[abs(sum(tapered[n, axis] * complex(math.cos(-2 * math.pi * k * n / 128),
                math.sin(-2 * math.pi * k * n / 128)) for n in range(125))) ** 2
                for axis in range(9)] for k in range(1, 65)])


def test_features_constant_stability_axis_order_and_independent_dft():
    constant = np.full((125, 9), 125.3, dtype=np.float64)
    out = features(constant)
    assert out["cheap"].shape == (36,) and out["full"].shape == (72,)
    assert np.array_equal(out["full"].reshape(9, 8)[:, 4:], np.zeros((9, 4)))
    assert np.all(out["cheap"].reshape(9, 4)[:, 1] == 0.)
    n = np.arange(125, dtype=np.float64)
    signal = np.column_stack([np.sin(2 * np.pi * 3 * n / 128 + axis) for axis in range(9)]).astype(np.float64)
    before = signal.copy(); result = features(signal)
    np.testing.assert_array_equal(signal, before)
    literal = _literal_power(signal)
    np.testing.assert_allclose(result["aux"]["powers"], literal, rtol=1e-10, atol=1e-10)
    literal_bands = np.array([literal[:5].sum(0), literal[5:15].sum(0),
                              literal[15:30].sum(0), literal[30:64].sum(0)]).T
    np.testing.assert_allclose(result["full"].reshape(9, 8)[:, 4:],
                               literal_bands / literal.sum(0)[:, None], rtol=1e-10, atol=1e-10)
    assert result["costs"]["common"]["reference_total"] == 7875
    assert result["costs"]["extra"]["rfft_128_transforms"] == 9


def test_feature_guards_reject_wrong_shape_dtype_and_nonfinite():
    with pytest.raises(ValueError): features(np.ones((124, 9), dtype=np.float64))
    with pytest.raises(ValueError): features(np.ones((125, 9), dtype=np.float32))
    bad = np.ones((125, 9), dtype=np.float64); bad[0, 0] = np.inf
    with pytest.raises(ValueError): features(bad)


def test_cheap_profile_avoids_fft_and_has_no_heavy_work(monkeypatch):
    values = np.ones((125, 9), dtype=np.float64)
    monkeypatch.setattr(np.fft, "rfft", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError))
    out = features(values, profile="cheap")
    assert out["full"] is None and out["aux"]["powers"] is None
    assert out["costs"]["extra"]["rfft_128_transforms"] == 0
    assert out["costs"]["extra"]["rfft_API_invocations"] == 0


def test_feature_computation_fails_closed_on_finite_input_overflow():
    values = np.where(np.arange(125)[:, None] % 2, -1e308, 1e308) * np.ones((1, 9))
    with pytest.raises(ValueError): features(values)
