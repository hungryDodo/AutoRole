"""Small production-path checks; no EPA files or annual replay are opened."""
from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_event_profile import LabelData
from autorole.data import epa_aqs_pm25_tplus2_task_loss_factorial_decoder as decoder


def fixture(nodes=5):
    rng = np.random.default_rng(812)
    severity = rng.uniform(0, 1.4, (96, nodes))
    valid = rng.random(severity.shape) > 0.1
    event = ((severity >= 1) & valid).sum(axis=1) >= 2
    arrays = (severity, valid, np.ones(96, bool), event, event.astype(int) * 2)
    for array in arrays:
        array.setflags(write=False)
    label = LabelData(*arrays)
    months = np.repeat(np.arange(1, 9), 12)
    weekdays, hours = np.arange(96) % 7, np.arange(96) % 24
    pairs = tuple(combinations(range(2, nodes), 2))
    return label, months, weekdays, hours, pairs


@pytest.mark.parametrize("nodes", (4, 5, 7, 11))
def test_templates_equal_explicit_previous_current_pair_distribution(nodes):
    sentinels = (0, 1)
    pairs = tuple(combinations(range(2, nodes), 2))
    templates = decoder.lease_templates(nodes, sentinels, pairs)
    expected = {}
    for index, current in enumerate(pairs):
        for previous in pairs:
            legal = np.zeros(nodes, bool)
            legal[list(sentinels + tuple(set(current) & set(previous)))] = True
            key = (1, index, legal.tobytes())
            expected[key] = expected.get(key, 0) + 0.5 / len(pairs) ** 2
        legal = np.zeros(nodes, bool)
        legal[list(sentinels + current)] = True
        expected[(2, index, legal.tobytes())] = 0.5 / len(pairs)
    actual = {
        (int(pos), int(pair), legal.tobytes()): float(weight)
        for pos, pair, legal, weight in zip(
            templates["position"], templates["pair_index"],
            templates["legal"], templates["weight"],
        )
    }
    assert actual == pytest.approx(expected)
    assert len(actual) <= 5 * len(pairs)


def test_duplicate_pair_roster_rejected():
    with pytest.raises(ValueError, match="roster"):
        decoder.lease_templates(5, (0, 1), ((2, 3), (2, 3), (3, 4)))


def test_runtime_legality_is_consecutive_attempts_and_current_label_validity():
    label, months, weekdays, hours, _ = fixture()
    valid = np.ones_like(label.node_valid)
    valid[0:2, 2] = False
    valid[3, 3] = False
    valid.setflags(write=False)
    label = replace(label, node_valid=valid)
    attempts = np.zeros_like(valid)
    attempts[:, :2] = True
    attempts[1:4, 2:4] = True
    x = decoder.attempted_features(label, attempts, months, weekdays, hours)
    assert x[1, 2] == 0  # new responder, even when a raw value exists
    assert x[2, 2] == label.severity[2, 2]  # no extra t-1/t-2 validity test
    assert x[3, 3] == x[3, 5 + 3] == 0
    assert x[3, 10 + 3] == 1  # unavailable acquisition still costs an attempt
    poisoned = label.severity.copy()
    legal = np.zeros_like(attempts)
    legal[1:] = attempts[1:] & attempts[:-1] & valid[1:]
    poisoned[~legal] = 999
    poisoned.setflags(write=False)
    np.testing.assert_array_equal(x, decoder.attempted_features(
        replace(label, severity=poisoned), attempts, months, weekdays, hours,
    ))


def test_streamed_statistics_equal_explicit_weighted_normal_equations():
    label, months, weekdays, hours, pairs = fixture()
    templates = decoder.lease_templates(5, (0, 1), pairs)
    rows = np.arange(2, 96)
    x, y, weights, row_months = decoder._template_block(
        label, rows, months, weekdays, hours, templates,
    )
    folds = ((1, 2), (3, 4), (5, 6), (7, 8))
    stats = decoder._fold_stats(label, rows, months, weekdays, hours, templates, folds)
    for alpha in decoder.ALPHAS:
        actual = decoder._fit_stats(decoder._combine_stats(stats), alpha)
        expected = decoder.weighted_ridge(
            np.column_stack((np.ones(len(x)), x)), y, weights, alpha,
        )
        for key in actual:
            np.testing.assert_allclose(actual[key], expected[key], atol=1e-10)
    np.testing.assert_array_equal(row_months, np.repeat(months[rows], len(templates["weight"])))
    np.testing.assert_array_equal(y, np.repeat(label.field_event[rows], len(templates["weight"])))


def test_nested_fit_matches_explicit_small_reference_and_excludes_poisoned_fold(monkeypatch):
    label, months, weekdays, hours, pairs = fixture()
    folds = ((1, 2), (3, 4), (5, 6), (7, 8))
    rows = np.arange(2, 96)
    # Exercise multiple blocks without making a large fixture.
    original = decoder._template_block
    seen = []
    def bounded(*args, **kwargs):
        seen.append(len(args[1]))
        return original(*args, **kwargs)
    monkeypatch.setattr(decoder, "_template_block", bounded)
    base = decoder.fit_nested_decoder(label, (0, 1), pairs, months, weekdays, hours, rows, folds)
    assert max(seen) <= decoder.BLOCK_HOURS
    x, y, w, m = original(label, rows, months, weekdays, hours, decoder.lease_templates(5, (0, 1), pairs))
    x = np.column_stack((np.ones(len(x)), x))
    held = folds[1]
    losses = {}
    for alpha in decoder.ALPHAS:
        numerator = denominator = 0.0
        for inner in (fold for fold in folds if fold != held):
            train = ~np.isin(m, held + inner)
            test = np.isin(m, inner)
            fit = decoder.weighted_ridge(x[train], y[train], w[train], alpha)
            p = decoder.predict(fit, x[test, 1:])
            numerator += float(w[test] @ ((p - y[test]) ** 2))
            denominator += float(w[test].sum())
        losses[alpha] = numerator / denominator
    outer = base["outer_models"][1]
    assert outer["alpha"] == min(losses, key=lambda a: (losses[a], a))
    assert outer["alpha_validation_brier"] == pytest.approx({str(a): v for a, v in losses.items()})
    values = label.severity.copy()
    truth = label.field_event.copy()
    values[np.isin(months, held)] += 1000
    truth[np.isin(months, held)] ^= True
    values.setflags(write=False)
    truth.setflags(write=False)
    changed = decoder.fit_nested_decoder(replace(label, severity=values, field_event=truth),
        (0, 1), pairs, months, weekdays, hours, rows, folds)
    altered = changed["outer_models"][1]
    assert altered["alpha"] == outer["alpha"]
    assert altered["fingerprint"] == outer["fingerprint"]
    assert altered["alpha_validation_brier"] == outer["alpha_validation_brier"]
    targets = decoder.nested_loss_targets(base, label, np.arange(94), (0, 1), pairs,
        pairs[0], months, weekdays, hours)
    np.testing.assert_array_equal(targets[:, 0], 0)
    assert np.isfinite(targets).all()


@pytest.mark.parametrize("seed", range(5))
def test_threshold_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    p = rng.integers(0, 11, 100) / 10
    y = rng.random(100) > 0.5
    w = rng.integers(1, 6, 100).astype(float)
    expected = []
    for threshold in np.unique(np.r_[0, p, 1]):
        emitted = p >= threshold
        tp, fp, fn = w[emitted & y].sum(), w[emitted & ~y].sum(), w[~emitted & y].sum()
        expected.append((2 * tp / max(2 * tp + fp + fn, 1), threshold))
    actual = decoder.select_event_threshold(p, y, w)
    assert (actual["weighted_event_F1"], actual["threshold"]) == max(expected)


def test_empty_threshold_rows_fail_clearly():
    with pytest.raises(ValueError, match="threshold"):
        decoder.select_event_threshold(np.array([]), np.array([], bool), np.array([]))


def test_eleven_node_decoder_keeps_each_design_block_bounded(monkeypatch):
    label, months, weekdays, hours, pairs = fixture(nodes=11)
    original = decoder._template_block
    blocks = []
    def checked(*args, **kwargs):
        x, y, w, m = original(*args, **kwargs)
        assert len(args[1]) <= 48
        assert x.shape[0] <= 48 * 5 * 36
        assert x.shape[1] == 76
        assert x.nbytes <= 48 * 5 * 36 * 76 * 8
        blocks.append(x.shape)
        return x, y, w, m
    monkeypatch.setattr(decoder, "_template_block", checked)
    fit = decoder.fit_nested_decoder(label, (0, 1), pairs, months, weekdays, hours,
        np.arange(2, 96), ((1, 2), (3, 4), (5, 6), (7, 8)))
    assert blocks and fit["alpha"] in decoder.ALPHAS
    assert len(fit["outer_models"]) == 4
