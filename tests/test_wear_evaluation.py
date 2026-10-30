import numpy as np
import pytest

from autorole.models.wear_evaluation import (
    classifier_metrics,
    coverage_fusion,
    equal_fusion,
    quantization_comparisons,
    stable_softmax,
)


CLASSES = 19


def _one_hot(labels):
    probabilities = np.zeros((len(labels), CLASSES), dtype=np.float64)
    probabilities[np.arange(len(labels)), labels] = 1.0
    return probabilities


def _probabilities(rows=1, nodes=4):
    return np.full((rows, nodes, CLASSES), 1.0 / CLASSES, dtype=np.float64)


def _coverage(rows=1, nodes=4):
    return np.zeros((rows, nodes, 18), dtype=np.int8)


def test_stable_softmax_perfect_uniform_and_extreme_logits_are_finite():
    logits = np.full((2, CLASSES), -1000.0)
    logits[0, 3] = 1000.0
    probabilities = stable_softmax(logits)

    assert probabilities.dtype == np.float64
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=0, atol=1e-15)
    assert probabilities[0, 3] == pytest.approx(1.0)
    np.testing.assert_allclose(stable_softmax(np.zeros((1, CLASSES))), 1.0 / CLASSES)


@pytest.mark.parametrize("bad", [np.zeros((19,)), np.zeros((1, 18)), np.array([[np.nan] * 19])])
def test_stable_softmax_requires_finite_two_dimensional_fixed19_logits(bad):
    with pytest.raises(ValueError):
        stable_softmax(bad)


def test_coverage_fusion_uses_only_feature15_and_preserves_all_rows():
    probabilities = _probabilities(rows=2)
    probabilities[0, 0] = _one_hot([1])[0]
    probabilities[0, 1] = _one_hot([2])[0]
    probabilities[0, 2] = _one_hot([3])[0]
    probabilities[0, 3] = _one_hot([4])[0]
    coverage = _coverage(rows=2)
    coverage[0, :, 0] = [127, 0, 0, 0]  # Must not be used as a fusion weight.
    coverage[0, :, 15] = [1, 2, 3, 4]

    fused = coverage_fusion(probabilities, coverage)

    assert fused.shape == (2, CLASSES)
    assert fused[0, 1] == pytest.approx(0.1)
    assert fused[0, 2] == pytest.approx(0.2)
    assert fused[0, 3] == pytest.approx(0.3)
    assert fused[0, 4] == pytest.approx(0.4)
    np.testing.assert_allclose(fused[1], 1.0 / CLASSES)  # Empty history stays eligible.


def test_coverage_fusion_supports_mode_axis_single_valid_node_and_allzero_uniform_fallback():
    probabilities = np.broadcast_to(_probabilities(), (1, 2, 4, CLASSES)).copy()
    probabilities[0, 0, 2] = _one_hot([7])[0]
    probabilities[0, 1, 3] = _one_hot([8])[0]
    coverage = np.zeros((1, 2, 4, 18), dtype=np.int8)
    coverage[0, 0, 2, 15] = 127
    coverage[0, 1, 3, 15] = 1

    fused = coverage_fusion(probabilities, coverage)

    assert fused.shape == (1, 2, CLASSES)
    np.testing.assert_allclose(fused[0, 0], _one_hot([7])[0])
    np.testing.assert_allclose(fused[0, 1], _one_hot([8])[0])
    np.testing.assert_allclose(
        coverage_fusion(_probabilities(), _coverage()), 1.0 / CLASSES
    )


def test_coverage_fusion_ignores_noncoverage_features_but_rejects_bad_feature15():
    probabilities = _probabilities()
    probabilities[0, 0] = _one_hot([2])[0]
    coverage = np.zeros((1, 4, 18), dtype=np.int16)
    coverage[0, 0, 0] = -1
    coverage[0, 1, 14] = 500
    coverage[0, 0, 15] = 127

    np.testing.assert_allclose(coverage_fusion(probabilities, coverage), _one_hot([2]))
    coverage[0, 0, 15] = -1
    with pytest.raises(ValueError):
        coverage_fusion(probabilities, coverage)


@pytest.mark.parametrize("probabilities", [
    np.full((1, 4, CLASSES), -1.0 / CLASSES),
    np.full((1, 4, CLASSES), 1.0 / (CLASSES - 1)),
    np.full((1, 4, CLASSES), np.nan),
])
def test_fusions_reject_nonprobabilities(probabilities):
    with pytest.raises(ValueError):
        equal_fusion(probabilities)
    with pytest.raises(ValueError):
        coverage_fusion(probabilities, _coverage())


def test_equal_fusion_is_unweighted_mean_of_all_four_nodes():
    probabilities = _probabilities()
    probabilities[0] = _one_hot([0, 1, 2, 3])

    fused = equal_fusion(probabilities)

    np.testing.assert_allclose(fused[0, :4], 0.25)
    np.testing.assert_allclose(fused[0, 4:], 0.0)


def test_classifier_metrics_closed_form_perfect_uniform_nll_floor_and_first_tie():
    labels = np.array([0, 1], dtype=np.int64)
    perfect = _one_hot(labels)
    metrics = classifier_metrics(perfect, labels)

    assert metrics["macro_f1"] == pytest.approx(2.0 / CLASSES)
    assert metrics["nll_nats"] == pytest.approx(0.0)
    assert metrics["mean_brier_sum"] == pytest.approx(0.0)
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["class_counts"] == [1, 1] + [0] * 17
    assert metrics["confusion"][0][0] == 1
    assert metrics["confusion"][1][1] == 1

    uniform = classifier_metrics(np.full((2, CLASSES), 1.0 / CLASSES), labels)
    assert uniform["accuracy"] == pytest.approx(0.5)  # Both rows tie to class zero.
    assert uniform["nll_nats"] == pytest.approx(np.log(CLASSES))
    assert uniform["mean_brier_sum"] == pytest.approx(18.0 / 19.0)

    floor = classifier_metrics(np.vstack([_one_hot([1]), _one_hot([1])]), labels)
    assert floor["nll_nats"] == pytest.approx(-np.log(1e-12) / 2.0)


def test_classifier_metrics_has_fixed19_denominator_when_classes_are_missing():
    metrics = classifier_metrics(_one_hot([5, 5, 5]), np.array([5, 5, 5]))

    assert metrics["macro_f1"] == pytest.approx(1.0 / CLASSES)
    assert len(metrics["class_counts"]) == CLASSES
    assert np.asarray(metrics["confusion"]).shape == (CLASSES, CLASSES)


@pytest.mark.parametrize("probabilities", [
    np.full((1, CLASSES), -1.0 / CLASSES),
    np.full((1, CLASSES), 1.0 / (CLASSES - 1)),
    np.full((1, CLASSES), np.nan),
])
def test_classifier_metrics_requires_finite_nonnegative_row_normalized_probabilities(probabilities):
    with pytest.raises(ValueError):
        classifier_metrics(probabilities, np.array([0]))


def test_quantization_comparisons_has_exactly_12_rows_and_no_branch_selection():
    labels = np.array([0, 1], dtype=np.int64)
    perfect = np.broadcast_to(_one_hot(labels)[:, None, :], (2, 4, CLASSES)).copy()
    quantized = perfect.copy()
    quantized[0, 0] = _one_hot([1])[0]
    coverage = _coverage(rows=2)
    coverage[:, :, 15] = [127, 1, 0, 0]
    modes = np.stack([perfect, perfect], axis=1)
    q_modes = np.stack([quantized, quantized], axis=1)
    coverages = np.stack([coverage[:, :, 15], coverage[:, :, 15]], axis=1)

    rows = quantization_comparisons(modes, q_modes, coverages, labels)

    assert len(rows) == 12
    assert {(row["mode"], row["predictor"]) for row in rows} == {
        (mode, predictor) for mode in ("FULL", "CHEAP")
        for predictor in ("local0", "local1", "local2", "local3", "coverage_weighted", "equal")
    }
    local0 = next(row for row in rows if row["mode"] == "FULL" and row["predictor"] == "local0")
    assert local0["macro_f1_loss"] > 0.01
    assert local0["nll_increase_nats"] > 0.05
    assert not local0["quantization_gate"]["passed"]
    assert all(isinstance(row["quantization_gate"]["passed"], bool) for row in rows)


def test_quantization_comparisons_uses_identical_coverage_weights_for_branches():
    labels = np.array([0], dtype=np.int64)
    floating = _probabilities()
    quantized = _probabilities()
    floating[0, 0] = _one_hot([0])[0]
    floating[0, 1] = _one_hot([1])[0]
    quantized[:] = floating
    coverage = _coverage()
    coverage[0, :, 15] = [127, 1, 0, 0]

    rows = quantization_comparisons(
        np.stack([floating, floating], axis=1),
        np.stack([quantized, quantized], axis=1),
        np.stack([coverage[:, :, 15], coverage[:, :, 15]], axis=1), labels,
    )

    weighted = next(row for row in rows if row["mode"] == "FULL" and row["predictor"] == "coverage_weighted")
    assert weighted["float"]["accuracy"] == pytest.approx(1.0)
    assert weighted["int8"]["accuracy"] == pytest.approx(1.0)
    assert weighted["macro_f1_loss"] == pytest.approx(0.0)
    assert weighted["nll_increase_nats"] == pytest.approx(0.0)
