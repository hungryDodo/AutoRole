from __future__ import annotations

import numpy as np
import pytest

from autorole.data.intel_delivery_receipt_belief import (
    application_receipt_absence_probability,
)
from autorole.data.intel_dynamic_receiver_teacher import dynamic_receiver_marginal
from autorole.data.intel_event_model import IntelEventModel, kalman_update
from autorole.data.intel_joint_receiver_posterior import (
    JointGaussianComponent,
    JointReceiptObservation,
    JointReceiverPosterior,
    condition_joint_on_measurement,
    condition_joint_on_receipt_round,
    initial_joint_receiver_posterior,
    joint_dynamic_marginal,
    joint_expected_age,
    joint_posterior_moments,
    joint_posterior_sha256,
    predict_joint_receiver_posterior,
)


def _model() -> IntelEventModel:
    initial = np.asarray(((1.0, 0.55), (0.55, 1.2)), dtype=np.float64)
    process = np.asarray(((0.2, 0.08), (0.08, 0.3)), dtype=np.float64)
    return IntelEventModel(
        "identity", 0.0, 1.0, 0.8, 0.1, initial, process,
        np.asarray((0.1, 0.2)), 0.2, 20, (15, 18),
    )


def _observation(*, arrived: bool, node: int = 0) -> JointReceiptObservation:
    return JointReceiptObservation(node, 3, 1.4, 0.6, 0.5, arrived)


def test_initial_and_predict_preserve_full_covariance_and_read_only_state() -> None:
    model = _model()
    posterior = initial_joint_receiver_posterior(model, 4)
    assert posterior.node_count == 2
    assert len(posterior.components) == 1
    assert np.array_equal(posterior.components[0].latest_generation, (-1.0, -1.0))
    with pytest.raises(ValueError):
        posterior.components[0].mean[0] = 2.0

    predicted = predict_joint_receiver_posterior(posterior, model)
    assert np.allclose(predicted.components[0].mean, model.predict(np.zeros(2)))
    assert np.allclose(
        predicted.components[0].covariance,
        model.predict_covariance(model.initial_covariance),
    )


def test_exact_measurement_matches_full_kalman_update() -> None:
    model = _model()
    prior = initial_joint_receiver_posterior(model, 4)
    result = condition_joint_on_measurement(
        prior, node_index=0, generation_ordinal=3, normalized_value=1.4,
        delivery_probability=1.0, model=model,
    )
    expected_mean, expected_covariance = kalman_update(
        np.zeros(2), model.initial_covariance, np.asarray((0,)),
        np.asarray((1.4,)), model.measurement_variance[:1],
    )
    assert len(result.components) == 1
    assert np.allclose(result.components[0].mean, expected_mean)
    assert np.allclose(result.components[0].covariance, expected_covariance)
    assert np.array_equal(result.components[0].latest_generation, (3.0, -1.0))


def test_single_component_assumed_density_matches_bernoulli_moments() -> None:
    model = _model()
    prior = initial_joint_receiver_posterior(model, 1)
    probability = 0.35
    result = condition_joint_on_measurement(
        prior, node_index=0, generation_ordinal=3, normalized_value=1.4,
        delivery_probability=probability, model=model,
    )
    success_mean, success_covariance = kalman_update(
        np.zeros(2), model.initial_covariance, np.asarray((0,)),
        np.asarray((1.4,)), model.measurement_variance[:1],
    )
    expected_mean = probability * success_mean
    expected_covariance = (
        probability * (success_covariance + np.outer(success_mean - expected_mean,
                                                       success_mean - expected_mean))
        + (1.0 - probability) * (
            model.initial_covariance + np.outer(expected_mean, expected_mean)
        )
    )
    mean, covariance, latest = joint_posterior_moments(result)
    assert len(result.components) == 1
    assert np.allclose(mean, expected_mean)
    assert np.allclose(covariance, expected_covariance)
    assert np.allclose(latest, (probability * 3.0 + (1.0 - probability) * -1.0, -1.0))


def test_bounded_mixture_retains_delivery_modes_and_expected_age() -> None:
    model = _model()
    prior = initial_joint_receiver_posterior(model, 8)
    result = condition_joint_on_measurement(
        prior, node_index=0, generation_ordinal=3, normalized_value=1.4,
        delivery_probability=0.35, model=model,
    )
    assert len(result.components) == 2
    assert sorted(row.mass for row in result.components) == pytest.approx((0.35, 0.65))
    assert joint_expected_age(result, 0, 5) == pytest.approx(4.6)


def test_paid_receipt_arrival_collapses_while_ignored_mode_is_outcome_invariant() -> None:
    model = _model()
    prior = initial_joint_receiver_posterior(model, 8)
    arrived = condition_joint_on_receipt_round(
        prior, (_observation(arrived=True),), mode="paid_receipt_visible", model=model,
    )
    assert len(arrived.components) == 1
    assert arrived.components[0].latest_generation[0] == 3.0

    ignored_left = condition_joint_on_receipt_round(
        prior, (_observation(arrived=False),), mode="paid_receipt_ignored", model=model,
    )
    ignored_right = condition_joint_on_receipt_round(
        prior, (_observation(arrived=True),), mode="paid_receipt_ignored", model=model,
    )
    assert joint_posterior_sha256(ignored_left) == joint_posterior_sha256(ignored_right)


def test_absent_receipt_uses_exact_conditional_forward_probability() -> None:
    model = _model()
    prior = initial_joint_receiver_posterior(model, 8)
    result = condition_joint_on_receipt_round(
        prior, (_observation(arrived=False),), mode="paid_receipt_visible", model=model,
    )
    expected = application_receipt_absence_probability(0.6, 0.5)
    masses = sorted(row.mass for row in result.components)
    assert masses == pytest.approx(sorted((expected, 1.0 - expected)))


def test_component_cap_is_deterministic_and_preserves_joint_moments() -> None:
    model = _model()
    posterior = initial_joint_receiver_posterior(model, 2)
    observations = (
        JointReceiptObservation(1, 2, -0.2, 0.45, 0.7, False),
        JointReceiptObservation(0, 3, 1.4, 0.6, 0.5, False),
    )
    left = condition_joint_on_receipt_round(
        posterior, observations, mode="paid_receipt_visible", model=model,
    )
    right = condition_joint_on_receipt_round(
        posterior, tuple(reversed(observations)), mode="paid_receipt_visible", model=model,
    )
    assert len(left.components) == 2
    assert joint_posterior_sha256(left) == joint_posterior_sha256(right)
    mean, covariance, _ = joint_posterior_moments(left)
    assert np.all(np.isfinite(mean))
    assert np.min(np.linalg.eigvalsh(covariance)) >= -1e-9


def test_joint_marginal_is_component_mass_weighted_and_exact_at_one_component() -> None:
    model = _model()
    current = np.asarray((0.7, -0.4))
    prior = initial_joint_receiver_posterior(model, 8)
    expected = dynamic_receiver_marginal(
        np.zeros(2), model.initial_covariance, current, 1, model, 0.65,
    )
    assert joint_dynamic_marginal(prior, current, 1, model, 0.65) == pytest.approx(expected)

    mixed = condition_joint_on_measurement(
        prior, node_index=0, generation_ordinal=0, normalized_value=1.1,
        delivery_probability=0.4, model=model,
    )
    manual = sum(
        row.mass * dynamic_receiver_marginal(
            row.mean, row.covariance, current, 1, model, 0.65,
        )
        for row in mixed.components
    )
    assert joint_dynamic_marginal(mixed, current, 1, model, 0.65) == pytest.approx(manual)


def test_invalid_duplicate_receipt_and_non_psd_component_fail_closed() -> None:
    model = _model()
    prior = initial_joint_receiver_posterior(model, 4)
    row = _observation(arrived=False)
    with pytest.raises(ValueError, match="duplicate"):
        condition_joint_on_receipt_round(
            prior, (row, row), mode="paid_receipt_visible", model=model,
        )
    with pytest.raises(ValueError, match="invalid"):
        JointGaussianComponent(
            1.0, np.zeros(2), np.asarray(((1.0, 2.0), (2.0, 1.0))),
            np.full(2, -1.0),
        )


def test_external_component_arrays_cannot_mutate_frozen_identity() -> None:
    mean = np.zeros(2)
    covariance = np.eye(2)
    latest = np.full(2, -1.0)
    component = JointGaussianComponent(1.0, mean, covariance, latest)
    posterior = JointReceiverPosterior((component,), 1)
    before = joint_posterior_sha256(posterior)
    mean[0], covariance[0, 0], latest[0] = 99.0, 99.0, 99.0
    assert joint_posterior_sha256(posterior) == before
