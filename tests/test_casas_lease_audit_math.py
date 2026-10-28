import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "scripts" / "data"))
from casas_lease_audit_math import anchor, forecast, nll, state_support


def soft_model():
    return {"basis": "linear", "theta": np.zeros((807, 11)), "mean": np.zeros(806),
            "std": np.ones(806), "n_classes": 11}


def utility_model():
    theta = np.zeros(807); theta[0] = -.5; theta[1] = 1.
    return {"theta": theta, "mean": np.zeros(806), "std": np.ones(806)}


def test_nll_uses_full_vocabulary_when_classes_are_missing():
    values = nll(soft_model(), np.zeros((2, 806)), np.array([0, 10], dtype=np.int16))
    np.testing.assert_allclose(values, [np.log(11), np.log(11)])


def test_nll_rejects_signed_labels():
    with pytest.raises(ValueError):
        nll(soft_model(), np.zeros((1, 806)), np.array([-1], dtype=np.int16))


def test_forecast_includes_empty_leases_and_cyclic_ties():
    output = forecast({"theta": np.zeros(807), "mean": np.zeros(806), "std": np.ones(806)},
                      np.zeros((3, 806)), np.array([0., 2., -1.]),
                      np.array([0., 4., 1.]), np.array([0., 2., 2.]), np.array([0, 2, 1], np.int16))
    assert output["arrays"]["modes"].tolist() == [0, 0, 0]
    assert output["arrays"]["target_modes"].tolist() == [0, 1, 0]
    assert output["stats"]["empty_leases"] == 1
    assert output["stats"]["selected_loss_sum"] == 5
    assert output["stats"]["regret_sum"] == 2
    assert output["stats"]["regret_nats_per_onset"] == pytest.approx(2 / 3)


def test_forecast_regret_is_closed_form_and_target_is_guarded():
    X = np.zeros((2, 806)); model = {"theta": np.r_[1., np.zeros(806)], "mean": np.zeros(806), "std": np.ones(806)}
    result = forecast(model, X, np.array([2., -3.]), np.array([5., 1.]), np.array([3., 4.]), np.array([1, 1]))
    np.testing.assert_allclose(result["arrays"]["regret"], [0., 3.])
    with pytest.raises(ValueError): forecast(model, X, np.ones(2), np.ones(2), np.ones(2), np.ones(2, np.int8))
    with pytest.raises(ValueError): forecast(model, X, np.zeros(2), np.ones(2), np.ones(2), np.zeros(2, np.int8))


def test_anchor_keeps_private_context_and_checks_saved_modes():
    cyclic = np.zeros((2, 806)); own = cyclic.copy(); own[0, 0] = 1
    result = anchor(utility_model(), cyclic, own, np.array([1, 0], np.uint8))
    assert result["arrays"]["disagree"].tolist() == [True, False]
    assert result["stats"]["staticfrac"] == .5
    with pytest.raises(ValueError): anchor(utility_model(), cyclic, own, np.array([0, 0], np.uint8))


def test_state_support_reports_exactness_and_l1_without_rejecting_difference():
    cyclic = np.zeros((2, 806)); static = cyclic.copy(); train_cyclic = cyclic.copy(); train_static = static.copy()
    train_cyclic[1, 5] = 2; static[0, 3] = 3
    result = state_support(cyclic, static, train_cyclic, train_static)
    assert result["arrays"]["cyclic_exactmatches"].tolist() == [True, False]
    np.testing.assert_allclose(result["arrays"]["static_L1norms"], [3, 0])
