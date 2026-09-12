import numpy as np
import pytest

from autorole.data.indoor_spatial_rank_replay import replay_rank_belief, replay_residual_belief
from autorole.data.indoor_spatial_temporal_state import replay_temporal_state


def _inputs():
    rng = np.random.default_rng(73)
    values = rng.normal(size=(17, 4))
    actions = np.array([[i % 4, (i + 1) % 4] for i in range(16)])
    qroot = rng.normal(size=(4, 4))
    proot = rng.normal(size=(12, 12))
    return values, actions, [.3, -.1], qroot @ qroot.T + .1 * np.eye(4), proot @ proot.T, np.full(4, .2)


def test_full_rank_matches_existing_dense_ar2_replay():
    args = _inputs()
    dense = replay_temporal_state(*args)
    reduced = replay_rank_belief(*args, rank=12)
    np.testing.assert_allclose(reduced['base'], dense['base'], rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(reduced['final_state'], dense['final_state'], rtol=1e-10, atol=1e-11)
    factor = reduced['final_factor']
    np.testing.assert_allclose(factor @ factor.T, dense['final_covariance'], rtol=1e-10, atol=1e-11)


def test_hidden_values_and_future_values_do_not_enter_recurrence():
    values, actions, *rest = _inputs()
    hidden = values.copy()
    for step, reporters in enumerate(actions):
        hidden[step + 1, np.setdiff1d(np.arange(4), reporters)] = np.nan
    first = replay_rank_belief(values, actions, *rest, rank=3)
    masked = replay_rank_belief(hidden, actions, *rest, rank=3)
    np.testing.assert_array_equal(masked['base'], first['base'])
    future = hidden.copy()
    future[9:] += 1000
    changed = replay_rank_belief(future, actions, *rest, rank=3)
    np.testing.assert_array_equal(changed['base'][:8], first['base'][:8])
    for step, reporters in enumerate(actions):
        np.testing.assert_array_equal(first['base'][step, reporters], values[step + 1, reporters])
    assert first['work']['posterior_factor_scalars'] == 36
    assert first['work']['dense_transition_scalars'] == 144
    assert not first['work']['total_peak_memory_measured']


def test_selected_nan_is_rejected_and_no_report_steps_work():
    values, actions, *rest = _inputs()
    values[1, actions[0, 0]] = np.nan
    with pytest.raises(ValueError):
        replay_rank_belief(values, actions, *rest, rank=3)
    result = replay_rank_belief(values, np.empty((16, 0), dtype=int), *rest, rank=3)
    assert np.isfinite(result['base']).all()
    assert not result['report_mask'].any()


@pytest.mark.parametrize('mode', ['diagonal', 'node_block'])
def test_residual_fullrank_matches_dense_and_hidden_cut(mode):
    values, actions, *rest = _inputs()
    dense = replay_temporal_state(values, actions, *rest)
    full = replay_residual_belief(values, actions, *rest, rank=12, residual_mode=mode)
    np.testing.assert_allclose(full['base'], dense['base'], rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(full['final_covariance'], dense['final_covariance'], rtol=1e-10, atol=1e-11)
    hidden = values.copy()
    for step, reporters in enumerate(actions):
        hidden[step + 1, np.setdiff1d(np.arange(4), reporters)] = np.nan
    original = replay_residual_belief(values, actions, *rest, rank=3, residual_mode=mode)
    masked = replay_residual_belief(hidden, actions, *rest, rank=3, residual_mode=mode)
    np.testing.assert_array_equal(original['base'], masked['base'])
    future = hidden.copy()
    future[9:] += 100
    changed = replay_residual_belief(future, actions, *rest, rank=3, residual_mode=mode)
    np.testing.assert_array_equal(changed['base'][:8], original['base'][:8])
    assert original['work']['posterior_covariance_scalars'] == 144
    assert original['work']['low_memory_implementation'] is False


def test_node_groups_follow_state_layout(monkeypatch):
    import autorole.data.indoor_spatial_residual_belief as module
    original = module.residual_belief_step
    groups_seen = []
    def capture(*args):
        groups_seen.append(args[-1])
        return original(*args)
    monkeypatch.setattr(module, 'residual_belief_step', capture)
    replay_residual_belief(*_inputs(), rank=3, residual_mode='node_block')
    assert groups_seen[0] == [[0, 4, 8], [1, 5, 9], [2, 6, 10], [3, 7, 11]]


def _gaussian_predict_update(mean, covariance, transition, process_covariance, observation_matrix, values, noise):
    """Exact dense selected-observation update used only by this oracle."""
    predicted_mean = transition @ mean
    predicted_covariance = transition @ covariance @ transition.T + process_covariance
    if not len(values):
        return predicted_mean, predicted_covariance
    innovation = observation_matrix @ predicted_covariance @ observation_matrix.T + np.diag(noise)
    gain = np.linalg.solve(innovation, observation_matrix @ predicted_covariance).T
    corrected_mean = predicted_mean + gain @ (values - observation_matrix @ predicted_mean)
    residual = np.eye(mean.size) - gain @ observation_matrix
    corrected_covariance = residual @ predicted_covariance @ residual.T + (gain * noise) @ gain.T
    return corrected_mean, (corrected_covariance + corrected_covariance.T) * 0.5


def _shared_ar2_factor_system():
    """A fixed loading B with factor and local innovations sharing one AR2."""
    B = np.array([[1.0, 0.3], [-0.2, 1.1], [0.7, -0.4]])  # deliberately nonorthogonal
    d = np.array([0.2, 0.5, 0.8])
    # Production state is [level, increment, previous_increment], not AR lags.
    ar2 = np.array([[1.0, 0.65, -0.18], [0.0, 0.65, -0.18], [0.0, 1.0, 0.0]])
    nodes, factors = B.shape
    physical_transition = np.kron(ar2, np.eye(nodes))
    augmented_transition = np.kron(ar2, np.eye(factors + nodes))
    loading = np.block([[B, np.eye(nodes)]])
    T = np.kron(np.eye(3), loading)
    physical_drive = np.vstack((np.eye(nodes), np.eye(nodes), np.zeros((nodes, nodes))))
    latent_size = factors + nodes
    augmented_drive = np.vstack((np.eye(latent_size), np.eye(latent_size), np.zeros((latent_size, latent_size))))
    physical_process = physical_drive @ (B @ B.T + np.diag(d)) @ physical_drive.T
    augmented_process = augmented_drive @ np.diag(np.r_[np.ones(factors), d]) @ augmented_drive.T
    return B, T, physical_transition, augmented_transition, physical_process, augmented_process


def test_fixed_basis_factor_and_persistent_local_state_are_exact_dense_ar2_equivalent():
    _, T, Fphysical, Faugmented, Qphysical, Qaugmented = _shared_ar2_factor_system()
    nodes, factors = 3, 2
    rng = np.random.default_rng(610)
    root = rng.normal(size=(3 * nodes, 3 * nodes))
    P0 = root @ root.T + 0.05 * np.eye(3 * nodes)
    mean0 = rng.normal(size=3 * nodes)
    from autorole.data.indoor_spatial_rank_replay import _prepare_replay
    prepared = _prepare_replay(np.zeros((2, nodes)), [np.array([0])],
                               np.array([0.65, -0.18]), Qphysical[:nodes, :nodes],
                               P0, np.ones(nodes), 3 * nodes)
    np.testing.assert_array_equal(Fphysical, prepared[4])
    np.testing.assert_allclose(Qphysical, prepared[5] @ prepared[5].T, atol=1e-14)
    # No fitted-factor prior is assumed: all arbitrary dense uncertainty is local.
    local_injection = np.kron(np.eye(3), np.block([[np.zeros((factors, nodes))], [np.eye(nodes)]]))
    Paugmented = local_injection @ P0 @ local_injection.T
    mean_augmented = local_injection @ mean0

    np.testing.assert_allclose(T @ Faugmented, Fphysical @ T, atol=1e-14)
    np.testing.assert_allclose(T @ Qaugmented @ T.T, Qphysical, atol=1e-14)
    np.testing.assert_allclose(T @ Paugmented @ T.T, P0, atol=1e-14)

    mean_physical, covariance_physical = mean0, P0
    reports = [
        (np.array([0, 2]), np.array([0.4, -1.2]), np.array([0.15, 0.7])),
        (np.array([1]), np.array([0.9]), np.array([0.35])),
        (np.array([0, 1]), np.array([-0.1, 0.6]), np.array([0.25, 1.1])),
    ]
    for indices, values, noise in reports:
        Hphysical = np.eye(3 * nodes)[indices]
        mean_physical, covariance_physical = _gaussian_predict_update(
            mean_physical, covariance_physical, Fphysical, Qphysical, Hphysical, values, noise)
        mean_augmented, Paugmented = _gaussian_predict_update(
            mean_augmented, Paugmented, Faugmented, Qaugmented, Hphysical @ T, values, noise)
        np.testing.assert_allclose(T @ mean_augmented, mean_physical, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(T @ Paugmented @ T.T, covariance_physical, rtol=1e-12, atol=1e-12)


def test_observed_factor_local_correlation_is_required_for_next_physical_prediction():
    # z = (f, e1, e2), prior I, and y1 = f + e1 + v with Var(v) = 1.
    prior = np.eye(3)
    h = np.array([1.0, 1.0, 0.0])
    posterior = prior - np.outer(h, h) / 3.0
    assert posterior[0, 1] == pytest.approx(-1.0 / 3.0)

    # Separate scalar AR(1) counterexample, not the production level/increment model.
    # x1 = f + e1 and both components propagate by 0.8.
    loading_x1 = np.array([1.0, 1.0, 0.0])
    correct_next_variance = 0.8 ** 2 * (loading_x1 @ posterior @ loading_x1) + 2.0
    forcibly_independent = posterior.copy()
    forcibly_independent[0, 1] = forcibly_independent[1, 0] = 0.0
    erased_next_variance = 0.8 ** 2 * (loading_x1 @ forcibly_independent @ loading_x1) + 2.0
    assert correct_next_variance == pytest.approx(2.4266666666666667)
    assert erased_next_variance == pytest.approx(2.8533333333333335)
    assert erased_next_variance - correct_next_variance == pytest.approx(0.42666666666666675)
