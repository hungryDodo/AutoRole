"""Received-only augmented AR2 increment state replay.

Train-only parameter fitting is separate from received-only replay. The replay
reads a value after bootstrap only when that node is selected as a reporter.
"""

from __future__ import annotations

import numpy as np

from autorole.data.indoor_spatial_crossnode_dynamics import LinearFieldModel
from autorole.data.indoor_spatial_gaussian_calibration import kernel
from autorole.data.indoor_spatial_portable_bank import _fit_covariance
from autorole.data.indoor_spatial_received_covariance import (
    _project_psd,
    _variance_only_update,
    conditional_increment_moment,
)
from autorole.data.indoor_spatial_observed_residual import (
    conditional_observed_second_moment,
    observed_ar2_residual,
)
from autorole.data.indoor_spatial_shared_temporal import fit_increment_ar_models


def _require_psd(matrix: np.ndarray, shape: tuple[int, int], name: str) -> np.ndarray:
    value = np.asarray(matrix, dtype=np.float64)
    if value.shape != shape or not np.isfinite(value).all() or not np.allclose(value, value.T, rtol=0.0, atol=1e-12):
        raise ValueError(f"{name} must be a finite symmetric matrix with shape {shape}")
    try:
        minimum = float(np.linalg.eigvalsh(value).min())
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"{name} eigendecomposition failed") from exc
    if minimum < -1e-10:
        raise ValueError(f"{name} must be positive semidefinite")
    return value


def _validate_actions(actions: np.ndarray, steps: int, nodes: int) -> np.ndarray:
    action_array = np.asarray(actions)
    if (action_array.ndim != 2 or action_array.shape[0] != steps
            or np.issubdtype(action_array.dtype, np.bool_) or not np.issubdtype(action_array.dtype, np.integer)):
        raise ValueError("actions must be an integer [time - 1, reporters] array")
    if action_array.size and (np.any(action_array < 0) or np.any(action_array >= nodes)):
        raise ValueError("action node index is out of bounds")
    if any(len(np.unique(row)) != len(row) for row in action_array):
        raise ValueError("each action row must select distinct nodes")
    return action_array.astype(np.intp, copy=False)


def _validate_receive_mask(receive_mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Validate the per-scheduled-reporter delivery indicator without coercion."""
    if not isinstance(receive_mask, np.ndarray):
        raise ValueError("receive_mask must be a bool array with shape actions.shape")
    mask = receive_mask
    if mask.dtype != np.bool_ or mask.shape != shape:
        raise ValueError("receive_mask must be a bool array with shape actions.shape")
    return mask


def _root_diagnostics(coefficients: np.ndarray) -> dict:
    roots = np.linalg.eigvals(np.array([[coefficients[0], coefficients[1]], [1.0, 0.0]], dtype=np.float64))
    radius = np.abs(roots)
    return {"real": roots.real.tolist(), "imag": roots.imag.tolist(), "radius": radius.tolist(),
            "spectral_radius": float(radius.max()), "stable": bool(np.all(radius < 1.0))}


def initial_temporal_covariance(level_covariance, increment_covariance, coefficients):
    """Independent level / stationary-increment bootstrap prior, not true history.

    Supply the same reference increment covariance for process-Q attribution
    arms so their initial uncertainty is identical. The two-dimensional unit
    driving-noise Lyapunov solution is shared across all nodes.
    """
    level = np.asarray(level_covariance, dtype=float)
    if level.ndim != 2 or level.shape[0] < 1:
        raise ValueError('invalid level covariance')
    nodes = level.shape[0]
    level = _require_psd(level, (nodes, nodes), 'level_covariance')
    q = _require_psd(increment_covariance, (nodes, nodes), 'increment_covariance')
    coefficients = np.asarray(coefficients, dtype=float)
    if coefficients.shape != (2,) or not np.isfinite(coefficients).all():
        raise ValueError('invalid bootstrap coefficients')
    if not _root_diagnostics(coefficients)['stable']:
        raise ValueError('stationary increment bootstrap requires stable coefficients')
    a = np.array([[coefficients[0], coefficients[1]], [1., 0.]])
    unit = np.linalg.solve(np.eye(4) - np.kron(a, a), np.array([1., 0., 0., 0.])).reshape(2, 2)
    unit = (unit + unit.T) * .5
    covariance = np.zeros((3 * nodes, 3 * nodes))
    covariance[:nodes, :nodes] = level
    covariance[nodes:, nodes:] = np.kron(unit, q)
    return _require_psd(covariance, covariance.shape, 'augmented_bootstrap_covariance')


def fit_temporal_parameters(
    train_normalized: np.ndarray,
    positions: np.ndarray,
    common_rw_model: LinearFieldModel,
    nuggets: tuple[float, ...] | list[float],
) -> dict:
    """Fit the shared AR2 state parameters from the outer-train view only.

    The ``ar2_same_q`` arm deliberately retains the supplied random-walk Q
    byte-for-byte in value.  The ``ar2_refit_q`` arm estimates only the AR2
    innovation covariance using the fixed common/independent kernel family.
    Both arms use the same bootstrap prior based on the original RW Q, so a
    difference between arms is process-Q attribution rather than an initial
    uncertainty change.
    """
    train = np.asarray(train_normalized, dtype=np.float64)
    coordinates = np.asarray(positions, dtype=np.float64)
    if (train.ndim != 2 or train.shape[0] < 12 or train.shape[1] < 2
            or not np.isfinite(train).all()):
        raise ValueError("train_normalized must be a finite [time, node] array with at least 12 rows and 2 nodes")
    if coordinates.shape != (train.shape[1], 2) or not np.isfinite(coordinates).all():
        raise ValueError("positions must be finite [node, 2] coordinates")
    if (not isinstance(common_rw_model, LinearFieldModel) or common_rw_model.node_count != train.shape[1]
            or not common_rw_model.fixed_random_walk
            or not np.array_equal(common_rw_model.transition, np.eye(train.shape[1]))):
        raise ValueError("common_rw_model must match the train node count")
    try:
        nugget_values = tuple(float(value) for value in nuggets)
    except (TypeError, ValueError) as exc:
        raise ValueError("nuggets must be a finite iterable") from exc
    if (not nugget_values or not np.isfinite(nugget_values).all()
            or any(value <= 0.0 or value > 1.0 for value in nugget_values)):
        raise ValueError("nuggets must be finite values in (0, 1]")

    shared = fit_increment_ar_models(train)["shared_ar2"]
    coefficients = np.asarray(shared["coefficients"], dtype=np.float64)
    rank = int(shared["rank"])
    roots = shared["root_diagnostics"]
    audit = {
        "fit_input": "outer_train_normalized_only",
        "outer_train_caller_boundary": True,
        "zero_x_d_prior": True,
        "shared_ar2_rank": rank,
        "coefficient_roots": roots,
        "clipping_or_refit": False,
    }
    if rank != 2:
        return {"accepted": False, "reason": "shared_ar2_rank_deficient", "coefficients": coefficients.tolist(),
                "coefficient_roots": roots, "rank": rank, "residual_second_moment": None,
                "process_covariances": None, "initial_covariance": None, "measurement_variance": None,
                "fit": None, "audit": audit}
    if not roots["stable"]:
        return {"accepted": False, "reason": "shared_ar2_unstable", "coefficients": coefficients.tolist(),
                "coefficient_roots": roots, "rank": rank, "residual_second_moment": None,
                "process_covariances": None, "initial_covariance": None, "measurement_variance": None,
                "fit": None, "audit": audit}

    increments = np.diff(train, axis=0)
    residual = increments[2:] - coefficients[0] * increments[1:-1] - coefficients[1] * increments[:-2]
    residual_moment = residual.T @ residual / len(residual)
    independent = [{"length": 1.0, "common": 0.0, "nugget": 1.0}]
    common = independent + [
        {"length": 1.0, "common": 1.0, "nugget": nugget}
        for nugget in nugget_values if nugget < 1.0
    ]
    common_q_fit = _fit_covariance(residual_moment, coordinates, common)
    refit_q = common_q_fit["amplitude"] * kernel(coordinates, **common_q_fit["parameters"])
    same_q = common_rw_model.process_covariance.copy()
    initial = initial_temporal_covariance(
        common_rw_model.initial_covariance, common_rw_model.process_covariance, coefficients,
    )
    audit.update({
        "residual_support": "d[2:] - a1*d[1:-1] - a2*d[:-2]",
        "residual_rows": int(len(residual)),
        "residual_second_moment_recentered": False,
        "common_candidate_family": common,
        "common_candidate_count": len(common),
        "same_q_is_original_common_rw_q": True,
        "initial_covariance_reference": "common_rw_P0_and_common_rw_Q_for_both_Q_arms",
    })
    return {
        "accepted": True,
        "reason": None,
        "coefficients": coefficients.tolist(),
        "coefficient_roots": roots,
        "rank": rank,
        "residual_second_moment": residual_moment.tolist(),
        "process_covariances": {"ar2_same_q": same_q.tolist(), "ar2_refit_q": refit_q.tolist()},
        "initial_covariance": initial.tolist(),
        "measurement_variance": common_rw_model.measurement_variance.tolist(),
        "fit": {"common_q_fit": common_q_fit},
        "matrices": {"same_q": same_q.tolist(), "refit_q": refit_q.tolist(),
                     "p0": common_rw_model.initial_covariance.tolist(),
                     "r": common_rw_model.measurement_variance.tolist()},
        "audit": audit,
    }


def _replay_temporal_state_fixed(
    values: np.ndarray,
    actions: np.ndarray,
    coefficients: np.ndarray,
    process_covariance: np.ndarray,
    initial_covariance: np.ndarray,
    measurement_variance: np.ndarray,
    receive_mask: np.ndarray | None = None,
) -> dict:
    """Replay an augmented linear-Gaussian filter conditioned on received reports.

    State order is ``[x, d, previous_d]``.  ``base`` is the posterior level
    reconstruction with selected entries overwritten by their exact reports; it
    never feeds the recurrence.
    """
    source = np.asarray(values, dtype=np.float64)
    if source.ndim != 2 or source.shape[0] < 2 or source.shape[1] < 1:
        raise ValueError("values must be a [time, node] array with at least two rows")
    steps, nodes = source.shape[0] - 1, source.shape[1]
    if not np.isfinite(source[0]).all():
        raise ValueError("bootstrap values must be finite")
    selected = _validate_actions(actions, steps, nodes)
    received = None if receive_mask is None else _validate_receive_mask(receive_mask, selected.shape)
    coefficients = np.asarray(coefficients, dtype=np.float64)
    if coefficients.shape != (2,) or not np.isfinite(coefficients).all():
        raise ValueError("coefficients must be two finite values")
    process = _require_psd(process_covariance, (nodes, nodes), "process_covariance")
    covariance = _require_psd(initial_covariance, (3 * nodes, 3 * nodes), "initial_covariance").copy()
    measurement = np.asarray(measurement_variance, dtype=np.float64)
    if measurement.shape != (nodes,) or not np.isfinite(measurement).all() or np.any(measurement <= 0.0):
        raise ValueError("measurement_variance must be finite and strictly positive per node")

    identity = np.eye(nodes)
    zeros = np.zeros((nodes, nodes))
    a1, a2 = coefficients
    transition = np.block([[identity, a1 * identity, a2 * identity],
                           [zeros, a1 * identity, a2 * identity],
                           [zeros, identity, zeros]])
    driving = np.vstack((identity, identity, np.zeros((nodes, nodes))))
    driving_covariance = driving @ process @ driving.T
    state = np.concatenate((source[0], np.zeros(nodes), np.zeros(nodes)))
    base = np.zeros((steps, nodes), dtype=np.float64)
    report_mask = np.zeros((steps, nodes), dtype=bool)
    innovations = np.zeros((steps, nodes), dtype=np.float64)
    state_identity = np.eye(3 * nodes)
    solve_count = 0

    for step, scheduled_reporters in enumerate(selected):
        reporters = scheduled_reporters if received is None else scheduled_reporters[received[step]]
        with np.errstate(over="raise", invalid="raise"):
            try:
                predicted_state = transition @ state
                predicted_covariance = transition @ covariance @ transition.T + driving_covariance
            except FloatingPointError as exc:
                raise ValueError("state prediction overflowed") from exc
        predicted_covariance = (predicted_covariance + predicted_covariance.T) * 0.5
        if not np.isfinite(predicted_state).all() or not np.isfinite(predicted_covariance).all():
            raise ValueError("state prediction was non-finite")
        if len(reporters):
            observation = source[step + 1, reporters]
            if not np.isfinite(observation).all():
                raise ValueError("selected reporter value must be finite")
            innovation = observation - predicted_state[reporters]
            cross_covariance = predicted_covariance[:, reporters]
            innovation_covariance = predicted_covariance[np.ix_(reporters, reporters)] + np.diag(measurement[reporters])
            try:
                gain = np.linalg.solve(innovation_covariance, cross_covariance.T).T
            except np.linalg.LinAlgError as exc:
                raise ValueError("selected innovation covariance solve failed") from exc
            if not np.isfinite(gain).all():
                raise ValueError("selected innovation gain was non-finite")
            state = predicted_state + gain @ innovation
            observation_matrix = np.zeros((len(reporters), 3 * nodes))
            observation_matrix[np.arange(len(reporters)), reporters] = 1.0
            residual_map = state_identity - gain @ observation_matrix
            covariance = residual_map @ predicted_covariance @ residual_map.T + gain @ np.diag(measurement[reporters]) @ gain.T
            report_mask[step, reporters] = True
            innovations[step, reporters] = innovation
            solve_count += 1
        else:
            state, covariance = predicted_state, predicted_covariance
        covariance = (covariance + covariance.T) * 0.5
        if not np.isfinite(state).all() or not np.isfinite(covariance).all():
            raise ValueError("state update was non-finite")
        try:
            if float(np.linalg.eigvalsh(covariance).min()) < -1e-8:
                raise ValueError("state update covariance was not positive semidefinite")
        except np.linalg.LinAlgError as exc:
            raise ValueError("state update covariance eigendecomposition failed") from exc
        base[step] = state[:nodes]
        if len(reporters):
            base[step, reporters] = observation

    work = {"steps": int(steps), "state_dimension": int(3 * nodes), "reporters_per_step": int(selected.shape[1]),
            "state_transition_vector_multiplications": int(steps),
            "covariance_transition_sandwich_multiplications": int(steps),
            "selected_innovation_solves": int(solve_count),
            "joseph_covariance_sandwiches": int(solve_count),
            "posterior_covariance_psd_eigendecompositions": int(steps), "mcu_cost_claim": False}
    if received is not None:
        received_per_step = received.sum(axis=1, dtype=np.intp)
        work.update({"scheduled_reporters": int(selected.size),
                     "scheduled_reporters_per_step": int(selected.shape[1]),
                     "received_reporters": int(received_per_step.sum()),
                     "received_reporters_per_step": received_per_step.tolist()})
    return {
        "base": base, "report_mask": report_mask, "preassim_innovations": innovations,
        "final_state": state, "final_covariance": covariance,
        "transition": transition, "driving_matrix": driving, "driving_covariance": driving_covariance,
        "coefficient_roots": _root_diagnostics(coefficients),
        "work": work,
        "claims": {"received_only": True, "hidden_values_used_after_bootstrap": False,
                   "parameter_fitting": False, "deployment_algorithm": False, "evidence_claim": False},
    }


def _replay_temporal_state_observed_residual(
    values: np.ndarray,
    actions: np.ndarray,
    coefficients: np.ndarray,
    process_covariance: np.ndarray,
    initial_covariance: np.ndarray,
    measurement_variance: np.ndarray,
    rate: float,
    retain_q_history: bool,
    mode: str = "observed_residual",
) -> dict:
    """Replay with a bounded next-step Q blend from four received levels.

    A node contributes only after the bootstrap and three later reports at
    consecutive levels have actually been received.  The matched-clock full
    control substitutes the existing innovation moment at those same nodes.
    """
    source = np.asarray(values, dtype=np.float64)
    if source.ndim != 2 or source.shape[0] < 2 or source.shape[1] < 1:
        raise ValueError("values must be a [time, node] array with at least two rows")
    steps, nodes = source.shape[0] - 1, source.shape[1]
    if not np.isfinite(source[0]).all():
        raise ValueError("bootstrap values must be finite")
    selected = _validate_actions(actions, steps, nodes)
    ar = np.asarray(coefficients, dtype=np.float64)
    if ar.shape != (2,) or not np.isfinite(ar).all():
        raise ValueError("coefficients must be two finite values")
    initial_process = _require_psd(process_covariance, (nodes, nodes), "process_covariance")
    process = initial_process.copy()
    covariance = _require_psd(initial_covariance, (3 * nodes, 3 * nodes), "initial_covariance").copy()
    measurement = np.asarray(measurement_variance, dtype=np.float64)
    if measurement.shape != (nodes,) or not np.isfinite(measurement).all() or np.any(measurement <= 0.0):
        raise ValueError("measurement_variance must be finite and strictly positive per node")

    identity, zeros = np.eye(nodes), np.zeros((nodes, nodes))
    a1, a2 = ar
    transition = np.block([[identity, a1 * identity, a2 * identity],
                           [zeros, a1 * identity, a2 * identity],
                           [zeros, identity, zeros]])
    driving = np.vstack((identity, identity, np.zeros((nodes, nodes))))
    driving_covariance = driving @ process @ driving.T
    state = np.concatenate((source[0], np.zeros(nodes), np.zeros(nodes)))
    base = np.zeros((steps, nodes), dtype=np.float64)
    report_mask = np.zeros((steps, nodes), dtype=bool)
    received_mask = np.zeros((steps + 1, nodes), dtype=bool)
    received_mask[0] = True
    innovations = np.zeros((steps, nodes), dtype=np.float64)
    state_identity = np.eye(3 * nodes)
    q_history = np.empty((steps, nodes, nodes), dtype=np.float64) if retain_q_history else None
    solve_count = support_nodes = support_steps = moment_solves = update_count = projection_count = 0

    for step, reporters in enumerate(selected):
        with np.errstate(over="raise", invalid="raise"):
            try:
                process_free_covariance = transition @ covariance @ transition.T
                predicted_state = transition @ state
                predicted_covariance = process_free_covariance + driving_covariance
            except FloatingPointError as exc:
                raise ValueError("state prediction overflowed") from exc
        predicted_covariance = (predicted_covariance + predicted_covariance.T) * 0.5
        process_free_covariance = (process_free_covariance + process_free_covariance.T) * 0.5
        if not np.isfinite(predicted_state).all() or not np.isfinite(predicted_covariance).all():
            raise ValueError("state prediction was non-finite")
        if len(reporters):
            observation = source[step + 1, reporters]
            if not np.isfinite(observation).all():
                raise ValueError("selected reporter value must be finite")
            innovation = observation - predicted_state[reporters]
            cross_covariance = predicted_covariance[:, reporters]
            innovation_covariance = predicted_covariance[np.ix_(reporters, reporters)] + np.diag(measurement[reporters])
            try:
                gain = np.linalg.solve(innovation_covariance, cross_covariance.T).T
            except np.linalg.LinAlgError as exc:
                raise ValueError("selected innovation covariance solve failed") from exc
            if not np.isfinite(gain).all():
                raise ValueError("selected innovation gain was non-finite")
            state = predicted_state + gain @ innovation
            observation_matrix = np.zeros((len(reporters), 3 * nodes))
            observation_matrix[np.arange(len(reporters)), reporters] = 1.0
            residual_map = state_identity - gain @ observation_matrix
            covariance = residual_map @ predicted_covariance @ residual_map.T + gain @ np.diag(measurement[reporters]) @ gain.T
            report_mask[step, reporters] = True
            received_mask[step + 1, reporters] = True
            innovations[step, reporters] = innovation
            solve_count += 1
        else:
            state, covariance = predicted_state, predicted_covariance
        covariance = (covariance + covariance.T) * 0.5
        if not np.isfinite(state).all() or not np.isfinite(covariance).all():
            raise ValueError("state update was non-finite")
        try:
            if float(np.linalg.eigvalsh(covariance).min()) < -1e-8:
                raise ValueError("state update covariance was not positive semidefinite")
        except np.linalg.LinAlgError as exc:
            raise ValueError("state update covariance eigendecomposition failed") from exc
        base[step] = state[:nodes]
        if len(reporters):
            base[step, reporters] = observation

        supported, residual = observed_ar2_residual(source, received_mask, ar, step + 1)
        support_nodes += len(supported)
        support_steps += int(bool(len(supported)))
        if len(supported) and rate:
            if mode == "observed_residual":
                moment = conditional_observed_second_moment(process, supported, residual)
            else:
                moment = conditional_increment_moment(process_free_covariance[:nodes, :nodes], process,
                                                       measurement, supported, innovations[step, supported])
            process = _project_psd((1.0 - rate) * process + rate * moment)
            driving_covariance = driving @ process @ driving.T
            moment_solves += 1
            update_count += 1
            projection_count += 1
        else:
            process = process.copy()
        if q_history is not None:
            q_history[step] = process

    result = {
        "base": base, "report_mask": report_mask, "preassim_innovations": innovations,
        "final_state": state, "final_covariance": covariance,
        "final_process_covariance": process,
        "transition": transition, "driving_matrix": driving, "driving_covariance": driving_covariance,
        "coefficient_roots": _root_diagnostics(ar),
        "adaptation": {"mode": mode, "gamma": rate, "postreceipt_q_updates": True,
                       "conditional_moment": ("four_consecutive_received_level_ar2_residual"
                                              if mode == "observed_residual"
                                              else "received_selected_innovation_matched_to_observed_support"),
                       "statistic_scope": ("observed_only_not_latent_process_noise"
                                           if mode == "observed_residual"
                                           else "innovation_moment_control_not_observed_residual")},
        "work": {"steps": int(steps), "state_dimension": int(3 * nodes), "reporters_per_step": int(selected.shape[1]),
                 "state_transition_vector_multiplications": int(steps),
                 "covariance_transition_sandwich_multiplications": int(steps),
                 "selected_innovation_solves": int(solve_count),
                 "joseph_covariance_sandwiches": int(solve_count),
                 "posterior_covariance_psd_eigendecompositions": int(steps),
                 "driving_covariance_sandwich_multiplications": int(update_count + 1),
                 "observed_residual_support_nodes": int(support_nodes),
                 "observed_residual_support_steps": int(support_steps),
                 "observed_residual_conditional_moment_evaluations": int(moment_solves),
                 "observed_residual_q_updates": int(update_count),
                 "observed_residual_psd_projections": int(projection_count), "mcu_cost_claim": False},
        "claims": {"received_only": True, "hidden_values_used_after_bootstrap": False,
                   "parameter_fitting": True, "deployment_algorithm": False, "evidence_claim": False},
    }
    if q_history is not None:
        result["q_history"] = q_history
    return result


def replay_temporal_state(
    values: np.ndarray,
    actions: np.ndarray,
    coefficients: np.ndarray,
    process_covariance: np.ndarray,
    initial_covariance: np.ndarray,
    measurement_variance: np.ndarray,
    *,
    adaptation: str = "fixed",
    gamma: float = 1.0 / 288,
    retain_q_history: bool = False,
    receive_mask: np.ndarray | None = None,
) -> dict:
    """Replay the received-only AR2 filter, optionally adapting its next-step Q.

    ``adaptation='full'`` blends the conditional innovation covariance moment
    into Q. ``'variance_only'`` instead preserves the original Q correlation
    form by a diagonal congruence.  Adaptation is deliberately post-receipt:
    the Q fitted at a step is used only by the following prediction.
    """
    if adaptation not in ("fixed", "variance_only", "full", "observed_residual", "support_gated_full"):
        raise ValueError("adaptation must be fixed, variance_only, full, observed_residual, or support_gated_full")
    if receive_mask is not None and adaptation != "fixed":
        raise ValueError("receive_mask is supported only with fixed adaptation")
    if not isinstance(retain_q_history, bool):
        raise ValueError("retain_q_history must be bool")
    # This call is intentionally an exact compatibility path, including its
    # return topology and numerical operation order.
    if adaptation == "fixed":
        return _replay_temporal_state_fixed(values, actions, coefficients, process_covariance,
                                            initial_covariance, measurement_variance, receive_mask)
    if not np.isscalar(gamma) or not np.isfinite(gamma) or not 0.0 <= float(gamma) <= 1.0:
        raise ValueError("gamma must be finite and in [0, 1]")
    rate = float(gamma)
    if adaptation in ("observed_residual", "support_gated_full"):
        return _replay_temporal_state_observed_residual(
            values, actions, coefficients, process_covariance, initial_covariance,
            measurement_variance, rate, retain_q_history, adaptation,
        )

    source = np.asarray(values, dtype=np.float64)
    if source.ndim != 2 or source.shape[0] < 2 or source.shape[1] < 1:
        raise ValueError("values must be a [time, node] array with at least two rows")
    steps, nodes = source.shape[0] - 1, source.shape[1]
    if not np.isfinite(source[0]).all():
        raise ValueError("bootstrap values must be finite")
    selected = _validate_actions(actions, steps, nodes)
    coefficients = np.asarray(coefficients, dtype=np.float64)
    if coefficients.shape != (2,) or not np.isfinite(coefficients).all():
        raise ValueError("coefficients must be two finite values")
    initial_process = _require_psd(process_covariance, (nodes, nodes), "process_covariance")
    process = initial_process.copy()
    covariance = _require_psd(initial_covariance, (3 * nodes, 3 * nodes), "initial_covariance").copy()
    measurement = np.asarray(measurement_variance, dtype=np.float64)
    if measurement.shape != (nodes,) or not np.isfinite(measurement).all() or np.any(measurement <= 0.0):
        raise ValueError("measurement_variance must be finite and strictly positive per node")

    identity, zeros = np.eye(nodes), np.zeros((nodes, nodes))
    a1, a2 = coefficients
    transition = np.block([[identity, a1 * identity, a2 * identity],
                           [zeros, a1 * identity, a2 * identity],
                           [zeros, identity, zeros]])
    driving = np.vstack((identity, identity, np.zeros((nodes, nodes))))
    state = np.concatenate((source[0], np.zeros(nodes), np.zeros(nodes)))
    base = np.zeros((steps, nodes), dtype=np.float64)
    report_mask = np.zeros((steps, nodes), dtype=bool)
    innovations = np.zeros((steps, nodes), dtype=np.float64)
    state_identity = np.eye(3 * nodes)
    q_history = np.empty((steps, nodes, nodes), dtype=np.float64) if retain_q_history else None
    solve_count = adaptation_solve_count = projection_count = 0

    for step, reporters in enumerate(selected):
        # Retain the process-free prediction for the conditional w moment.
        # At the level block H G = I, so helper's P + Q is exactly the
        # selected innovation covariance for this augmented AR2 transition.
        with np.errstate(over="raise", invalid="raise"):
            try:
                process_free_covariance = transition @ covariance @ transition.T
                predicted_state = transition @ state
                predicted_covariance = process_free_covariance + driving @ process @ driving.T
            except FloatingPointError as exc:
                raise ValueError("state prediction overflowed") from exc
        process_free_covariance = (process_free_covariance + process_free_covariance.T) * 0.5
        predicted_covariance = (predicted_covariance + predicted_covariance.T) * 0.5
        if not np.isfinite(predicted_state).all() or not np.isfinite(predicted_covariance).all():
            raise ValueError("state prediction was non-finite")
        if len(reporters):
            observation = source[step + 1, reporters]
            if not np.isfinite(observation).all():
                raise ValueError("selected reporter value must be finite")
            innovation = observation - predicted_state[reporters]
            cross_covariance = predicted_covariance[:, reporters]
            innovation_covariance = predicted_covariance[np.ix_(reporters, reporters)] + np.diag(measurement[reporters])
            try:
                gain = np.linalg.solve(innovation_covariance, cross_covariance.T).T
            except np.linalg.LinAlgError as exc:
                raise ValueError("selected innovation covariance solve failed") from exc
            if not np.isfinite(gain).all():
                raise ValueError("selected innovation gain was non-finite")
            # This moment is formed from the old Q and pre-assimilation
            # covariance; Q itself is not changed until below.
            moment = conditional_increment_moment(process_free_covariance[:nodes, :nodes], process,
                                                   measurement, reporters, innovation)
            adaptation_solve_count += 2 if len(reporters) else 0
            state = predicted_state + gain @ innovation
            observation_matrix = np.zeros((len(reporters), 3 * nodes))
            observation_matrix[np.arange(len(reporters)), reporters] = 1.0
            residual_map = state_identity - gain @ observation_matrix
            covariance = residual_map @ predicted_covariance @ residual_map.T + gain @ np.diag(measurement[reporters]) @ gain.T
            report_mask[step, reporters] = True
            innovations[step, reporters] = innovation
            solve_count += 1
        else:
            state, covariance = predicted_state, predicted_covariance
            moment = None
        covariance = (covariance + covariance.T) * 0.5
        if not np.isfinite(state).all() or not np.isfinite(covariance).all():
            raise ValueError("state update was non-finite")
        try:
            if float(np.linalg.eigvalsh(covariance).min()) < -1e-8:
                raise ValueError("state update covariance was not positive semidefinite")
        except np.linalg.LinAlgError as exc:
            raise ValueError("state update covariance eigendecomposition failed") from exc
        base[step] = state[:nodes]
        if len(reporters):
            base[step, reporters] = observation

        old = process
        if moment is None or rate == 0.0:
            process = old.copy()
        elif adaptation == "full":
            process = _project_psd((1.0 - rate) * old + rate * moment)
            projection_count += 1
        else:
            process = _variance_only_update(initial_process, old, moment, rate)
        if q_history is not None:
            q_history[step] = process

    result = {
        "base": base, "report_mask": report_mask, "preassim_innovations": innovations,
        "final_state": state, "final_covariance": covariance,
        "final_process_covariance": process,
        "transition": transition, "driving_matrix": driving, "driving_covariance": driving @ process @ driving.T,
        "coefficient_roots": _root_diagnostics(coefficients),
        "adaptation": {"mode": adaptation, "gamma": rate, "postreceipt_q_updates": True,
                       "conditional_moment": "received_selected_innovation"},
        "work": {"steps": int(steps), "state_dimension": int(3 * nodes), "reporters_per_step": int(selected.shape[1]),
                 "state_transition_vector_multiplications": int(steps),
                 "covariance_transition_sandwich_multiplications": int(steps),
                 "selected_innovation_solves": int(solve_count),
                 "joseph_covariance_sandwiches": int(solve_count),
                 "posterior_covariance_psd_eigendecompositions": int(steps),
                 "adaptation_conditional_moment_solves": int(adaptation_solve_count),
                 "adaptation_prior_process_psd_checks": int(adaptation_solve_count),
                 "driving_covariance_sandwich_multiplications": int(steps + 1),
                 "adaptation_psd_projections": int(projection_count), "mcu_cost_claim": False},
        "claims": {"received_only": True, "hidden_values_used_after_bootstrap": False,
                   "parameter_fitting": True, "deployment_algorithm": False, "evidence_claim": False},
    }
    if q_history is not None:
        result["q_history"] = q_history
    return result


__all__ = ("fit_temporal_parameters", "replay_temporal_state", "initial_temporal_covariance")
