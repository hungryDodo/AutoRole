"""Source-free, leave-one-row geometry diagnostics for a node second moment.

This is deliberately an algebraic audit: each target's row and column are
excluded from every fitted covariance.  It is not an unseen-node evaluation.
"""
from __future__ import annotations

from itertools import combinations, product

import numpy as np

from autorole.data.indoor_spatial_gaussian_calibration import kernel
from autorole.data.indoor_spatial_portable_bank import _fit_covariance


_COMMON_CANDIDATES = ([{"length": 1.0, "common": 0.0, "nugget": 1.0}]
                      + [{"length": 1.0, "common": 1.0, "nugget": nugget}
                         for nugget in (0.05, 0.2, 0.5)])


def _validate(moment, positions, reports):
    q, p = np.asarray(moment, dtype=float), np.asarray(positions, dtype=float)
    if (q.ndim != 2 or q.shape[0] != q.shape[1] or len(q) < 8
            or p.shape != (len(q), 2) or not np.isfinite(q).all()
            or not np.isfinite(p).all() or int(reports) != reports
            or reports < 1 or reports >= len(q)):
        raise ValueError("invalid moment, positions, or reporter count")
    if not np.allclose(q, q.T, atol=1e-10, rtol=1e-10):
        raise ValueError("moment must be symmetric")
    scale = max(float(np.max(np.abs(q))), 1.0)
    if float(np.linalg.eigvalsh(q).min()) < -1e-9 * scale:
        raise ValueError("moment must be positive semidefinite")
    if np.any(np.diag(q) <= 0):
        raise ValueError("moment diagonal must be positive")
    distance = np.linalg.norm(p[:, None] - p[None, :], axis=-1)
    if np.any(distance[np.triu_indices(len(p), 1)] <= 1e-9):
        raise ValueError("positions must be distinct")
    return (q + q.T) / 2.0, p, int(reports)


def _matern_candidates(training_positions):
    distance = np.linalg.norm(training_positions[:, None] - training_positions[None, :], axis=-1)
    median = float(np.median(distance[np.triu_indices(len(training_positions), 1)]))
    if median <= 1e-9:
        raise ValueError("degenerate training geometry")
    spatial = [{"length": median * ratio, "common": common, "nugget": nugget}
               for ratio, common, nugget in product((0.5, 1.0, 2.0), (0.0, 0.5, 0.9),
                                                     (0.05, 0.2, 0.5))]
    return _COMMON_CANDIDATES + spatial, median


def _quadratic_design(points, mean, std):
    xy = (points - mean) / std
    x, y = xy[:, 0], xy[:, 1]
    return np.column_stack((np.ones(len(points)), x, y, x * x, x * y, y * y))


def _fit_quadratic_covariance(training_moment, training_positions, all_positions):
    mean = training_positions.mean(axis=0)
    std = training_positions.std(axis=0)
    if np.any(std <= 1e-12):
        raise ValueError("training coordinates must vary on both axes")
    phi = _quadratic_design(training_positions, mean, std)
    pinv = np.linalg.pinv(phi)
    hat = phi @ pinv
    rank = int(np.linalg.matrix_rank(phi))
    residual_df = len(phi) - rank
    sigma = max(float(np.trace((np.eye(len(phi)) - hat) @ training_moment) / residual_df), 1e-8) if residual_df else 1e-8
    raw = pinv @ (training_moment - sigma * np.eye(len(phi))) @ pinv.T
    raw = (raw + raw.T) / 2.0
    values, vectors = np.linalg.eigh(raw)
    clipped = np.maximum(values, 0.0)
    beta = (vectors * clipped) @ vectors.T
    all_phi = _quadratic_design(all_positions, mean, std)
    covariance = all_phi @ beta @ all_phi.T + sigma * np.eye(len(all_phi))
    return covariance, {"coordinate_mean": mean.tolist(), "coordinate_std": std.tolist(),
                        "rank": rank, "sigma": sigma, "coefficient_matrix": beta.tolist(),
                        "negative_eigenvalues_clipped": int(np.count_nonzero(values < 0.0)),
                        "negative_eigenvalue_sum": float(np.minimum(values, 0.0).sum())}


def _fit_model_for_target(moment, positions, target, family):
    """Fit one model without ever reading ``moment[target, :]`` or ``[:, target]``."""
    others = np.delete(np.arange(len(moment)), target)
    train_q, train_p = moment[np.ix_(others, others)], positions[others]
    if family == "common":
        fit = _fit_covariance(train_q, train_p, _COMMON_CANDIDATES)
        covariance = fit["amplitude"] * kernel(positions, **fit["parameters"])
        return covariance, {**fit, "family": family}
    if family == "matern":
        candidates, median = _matern_candidates(train_p)
        fit = _fit_covariance(train_q, train_p, candidates)
        covariance = fit["amplitude"] * kernel(positions, **fit["parameters"])
        return covariance, {**fit, "family": family, "training_median_distance": median}
    if family == "quadratic":
        covariance, details = _fit_quadratic_covariance(train_q, train_p, positions)
        return covariance, {**details, "family": family}
    raise ValueError("unknown covariance family")


def linear_second_moment_risk(moment, model, target, reporters):
    """Exact squared-loss expectation for a linear predictor, using only Q."""
    reporters = np.asarray(reporters, dtype=int)
    reporter_model = model[np.ix_(reporters, reporters)]
    try:
        weights = np.linalg.solve(reporter_model, model[target, reporters])
    except np.linalg.LinAlgError:
        # The audit accepts PSD moments, so an oracle reporter block can be
        # singular.  This is the minimum-norm solution of the same equations.
        weights = np.linalg.pinv(reporter_model) @ model[target, reporters]
    q_to = moment[target, reporters]
    return float(moment[target, target] - 2.0 * weights @ q_to
                 + weights @ moment[np.ix_(reporters, reporters)] @ weights), weights


def _summarize_arm(moment, models, reports):
    rows, means = [], []
    for target, model in enumerate(models):
        target_rows = []
        for reporters in combinations((node for node in range(len(moment)) if node != target), reports):
            risk, _ = linear_second_moment_risk(moment, model, target, reporters)
            target_rows.append({"reporters": list(reporters), "risk": risk})
        means.append(float(np.mean([row["risk"] for row in target_rows])))
        rows.append({"target": target, "triplet_risks": target_rows, "mean_risk": means[-1]})
    return {"per_target": rows, "per_target_mean_risk": means,
            "pooled_mean_risk": float(np.mean(means))}


def run_geometry_moment_audit(moment, positions, reports=3, wrong_coordinate_seed=2026090801):
    """Run leave-target-out covariance fits and all fixed-size reporter subsets.

    The returned diagnostic reuses a shared-roster second moment and explicitly
    does not open native outcomes or constitute unseen-node validation.
    """
    q, p, reports = _validate(moment, positions, reports)
    n = len(q)
    permutation = np.random.default_rng(wrong_coordinate_seed).permutation(n)
    models, details = {}, {}
    for label, fit_positions, families in (("", p, ("common", "matern", "quadratic")),
                                            ("_wrong_coordinates", p[permutation], ("matern", "quadratic"))):
        for family in families:
            name = family + label
            fitted = [_fit_model_for_target(q, fit_positions, target, family) for target in range(n)]
            models[name] = [row[0] for row in fitted]
            details[name] = [{"target": target, **row[1]} for target, row in enumerate(fitted)]
    models["full_moment_oracle"] = [q] * n
    models["no_mixing"] = [np.diag(np.diag(q))] * n
    arms = {name: _summarize_arm(q, model, reports) for name, model in models.items()}
    for name, rows in details.items():
        arms[name]["covariance_fits"] = rows
    return {"status": "SOURCE_FREE_GEOMETRY_MOMENT_AUDIT_COMPLETE", "reports": reports,
            "node_count": n, "wrong_coordinate_seed": int(wrong_coordinate_seed),
            "wrong_coordinate_permutation": permutation.tolist(), "arms": arms,
            "held_source_opened": False, "native_outcomes_opened": False,
            "validation_boundary": "reused training moment with held spatial row/column exclusion; not end-to-end unseen-node validation because shared AR2 coefficients were fitted on all roster nodes"}


__all__ = ("run_geometry_moment_audit", "linear_second_moment_risk", "_fit_model_for_target",
           "_fit_quadratic_covariance")
