from __future__ import annotations

import numpy as np

from autorole.data.beijing_pm25_state_space import ForecastModel


def _model() -> ForecastModel:
    weights = np.eye(12) * 0.72 + (np.ones((12, 12)) - np.eye(12)) * 0.018
    return ForecastModel(
        mean=np.ones(12) * 30.0,
        scale=np.ones(12) * 10.0,
        weights=weights,
        bias=np.zeros(12),
        diagonal_weights=np.ones(12) * 0.76,
        diagonal_bias=np.zeros(12),
        leverage=np.sum(weights**2, axis=1),
        process_covariance=np.eye(12) * 0.08 + 0.01,
        measurement_variance=np.ones(12) * 0.01,
        local_residual_variance=np.ones(12) * 0.12,
        fit_pairs=500,
    )
