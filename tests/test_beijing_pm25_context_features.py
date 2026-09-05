from __future__ import annotations

from dataclasses import replace

import numpy as np

from autorole.data.beijing_pm25_context_features import (
    FEATURE_GROUPS, FEATURE_GROUP_INDICES, fit_context_feature_models,
)
from autorole.data.beijing_pm25_hybrid_sampling import freeze_hybrid_actions
from autorole.data.beijing_pm25_task_value_trigger import FEATURE_NAMES, fit_wake_value_model

from test_beijing_pm25_hybrid_sampling import _graph, _model, _trace, _trigger


def _fitted():
    trace = _trace()
    trigger = _trigger(trace)
    source = freeze_hybrid_actions(
        trace, trigger, _graph(), trace.timestamps[45], trace.timestamps[90],
        policy="local_burst1", threshold_scale=0.2,
    )
    return trace, trigger, source, fit_context_feature_models(
        trace, trigger, _model(), source,
    )


def test_feature_groups_are_nested_or_parallel_and_full_reproduces_parent_model() -> None:
    trace, trigger, source, fits = _fitted()
    assert tuple(fits) == FEATURE_GROUPS
    assert set(FEATURE_GROUP_INDICES["portable_local_state"]) < set(
        FEATURE_GROUP_INDICES["portable_plus_calendar"]
    )
    assert set(FEATURE_GROUP_INDICES["portable_local_state"]) < set(
        FEATURE_GROUP_INDICES["portable_plus_station"]
    )
    assert fits["full_context"].model == fit_wake_value_model(
        trace, trigger, _model(), source, mode="contextual_report",
    )
    for group, fit in fits.items():
        assert fit.included_features == tuple(
            FEATURE_NAMES[index] for index in FEATURE_GROUP_INDICES[group]
        )


def test_excluded_features_have_exactly_zero_weight_and_group_identity() -> None:
    _, _, _, fits = _fitted()
    hashes = set()
    for group in FEATURE_GROUPS[:-1]:
        fit = fits[group]
        hashes.add(fit.model.sha256)
        included = set(FEATURE_GROUP_INDICES[group])
        assert all(
            fit.model.coefficients[index + 1] == 0.0
            for index in range(len(FEATURE_NAMES)) if index not in included
        )
    assert len(hashes) == len(FEATURE_GROUPS) - 1


def test_all_group_fits_are_fit_interval_only() -> None:
    trace, trigger, source, fits = _fitted()
    values = trace.values.copy()
    values[100:, :] = 1.0e9
    values.setflags(write=False)
    changed = fit_context_feature_models(
        replace(trace, values=values), trigger, _model(), source,
    )
    assert changed == fits


def test_context_feature_models_are_deterministic_and_finite() -> None:
    trace, trigger, source, fits = _fitted()
    repeated = fit_context_feature_models(trace, trigger, _model(), source)
    assert repeated == fits
    assert all(np.isfinite(fit.model.coefficients).all() for fit in fits.values())
