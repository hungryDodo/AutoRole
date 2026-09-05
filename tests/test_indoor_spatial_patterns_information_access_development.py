from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from autorole.data.indoor_spatial_patterns_information_access_development import (
    DEFAULT_CONFIG,
    load_information_access_config,
    run_information_access_development,
)
from autorole.data.indoor_spatial_patterns_information_access_evaluation import select_access


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/data/run_indoor_spatial_information_access_development.py"


def _script_module():
    spec = importlib.util.spec_from_file_location("information_access_runner", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _comparison(gain: float, positive: int = 10) -> dict[str, object]:
    return {
        "post_gain": gain,
        "pre_gain": 0.2,
        "absolute_post_RMSE_improvement": 0.2,
        "positive_day_blocks": positive,
        "day_blocks": 10,
    }


def _primary() -> dict[str, object]:
    phases = {}
    for phase in ("selection", "consumed_replication"):
        phases[phase] = {
            "rows": {
                "full": {
                    "formulas": {
                        "gain_norm": {"post_mse": 2.0},
                        "uniform": {"post_mse": 1.0},
                        "sqrt_gain": {"post_mse": 1.5},
                        "standardized": {"post_mse": 3.0},
                    },
                    "access": {"bucketed_hash_w4": {"minimum_sensing_node_bins": 10}},
                    "scheduled": {"exact_covariance": {"minimum_sensing_node_bins": 10}},
                }
            },
            "comparisons": {
                "full": {
                    "access": {
                        "bucketed_hash_w2": _comparison(0.14),
                        "bucketed_hash_w4": _comparison(0.20),
                        "bucketed_hash_w8": _comparison(0.22),
                    }
                }
            },
        }
    return {
        **phases,
        "selected_references_on_Sample00": {"full": "exact_covariance"},
    }


def test_config_freezes_consumed_cells_selection_and_held_boundary() -> None:
    config = load_information_access_config()
    assert config["source"]["held_opened"] is False
    assert config["factorial"]["access_selection_candidates"] == [
        "bucketed_hash_w2", "bucketed_hash_w4", "bucketed_hash_w8"
    ]
    assert config["factorial"]["expected_selected_formula"] == "uniform"
    assert config["factorial"]["expected_selected_access"] == "bucketed_hash_w4"
    assert [row["role"] for row in config["task"]["cells"]] == [
        "primary", "horizon_negative_control", "channel_negative_control"
    ]


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("source", "held_opened", True),
        ("factorial", "expected_selected_formula", "gain_norm"),
        ("factorial", "access_selection_candidates", ["bucketed_hash_w8"]),
        ("decision", "minimum_post_update_gain", 0.01),
        ("claim_boundary", "does_not_support", []),
    ],
)
def test_config_mutations_fail_closed(
    tmp_path: Path, section: str, key: str, value: object
) -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    raw[section][key] = value
    target = tmp_path / "changed.yaml"
    target.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from canonical"):
        load_information_access_config(target)


def test_select_access_uses_both_phases_and_smallest_passing_width() -> None:
    primary = _primary()
    assert select_access(
        primary,
        ("bucketed_hash_w2", "bucketed_hash_w4", "bucketed_hash_w8"),
        minimum_gain=0.15,
        minimum_day_fraction=0.8,
    ) == "bucketed_hash_w4"
    primary["consumed_replication"]["comparisons"]["full"]["access"][
        "bucketed_hash_w4"
    ] = _comparison(0.20, positive=7)
    assert select_access(
        primary,
        ("bucketed_hash_w2", "bucketed_hash_w4", "bucketed_hash_w8"),
        minimum_gain=0.15,
        minimum_day_fraction=0.8,
    ) == "bucketed_hash_w8"


def test_all_positive_qualifiers_remain_task_only_not_failure(monkeypatch) -> None:
    primary = _primary()
    campaign = SimpleNamespace(
        temperature_c=np.ones((4, 13)), humidity_percent=np.ones((4, 13))
    )
    import autorole.data.indoor_spatial_patterns_information_access_development as module

    monkeypatch.setattr(module, "load_development_campaign", lambda *_args, **_kwargs: campaign)
    monkeypatch.setattr(module, "_cell", lambda *_args, **_kwargs: copy.deepcopy(primary))
    result = run_information_access_development()
    assert result["selected_priority_formula"] == "uniform"
    assert result["selected_access"] == "bucketed_hash_w4"
    assert all(value is True for key, value in result["checks"].items() if key != "system_admission_evaluated")
    assert result["checks"]["system_admission_evaluated"] is False
    assert result["decision"] == "NARROW_TO_CURRENT_DEADLINE_EVENT_UTILITY_WITHOUT_HELD"


def test_dry_runner_is_source_and_write_free(monkeypatch, capsys) -> None:
    module = _script_module()
    monkeypatch.setitem(module.main.__globals__, "_repository_state", lambda: ("a" * 40, "dirty"))
    import autorole.data.indoor_spatial_patterns_information_access_development as development

    monkeypatch.setattr(
        development, "run_information_access_development",
        lambda **_kwargs: pytest.fail("dry runner reached scientific computation"),
    )
    assert module.main([]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "access_arms": 8,
        "actual": False,
        "cells": 3,
        "consumed_replication": "Sample01",
        "fit_campaign": "Sample00",
        "held_opened": False,
        "opens_source": False,
        "ready": True,
        "writes_output": False,
    }


def test_dirty_actual_refuses_before_computation(monkeypatch) -> None:
    module = _script_module()
    monkeypatch.setitem(module.main.__globals__, "_repository_state", lambda: ("a" * 40, "dirty"))
    import autorole.data.indoor_spatial_patterns_information_access_development as development

    monkeypatch.setattr(
        development, "run_information_access_development",
        lambda **_kwargs: pytest.fail("dirty runner reached scientific computation"),
    )
    with pytest.raises(RuntimeError, match="clean launch worktree"):
        module.main(["--actual"])
