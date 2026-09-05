from __future__ import annotations

from datetime import datetime, timedelta, timezone
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from autorole.data.indoor_spatial_patterns_context_transfer import ContextModel
from autorole.data.indoor_spatial_patterns_reporting import FieldModel
from autorole.data.uk_air_london_pm25_context_experiment import (
    DEFAULT_CONFIG,
    _phase,
    load_context_transfer_config,
)
from autorole.data.uk_air_london_pm25_context_fit import UKAirContextCalibration


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/data/run_uk_air_london_pm25_context_transfer.py"


def _script_module():
    spec = importlib.util.spec_from_file_location("uk_air_context_runner", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _times(rows: int) -> tuple[datetime, ...]:
    start = datetime(2022, 1, 1, tzinfo=timezone.utc)
    return tuple(start + timedelta(hours=step) for step in range(rows))


def _field(nodes: int = 5) -> FieldModel:
    covariance = np.full((nodes, nodes), 0.3, dtype=np.float64)
    np.fill_diagonal(covariance, 1.0)
    return FieldModel(
        np.zeros(nodes), np.full(nodes, 0.8), covariance.copy(), covariance.copy(),
        np.full(nodes, 0.01),
    )


def _models() -> dict[str, ContextModel]:
    portable = ContextModel(
        "portable_local_state", (30.0,) + (0.0,) * 6, (0.0,) * 6, (1.0,) * 6,
        100, 0.5, 0.5, 0.25, "a" * 64,
    )
    calendar = ContextModel(
        "portable_plus_calendar", (30.0,) + (0.0,) * 10, (0.0,) * 10,
        (1.0,) * 10, 100, 0.5, 0.5, 0.25, "b" * 64,
    )
    return {portable.group: portable, calendar.group: calendar}


def _calibrations() -> dict[str, UKAirContextCalibration]:
    return {
        group: UKAirContextCalibration(
            group, 0.5, 0.8, 0.85, 0.7, 0.85, 0.9, 48, 20, digest,
        )
        for group, digest in (("portable_local_state", "c" * 64),
                              ("portable_plus_calendar", "d" * 64))
    }


def test_config_freezes_two_year_parallel_matrix_and_unopened_held_year() -> None:
    config = load_context_transfer_config()
    assert config["source"]["fit_year"] == 2021
    assert config["source"]["held_year"] == 2024
    assert config["source"]["held_values_opened"] is False
    assert config["matrix"]["expected_rows"] == 28
    assert config["matrix"]["decoders"] == ["full", "diagonal"]


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("source", "held_values_opened", True),
        ("source", "development_replication_year", 2024),
        ("fit", "overall_sensing_ratio_cap", 0.95),
        ("matrix", "policies", ["fixed_burst1"]),
        ("decision", "minimum_fraction_of_fixed_burst_gain", 0.5),
    ],
)
def test_config_mutations_fail_closed(
    tmp_path: Path, section: str, key: str, value: object
) -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    raw[section][key] = value
    changed = tmp_path / "changed.yaml"
    changed.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from canonical"):
        load_context_transfer_config(changed)


def test_phase_freezes_each_action_before_both_decoders() -> None:
    rng = np.random.default_rng(88)
    common = rng.normal(size=(96, 1))
    values = common + rng.normal(scale=0.2, size=(96, 5))
    observed = np.ones(values.shape, dtype=np.bool_)
    observed[30:34, 2] = False
    values[~observed] = np.nan
    rows, decoded, comparisons = _phase(
        values, observed, _times(len(values)), _field(), 0.2, _models(),
        _calibrations(), phase="fixture", block_steps=24,
        bootstrap_samples=100, bootstrap_seed=9,
    )
    assert len(rows) == 14
    for policy in decoded["full"]:
        assert (
            decoded["full"][policy].summary["action_sha256"]
            == decoded["diagonal"][policy].summary["action_sha256"]
        )
        assert decoded["full"][policy].summary["n"] == decoded["diagonal"][policy].summary["n"]
    assert set(comparisons) == {"full", "diagonal"}


def test_dry_runner_is_source_and_write_free(monkeypatch, capsys) -> None:
    module = _script_module()
    monkeypatch.setitem(module.main.__globals__, "_repository_state", lambda: ("a" * 40, "dirty"))
    import autorole.data.uk_air_london_pm25_context_experiment as experiment

    monkeypatch.setattr(
        experiment, "run_context_transfer_experiment",
        lambda **_kwargs: pytest.fail("dry runner reached scientific computation"),
    )
    assert module.main([]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["ready"] is True
    assert output["opens_source"] is False
    assert output["writes_output"] is False
    assert output["held_values_opened"] is False
    assert output["expected_rows"] == 28


def test_dirty_actual_refuses_before_source_or_output(monkeypatch) -> None:
    module = _script_module()
    monkeypatch.setitem(module.main.__globals__, "_repository_state", lambda: ("a" * 40, "dirty"))
    import autorole.data.uk_air_london_pm25_context_experiment as experiment

    monkeypatch.setattr(
        experiment, "run_context_transfer_experiment",
        lambda **_kwargs: pytest.fail("dirty runner reached scientific computation"),
    )
    with pytest.raises(RuntimeError, match="clean launch worktree"):
        module.main(["--actual"])
