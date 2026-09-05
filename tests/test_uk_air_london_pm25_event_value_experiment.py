from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from autorole.data.uk_air_london_pm25_event_value_experiment import (
    DEFAULT_CONFIG,
    PARENT_RESULT_SHA256,
    PHASE_YEARS,
    REFERENCES,
    _decision_checks,
    load_event_value_config,
)


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/data/run_uk_air_london_pm25_event_value.py"
def _runner_module():
    spec = importlib.util.spec_from_file_location("uk_air_event_value_runner", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_event_value_config_pins_parent_and_keeps_held_closed() -> None:
    config = load_event_value_config()
    assert config["parent"]["result_sha256"] == PARENT_RESULT_SHA256
    assert config["source"]["held_year"] == 2024
    assert config["source"]["held_values_opened"] is False
    assert config["matrix"]["expected_rows"] == 8
    assert config["decision"]["references"] == list(REFERENCES)
    assert config["fit"]["expected_portable_requested_node_steps"] == 14040


def test_event_value_config_rejects_mutation(tmp_path: Path) -> None:
    config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    config["matrix"]["expected_rows"] = 9
    changed = tmp_path / "changed.yaml"
    changed.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from canonical"):
        load_event_value_config(changed)


def _gate_fixture():
    config = load_event_value_config()
    decoded = {}
    comparisons = {}
    daily = {}
    candidate = config["decision"]["candidate"]
    for phase in PHASE_YEARS:
        decoded[phase] = {
            candidate: SimpleNamespace(summary={"sensing_requested": 8, "reports": 7}),
            **{
                reference: SimpleNamespace(
                    summary={"sensing_requested": 10, "reports": 9}
                )
                for reference in REFERENCES
            },
        }
        comparisons[phase] = {candidate: {}}
        for reference in REFERENCES:
            comparisons[phase][candidate][reference] = {
                metric: {
                    loss: {
                        "relative_loss_gain": 0.2,
                        "paired_block_bootstrap_95": [0.1, 0.3],
                        "positive_block_fraction": 0.8,
                        "positive_nodes": 5,
                        "at_or_above_threshold": {"relative_loss_gain": 0.2},
                        "below_threshold": {"relative_loss_gain": 0.1},
                        "trimmed_relative_loss_gain": 0.1,
                    }
                    for loss in config["statistics"]["losses"]
                }
                for metric in config["statistics"]["metrics"]
            }
        daily[phase] = {
            candidate: {
                metric: {"mse": 1.0, "mae": 1.0, "recall": 0.9}
                for metric in config["statistics"]["metrics"]
            },
            **{
                reference: {
                    metric: {"mse": 2.0, "mae": 2.0, "recall": 0.8}
                    for metric in config["statistics"]["metrics"]
                }
                for reference in REFERENCES
            },
        }
    return config, decoded, comparisons, daily


def test_event_value_gate_requires_uniform_and_daily_station_value() -> None:
    config, decoded, comparisons, daily = _gate_fixture()
    metric, station, passed = _decision_checks(config, decoded, comparisons, daily)
    assert passed and len(metric) == 16 and len(station) == 8
    phase = next(iter(PHASE_YEARS))
    candidate = config["decision"]["candidate"]
    daily[phase][candidate]["post"]["recall"] = 0.1
    _, station, passed = _decision_checks(config, decoded, comparisons, daily)
    assert not passed
    assert not station[0]["checks"]["recall_nondecrease"]


def test_event_value_gate_rejects_tail_only_gain() -> None:
    config, decoded, comparisons, daily = _gate_fixture()
    phase = next(iter(PHASE_YEARS))
    candidate = config["decision"]["candidate"]
    reference = REFERENCES[0]
    comparisons[phase][candidate][reference]["post"]["mse"]["below_threshold"][
        "relative_loss_gain"
    ] = -0.01
    metric, _, passed = _decision_checks(config, decoded, comparisons, daily)
    assert not passed
    assert not metric[0]["checks"]["low_regime"]


def test_event_value_runner_dry_is_source_and_write_free(monkeypatch, capsys) -> None:
    import autorole.data.uk_air_london_pm25_event_value_experiment as experiment

    def forbidden(**_kwargs):
        pytest.fail("dry runner reached source experiment")

    monkeypatch.setattr(experiment, "run_event_value_experiment", forbidden)
    runner = _runner_module()
    assert runner.main([]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ready"] is True
    assert payload["actual"] is False
    assert payload["opens_source"] is False
    assert payload["opens_held_2024"] is False
    assert payload["writes_output"] is False


def test_event_value_files_respect_review_line_limit() -> None:
    for path in (
        ROOT / "src/autorole/data/uk_air_london_pm25_event_value_experiment.py",
        SCRIPT,
        Path(__file__),
    ):
        assert len(path.read_text(encoding="utf-8").splitlines()) <= 600
