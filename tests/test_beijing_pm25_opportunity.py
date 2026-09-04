from __future__ import annotations

import csv
from datetime import datetime, timedelta
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest
import yaml

import autorole.data.beijing_pm25 as source_module
from autorole.data.beijing_pm25 import BeijingPM25Trace, load_beijing_pm25
from autorole.data.beijing_pm25_opportunity import (
    DECODERS,
    SELECTORS,
    _block_metrics,
    _blocks,
    _fit_model,
    _normalized,
    _predictions,
    _schedule,
    load_opportunity_config,
)
from autorole.data.beijing_pm25_state_space import ForecastModel, update
from autorole.data.paths import resolve_data_root


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/beijing_pm25_consumed_opportunity_audit.yaml"


def _model() -> ForecastModel:
    weights = np.eye(12) * 0.75 + (np.ones((12, 12)) - np.eye(12)) * 0.015
    return ForecastModel(
        mean=np.arange(12, dtype=float),
        scale=np.ones(12) * 10.0,
        weights=weights,
        bias=np.zeros(12),
        diagonal_weights=np.ones(12) * 0.8,
        diagonal_bias=np.zeros(12),
        leverage=np.sum(weights**2, axis=1),
        process_covariance=np.eye(12) * 0.05,
        measurement_variance=np.ones(12) * 0.005,
        local_residual_variance=np.ones(12) * 0.08,
        fit_pairs=100,
    )


def _block() -> np.ndarray:
    steps = np.arange(24, dtype=float)[:, None]
    nodes = np.arange(12, dtype=float)[None, :]
    return np.sin(steps * 0.31 + nodes * 0.27) + 0.1 * np.cos(steps * 0.07 - nodes)


def _static() -> dict[str, tuple[int, ...]]:
    return {"static_cache_k3": (0, 4, 8), "static_state_space_k3": (1, 5, 9)}


def test_contract_locks_parallel_matrix_and_reserved_boundary() -> None:
    config = load_opportunity_config(CONFIG)
    assert config["matrix"]["expected_rows"] == len(SELECTORS) * len(DECODERS) == 22
    assert config["source"]["reserved_evaluation_opened"] is False
    assert config["source"]["consumed_audit"] == [
        "2015-03-01T00:00:00", "2016-03-01T00:00:00"
    ]
    assert config["limits"]["no_reserved_year_access"] is True


def test_contract_rejects_matrix_and_boundary_mutations(tmp_path: Path) -> None:
    value = yaml.safe_load(CONFIG.read_text())
    value["matrix"]["selectors"] = value["matrix"]["selectors"][:-1]
    changed = tmp_path / "changed.yaml"
    changed.write_text(yaml.safe_dump(value, sort_keys=False))
    with pytest.raises(ValueError, match="matrix"):
        load_opportunity_config(changed)
    value = yaml.safe_load(CONFIG.read_text())
    value["source"]["reserved_evaluation_opened"] = True
    changed.write_text(yaml.safe_dump(value, sort_keys=False))
    with pytest.raises(ValueError, match="held boundary"):
        load_opportunity_config(changed)


def _source_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    start = datetime(2020, 1, 1)
    stations = ("Alpha", "Beta")
    prefix = source_module.PREFIX
    inner_buffer = io.BytesIO()
    sizes = {}
    with zipfile.ZipFile(inner_buffer, "w", compression=zipfile.ZIP_STORED) as inner:
        inner.writestr(prefix, b"")
        sizes[prefix] = 0
        for station_index, station in enumerate(stations):
            text = io.StringIO(newline="")
            writer = csv.DictWriter(text, fieldnames=source_module.CSV_FIELDS)
            writer.writeheader()
            for offset in range(4):
                stamp = start + timedelta(hours=offset)
                row = {key: "0" for key in source_module.CSV_FIELDS}
                row.update({
                    "No": str(offset + 1), "year": str(stamp.year),
                    "month": str(stamp.month), "day": str(stamp.day),
                    "hour": str(stamp.hour), "station": station,
                    "PM2.5": "BAD_AFTER_STOP" if offset == 3 else str(10 * station_index + offset),
                })
                writer.writerow(row)
            name = f"{prefix}PRSA_Data_{station}_20130301-20170228.csv"
            raw = text.getvalue().encode()
            inner.writestr(name, raw)
            sizes[name] = len(raw)
    inner_raw = inner_buffer.getvalue()
    outer_buffer = io.BytesIO()
    with zipfile.ZipFile(outer_buffer, "w", compression=zipfile.ZIP_STORED) as outer:
        outer.writestr(source_module.INNER_MEMBER, inner_raw)
    outer_raw = outer_buffer.getvalue()
    path = tmp_path / "source.zip"
    path.write_bytes(outer_raw)
    monkeypatch.setattr(source_module, "STATIONS", stations)
    monkeypatch.setattr(source_module, "SOURCE_START", start)
    monkeypatch.setattr(source_module, "SOURCE_STOP", start + timedelta(hours=4))
    monkeypatch.setattr(source_module, "INNER_MEMBERS", sizes)
    monkeypatch.setattr(
        source_module, "OUTER_MEMBERS", {source_module.INNER_MEMBER: len(inner_raw)}
    )
    monkeypatch.setattr(source_module, "INNER_SHA256", hashlib.sha256(inner_raw).hexdigest())
    monkeypatch.setattr(source_module, "ARCHIVE_BYTES", len(outer_raw))
    monkeypatch.setattr(source_module, "ARCHIVE_SHA256", hashlib.sha256(outer_raw).hexdigest())
    return path


def test_loader_stops_before_unopened_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _source_archive(tmp_path, monkeypatch)
    start = datetime(2020, 1, 1)
    trace = load_beijing_pm25(
        path, start=start + timedelta(hours=1), stop=start + timedelta(hours=3)
    )
    np.testing.assert_array_equal(trace.values, [[1.0, 11.0], [2.0, 12.0]])
    assert trace.audit["rows_at_or_after_stop_decoded"] is False
    assert trace.timestamps[-1] == start + timedelta(hours=2)
    assert not trace.values.flags.writeable


def test_state_update_reduces_selected_uncertainty() -> None:
    model = _model()
    prior_mean = np.zeros(12)
    prior_covariance = np.eye(12) * 0.2
    current = np.arange(12, dtype=float) / 10
    posterior_mean, posterior_covariance = update(
        prior_mean, prior_covariance, current, (2, 7), model
    )
    assert posterior_covariance[2, 2] < prior_covariance[2, 2]
    assert posterior_covariance[7, 7] < prior_covariance[7, 7]
    assert posterior_mean[2] > 0
    assert posterior_mean[7] > posterior_mean[2]


@pytest.mark.parametrize(
    "selector",
    [
        "periodic_k3",
        "static_cache_k3",
        "static_state_space_k3",
        "causal_local_cache_bid_topk",
        "causal_local_surprise_bid_topk",
        "causal_local_surprise_covariance_bid_topk",
        "causal_global_covariance_greedy_k3",
        "privileged_current_global_k3",
        "noncausal_future_oracle_k3",
    ],
)
def test_exact_k_schedules_are_complete(selector: str) -> None:
    actions = _schedule(_block(), selector, _model(), _static(), 0.25)
    assert len(actions) == 22
    assert all(len(nodes) == len(set(nodes)) == 3 for nodes in actions)


def test_local_schedule_is_prefix_causal() -> None:
    original = _block()
    poison = original.copy()
    poison[10:] += np.arange(12) * 1000
    for selector in (
        "causal_local_cache_bid_topk",
        "causal_local_surprise_bid_topk",
        "causal_local_surprise_covariance_bid_topk",
    ):
        left = _schedule(original, selector, _model(), _static(), 0.25)
        right = _schedule(poison, selector, _model(), _static(), 0.25)
        assert left[:9] == right[:9]


def test_decoders_replay_the_exact_same_actions_and_full_denominator() -> None:
    block = _block()
    actions = _schedule(
        block, "causal_local_surprise_bid_topk", _model(), _static(), 0.25
    )
    rows = {}
    for decoder in DECODERS:
        prediction = _predictions(block, actions, _model(), decoder)
        rows[decoder] = _block_metrics(block, actions, prediction, _model(), 0.2, 75.0)
    assert rows["cache_linear"]["reports"] == rows["state_space_kalman"]["reports"] == 66
    assert rows["cache_linear"]["full_n"] == rows["state_space_kalman"]["full_n"] == 264
    assert rows["cache_linear"]["unreported_n"] == 198


def test_real_consumed_range_reproduces_legacy_metrics_when_available() -> None:
    archive = (
        resolve_data_root()
        / "beijing_air_quality/_downloads/beijing+multi+site+air+quality+data.zip"
    )
    if not archive.exists():
        pytest.skip("optional Beijing source archive is absent")
    config = load_opportunity_config(CONFIG)
    design_trace = load_beijing_pm25(
        archive, start=datetime(2013, 3, 1), stop=datetime(2015, 3, 1)
    )
    audit_trace = load_beijing_pm25(
        archive, start=datetime(2015, 3, 1), stop=datetime(2016, 3, 1)
    )
    model = _fit_model(design_trace, datetime(2014, 3, 1), config)
    audit = _normalized(audit_trace, model, 0.1)
    blocks = _blocks(audit, datetime(2015, 3, 1), datetime(2016, 3, 1))
    assert len(blocks) == 163
    losses = {"local": [], "periodic": []}
    for _, block in blocks:
        for name, selector in (("local", "legacy_local_quota"), ("periodic", "periodic_k3")):
            actions = _schedule(block, selector, model, {}, 0.25)
            prediction = _predictions(block, actions, model, "cache_linear")
            losses[name].append(float(np.mean((prediction - block[2:]) ** 2)))
    legacy = config["legacy_reproduction"]
    assert np.mean(losses["local"]) == pytest.approx(
        legacy["expected_consumed_local_mse"], abs=legacy["absolute_tolerance"]
    )
    assert np.mean(losses["periodic"]) == pytest.approx(
        legacy["expected_consumed_periodic_mse"], abs=legacy["absolute_tolerance"]
    )


def test_runner_default_is_nonwriting(capsys: pytest.CaptureFixture[str]) -> None:
    import importlib.util

    path = ROOT / "scripts/data/run_beijing_pm25_consumed_opportunity_audit.py"
    spec = importlib.util.spec_from_file_location("beijing_opportunity_runner", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main([]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["scientific_run"] is False
    assert payload["writes_output"] is False
    assert payload["reserved_evaluation_opened"] is False
