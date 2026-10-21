from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from autorole.data.room_climate import RoomClimateMeasurement
from autorole.data.room_climate_reporting import fit_reporting_dynamics
from autorole.data import room_climate_event_code_evaluation, room_climate_residual_burst_evaluation
from autorole.data.room_climate_residual_burst import (
    ResidualBasis,
    ResidualPolicy,
    SignedInt4Codebook,
    build_residual_basis,
    build_residual_history_trace,
    fit_codebook,
    fit_trigger_threshold,
    load_residual_burst_config,
    local_residuals,
    rollout_residual_policy,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/room_climate_residual_burst_factorial.yaml"
RUNNER = ROOT / "scripts/data/run_room_climate_residual_burst.py"


def test_incorrect_age_shared_helper_retains_reset_and_threshold_behavior() -> None:
    helper = room_climate_event_code_evaluation._incorrect_ages
    assert room_climate_residual_burst_evaluation._incorrect_ages is helper
    trace = SimpleNamespace(labels=np.array([1, 1, 0, 1, 1]), absolute_time_ms=np.array([0, 1000, 2500, 4000, 7000]))
    np.testing.assert_array_equal(helper(trace, np.array([0.1, 0.2, 0.2, 0.1, 0.5]), 0.5), [0, 1, 0, 0, 0])


def _measurement(rows: int = 24) -> RoomClimateMeasurement:
    nodes = np.resize(np.arange(1, 5, dtype=np.int64), rows)
    time = np.arange(rows, dtype=np.int64) * 1000
    base = np.arange(rows, dtype=np.float64)
    climate = np.column_stack((20.0 + 0.04 * base, 45.0 + 0.1 * base))
    labels = (base >= rows // 2).astype(np.int64)
    return RoomClimateMeasurement(
        "A",
        1,
        "fixture.csv",
        "0" * 64,
        "0" * 40,
        rows,
        0,
        np.arange(1, rows + 1, dtype=np.int64),
        time,
        time // 1000,
        nodes,
        climate,
        labels,
        np.zeros(rows, dtype=np.int64),
        np.zeros(rows, dtype=np.int64),
        np.zeros(rows, dtype=np.int64),
    )


def test_config_freezes_factorial_and_held_boundary(tmp_path: Path) -> None:
    config = load_residual_burst_config(CONFIG)
    assert config["representations"]["roster"] == [
        "legacy_state_direction",
        "signed_delta_int4x2",
        "signed_ewma_residual_int4x2",
    ]
    assert config["schedules"]["roster"] == [
        "periodic",
        "stateless_innovation",
        "persistent_burst_30s",
    ]
    assert config["limits"]["maximum_factorial_arms"] == 27
    assert config["source"]["held_location_C_opened"] is False
    changed = tmp_path / "changed.yaml"
    changed.write_text(
        CONFIG.read_text(encoding="utf-8").replace(
            "persistent_burst_seconds: 30.0", "persistent_burst_seconds: 60.0"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="schedule roster"):
        load_residual_burst_config(changed)


def test_signed_int4_codebook_round_trips_and_marks_saturation() -> None:
    scales = np.asarray([0.1, 0.2], dtype=np.float64)
    scales.setflags(write=False)
    codebook = SignedInt4Codebook(scales)
    values = np.asarray([[-0.7, 0.4], [0.75, -2.0], [0.0, 0.0]])
    wire, decoded, saturated = codebook.encode(values)
    assert wire.dtype == np.uint8
    assert wire.tolist() == [9, 14 * 16, 7 * 16 + 7]
    assert saturated.tolist() == [False, True, False]
    np.testing.assert_array_equal(codebook.decode(wire), decoded)
    with pytest.raises(ValueError, match="reserved nibble"):
        codebook.decode(np.asarray([0xFF], dtype=np.uint8))


def test_numeric_residual_is_local_causal_and_resets_per_measurement() -> None:
    item = _measurement(24)
    dynamics = fit_reporting_dynamics((item,), minimum_variance=1.0e-6)
    original = local_residuals(
        item,
        dynamics,
        "signed_ewma_residual_int4x2",
        ewma_half_life_seconds=60.0,
    )
    climate = np.array(item.climate, copy=True)
    climate[16:] += 1000.0
    changed = replace(item, climate=climate)
    altered = local_residuals(
        changed,
        dynamics,
        "signed_ewma_residual_int4x2",
        ewma_half_life_seconds=60.0,
    )
    np.testing.assert_array_equal(original[:16], altered[:16])
    restarted = local_residuals(
        item,
        dynamics,
        "signed_ewma_residual_int4x2",
        ewma_half_life_seconds=60.0,
    )
    np.testing.assert_array_equal(original, restarted)
    for node in range(1, 5):
        first = int(np.flatnonzero(item.node_id == node)[0])
        np.testing.assert_array_equal(original[first], np.zeros(2))


def test_fit_only_codebook_and_threshold_bind_numeric_payload() -> None:
    item = _measurement(40)
    dynamics = fit_reporting_dynamics((item,), minimum_variance=1.0e-6)
    config = load_residual_burst_config(CONFIG)
    codebook = fit_codebook(
        (item,), dynamics, "signed_ewma_residual_int4x2", config
    )
    basis = build_residual_basis(
        item,
        dynamics,
        "signed_ewma_residual_int4x2",
        config,
        codebook=codebook,
    )
    np.testing.assert_array_equal(codebook.decode(basis.wire_code), basis.payload_values)
    expected = float(np.quantile(basis.selector_score, 0.9))
    assert fit_trigger_threshold((basis,), config) == expected
    assert basis.saturated.shape == basis.selector_score.shape


def test_persistent_burst_accumulates_after_trigger_without_creating_tokens() -> None:
    item = _measurement(20)
    scores = np.zeros(20, dtype=np.float64)
    scores[0] = 2.0
    basis = ResidualBasis(
        item,
        "signed_ewma_residual_int4x2",
        np.full(20, 0x77, dtype=np.uint8),
        np.zeros((20, 2), dtype=np.float64),
        scores,
        np.zeros(20, dtype=bool),
    )
    config = load_residual_burst_config(CONFIG)
    stateless = rollout_residual_policy(
        basis,
        ResidualPolicy(
            basis.representation, "stateless_innovation", 0.25, threshold=1.0
        ),
        config,
    )
    persistent = rollout_residual_policy(
        basis,
        ResidualPolicy(
            basis.representation, "persistent_burst_30s", 0.25, threshold=1.0
        ),
        config,
    )
    assert stateless.report_count == 0
    assert np.flatnonzero(persistent.reports).tolist() == [12]
    assert persistent.payload_bytes == 1


def test_sink_history_uses_only_received_marks_and_never_backfills() -> None:
    item = _measurement(24)
    scores = np.ones(24, dtype=np.float64)
    basis = ResidualBasis(
        item,
        "signed_delta_int4x2",
        np.full(24, 0x77, dtype=np.uint8),
        np.column_stack((np.arange(24), -np.arange(24))).astype(np.float64),
        scores,
        np.zeros(24, dtype=bool),
    )
    config = load_residual_burst_config(CONFIG)
    policy = ResidualPolicy(basis.representation, "stateless_innovation", 0.25, 0.5)
    trace = rollout_residual_policy(basis, policy, config)
    original = build_residual_history_trace(trace, config)
    payload = np.array(trace.payload_values, copy=True)
    future = int(np.flatnonzero(trace.reports)[-1])
    payload[future] += 99.0
    changed = replace(trace, payload_values=payload)
    altered = build_residual_history_trace(changed, config)
    np.testing.assert_array_equal(
        original.sink_features[:future], altered.sink_features[:future]
    )
    suppressed = np.array(trace.payload_values, copy=True)
    suppressed[~trace.reports] = 1000.0
    with pytest.raises(ValueError, match="sparse report trace"):
        replace(trace, payload_values=suppressed)


def test_runner_dry_run_is_nonwriting() -> None:
    config = load_residual_burst_config(CONFIG)
    output = ROOT / config["output_json"]
    before = output.read_bytes() if output.exists() else None
    before_mtime = output.stat().st_mtime_ns if output.exists() else None
    completed = subprocess.run(
        [sys.executable, str(RUNNER)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(completed.stdout)
    assert result == {
        "factorial_arms": 27,
        "hardware": False,
        "held_location_C_opened": False,
        "rate_ceilings": [0.1, 0.16, 0.25],
        "ready": True,
        "representations": [
            "legacy_state_direction",
            "signed_delta_int4x2",
            "signed_ewma_residual_int4x2",
        ],
        "schedules": [
            "periodic",
            "stateless_innovation",
            "persistent_burst_30s",
        ],
        "scientific_run": False,
        "writes_output": False,
    }
    if before is None:
        assert not output.exists()
    else:
        assert output.read_bytes() == before
        assert output.stat().st_mtime_ns == before_mtime


def test_new_files_stay_below_review_limit() -> None:
    for path in (
        ROOT / "src/autorole/data/room_climate_residual_burst.py",
        ROOT / "src/autorole/data/room_climate_residual_burst_evaluation.py",
        RUNNER,
        Path(__file__),
    ):
        assert len(path.read_text(encoding="utf-8").splitlines()) < 600
