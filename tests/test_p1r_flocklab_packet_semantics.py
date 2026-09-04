from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from autorole.data.flocklab_packet_trace import FlockLabPacketTrace
from autorole.data.p1r_flocklab_packet_mechanisms import (
    JointVariant,
    joint_report_arm,
    second_hop_uniform_arm,
)
from autorole.data.p1r_flocklab_packet_semantics import _risk_metrics, _stream_diagnostics
from autorole.data.p1r_flocklab_packet_semantics_config import load_packet_semantics_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/flocklab_native_packet_semantics_matrix.yaml"
RUNNER = ROOT / "scripts/data/run_p1r_flocklab_packet_semantics.py"


def _trace() -> FlockLabPacketTrace:
    streams = np.ones((3, 5, 5, 100), dtype=np.uint8)
    streams[:, 0, 1, 32:] = 0
    streams[:, 0, 2, :32] = 0
    streams[:, 1, 4, :16] = 0
    streams[:, 2, 4, 16:32] = 0
    return FlockLabPacketTrace(
        test_ids=(10, 11, 12), node_ids=(1, 2, 3, 4, 5), streams=streams,
        audit={"month": "synthetic"},
    )


def test_packet_semantics_config_freezes_parallel_root_cause_matrix(tmp_path: Path) -> None:
    config = load_packet_semantics_config(CONFIG)
    assert len(config.fixed_modes) + len(config.adaptive_modes) == 6
    assert len(config.prior_strengths) == 4
    assert config.information_transmissions == 32
    assert (config.prefix_packets, config.suffix_packets) == (32, 68)
    changed = tmp_path / "changed.yaml"
    changed.write_text(
        CONFIG.read_text(encoding="utf-8").replace(
            "iid_bernoulli_resampling_used: false", "iid_bernoulli_resampling_used: true",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="information boundary"):
        load_packet_semantics_config(changed)


def test_native_packet_mechanisms_match_information_work_and_use_real_bits() -> None:
    trace = _trace()
    sources = (0, 3)
    pools = {0: (1, 2), 3: (1, 2)}
    relays = (1, 2)
    first = {(source, relay): 0.7 for source in sources for relay in pools[source]}
    second = {1: 0.5, 2: 0.5}
    uniform = second_hop_uniform_arm(
        trace, sources, pools, relays, 4, first, (0, 5),
    )
    joint = joint_report_arm(
        trace, sources, pools, relays, 4, first, second, {1: 2, 2: 2},
        (0, 5), JointVariant("missing_selected", 2.0),
    )
    assert uniform.information_transmissions == joint.information_transmissions == 32
    assert uniform.losses.shape == joint.losses.shape == (2, 3)
    assert 0 <= joint.report_visibility <= 1
    assert not uniform.losses.flags.writeable and not joint.routes.flags.writeable


def test_packet_stream_diagnostic_detects_burst_departure_from_iid() -> None:
    trace = _trace()
    report = _stream_diagnostics(
        trace, (0, 3), {0: (1, 2), 3: (1, 2)}, (1, 2), 4,
    )
    assert report["edges"] == 6
    assert report["transition_to_iid_ratio"] < 1


def test_risk_metrics_keep_every_predeclared_threshold_and_tail() -> None:
    metrics = _risk_metrics(
        np.asarray([0.1, 0.2, 0.4, 0.9]), {"q75": 0.3}, (0.25, 0.5),
    )
    assert metrics["sla"]["q75"]["failure_count"] == 2
    assert metrics["sla"]["q75"]["mean_excess"] == pytest.approx(0.175)
    assert metrics["empirical_tail_mean"]["top_0.25"] == pytest.approx(0.9)


def test_packet_semantics_runner_dry_run_is_write_free() -> None:
    config = load_packet_semantics_config(CONFIG)
    output = ROOT / config.output_json
    before = output.read_bytes() if output.exists() else None
    environment = dict(os.environ)
    environment.update({
        "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
    })
    completed = subprocess.run(
        [str(ROOT / ".venv/bin/python"), str(RUNNER), "--dry-run"],
        cwd=ROOT, env=environment, check=True, capture_output=True, text=True,
    )
    payload = json.loads(completed.stdout)
    assert payload == {
        "fresh_data": False,
        "hardware": False,
        "information_transmissions_per_test": 32,
        "joint_variants": 24,
        "learner": False,
        "packet_months": {"2019-10": 130, "2019-11": 108, "2019-12": 100},
        "ready": True,
        "simulator": False,
        "task_id": "flocklab_native_packet_semantics_matrix_v1",
        "two_stage_variants": 36,
        "writes_output": False,
    }
    assert (output.read_bytes() if output.exists() else None) == before


def test_packet_semantics_handwritten_files_stay_below_review_limit() -> None:
    for path in (
        ROOT / "src/autorole/data/flocklab_packet_trace.py",
        ROOT / "src/autorole/data/p1r_flocklab_packet_semantics_config.py",
        ROOT / "src/autorole/data/p1r_flocklab_packet_mechanisms.py",
        ROOT / "src/autorole/data/p1r_flocklab_packet_semantics.py",
        RUNNER,
        Path(__file__),
    ):
        assert len(path.read_text(encoding="utf-8").splitlines()) < 600
