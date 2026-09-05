from __future__ import annotations

from pathlib import Path
import json
import subprocess
import sys

import pytest
import yaml

from autorole.data.intel_selector_decoder_attribution import DECODERS, SOURCE_TRACE_IDS
from autorole.data.intel_selector_decoder_experiment import (
    PRIMARY_WORK_AXES,
    _evaluate,
    canonical_config_sha256,
    load_selector_decoder_config,
    load_selector_decoder_config_bytes,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/intel_selector_decoder_attribution_v2.yaml"


def test_config_freezes_design_only_four_by_two_matrix() -> None:
    config = load_selector_decoder_config(CONFIG)
    assert tuple(config["matrix"]["source_trace_ids"]) == SOURCE_TRACE_IDS
    assert tuple(config["matrix"]["decoders"]) == DECODERS
    assert config["matrix"]["aggregate_iid_rows"] == 64
    assert config["inputs"]["scored_interval"] == "mechanism_select"
    assert config["inputs"]["forbidden_intervals"] == ["consumed_audit"]
    assert len(canonical_config_sha256(config)) == 64


@pytest.mark.parametrize(
    ("section", "key", "value"),
    (
        ("inputs", "horizon_minutes", 15),
        ("inputs", "forbidden_intervals", []),
        ("matrix", "aggregate_iid_rows", 63),
        ("receiver_mixture", "task_labels_used_for_fit", True),
        ("metric", "fit_tolerance_quantile", 0.95),
        ("selection", "minimum_positive_blocks_of_21", 13),
        ("boundaries", "numerical_threads", 2),
    ),
)
def test_config_rejects_boundary_mutations(section: str, key: str, value: object) -> None:
    document = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    document[section][key] = value
    with pytest.raises(ValueError, match="boundary"):
        load_selector_decoder_config_bytes(
            yaml.safe_dump(document, sort_keys=False).encode(),
        )


def _work(amount: float) -> dict[str, float]:
    row = {axis: amount for axis in PRIMARY_WORK_AXES}
    row.update({
        "delivered_packets": amount,
        "failed_packets": amount / 10.0,
        "deadline_failures": amount / 10.0,
        "deadline_failure_rate": 0.1,
        "maximum_source_deadline_failure_rate": 0.2,
        "p95_censored_latency_us": 100_001.0,
    })
    return row


def _row(seed: int, source: str, decoder: str, costs: tuple[float, float, float], work: float):
    mse, q90, age = costs
    return {
        "transport_seed": seed,
        "source_trace_id": source,
        "decoder": decoder,
        "full_mse": mse,
        "q90_age_weighted_excess_c_steps": q90,
        "q90_mean_material_age_all_observed_steps": age,
        "work": _work(work),
        "mse_blocks": [{"sse": mse * 20.0, "n": 20} for _ in range(21)],
        "q90_detail": {"blocks": [
            {
                "weighted_excess_sum_c_steps": q90 * 20.0,
                "age_sum": age * 20.0,
                "observed": 20,
            }
            for _ in range(21)
        ]},
    }


def test_evaluation_selects_whole_h12_full_and_rejects_mixture() -> None:
    config = load_selector_decoder_config(CONFIG)
    full = {
        "periodic_k4": ((10.0, 10.0, 6.0), 100.0),
        "event_r20_joint_expected_value": ((8.0, 8.0, 8.0), 90.0),
        "event_r20_joint_expected_value_h12": ((5.0, 5.0, 7.0), 80.0),
        "event_r20_receiver_mixture_budgeted": ((7.0, 8.0, 9.0), 70.0),
    }
    rows = []
    for seed in config["matrix"]["transport_seeds"]:
        for source in SOURCE_TRACE_IDS:
            costs, work = full[source]
            rows.append(_row(seed, source, "full", costs, work))
            rows.append(_row(seed, source, "diagonal", tuple(2 * x for x in costs), work))
    result = _evaluate(rows, config)
    assert result["strongest_whole_arm_reference"] == {
        "source_trace_id": "event_r20_joint_expected_value_h12",
        "decoder": "full",
    }
    assert result["full_decoder_mean_improves_every_source_metric"]
    assert result["full_decoder_all_seed_improves_every_source_metric"]
    assert not result["receiver_mixture_supported"]
    assert not result["receiver_mixture_qualifications"]["full"]["passes"]
    assert result["decision"].endswith("RECEIVER_MIXTURE_NOT_SUPPORTED")


def test_evaluation_requires_complete_seed_arm_roster() -> None:
    config = load_selector_decoder_config(CONFIG)
    rows = [
        _row(seed, source, decoder, (1.0, 1.0, 1.0), 1.0)
        for seed in config["matrix"]["transport_seeds"]
        for source in SOURCE_TRACE_IDS
        for decoder in DECODERS
    ]
    with pytest.raises(ValueError, match="incomplete"):
        _evaluate(rows[:-1], config)


def test_runner_dry_run_is_source_and_write_free(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/data/run_intel_selector_decoder_attribution_v2.py"),
            "--dry-run",
            "--data-root",
            str(tmp_path / "absent"),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    result = json.loads(completed.stdout)
    assert result == {
        "design_only": True,
        "hardware": False,
        "opens_consumed_audit": False,
        "opens_source": False,
        "ready": True,
        "scientific_run": False,
        "transport_rows": 64,
        "writes_output": False,
    }
    assert not (tmp_path / "absent").exists()
