from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from autorole.data.intel_directed_link import (
    build_directed_data_tree,
    parse_selected_prr_matrix,
)
from autorole.data.intel_event_attribution import (
    ActionStep,
    ActionTrace,
    build_action_trace,
    decode_action_trace,
)
from autorole.data.intel_event_link_config import load_intel_event_link_config
from autorole.data.intel_event_link_frontier import _etx_penalty
from autorole.data.intel_event_link_mechanisms import (
    _packets,
    _receiver_prior,
    event_mechanisms,
    reference_mechanisms,
    run_link_mechanism,
)
from autorole.data.intel_event_mechanisms import fit_trigger_calibration
from autorole.data.intel_event_model import fit_intel_event_model, greedy_covariance_nodes


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/intel_event_aggregate_link_frontier.yaml"


def _fixture():
    generator = np.random.default_rng(91)
    steps, nodes = 620, 4
    latent = np.sin(np.arange(steps) / 19.0) + generator.normal(0, 0.16, steps)
    values = np.column_stack([
        latent + 0.12 * node + generator.normal(0, 0.08 + 0.01 * node, steps)
        for node in range(nodes)
    ])
    observed = generator.random((steps, nodes)) > 0.04
    model = fit_intel_event_model(
        values,
        observed,
        range(0, 280),
        transform="identity",
        minimum_pairs=16,
    )
    normalized = model.normalize(values, observed)
    calibration = fit_trigger_calibration(normalized, observed, range(280, 440), model)
    static = greedy_covariance_nodes(
        model.initial_covariance, model.measurement_variance, range(nodes), 2
    )
    trace = build_action_trace(
        normalized,
        observed,
        range(440, 600),
        model,
        calibration,
        static,
        "event_r20",
        budget_count=2,
    )
    rows = []
    for left in range(1, nodes + 1):
        for right in range(1, nodes + 1):
            if left != right:
                rows.append((left, right, 0.72 + 0.02 * ((left + right) % 4)))
    matrix = parse_selected_prr_matrix(
        pd.DataFrame(rows, columns=("src", "dst", "prob")), (1, 2, 3, 4)
    )
    tree = build_directed_data_tree(matrix, root=4, min_prr=0.7, max_hops=2)
    return values, observed, model, calibration, trace, tree


def _run(mechanism_id: str):
    values, observed, model, calibration, trace, tree = _fixture()
    mechanism = next(row for row in event_mechanisms() if row.id == mechanism_id)
    result = run_link_mechanism(
        raw_values=values,
        observed=observed,
        model=model,
        calibration=calibration,
        source_trace=trace,
        source_trace_id="event_r20",
        tree=tree,
        node_ids=("1", "2", "3", "4"),
        fit_availability=observed[:440].mean(axis=0),
        mechanism=mechanism,
        transport_seed=27,
        outcome_namespace="synthetic_link_fixture",
        payload_bytes=2,
        frame_overhead_bytes=9,
        ack_bytes=4,
        bitrate_bps=250_000,
        propagation_delay_us=1,
        ack_turnaround_us=192,
        retry_backoff_us=320,
        deadline_us=100_000,
        block_steps=8,
    )
    return result, values, observed, model, trace


def test_config_and_parallel_mechanism_rosters_are_frozen(tmp_path: Path) -> None:
    config = load_intel_event_link_config(CONFIG)
    references, events = reference_mechanisms(), event_mechanisms()

    assert len(references) == config["matrix"]["expected_reference_mechanisms"] == 20
    assert len(events) == config["matrix"]["expected_event_mechanisms"] == 19
    assert sum(row.admission_eligible for row in references) == 12
    assert {row.source_trace_id for row in events} == set(
        config["matrix"]["event_trace_variants"]
    )
    assert any("loss_weighted" in row.id for row in events)
    assert any("hb4" in row.id for row in events)
    assert any("etx_penalty" in row.id for row in events)

    changed = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    changed["transport"]["end_to_end_source_feedback"] = True
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="transport changed"):
        load_intel_event_link_config(path)


def test_reliable_true_silence_reproduces_the_frozen_decoder() -> None:
    linked, values, observed, model, trace = _run(
        "event_r20__reliable_true_silence_ceiling"
    )
    direct = decode_action_trace(
        values, observed, model, trace, "full_silence", block_steps=8
    )

    assert linked.summary["full_mse"] == direct.summary["full_mse"]
    assert linked.summary["native_rmse"] == direct.summary["native_rmse"]
    assert linked.summary["action_sha256"] == direct.summary["action_sha256"]
    assert linked.summary["network"]["deadline_failures"] == 0
    assert linked.summary["boundaries"][
        "aggregate_iid_link_sensitivity_not_native_radio_trace"
    ]


def test_decoder_factorial_shares_exact_transport_outcomes() -> None:
    full, *_ = _run("event_r20__received_retry1__full")
    diagonal, *_ = _run("event_r20__received_retry1__diagonal")

    assert full.summary["network"] == diagonal.summary["network"]
    assert full.summary["action_sha256"] == diagonal.summary["action_sha256"]
    assert full.summary["network"]["requested_network_reports"] > 0
    assert full.summary["network"]["tx_bytes"] == full.summary["network"]["rx_bytes"]
    assert full.summary["network"]["deadline_failure_rate"] > 0


def test_sink_prior_never_imports_a_lost_sender_value() -> None:
    values, observed, model, _, _, _ = _fixture()
    normalized = model.normalize(values, observed)
    steps = (
        ActionStep(0, 440, 441, (0,), (), (), ()),
        ActionStep(1, 441, 442, (), (0,), (0.0,), (1.0,)),
    )
    trace = ActionTrace(
        "event_r20", steps, 1, 0, 8, 0, 0, "0" * 64
    )
    lost_known, _ = _receiver_prior(
        trace, normalized, model, {0: set(), 1: set()}, root_index=3
    )
    received_known, _ = _receiver_prior(
        trace, normalized, model, {0: {0}, 1: set()}, root_index=3
    )

    assert not lost_known[1][0]
    assert received_known[1][0]


def test_transport_identity_uses_absolute_data_step_not_partition_ordinal() -> None:
    *_, trace, tree = _fixture()
    packets = _packets(trace, ("1", "2", "3", "4"), tree.root, payload_bytes=2)
    current_steps = {step.current_step for step in trace.steps}

    assert packets
    assert {packet.logical_step for packet in packets}.issubset(current_steps)
    assert min(packet.logical_step for packet in packets) >= 440
    assert max(packet.logical_step for packet in packets) > len(trace.steps)


def test_etx_penalty_is_local_static_and_never_lowers_trigger_threshold() -> None:
    *_, tree = _fixture()
    penalty = _etx_penalty(tree, ("1", "2", "3", "4"))

    assert penalty.shape == (4,)
    assert np.all(penalty >= 1.0)
    assert penalty[3] == 1.0
    assert np.any(penalty[:3] > 1.0)


def test_cli_default_is_nonwriting_readiness() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_intel_event_aggregate_link_frontier.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert '"matrix_rows": 312' in completed.stdout
    assert '"scientific_run": false' in completed.stdout
    assert '"writes_output": false' in completed.stdout
