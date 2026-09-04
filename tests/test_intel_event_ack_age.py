from __future__ import annotations

import json

import numpy as np
import pandas as pd

from autorole.data.intel_directed_link import (
    build_directed_data_tree,
    parse_selected_prr_matrix,
)
from autorole.data.intel_event_ack_age import (
    DeliveryReceiptInbox,
    ack_age_mechanisms,
    run_ack_age_mechanism,
)
from autorole.data.intel_event_attribution import build_action_trace
from autorole.data.intel_event_mechanisms import fit_trigger_calibration
from autorole.data.intel_event_model import fit_intel_event_model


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
        values, observed, range(0, 280), transform="identity", minimum_pairs=16
    )
    normalized = model.normalize(values, observed)
    calibration = fit_trigger_calibration(
        normalized, observed, range(280, 440), model
    )
    node_ids = ("4", "1", "3", "2")  # model order is intentionally noncanonical
    rows = [
        (left, right, 0.72 + 0.02 * ((left + right) % 4))
        for left in range(1, nodes + 1)
        for right in range(1, nodes + 1)
        if left != right
    ]
    matrix = parse_selected_prr_matrix(
        pd.DataFrame(rows, columns=("src", "dst", "prob")), (1, 2, 3, 4)
    )
    tree = build_directed_data_tree(matrix, root=4, min_prr=0.7, max_hops=2)
    transport = {
        "max_retries": 1,
        "frame_overhead_bytes": 9,
        "ack_frame_bytes": 4,
        "bitrate_bps": 250_000,
        "propagation_delay_us": 1,
        "ack_turnaround_us": 192,
        "retry_backoff_us": 320,
        "deadline_us": 100_000,
        "measurement_payload_bytes": 2,
        "receipt_payload_bytes": 4,
    }
    return values, observed, model, normalized, calibration, tree, node_ids, transport


def _run(mechanism_id: str):
    values, observed, model, _, calibration, tree, node_ids, transport = _fixture()
    mechanism = next(row for row in ack_age_mechanisms() if row.id == mechanism_id)
    return run_ack_age_mechanism(
        raw_values=values,
        observed=observed,
        indices=range(440, 600),
        model=model,
        calibration=calibration,
        tree=tree,
        node_ids=node_ids,
        fit_availability=observed[:440].mean(axis=0),
        mechanism=mechanism,
        transport_seed=27,
        outcome_namespace="ack-age-synthetic-fixture",
        transport=transport,
        block_steps=8,
    )


def test_receipt_inbox_cannot_expose_a_same_ordinal_outcome() -> None:
    inbox = DeliveryReceiptInbox()

    assert inbox.begin_ordinal(0) == ()
    receipt = inbox.schedule_next(node_index=2, generation_step=440)
    assert receipt.available_ordinal == 1
    assert inbox.begin_ordinal(1) == (receipt,)


def test_mechanism_roster_separates_feedback_cost_and_information() -> None:
    rows = ack_age_mechanisms()

    assert len(rows) == 11
    assert len({row.id for row in rows}) == len(rows)
    assert sum(row.admission_eligible for row in rows) == 8
    assert all(
        row.generate_receipts for row in rows if row.refresh_state == "confirmed_age"
    )
    assert all(
        not row.admission_eligible
        for row in rows if row.diagnostic_class == "receipt_cost_only_control"
    )


def test_none_and_attempt_age_exactly_preserve_frozen_source_actions() -> None:
    values, observed, model, normalized, calibration, _, _, _ = _fixture()
    static_placeholder = (0, 1)
    for mechanism_id, heartbeat in (
        ("event_r20_none__full", None),
        ("event_r20_attempt_h4__full", 4),
    ):
        expected = build_action_trace(
            normalized,
            observed,
            range(440, 600),
            model,
            calibration,
            static_placeholder,
            "event_r20",
            budget_count=2,
            heartbeat_max_age=heartbeat,
        )
        actual = _run(mechanism_id)

        assert actual.summary["action_sha256"] == expected.action_sha256
        assert actual.summary["reports"] == expected.reports
        assert actual.summary["network"]["forward"]["transport_key_schema"] == "edge_v2"


def test_receipt_cost_control_replays_attempt_actions_and_task_exactly() -> None:
    attempt = _run("event_r20_attempt_h4__full")
    padded = _run("event_r20_attempt_h4_receipt_cost__full")

    assert padded.summary["action_sha256"] == attempt.summary["action_sha256"]
    assert padded.summary["full_mse"] == attempt.summary["full_mse"]
    assert np.array_equal(padded.decoded.predictions, attempt.decoded.predictions)
    assert padded.summary["network"]["forward"] == attempt.summary["network"]["forward"]
    assert padded.summary["network"]["tx_bytes"] > attempt.summary["network"]["tx_bytes"]
    assert padded.summary["network"]["feedback"]["generated_receipts"] > 0


def test_delayed_confirmation_changes_only_the_feedback_aware_controller() -> None:
    padded = _run("event_r20_attempt_h4_receipt_cost__full")
    confirmed = _run("event_r20_confirmed_h4__full")

    assert confirmed.summary["action_sha256"] != padded.summary["action_sha256"]
    assert confirmed.summary["network"]["ack_age"]["unknown_fraction"] < 1.0
    assert confirmed.summary["network"]["ack_age"]["maximum"] >= 4
    assert confirmed.summary["boundaries"][
        "same_step_receipt_never_changes_current_action"
    ]


def test_summary_is_strict_json_and_missing_cells_create_no_status_packets() -> None:
    result = _run("event_r20_confirmed_h4__diagonal")
    network = result.summary["network"]

    json.dumps(result.summary, allow_nan=False, sort_keys=True)
    assert result.summary["missing_status_frames"] == 0
    assert (
        network["measurement_requested_network_reports"]
        + network["root_local_report_uses"]
        == result.summary["reports"]
    )
    assert network["feedback"]["generated_receipts"] <= (
        network["measurement_requested_network_reports"]
    )
    assert network["active_frame_listener_lower_bound"] <= (
        network["listener_opportunity_units"]
    )
