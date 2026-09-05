from __future__ import annotations

from dataclasses import replace
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from autorole.data.intel_directed_link import (
    parse_selected_prr_matrix,
    tree_from_parents,
)
from autorole.data.intel_event_attribution import ActionStep, ActionTrace
from autorole.data.intel_event_mechanisms import TriggerCalibration
from autorole.data.intel_event_model import IntelEventModel
from autorole.data.intel_material_error_age import MaterialTolerance
from autorole.data.intel_selector_decoder_attribution import (
    DECODERS,
    FOUR_HOUR_BLOCK_STEPS,
    NO_LOSS_CUT,
    SOURCE_TRACE_IDS,
    TRANSPORT_CUT,
    WORK_AXES,
    AttributionTransport,
    DecoderPair,
    NamedActionTrace,
    action_trace_sha256,
    decode_no_loss_pair,
    run_selector_decoder_attribution,
    run_transport_pair,
    validate_transport_seeds,
)


def _model() -> IntelEventModel:
    initial = np.asarray([
        [1.00, 0.72, 0.43],
        [0.72, 1.10, 0.58],
        [0.43, 0.58, 0.90],
    ])
    process = np.asarray([
        [0.18, 0.09, 0.04],
        [0.09, 0.17, 0.06],
        [0.04, 0.06, 0.15],
    ])
    return IntelEventModel(
        "identity", 0.0, 1.0, 0.77, 0.03,
        initial, process, np.asarray((0.03, 0.04, 0.05)),
        0.12, 120, (100, 110),
    )


def _trace(selector: str, shift: int = 0) -> ActionTrace:
    patterns = (
        (0, 1, 2), (2,), (0, 2), (1, 2),
        (2,), (0, 2), (1, 2), (2,),
    )
    patterns = patterns[shift:] + patterns[:shift]
    steps = tuple(
        ActionStep(ordinal, ordinal + 1, ordinal + 2, selected, (), (), ())
        for ordinal, selected in enumerate(patterns)
    )
    digest = hashlib.sha256()
    for selected in patterns:
        digest.update(json.dumps(selected, separators=(",", ":")).encode())
    reports = sum(map(len, patterns))
    return ActionTrace(
        selector, steps, reports, reports - len(patterns[0]),
        len(patterns) * 3, 0, 0, digest.hexdigest(),
    )


def _source(source_trace_id: str, shift: int = 0) -> NamedActionTrace:
    selector = {
        "periodic_k4": "periodic_k4",
        "event_r20_joint_expected_value": "event_r20",
        "event_r20_joint_expected_value_h12": "event_r20",
        "event_r20_receiver_mixture_budgeted": "event_r20",
    }[source_trace_id]
    return NamedActionTrace(source_trace_id, _trace(selector, shift))


def _fixture():
    time = np.arange(11, dtype=np.float64)
    latent = 0.35 * np.sin(time / 1.9) + 0.08 * time
    values = np.column_stack((
        latent + 0.11 * np.cos(time / 1.3),
        0.82 * latent + 0.17 * np.sin(time / 1.1) + 0.2,
        1.12 * latent - 0.09 * np.cos(time / 1.5) - 0.1,
    ))
    observed = np.ones_like(values, dtype=bool)
    rows = [
        (1, 2, 0.58), (2, 1, 0.81),
        (2, 3, 0.64), (3, 2, 0.73),
        (1, 3, 0.51), (3, 1, 0.55),
    ]
    matrix = parse_selected_prr_matrix(
        pd.DataFrame(rows, columns=("src", "dst", "prob")), (3, 1, 2)
    )
    tree = tree_from_parents(
        matrix, "3", 0.5, 2, {"1": "2", "2": "3"}
    )
    calibration = TriggerCalibration(
        {0.10: 1.0, 0.16: 1.0, 0.20: 1.0},
        {0.10: 0.10, 0.16: 0.16, 0.20: 0.20},
        100,
    )
    tolerance = (MaterialTolerance(0.90, 1.0e-6, 100),)
    return {
        "raw_values": values,
        "observed": observed,
        "model": _model(),
        "calibration": calibration,
        "tree": tree,
        "node_ids": ("1", "2", "3"),
        "fit_availability": np.asarray((0.96, 0.92, 0.98)),
        "tolerances": tolerance,
        "transport": AttributionTransport(),
        "transport_seed": 29,
        "outcome_namespace": "synthetic-selector-decoder-attribution",
        "block_steps": FOUR_HOUR_BLOCK_STEPS,
    }


def _common(fixture: dict) -> dict:
    return {
        name: fixture[name]
        for name in (
            "raw_values", "observed", "model", "tree", "node_ids",
            "tolerances", "block_steps",
        )
    }


def _transport(fixture: dict) -> dict:
    return {
        **_common(fixture),
        **{
            name: fixture[name]
            for name in (
                "calibration", "fit_availability", "transport",
                "transport_seed", "outcome_namespace",
            )
        },
    }


def test_named_trace_preserves_logical_identity_outside_selector_whitelist() -> None:
    h12 = _source("event_r20_joint_expected_value_h12")
    receiver = _source("event_r20_receiver_mixture_budgeted")

    assert h12.trace.selector == receiver.trace.selector == "event_r20"
    assert h12.source_trace_id != receiver.source_trace_id
    assert len(action_trace_sha256(h12.trace)) == 64
    assert action_trace_sha256(h12.trace) != action_trace_sha256(
        replace(h12.trace, sensing_ops=h12.trace.sensing_ops + 1)
    )
    with pytest.raises(ValueError, match="identity"):
        NamedActionTrace(h12.source_trace_id, _trace("periodic_k4"))


def test_no_loss_pair_changes_only_decoder_covariance() -> None:
    fixture = _fixture()
    pair = decode_no_loss_pair(
        _source("event_r20_joint_expected_value_h12"), **_common(fixture)
    )

    assert pair.cut == NO_LOSS_CUT
    assert pair.exact_source_trace_across_decoders
    assert pair.exact_transport_trace_across_decoders
    assert pair.full.work is pair.diagonal.work is None
    assert pair.full.source_trace_sha256 == pair.diagonal.source_trace_sha256
    assert pair.full.delivered_selection_sha256 == pair.diagonal.delivered_selection_sha256
    assert pair.full.full_denominator == pair.diagonal.full_denominator == 24
    assert pair.full.q90_observed_cells == pair.full.full_denominator
    assert not np.allclose(pair.full.decoded.predictions, pair.diagonal.decoded.predictions)


def test_transport_pair_has_exact_outcomes_work_and_action_hashes() -> None:
    fixture = _fixture()
    source = _source("event_r20_joint_expected_value_h12")
    linked = run_transport_pair(source, **_transport(fixture))
    no_loss = decode_no_loss_pair(source, **_common(fixture))

    assert linked.cut == TRANSPORT_CUT
    assert (linked.full.decoder, linked.diagonal.decoder) == DECODERS
    assert linked.full.mechanism_id.endswith("__attribution_full")
    assert linked.diagonal.mechanism_id.endswith("__attribution_diagonal")
    assert linked.full.transport_network_sha256 == linked.diagonal.transport_network_sha256
    assert linked.full.delivered_selection_sha256 == linked.diagonal.delivered_selection_sha256
    assert linked.full.work == linked.diagonal.work
    assert set(linked.full.work) == set(WORK_AXES)
    assert linked.full.work["requested_network_reports"] == linked.full.requested_network_reports
    assert linked.full.work["tx_bytes"] > 0
    assert linked.full.work["rx_bytes"] > 0
    assert linked.full.packet_identity_sha256 == no_loss.full.packet_identity_sha256
    assert linked.full.root_local_report_uses == len(source.trace.steps)


def test_semantic_transport_keys_ignore_logical_source_name() -> None:
    fixture = _fixture()
    h12 = run_transport_pair(
        _source("event_r20_joint_expected_value_h12"), **_transport(fixture)
    )
    receiver = run_transport_pair(
        _source("event_r20_receiver_mixture_budgeted"), **_transport(fixture)
    )

    assert h12.full.source_trace_id != receiver.full.source_trace_id
    assert h12.full.mechanism_id != receiver.full.mechanism_id
    assert h12.full.packet_identity_sha256 == receiver.full.packet_identity_sha256
    assert h12.full.delivered_selection_sha256 == receiver.full.delivered_selection_sha256
    assert h12.full.transport_network_sha256 == receiver.full.transport_network_sha256
    assert h12.full.work == receiver.full.work


def test_four_source_matrix_canonicalizes_input_and_labels_boundary() -> None:
    fixture = _fixture()
    sources = tuple(_source(name, index % 3) for index, name in enumerate(SOURCE_TRACE_IDS))
    result = run_selector_decoder_attribution(
        tuple(reversed(sources)), **fixture
    )

    assert tuple(row.source_trace_id for row in result.transport_pairs) == SOURCE_TRACE_IDS
    assert tuple(row.source_trace_id for row in result.no_loss_pairs) == SOURCE_TRACE_IDS
    assert result.aggregate_iid_sensitivity_not_native_trace
    assert result.mechanism_select_reference_selection_allowed
    assert not result.deployment_or_system_admission_allowed
    assert len(result.diagnostic_sha256) == 64
    assert all(row.cut == TRANSPORT_CUT for row in result.transport_pairs)
    assert all(row.cut == NO_LOSS_CUT for row in result.no_loss_pairs)

    with pytest.raises(ValueError, match="roster"):
        run_selector_decoder_attribution(sources[:-1], **fixture)


def test_pair_fails_closed_on_action_or_work_drift() -> None:
    fixture = _fixture()
    pair = run_transport_pair(
        _source("event_r20_joint_expected_value"), **_transport(fixture)
    )

    changed = replace(pair.diagonal, source_action_sha256="f" * 64)
    with pytest.raises(ValueError, match="exact trace"):
        DecoderPair(
            pair.source_trace_id, pair.cut, pair.full, changed,
            pair.pair_sha256,
        )

    work = dict(pair.diagonal.work)
    work["tx_bytes"] += 1
    changed = replace(pair.diagonal, work=work)
    with pytest.raises(ValueError, match="exact trace"):
        DecoderPair(
            pair.source_trace_id, pair.cut, pair.full, changed,
            pair.pair_sha256,
        )


def test_frozen_seed_axis_requires_eight_unique_public_keys() -> None:
    seeds = tuple(range(101, 109))
    assert validate_transport_seeds(seeds) == seeds
    with pytest.raises(ValueError, match="eight unique"):
        validate_transport_seeds(seeds[:-1])
    with pytest.raises(ValueError, match="eight unique"):
        validate_transport_seeds((*seeds[:-1], seeds[0]))
