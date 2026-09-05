from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from autorole.data.intel_directed_link import (
    PUBLIC_AGGREGATE_SCOPE,
    SelectedPrrMatrix,
    tree_from_parents,
)
from autorole.data.intel_event_attribution import ActionStep, ActionTrace
from autorole.data.intel_event_mechanisms import TriggerCalibration
from autorole.data.intel_event_model import IntelEventModel
from autorole.data.intel_structured_paid_receipt import (
    STRUCTURED_COMPONENT_COUNTS,
    run_structured_paid_receipt,
)


def _fixture() -> dict:
    initial = np.asarray(((1.0, 0.72, 0.43), (0.72, 1.1, 0.58), (0.43, 0.58, 0.9)))
    process = np.asarray(((0.18, 0.09, 0.04), (0.09, 0.17, 0.06), (0.04, 0.06, 0.15)))
    model = IntelEventModel(
        "identity", 0.0, 1.0, 0.77, 0.03, initial, process,
        np.asarray((0.03, 0.04, 0.05)), 0.12, 120, (100, 110),
    )
    time = np.arange(14, dtype=np.float64)
    latent = 0.35 * np.sin(time / 1.9) + 0.08 * time
    values = np.column_stack((
        latent + 0.23 * np.cos(time / 1.3),
        0.82 * latent + 0.31 * np.sin(time / 1.1) + 0.2,
        1.12 * latent - 0.09 * np.cos(time / 1.5) - 0.1,
    ))
    matrix = SelectedPrrMatrix(
        ("1", "2", "3"),
        ((None, 0.40, 0.38), (0.42, None, 0.46), (0.51, 0.53, None)),
        PUBLIC_AGGREGATE_SCOPE,
    )
    tree = tree_from_parents(matrix, "3", 0.3, 1, {"1": "3", "2": "3"})
    indices = np.arange(14, dtype=np.int64)
    patterns = ((0, 1, 2),) + tuple(
        (0, 2) if ordinal % 2 else (1, 2) for ordinal in range(1, 13)
    )
    digest = hashlib.sha256()
    steps = []
    for ordinal, selected in enumerate(patterns):
        digest.update(json.dumps(selected, separators=(",", ":")).encode())
        steps.append(ActionStep(ordinal, ordinal, ordinal + 1, selected, (), (), ()))
    reports = sum(map(len, patterns))
    trace = ActionTrace(
        "event_r20", tuple(steps), reports, reports - len(patterns[0]),
        39, 0, 39, digest.hexdigest(),
    )
    return {
        "raw_values": values,
        "observed": np.ones_like(values, dtype=bool),
        "indices": indices,
        "model": model,
        "calibration": TriggerCalibration(
            {0.10: 1.0, 0.16: 1.0, 0.20: 1.0},
            {0.10: 0.10, 0.16: 0.16, 0.20: 0.20}, 100,
        ),
        "h12_trace": trace,
        "tree": tree,
        "node_ids": ("1", "2", "3"),
        "fit_availability": np.asarray((0.96, 0.92, 0.98)),
        "expected_work_weights": np.asarray((10.0, 10.0, 0.0)),
        "tolerance_c": 0.2,
        "outcome_namespace": "synthetic-structured-paid-receipt",
        "block_steps": 4,
    }


def _run(mode: str, components: int, seed: int = 7, values=None):
    fixture = _fixture()
    if values is not None:
        fixture["raw_values"] = values
    return run_structured_paid_receipt(
        mode=mode, maximum_components=components,
        transport_seed=seed, **fixture,
    )


@pytest.mark.parametrize("components", STRUCTURED_COMPONENT_COUNTS)
@pytest.mark.parametrize("mode", ("paid_receipt_ignored", "paid_receipt_visible"))
def test_structured_arm_preserves_envelope_and_exact_forward_replay(
    mode: str, components: int,
) -> None:
    result = _run(mode, components)
    assert result.privileged and not result.admission_eligible
    assert result.exact_forward_replay_verified
    assert result.maximum_components == components
    assert 1 <= result.maximum_components_observed <= components
    assert result.decoded.decoder == "full_received"
    assert result.network["feedback"]["generated_receipts"] > 0
    for row in result.step_rows:
        assert len(row.selected_nonroot) == len(row.envelope_nodes)
        assert row.selected_expected_work <= row.expected_work_allowance + 1e-7
        visible = set(row.delivered_nonroot)
        if 2 in result.source_trace.steps[row.ordinal].selected:
            visible.add(2)
        assert visible == set(np.flatnonzero(result.decoded.selected[row.ordinal]))


def _seed_pair(mode: str, components: int):
    rows = [_run(mode, components, seed) for seed in range(16)]
    for left_index, left in enumerate(rows):
        for right in rows[left_index + 1:]:
            differences = [
                index for index, (a, b) in enumerate(zip(left.step_rows, right.step_rows))
                if a.delivered_receipts != b.delivered_receipts
            ]
            if differences:
                return left, right, differences[0]
    raise AssertionError("synthetic receipts did not vary by seed")


@pytest.mark.parametrize("components", STRUCTURED_COMPONENT_COUNTS)
def test_ignored_receipt_outcomes_do_not_change_structured_actions(components: int) -> None:
    left, right, _ = _seed_pair("paid_receipt_ignored", components)
    assert left.source_trace.action_sha256 == right.source_trace.action_sha256
    assert tuple(row.selected_order for row in left.step_rows) == tuple(
        row.selected_order for row in right.step_rows
    )


@pytest.mark.parametrize("components", STRUCTURED_COMPONENT_COUNTS)
def test_visible_receipts_enter_only_at_the_next_structured_cut(components: int) -> None:
    left, right, first = _seed_pair("paid_receipt_visible", components)
    assert tuple(row.selected_order for row in left.step_rows[: first + 1]) == tuple(
        row.selected_order for row in right.step_rows[: first + 1]
    )
    assert left.posterior_state_sha256 != right.posterior_state_sha256


@pytest.mark.parametrize("components", STRUCTURED_COMPONENT_COUNTS)
def test_future_values_cannot_change_earlier_structured_actions(components: int) -> None:
    values = _fixture()["raw_values"]
    poisoned = values.copy()
    poisoned[8:] += np.asarray((900.0, -700.0, 500.0))
    for mode in ("paid_receipt_ignored", "paid_receipt_visible"):
        clean = _run(mode, components, seed=9, values=values)
        changed = _run(mode, components, seed=9, values=poisoned)
        assert tuple(row.selected_order for row in clean.step_rows[:8]) == tuple(
            row.selected_order for row in changed.step_rows[:8]
        )


def test_one_and_eight_component_representations_are_distinct() -> None:
    one = _run("paid_receipt_visible", 1, seed=3)
    eight = _run("paid_receipt_visible", 8, seed=3)
    assert one.posterior_state_sha256 != eight.posterior_state_sha256
    assert eight.maximum_components_observed > one.maximum_components_observed


def test_combined_maxima_are_after_forward_and_feedback_per_node_sum() -> None:
    result = _run("paid_receipt_visible", 8, seed=4)
    for field in ("tx_bytes", "rx_bytes", "hop_attempts", "retries"):
        assert result.network["maximum_per_node"][field] == max(
            row[field] for row in result.network["per_node"]
        )


def test_invalid_component_count_and_shifted_cut_fail_closed() -> None:
    fixture = _fixture()
    with pytest.raises(TypeError, match="inputs"):
        run_structured_paid_receipt(
            mode="paid_receipt_visible", maximum_components=3,
            transport_seed=7, **fixture,
        )
    fixture["indices"] = fixture["indices"] + 1
    with pytest.raises(ValueError, match="inputs"):
        run_structured_paid_receipt(
            mode="paid_receipt_visible", maximum_components=8,
            transport_seed=7, **fixture,
        )
