from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from autorole.experiment.persistent_signed_kernel_filter_contract import (
    load_kernel_filter_contract,
)
from autorole.experiment.persistent_signed_kernel_filter_decoder import (
    FixedKernelInnovationDecoder,
    KernelGeometry,
    build_kernel_geometry,
    decode_kernel_release,
    decode_kernel_release_for_arm,
    require_issued_kernel_decode,
    signed_round_half_even,
)
from autorole.experiment.persistent_signed_kernel_filter_evaluation import (
    evaluate_kernel_trace_bundle,
    evaluate_legal_trace_bundle,
)
from autorole.experiment.persistent_signed_kernel_filter_execution import (
    execute_kernel_trace,
    require_issued_kernel_trace,
)
from autorole.experiment.persistent_signed_kernel_filter_runtime import (
    build_public_kernel_world,
)
from autorole.experiment.persistent_signed_spatial_sketch_step_end import (
    StepEndSinkInput,
    StepEndTaskDelivery,
)
from autorole.experiment.persistent_signed_spatial_sketch_prediction import (
    ScientificPredictionRegistry,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/persistent_signed_causal_kernel_filter_train_v1.json"
SHA = "1" * 64


def _go_contract():
    document = json.loads(CONFIG.read_text(encoding="utf-8"))
    document["execution"].update({
        "tune_review_status": "go",
        "tune_authorized": True,
    })
    return load_kernel_filter_contract(
        CONFIG, snapshot_bytes=json.dumps(document).encode("utf-8")
    )


@pytest.mark.parametrize(
    ("numerator", "denominator", "expected"),
    [
        (0, 4, 0),
        (1, 2, 0),
        (3, 2, 2),
        (5, 2, 2),
        (-1, 2, 0),
        (-3, 2, -2),
        (-5, 2, -2),
        (7, 3, 2),
        (-7, 3, -2),
    ],
)
def test_signed_integer_rounding_is_exact_half_even(
    numerator: int, denominator: int, expected: int
) -> None:
    assert signed_round_half_even(numerator, denominator) == expected


def test_public_geometry_produces_deterministic_symmetric_q12_weights() -> None:
    contract = load_kernel_filter_contract(CONFIG)
    world, _, _, _ = build_public_kernel_world(contract, contract.fit_cases[0])
    geometries = tuple(
        build_kernel_geometry(contract, candidate, world)
        for candidate in contract.candidates
    )
    assert len({row.decoder_sha256 for row in geometries}) == 3
    for candidate, geometry in zip(contract.candidates, geometries):
        rebuilt = build_kernel_geometry(contract, candidate, world)
        assert rebuilt == geometry
        assert all(geometry.weights_q[node][node] == 4096 for node in range(20))
        assert all(
            geometry.weights_q[left][right] == geometry.weights_q[right][left]
            for left in range(20)
            for right in range(20)
        )


def test_fixed_decoder_uses_only_current_dto_and_reset_clears_state() -> None:
    contract = load_kernel_filter_contract(CONFIG)
    world, _, _, _ = build_public_kernel_world(contract, contract.fit_cases[0])
    geometry = build_kernel_geometry(contract, contract.candidates[1], world)
    decoder = FixedKernelInnovationDecoder(geometry)
    first = StepEndSinkInput(
        step=0,
        local_sample_q7=64,
        task_deliveries=(),
        consumer_compute_realized=True,
        local_reset=False,
        public_tree_sha256=SHA,
        public_basis_sha256=geometry.decoder_sha256,
    )
    values, contributors, age, observations = decoder.decode(first)
    assert values is not None and values[0] == 64
    assert (contributors, age, observations) == (1, 0, 1)
    second = StepEndSinkInput(
        step=1,
        local_sample_q7=None,
        task_deliveries=(StepEndTaskDelivery(
            packet_step=1,
            semantic_slot=1,
            source=1,
            payload=bytes((224,)),
            received_at_us=100_100,
        ),),
        consumer_compute_realized=True,
        local_reset=False,
        public_tree_sha256=SHA,
        public_basis_sha256=geometry.decoder_sha256,
    )
    values, contributors, age, observations = decoder.decode(second)
    assert values is not None and values[1] == -32
    assert (contributors, age, observations) == (2, 1, 1)
    reset = StepEndSinkInput(
        step=2,
        local_sample_q7=None,
        task_deliveries=(),
        consumer_compute_realized=False,
        local_reset=True,
        public_tree_sha256=SHA,
        public_basis_sha256=geometry.decoder_sha256,
    )
    assert decoder.decode(reset) == (None, 0, 0, 0)
    after = replace(reset, step=3, consumer_compute_realized=True, local_reset=False)
    assert decoder.decode(after) == (None, 0, 0, 0)


def test_sequential_negative_innovations_preserve_symmetric_scientific_q7() -> None:
    weights = tuple(
        tuple(4096 if target == source else 2048 for source in range(20))
        for target in range(20)
    )
    geometry = KernelGeometry(
        candidate_name="synthetic_symmetric_q7_boundary",
        sigma_m=1.0,
        fraction_bits=12,
        coordinate_sha256=SHA,
        weights_q=weights,
        decoder_sha256=SHA,
    )
    decoder = FixedKernelInnovationDecoder(geometry)
    sink_input = StepEndSinkInput(
        step=0,
        local_sample_q7=-127,
        task_deliveries=(StepEndTaskDelivery(
            packet_step=0,
            semantic_slot=1,
            source=1,
            payload=bytes((129,)),
            received_at_us=90_000,
        ),),
        consumer_compute_realized=True,
        local_reset=False,
        public_tree_sha256=SHA,
        public_basis_sha256=SHA,
    )
    values, contributors, age, observations = decoder.decode(sink_input)
    assert values is not None
    assert values[0] == values[1] == -127
    assert all(-127 <= value <= 127 for value in values)
    assert (contributors, age, observations) == (2, 0, 2)

    registry = ScientificPredictionRegistry(
        20, 64, tree_sha256=SHA, decoder_sha256=SHA
    )
    row = registry.append(
        sink_input,
        decoded_values_q7=values,
        contributor_count=contributors,
        maximum_contribution_age=age,
        saturated_input=False,
    )
    assert row.issued and row.values_q7 == values


def test_one_fit_release_issues_all_candidate_rows_on_the_exact_same_trace() -> None:
    contract = _go_contract()
    released = execute_kernel_trace(
        contract,
        contract.fit_cases[0],
        mode="legal_local_delta_age_same_cut",
    )
    with pytest.raises(TypeError, match="official trace-release"):
        require_issued_kernel_trace(replace(released))
    decoded = decode_kernel_release(contract, released, contract.candidates[0])
    forged = replace(decoded)
    with pytest.raises(TypeError, match="fixed-decoder-issued"):
        require_issued_kernel_decode(forged)
    bundle = evaluate_legal_trace_bundle(contract, released)
    assert [row.candidate_name for row in bundle.candidates] == [
        row.name for row in contract.candidates
    ]
    assert all(
        row.trace_binding_sha256 == bundle.control.trace_binding_sha256
        for row in bundle.candidates
    )
    assert all(
        row.prediction_availability == bundle.control.prediction_availability
        for row in bundle.candidates
    )
    assert all(
        row.requested == bundle.control.requested
        and row.realized == bundle.control.realized
        and row.transport == bundle.control.transport
        and row.latency == bundle.control.latency
        for row in bundle.candidates
    )
    assert all(
        row.primitive.actual_target_updates
        <= row.primitive.padded_target_update_budget
        == bundle.control.primitive.padded_target_update_budget
        for row in bundle.candidates
    )


def test_generic_decoder_binds_one_periodic_trace_without_actor_reexecution() -> None:
    contract = _go_contract()
    released = execute_kernel_trace(
        contract,
        contract.fit_cases[0],
        mode="periodic_round_robin_same_cut",
    )
    candidate = contract.candidates[1]
    decoded = decode_kernel_release_for_arm(
        contract,
        released,
        candidate,
        expected_arm="periodic_round_robin_same_cut",
    )
    assert decoded.trace_arm == "periodic_round_robin_same_cut"
    bundle = evaluate_kernel_trace_bundle(
        contract,
        released,
        expected_trace_arm="periodic_round_robin_same_cut",
        candidates=(candidate,),
    )
    assert bundle.trace_arm == "periodic_round_robin_same_cut"
    assert len(bundle.candidates) == 1
    assert bundle.candidates[0].trace_binding_sha256 == bundle.control.trace_binding_sha256
    with pytest.raises(ValueError, match="exact requested scalar trace"):
        decode_kernel_release_for_arm(
            contract,
            released,
            candidate,
            expected_arm="matched_direct_same_cut",
        )


def test_static_trace_completes_fixed_kernel_decode_with_symmetric_q7() -> None:
    contract = _go_contract()
    reporters = contract.direct_screen.static_candidate_reporters[0]
    released = execute_kernel_trace(
        contract,
        contract.fit_cases[0],
        mode="fit_grid_static_reporters_same_cut",
        static_reporters=reporters,
    )
    candidate = contract.candidates[1]
    decoded = decode_kernel_release_for_arm(
        contract,
        released,
        candidate,
        expected_arm="fit_grid_static_reporters_same_cut",
    )
    assert decoded.trace_arm == "fit_grid_static_reporters_same_cut"
    assert len(decoded.predictions) == 64
    assert all(
        -127 <= value <= 127
        for row in decoded.predictions
        for value in row.values_q7
    )
