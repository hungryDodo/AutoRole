from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from autorole.experiment.persistent_signed_spatial_sketch_basis import (
    FixedSpatialSketchDecoder,
    build_fixed_geometry_basis,
)
from autorole.experiment.persistent_signed_spatial_sketch_codec import (
    IntegerLinearSketchCodec,
    SketchSpec,
)
from autorole.experiment.persistent_signed_spatial_sketch_contract import (
    load_spatial_sketch_contract,
)
from autorole.experiment.persistent_signed_spatial_sketch_execution import (
    execute_direct_case,
    execute_engineering_direct_case,
)
import autorole.experiment.persistent_signed_spatial_sketch_runtime as spatial_runtime
from autorole.experiment.persistent_signed_spatial_sketch_policy import (
    DirectNodeRole,
    affordable_power_intent,
)
from autorole.experiment.persistent_signed_spatial_sketch_prediction import (
    ScientificPredictionRegistry,
)
from autorole.experiment.persistent_signed_spatial_sketch_step_end import (
    StepEndSinkInput,
)
from autorole.sim.physical_world import PhysicalWorld, PhysicalWorldSpec
from autorole.sim.episode_types import (
    ActionMask,
    LocalCausalObservation,
    PowerIntent,
    PreSenseContext,
    ResourceState,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/persistent_signed_step_end_spatial_sketch_train_v1.json"
SHA = "0" * 64


def test_fixed_public_bases_match_candidate_shapes_and_coordinate_identity() -> None:
    contract = load_spatial_sketch_contract(CONFIG)
    world = PhysicalWorld.generate(PhysicalWorldSpec(node_count=20, layout_seed=821001))
    hashes = []
    for candidate in contract.direct_candidates:
        basis = build_fixed_geometry_basis(candidate, world)
        assert basis.node_count == 20
        assert basis.component_count == candidate.component_count
        assert basis.coordinate_sha256 == world.coordinate_sha256
        assert all(len(row) == candidate.component_count for row in basis.basis_q)
        hashes.append(basis.basis_sha256)
    assert len(set(hashes)) == 3


def test_full_poly_sketch_is_deterministic_and_beats_zero_on_a_linear_field() -> None:
    contract = load_spatial_sketch_contract(CONFIG)
    candidate = contract.direct_candidates[0]
    world = PhysicalWorld.generate(PhysicalWorldSpec(node_count=20, layout_seed=17))
    basis = build_fixed_geometry_basis(candidate, world)
    codec = IntegerLinearSketchCodec(SketchSpec(component_count=4, node_count=20))
    decoder = FixedSpatialSketchDecoder(basis, codec)
    scale = basis.scale
    truth = tuple(
        max(-127, min(127, round(sum(
            value * coefficient / scale
            for value, coefficient in zip(row, (24, 11, -7, 4))
        ))))
        for row in basis.basis_q
    )
    frames = tuple(
        codec.local_frame(
            node=node, source_step=0, source_depth=1, reset_epoch=0,
            contribution_age=0,
            components=decoder.local_components(node, truth[node]),
        )
        for node in range(20)
    )
    folded = codec.fold_direct_step_end(
        replace(frames[0], source_depth=0),
        tuple((node, frames[node]) for node in range(1, 20)),
        sink_node=0,
        source_depths=(0,) + (1,) * 19,
        source_step=0,
        reset_epoch=0,
    )
    prediction = decoder.decode_frame(folded)
    assert prediction == decoder.decode_frame(folded)
    assert sum((p - y) ** 2 for p, y in zip(prediction, truth)) < sum(y * y for y in truth)


def test_sink_whole_intent_uses_exact_battery_projection_or_sleeps() -> None:
    contract = load_spatial_sketch_contract(CONFIG)
    resource = ResourceState(8, 32, 760_000, 0, 0, 0, 3)
    mask = ActionMask(True, True, ("none", "tiny", "rich"), True, False, False, 95_000, 0, 3)
    role = DirectNodeRole(0, 0, True, False, False)
    def context(battery: int) -> PreSenseContext:
        observation = LocalCausalObservation(
            node_id=0, step=0, phase="pre_sense", resource_state=resource,
            battery_units=battery, previous_sample_q7=None,
            previous_sample_age=None, local_reset=True,
        )
        return PreSenseContext(observation, mask)
    assert affordable_power_intent(
        role, context(5), contract,
        previous_requested_intent=PowerIntent.sleeping(),
    ).sleep
    desired = affordable_power_intent(
        role, context(6), contract,
        previous_requested_intent=PowerIntent.sleeping(),
    )
    assert desired.sense and desired.compute_tier == "rich" and desired.radio_on
def test_scientific_registry_holds_then_issues_exact_twenty_values() -> None:
    registry = ScientificPredictionRegistry(20, 64, tree_sha256=SHA, decoder_sha256=SHA)
    held = registry.append(
        StepEndSinkInput(0, None, (), False, False, SHA, SHA),
        decoded_values_q7=None,
        contributor_count=0,
        maximum_contribution_age=0,
        saturated_input=False,
    )
    assert not held.issued and held.application_age_steps == 1
    issued = registry.append(
        StepEndSinkInput(1, 3, (), True, False, SHA, SHA),
        decoded_values_q7=(3,) * 20,
        contributor_count=1,
        maximum_contribution_age=0,
        saturated_input=False,
    )
    assert issued.issued and issued.values_q7 == (3,) * 20
    with pytest.raises(ValueError, match="one signed Q7 value per node"):
        registry.append(
            StepEndSinkInput(2, 3, (), True, False, SHA, SHA),
            decoded_values_q7=(3,) * 19,
            contributor_count=1,
            maximum_contribution_age=0,
            saturated_input=False,
        )


@pytest.mark.parametrize("candidate_index", (0, 1, 2))
def test_each_candidate_completes_without_releasing_or_scoring_evaluator_truth(
    candidate_index: int,
) -> None:
    contract = load_spatial_sketch_contract(CONFIG)
    candidate = contract.direct_candidates[candidate_index]
    smoke = execute_engineering_direct_case(
        contract, contract.fit_cases[0], mode="spatial_candidate", candidate=candidate,
    )
    assert smoke.case_id == "fit_0"
    assert smoke.candidate_name == candidate.name
    assert smoke.completed_steps == 64
    assert not smoke.scientific_evidence and not smoke.admission_eligible


@pytest.mark.parametrize(
    "mode",
    (
        "matched_direct_same_cut",
        "fit_grid_static_reporters_same_cut",
        "periodic_round_robin_same_cut",
        "legal_local_delta_age_same_cut",
    ),
)
def test_each_control_completes_as_an_unscored_engineering_smoke(mode: str) -> None:
    contract = load_spatial_sketch_contract(CONFIG)
    static = (
        contract.direct_screen.static_candidate_reporters[0]
        if mode == "fit_grid_static_reporters_same_cut" else None
    )
    smoke = execute_engineering_direct_case(
        contract,
        contract.fit_cases[0],
        mode=mode,  # type: ignore[arg-type]
        static_reporters=static,
    )
    assert smoke.completed_steps == 64 and not smoke.scientific_evidence


def test_pending_contract_cannot_execute_scored_case(tmp_path: Path) -> None:
    document = json.loads(CONFIG.read_text(encoding="utf-8"))
    document["execution"]["tune_screen_review_status"] = "pending_independent_review"
    document["execution"]["tune_screen_authorized"] = False
    path = tmp_path / "pending.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    pending = load_spatial_sketch_contract(path)
    with pytest.raises(RuntimeError, match="tune-screen GO"):
        execute_direct_case(
            pending,
            pending.tune_cases[0],
            mode="spatial_candidate",
            candidate=pending.direct_candidates[0],
        )


def test_admission_case_cannot_materialize_before_separate_authority(
    monkeypatch,
) -> None:
    contract = load_spatial_sketch_contract(CONFIG)
    for name in (
        "generate_signed_multi_event_tape",
        "generate_persistent_fault_tape",
        "generate_persistent_link_availability_tape",
        "generate_persistent_resource_tape",
    ):
        monkeypatch.setattr(
            spatial_runtime,
            name,
            lambda *args, _name=name, **kwargs: pytest.fail(
                f"sealed admission invoked {_name}"
            ),
        )
    with pytest.raises(RuntimeError, match="separate admission GO"):
        spatial_runtime.build_spatial_episode(
            contract,
            contract.admission_cases[0],
            arm_name="selected_spatial_sketch_direct_same_cut",
            candidate=contract.direct_candidates[0],
        )
