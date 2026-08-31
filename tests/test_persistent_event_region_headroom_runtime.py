from __future__ import annotations

from dataclasses import asdict, replace
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autorole.experiment.persistent_event_region_headroom import (
    RESULT_ARMS,
    TARGET_ARM,
    LocalPlannerFeature,
    PlannerHopFeedback,
    PlannerMessage,
    build_case_runtime,
    load_contract,
    local_planner_feature,
)
from autorole.experiment.persistent_event_region_headroom_episode import (
    ReleasedEventEvaluation,
    _PredictionRegistry,
    build_event_handles,
    consumer_issue_realized,
)
from autorole.experiment.persistent_event_region_headroom_evaluation import (
    _route_censored_latency,
    collect_work_accounting,
    score_event_case,
)
from autorole.experiment.persistent_event_region_headroom_execution import (
    LocalNodeActor,
    PredictionRow,
    SinkDecoder,
    _power_intent_battery_cost,
)
from autorole.experiment.persistent_event_region_headroom_replay import (
    PaidActionReplay,
    ReplayStep,
    assert_no_message_replay_equivalence,
)
from autorole.sim.episode_types import ActionMask, FastDecision, PowerIntent


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "configs/experiments/persistent_event_region_headroom_train_v1.json"


@pytest.fixture(scope="module")
def contract():
    loaded = load_contract(CONTRACT)
    assert loaded.review_status == "go"
    assert loaded.scientific_run_authorized is True
    assert loaded.actual_authorized
    return loaded


@pytest.fixture(scope="module")
def pending_contract(tmp_path_factory):
    payload = json.loads(CONTRACT.read_text(encoding="utf-8"))
    payload["authorization"]["review_status"] = "pending_independent_review"
    payload["authorization"]["scientific_run_authorized"] = False
    path = tmp_path_factory.mktemp("event-runtime-authority") / "pending.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_contract(path)
    assert loaded.review_status == "pending_independent_review"
    assert loaded.scientific_run_authorized is False
    assert not loaded.actual_authorized
    return loaded


def test_local_planner_dto_cannot_receive_episode_or_all_node_context(contract) -> None:
    runtime = build_case_runtime(contract, contract.admission_cases[0])
    contexts = runtime.episode.begin_step()
    feature = local_planner_feature(contexts[0].observation)
    assert feature.current_sample_q7 is None
    assert not ({"case", "seed", "tape", "manifest", "episode"} & set(vars(feature)))
    with pytest.raises(TypeError, match="one LocalCausalObservation"):
        local_planner_feature(contexts)  # type: ignore[arg-type]


def test_rollout_facade_separates_truth_and_requires_issue_time_prediction(
    contract,
) -> None:
    rollout, evaluator = build_event_handles(
        contract, contract.admission_cases[0]
    )
    for forbidden in ("task_tape", "fault_tape", "link_tape", "manifest", "case", "seed"):
        assert not hasattr(rollout, forbidden)
    with pytest.raises(RuntimeError, match="remains sealed"):
        evaluator.release()
    rollout.begin_step()
    rollout.commit_power_intents(tuple(PowerIntent.sleeping() for _ in range(20)))
    with pytest.raises(RuntimeError, match="freeze the current prediction"):
        rollout.commit_fast_decisions(tuple(FastDecision.silent() for _ in range(20)))


def _zero_prediction(step: int) -> PredictionRow:
    return PredictionRow(
        target_step=step, issued_cut=f"post_sense:{step}", consumer=0,
        consumer_available=True, issued=True, application_age=0,
        presence_probability=0.0, region_probability=(0.0,) * 20,
        center_m=(0.0, 0.0),
    )


def test_pending_complete_rollout_cannot_release_scientific_evaluation(
    pending_contract,
) -> None:
    rollout, evaluator = build_event_handles(
        pending_contract, pending_contract.admission_cases[0]
    )
    while rollout.phase != "complete":
        rollout.begin_step()
        rollout.commit_power_intents(tuple(PowerIntent.sleeping() for _ in range(20)))
        step = rollout.step
        rollout.freeze_consumer_prediction(lambda step=step: _zero_prediction(step))
        rollout.commit_fast_decisions(tuple(FastDecision.silent() for _ in range(20)))
    with pytest.raises(RuntimeError, match="review_status=go"):
        evaluator.release()


def _feature(
    node: int, step: int, *, previous: int | None = None,
    current: int | None = None, messages=(), local_reset: bool = False,
    feedback=(), phase: str | None = None, battery: int = 96,
) -> LocalPlannerFeature:
    return LocalPlannerFeature(
        node_id=node, step=step,
        phase=phase or ("post_sense" if current is not None else "pre_sense"),
        battery_units=battery, previous_sample_q7=previous,
        previous_sample_age=None if previous is None else 1,
        current_sample_q7=current, local_reset=local_reset,
        messages=tuple(messages), hop_feedback=tuple(feedback),
    )


def _mask() -> ActionMask:
    return ActionMask(
        can_sleep=True, can_sense=True, compute_tiers=("none", "tiny"),
        can_radio=True, can_transmit=True, can_relay=True,
        max_listen_us=100000, max_payload_bytes=4, max_hops=3,
    )


def _hop_feedback(
    packet_step: int, *, owner: int = 1, src: int | None = None,
    semantic_slot: int | None = None, acknowledged: bool = False,
) -> PlannerHopFeedback:
    source = owner if src is None else src
    slot = owner if semantic_slot is None else semantic_slot
    return PlannerHopFeedback(
        packet_step=packet_step, semantic_slot=slot, packet_class="task",
        src=source, dst=0, node=owner, next_hop=0, path_hop=0,
        acknowledged=acknowledged, available_step=packet_step + 1, age_steps=0,
    )


def test_node_actors_are_independent_order_invariant_and_fail_poison() -> None:
    def actors():
        return {
            node: LocalNodeActor(
                node, "matched_direct", threshold_q7=32,
                static_reporters=(1, 2, 3, 4, 5), route_hops_to_sink=1,
            ) for node in (1, 2)
        }

    features = {1: _feature(1, 0), 2: _feature(2, 0)}
    first, second = actors(), actors()
    left = {node: first[node].choose_power(features[node], _mask()) for node in (1, 2)}
    right = {node: second[node].choose_power(features[node], _mask()) for node in (2, 1)}
    assert left == right
    role_before = first[1].role
    first[2].choose_power(_feature(2, 1, previous=100, local_reset=True), _mask())
    assert first[1].role == role_before
    assert not ({"case", "seed", "tape", "manifest", "runtime"} & set(vars(first[1])))
    with pytest.raises(TypeError, match="own LocalPlannerFeature"):
        first[1].choose_power(SimpleNamespace(node_id=1), _mask())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="actor arm"):
        LocalNodeActor(
            1, "no_messages", threshold_q7=32,
            static_reporters=(1, 2, 3, 4, 5), route_hops_to_sink=1,
        )


def test_actor_affordability_uses_only_successfully_committed_previous_intent() -> None:
    def actor() -> LocalNodeActor:
        return LocalNodeActor(
            1, TARGET_ARM, threshold_q7=32,
            static_reporters=(1, 2, 3, 4, 5), route_hops_to_sink=1,
        )

    uncommitted = actor()
    first = uncommitted.choose_power(
        _feature(1, 0, local_reset=True), _mask(),
    )
    assert not first.sleep
    assert uncommitted.choose_power(
        _feature(1, 1, battery=12), _mask(),
    ) == PowerIntent.sleeping()

    committed = actor()
    first = committed.choose_power(
        _feature(1, 0, local_reset=True), _mask(),
    )
    committed.commit_power(0, first)
    held = committed.choose_power(_feature(1, 1, battery=12), _mask())
    assert not held.sleep
    committed.commit_power(1, held)
    assert committed.choose_power(
        _feature(1, 2, battery=14, local_reset=True), _mask(),
    ) == PowerIntent.sleeping()


def test_actor_fails_at_pre_sense_when_even_sleep_transition_is_unaffordable() -> None:
    actor = LocalNodeActor(
        1, TARGET_ARM, threshold_q7=32,
        static_reporters=(1, 2, 3, 4, 5), route_hops_to_sink=1,
    )
    active = actor.choose_power(_feature(1, 0, local_reset=True), _mask())
    actor.commit_power(0, active)
    sleeping_only = ActionMask(
        can_sleep=True, can_sense=False, compute_tiers=("none",),
        can_radio=False, can_transmit=False, can_relay=False,
        max_listen_us=0, max_payload_bytes=0, max_hops=0,
    )
    pre = _feature(1, 1, battery=0)
    assert pre.phase == "pre_sense" and pre.current_sample_q7 is None
    with pytest.raises(ValueError, match="before current truth"):
        actor.choose_power(pre, sleeping_only)


@pytest.mark.parametrize("arm", RESULT_ARMS[:-1])
def test_recomputed_arms_clear_bounded_admission_1_battery_risk(
    contract, arm: str,
) -> None:
    rollout, _evaluator = build_event_handles(
        contract, contract.admission_cases[0]
    )
    actors = tuple(
        LocalNodeActor(
            node, arm, threshold_q7=32,
            static_reporters=(0, 2, 19, 13, 15),
            route_hops_to_sink=rollout.route_hops_to_sink[node],
        )
        for node in range(20)
    )
    decoder = SinkDecoder(rollout.positions_m, threshold_q7=32)
    previous = [PowerIntent.sleeping() for _ in range(20)]
    saw_regression_cut = False
    while rollout.phase != "complete":
        step = rollout.step
        pre = rollout.begin_step()
        for node, context in enumerate(pre):
            if context.observation.local_reset:
                previous[node] = PowerIntent.sleeping()
        intents = tuple(
            actor.choose_power(
                local_planner_feature(pre[node].observation), pre[node].action_mask,
            )
            for node, actor in enumerate(actors)
        )
        if arm == TARGET_ARM and step == 13:
            context = pre[1]
            desired = PowerIntent(
                sleep=False, sense=True, compute_tier="tiny", radio_on=True,
                listen_us=70000, relay_ready=True, hop_limit=3,
            )
            assert context.observation.battery_units == 7
            assert context.action_mask.max_listen_us == 70000
            assert previous[1].listen_us == 100000
            assert _power_intent_battery_cost(desired, previous[1]) == 12
            assert intents[1] == PowerIntent.sleeping()
            saw_regression_cut = True
        post = rollout.commit_power_intents(intents)
        for actor, intent in zip(actors, intents, strict=True):
            actor.commit_power(step, intent)
        sink = local_planner_feature(post[0].observation)
        rollout.freeze_consumer_prediction(lambda sink=sink: decoder.predict(sink))
        decisions = tuple(
            actor.choose_fast(
                local_planner_feature(post[node].observation),
                post[node].action_mask, intents[node],
            )
            for node, actor in enumerate(actors)
        )
        receipt = rollout.commit_fast_decisions(decisions)
        for actor, decision in zip(actors, decisions, strict=True):
            actor.commit_fast(receipt.step, decision)
        previous[:] = intents
    assert saw_regression_cut == (arm == TARGET_ARM)
    assert rollout.phase == "complete"


def test_s8_local_history_reprobes_at_0_6_12_and_denied_send_stays_due() -> None:
    actor = LocalNodeActor(
        1, "legal_heuristic", threshold_q7=32,
        static_reporters=(1, 2, 3, 4, 5), route_hops_to_sink=1,
    )
    attempts = []
    for step in range(13):
        intent = actor.choose_power(_feature(1, step, previous=0), _mask())
        decision = actor.choose_fast(
            _feature(1, step, previous=0, current=0), _mask(), intent,
        )
        if decision.transmit:
            attempts.append(step)
        actor.commit_fast(step, decision)
    assert attempts == [0, 6, 12]

    denied_actor = LocalNodeActor(
        1, "legal_heuristic", threshold_q7=32,
        static_reporters=(1, 2, 3, 4, 5), route_hops_to_sink=1,
    )
    denied = replace(_mask(), can_transmit=False, can_relay=False)
    intent = denied_actor.choose_power(_feature(1, 0, previous=0), denied)
    decision = denied_actor.choose_fast(
        _feature(1, 0, previous=0, current=0), denied, intent,
    )
    assert not decision.transmit and denied_actor.delivery_history.probe_age == 6
    denied_actor.commit_fast(0, decision)
    denied_actor.choose_power(_feature(1, 1, previous=0), _mask())
    assert denied_actor.role == "reporter" and denied_actor.delivery_history.probe_age == 7


def test_s8_posterior_accepts_only_exact_own_t_plus_one_hop_and_reset_clears() -> None:
    def actor() -> LocalNodeActor:
        return LocalNodeActor(
            1, "legal_heuristic", threshold_q7=32,
            static_reporters=(1, 2, 3, 4, 5), route_hops_to_sink=1,
        )

    own, peer = actor(), actor()
    for current in (own, peer):
        intent = current.choose_power(_feature(1, 0, previous=100), _mask())
        decision = current.choose_fast(
            _feature(1, 0, previous=100, current=100), _mask(), intent,
        )
        current.commit_fast(0, decision)
    own_feedback = _hop_feedback(0)
    peer_relay_feedback = _hop_feedback(0, src=2, semantic_slot=2)
    for current, feedback in ((own, own_feedback), (peer, peer_relay_feedback)):
        intent = current.choose_power(
            _feature(1, 1, previous=100, feedback=(feedback,)), _mask(),
        )
        decision = current.choose_fast(
            _feature(1, 1, previous=100, current=100), _mask(), intent,
        )
        current.commit_fast(1, decision)
    own.choose_power(
        _feature(1, 2, previous=100, feedback=(_hop_feedback(1),)), _mask(),
    )
    peer.choose_power(
        _feature(
            1, 2, previous=100,
            feedback=(_hop_feedback(1, src=2, semantic_slot=2),),
        ),
        _mask(),
    )
    assert own.delivery_history.fault_posterior > peer.delivery_history.fault_posterior
    with pytest.raises(ValueError, match="duplicate causal keys"):
        _feature(
            1, 3, previous=100,
            feedback=(_hop_feedback(2), _hop_feedback(2)),
        )
    own.choose_power(_feature(1, 3, previous=100, local_reset=True), _mask())
    assert own.delivery_history.fault_posterior == 0.0
    assert own.delivery_history.probe_age == 6 and own.role == "reporter"
    with pytest.raises(ValueError, match="single-node causal cut"):
        _feature(1, 4, current=10, phase="pre_sense")


def test_no_messages_is_exact_target_replay_and_retry_regression_fails(contract) -> None:
    sleeping = tuple(PowerIntent.sleeping() for _ in range(20))
    silent = tuple(FastDecision.silent() for _ in range(20))
    replay = PaidActionReplay(
        contract.document_sha256, "admission_1",
        tuple(ReplayStep(step, sleeping, silent) for step in range(64)),
    )
    replay.require_binding(contract.document_sha256, "admission_1")
    target = {
        "arm": "paid_h3_persistent", "case_id": "admission_1",
        "episode_manifest": {"transport_seed": 7},
        "action_trace_sha256": replay.sha256,
        "transport_trace_sha256": "a" * 64,
        "accounting": {
            "realized_logical": {"origin_payload_bytes": 4},
            "retry_inclusive_transport": {"retry_attempts": 2},
        },
        "score": {"primary_loss": 0.2},
    }
    intervention = {
        **target, "arm": "no_messages", "score": {"primary_loss": 0.8},
    }
    assert_no_message_replay_equivalence(target, intervention)
    retries_changed = {
        **intervention,
        "accounting": {
            "realized_logical": {"origin_payload_bytes": 4},
            "retry_inclusive_transport": {"retry_attempts": 3},
        },
    }
    with pytest.raises(ValueError, match="replay-locked accounting"):
        assert_no_message_replay_equivalence(target, retries_changed)


def test_sink_prediction_is_issue_time_frozen_and_later_mail_only_changes_future() -> None:
    positions = np.stack((np.arange(20), np.arange(20)), axis=1).astype(np.float64)
    decoder = SinkDecoder(positions, threshold_q7=32)
    row0 = decoder.predict(_feature(0, 0, current=0))
    frozen = asdict(row0)
    message = PlannerMessage(
        packet_step=0, semantic_slot=1, packet_class="task", sender=1,
        receiver=0, available_step=1, age_steps=0,
        payload=bytes((1, 1, 100, 0)),
    )
    row1 = decoder.predict(_feature(0, 1, current=0, messages=(message,)))
    assert asdict(row0) == frozen
    assert row1.region_probability[1] > row0.region_probability[1]
    assert row0.target_step == 0 and row0.issued_cut == "post_sense:0" and row0.consumer == 0
    assert row0.consumer_available and row0.issued and row0.application_age == 0
    registry = _PredictionRegistry(2)
    with pytest.raises(RuntimeError, match="no matching frozen"):
        registry.mark_committed(0)
    registry.freeze(row0, step=0, phase="post_sense")
    registry.mark_committed(0)
    with pytest.raises(RuntimeError, match="incomplete"):
        registry.complete()


def test_sink_outage_never_calls_decoder_and_holds_only_committed_application() -> None:
    registry = _PredictionRegistry(4)
    first = _zero_prediction(0)
    registry.freeze(first, step=0, phase="post_sense")
    registry.mark_committed(0)
    called = False

    def forbidden() -> PredictionRow:
        nonlocal called
        called = True
        raise AssertionError("offline sink decoder ran")

    held1 = registry.freeze_consumer(
        forbidden, consumer_available=False, step=1, phase="post_sense"
    )
    assert not called and not held1.consumer_available and not held1.issued
    assert held1.issued_cut is None and held1.application_age == 1
    assert held1.presence_probability == first.presence_probability
    registry.mark_committed(1)
    held2 = registry.freeze_consumer(
        forbidden, consumer_available=False, step=2, phase="post_sense"
    )
    assert held2.application_age == 2 and not called
    empty = _PredictionRegistry(1).freeze_consumer(
        forbidden, consumer_available=False, step=0, phase="post_sense"
    )
    assert empty.presence_probability == 0.0 and empty.region_probability == (0.0,) * 20
    assert empty.center_m == (0.0, 0.0) and empty.application_age == 1


def test_sink_recovery_reset_precedes_compute_denial_and_clears_every_cache() -> None:
    positions = np.stack((np.arange(20), np.arange(20)), axis=1).astype(np.float64)
    decoder = SinkDecoder(positions, threshold_q7=32)
    message = PlannerMessage(
        packet_step=0, semantic_slot=1, packet_class="task", sender=1,
        receiver=0, available_step=1, age_steps=0,
        payload=bytes((1, 1, 100, 0)),
    )
    before = decoder.predict(_feature(0, 1, current=0, messages=(message,)))
    assert before.region_probability[1] > 0.0
    decoder.reset()
    called = False

    def denied_recovery() -> PredictionRow:
        nonlocal called
        called = True
        return decoder.predict(_feature(0, 1, phase="post_sense"))

    held = _PredictionRegistry(1).freeze_consumer(
        denied_recovery, consumer_available=False, step=0, phase="post_sense"
    )
    assert not called and not held.issued
    later = decoder.predict(_feature(0, 2, current=0))
    assert later.region_probability[1] == 0.0
    assert later.center_m == tuple(float(value) for value in np.mean(positions, axis=0))


def test_event_score_locks_task_availability_and_every_task_denominator(
    contract,
) -> None:
    runtime = build_case_runtime(contract, contract.admission_cases[0])
    tape = runtime.task_tape
    rollout, evaluator = build_event_handles(contract, contract.admission_cases[0])
    while rollout.phase != "complete":
        pre = rollout.begin_step()
        intents = [PowerIntent.sleeping() for _ in range(20)]
        if rollout.step % 7 and "tiny" in pre[0].action_mask.compute_tiers:
            intents[0] = PowerIntent(
                sleep=False, sense=False, compute_tier="tiny", radio_on=False,
                listen_us=0, relay_ready=False, hop_limit=0,
            )
        rollout.commit_power_intents(tuple(intents))
        step = rollout.step

        def truth_row(step=step) -> PredictionRow:
            return PredictionRow(
                target_step=step, issued_cut=f"post_sense:{step}", consumer=0,
                consumer_available=True, issued=True, application_age=0,
                presence_probability=float(tape.event_active[step]),
                region_probability=tuple(float(value) for value in tape.event_region[step]),
                center_m=tuple(float(value) for value in tape.event_centers_m[step]),
            )

        rollout.freeze_consumer_prediction(truth_row)
        rollout.commit_fast_decisions(tuple(FastDecision.silent() for _ in range(20)))
    released = evaluator.release()
    results = released.results
    result = score_event_case(contract, released)
    with pytest.raises(ValueError, match="evaluator-issued release capability"):
        score_event_case(contract, replace(released, contract_sha256="f" * 64))
    with pytest.raises(ValueError, match="environment/spec identity"):
        replace(released, case_id="admission_2")
    expected_failures = sum(not consumer_issue_realized(row) for row in results)
    assert result["task_availability"]["failed_target_steps"] == expected_failures
    assert result["task_availability"]["target_steps"] == 64
    assert result["full_denominators"] == {
        "presence_steps": 64, "node_region_values": 64 * 20,
        "iou_all_steps": 64,
        "iou_active_steps": int(np.count_nonzero(tape.event_active)),
        "localization_active_steps": int(np.count_nonzero(tape.event_active)),
        "sensor_recovery_intervals": 2, "node_recovery_intervals": 1,
        "link_recovery_intervals": 1, "task_availability_steps": 64,
    }
    with pytest.raises(ValueError, match="evaluator-issued release capability"):
        collect_work_accounting(replace(released, results=tuple(reversed(results))))
    with pytest.raises(ValueError, match="environment/spec identity"):
        replace(released, episode_spec_sha256="f" * 64)
    with pytest.raises(ValueError, match="environment/spec identity"):
        replace(released, step_duration_us=99999)


def test_released_truth_bundle_cannot_be_hand_built_or_copied_before_scoring(
    contract,
) -> None:
    poison = SimpleNamespace()
    with pytest.raises(TypeError, match="only be issued by SealedEventEvaluator"):
        ReleasedEventEvaluation(
            _issuer=object(), case_id="admission_1",
            contract_sha256=contract.document_sha256,
            extent_m=(1.0, 1.0), task_tape=poison, fault_tape=poison,
            link_tape=poison, expected_recovery_intervals=(1, 1, 1),
            predictions=(), results=(), environment_json="{}",
            environment_sha256="0" * 64, episode_spec_sha256="0" * 64,
            step_duration_us=100000,
        )


def test_latency_censor_is_sealed_and_distinguishes_deadline_success_from_failure() -> None:
    success = SimpleNamespace(
        receiver_delivered=True, receiver_delivery_time_us=110000,
    )
    failure = SimpleNamespace(
        receiver_delivered=False, receiver_delivery_time_us=None,
    )
    assert _route_censored_latency(
        success, start_time_us=10000, deadline_us=100000
    ) == 100000
    assert _route_censored_latency(
        failure, start_time_us=10000, deadline_us=100000
    ) == 100001
    assert tuple(inspect.signature(collect_work_accounting).parameters) == ("released",)


def test_runtime_file_remains_below_six_hundred_lines() -> None:
    assert len(Path(__file__).read_text(encoding="utf-8").splitlines()) < 600
