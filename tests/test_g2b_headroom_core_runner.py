"""Policy, metric, schedule, and unbound-result attacks for G2b headroom."""

from dataclasses import replace
from hashlib import sha256
import math

import pytest

from autorole.experiment.g2b_headroom_core import (
    CANDIDATE_ID,
    REFERENCE_IDS,
    EpisodeOutcome,
    initial_ewma_state,
    policy_actions,
    recompute_unbound_preflight,
    validate_unbound_report,
)
from autorole.experiment.g2b_persistent_fault_simulator import generate_episode_schedule
from autorole.experiment.g2b_persistent_fault_simulator_ledger import ScheduleBinding
from autorole.experiment.g2b_persistent_fault_simulator_runtime import G2BEpisodeRuntime


def _hash(label: str) -> str:
    return sha256(label.encode()).hexdigest()


def _binding(seed: int, episode: int, *, no_fault: bool = False) -> ScheduleBinding:
    common = {
        "phase": "preflight",
        "seed": seed,
        "episode_id": episode,
        "scene_schedule_sha256": _hash(f"scene:{seed}:{episode}"),
        "link_schedule_sha256": _hash(f"link:{seed}:{episode}"),
        "policy_schedule_sha256": _hash(f"policy:{seed}:{episode}"),
        "graph_sha256": _hash("graph"),
        "route_table_sha256": _hash("routes"),
    }
    fault = _hash(f"fault:{seed}:{episode}:{no_fault}")
    return ScheduleBinding(
        **common,
        fault_schedule_sha256=fault,
        environment_schedule_sha256=_hash(f"environment:{seed}:{episode}:{no_fault}"),
    )


def _xy_for_loss(loss: float) -> tuple[tuple[float, float], ...]:
    return ((math.sqrt(2.0 * loss), 0.0),) * 256


def _episode(method: str, seed: int, episode: int) -> EpisodeOutcome:
    fault = "no_fault" if episode % 3 == 0 else (
        "persistent_sensor_dropout" if episode % 3 == 1 else "persistent_link_impairment"
    )
    loss = {
        REFERENCE_IDS[0]: 0.20,
        REFERENCE_IDS[1]: 0.18,
        CANDIDATE_ID: 0.10,
    }[method]
    raw_cost = 10 if method != REFERENCE_IDS[1] else 12
    counterfactual = None if fault == "no_fault" else _xy_for_loss(0.0)
    return EpisodeOutcome(
        method_id=method,
        binding=_binding(seed, episode),
        fault_class=fault,
        common_counterfactual_sha256=_hash(f"common:{seed}:{episode}"),
        truth_xy=((0.0, 0.0),) * 256,
        estimate_xy=_xy_for_loss(loss),
        no_fault_binding=None if counterfactual is None else _binding(seed, episode, no_fault=True),
        no_fault_truth_xy=None if counterfactual is None else ((0.0, 0.0),) * 256,
        no_fault_estimate_xy=counterfactual,
        raw_costs={name: raw_cost for name in (
            "tx_byte_hop", "rx_byte_hop", "listen_time_us", "retry_attempt",
            "decision_latency_us", "compute_cycles", "sense_operation", "role_switch_l1",
        )},
        runtime_event_sha256=_hash(f"event:{method}:{seed}:{episode}"),
        executed_action_sha256=_hash(f"action:{method}:{seed}:{episode}"),
    )


def _episodes() -> tuple[EpisodeOutcome, ...]:
    return tuple(
        _episode(method, seed, episode)
        for method in (*REFERENCE_IDS, CANDIDATE_ID)
        for seed in (101, 103, 107)
        for episode in range(32)
    )


def test_static_and_ewma_policies_are_h1_actor_legal_and_causal() -> None:
    schedule = generate_episode_schedule(phase="preflight", seed=101, episode_id=0)
    observations = G2BEpisodeRuntime(schedule).observe()
    static, state, path = policy_actions(
        REFERENCE_IDS[0], observations, state=None
    )
    assert path == "p24"
    assert state is None
    assert static[4].query == "p24" and static[4].sense and static[4].fuse
    assert all(not action.relay for action in static)

    before = initial_ewma_state()
    candidate, after, selected = policy_actions(CANDIDATE_ID, observations, state=before)
    assert selected == "p24"
    assert after.last_selected_path == "p24"
    assert candidate[4].query == "p24"
    assert all(not action.relay for action in candidate)


def test_unbound_core_recomputes_all_metrics_normalizers_and_both_references() -> None:
    episodes = _episodes()
    report = recompute_unbound_preflight(episodes)
    assert report["schema"] == "autorole.g2b-headroom-unbound.v1"
    assert report["evidence_state"] == "unbound_not_executable"
    assert report["execute_authorized"] is False
    assert report["headroom_established"] is False
    assert report["episode_count"] == 288
    assert tuple(report["comparisons"]) == REFERENCE_IDS
    assert all(row["gate"]["all_conjuncts"] for row in report["comparisons"].values())
    assert report["all_references_pass_unbound"] is True
    for reference in REFERENCE_IDS:
        comparison = report["comparisons"][reference]
        assert comparison["task"]["relative_improvement"] >= 0.08
        assert comparison["recovery"]["relative_improvement"] >= 0.10
        assert comparison["joint_seed_wins"] == 3
        assert comparison["cost"]["aggregate_increase"] <= 0.02
        assert set(comparison["cost"]["normalizer"]) == set(episodes[0].raw_costs)
    validate_unbound_report(episodes, report)


def test_reference_schedule_and_cost_attacks_fail_closed() -> None:
    episodes = list(_episodes())
    candidate_index = next(i for i, row in enumerate(episodes) if row.method_id == CANDIDATE_ID)
    binding = episodes[candidate_index].binding
    episodes[candidate_index] = replace(
        episodes[candidate_index],
        binding=replace(binding, scene_schedule_sha256=_hash("forged-scene")),
    )
    with pytest.raises(ValueError, match="matched schedule"):
        recompute_unbound_preflight(tuple(episodes))

    with pytest.raises(ValueError, match="raw cost"):
        replace(_episodes()[0], raw_costs=_episodes()[0].raw_costs | {"compute_cycles": -1})


def test_resigned_no_fault_truth_attack_is_rejected_before_recovery_metrics() -> None:
    faulted = next(row for row in _episodes() if row.fault_class != "no_fault")
    altered_truth = ((1.0, 1.0),) + faulted.no_fault_truth_xy[1:]
    with pytest.raises(ValueError, match="same source truth"):
        replace(faulted, no_fault_truth_xy=altered_truth)


def test_action_metric_reference_and_result_forgery_are_rejected() -> None:
    episodes = _episodes()
    with pytest.raises(ValueError, match="SHA-256"):
        replace(episodes[0], executed_action_sha256="0" * 63)

    report = recompute_unbound_preflight(episodes)
    forged = dict(report)
    forged["headroom_established"] = True
    with pytest.raises(ValueError, match="unbound report"):
        validate_unbound_report(episodes, forged)

    forged = dict(report)
    forged["comparisons"] = dict(report["comparisons"])
    first = REFERENCE_IDS[0]
    forged["comparisons"][first] = dict(forged["comparisons"][first])
    forged["comparisons"][first]["joint_seed_wins"] = 0
    with pytest.raises(ValueError, match="unbound report"):
        validate_unbound_report(episodes, forged)
