"""Unscored readiness and paid-seam smoke for event-region headroom."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from autorole.experiment.persistent_event_region_headroom import (
    CaseRuntime,
    EventHeadroomContract,
    build_case_runtime,
)
from autorole.sim.episode_types import FastDecision, PowerIntent


@dataclass(frozen=True)
class EngineeringSmokeResult:
    """Unscored seam evidence that cannot be passed to the admission evaluator."""

    path: tuple[int, ...]
    packet_step: int
    message_available_step: int
    feedback_records: int
    receipt: dict[str, object]
    paid_sample: bool = field(init=False, default=True)
    relay_hops: int = field(init=False, default=1)
    evaluator_truth_released: bool = field(init=False, default=False)
    admission_eligible: bool = field(init=False, default=False)
    scientific_run: bool = field(init=False, default=False)


def dry_run_plan(contract: EventHeadroomContract) -> dict[str, object]:
    """Construct declared tapes and execute one unscored relay/message/ACK smoke."""

    rosters = []
    for case in contract.all_cases:
        runtime = build_case_runtime(contract, case)
        rosters.append({
            "case_id": case.case_id, "split": case.split,
            "task_tape_sha256": runtime.task_tape.tape_sha256,
            "graph_sha256": runtime.episode.graph.graph_sha256,
        })
    smoke = _dry_run_seam_smoke(
        build_case_runtime(contract, contract.admission_cases[0])
    )
    return {
        "schema": "autorole.persistent-event-region-headroom-dry-run.v1",
        "contract_id": contract.contract_id,
        "contract_sha256": contract.document_sha256,
        "ready": True, "scientific_run": False, "writes_output": False,
        "fit_cases": 4, "tune_cases": 2, "admission_cases": 6,
        "fresh_cases_opened": False, "learner": False, "hardware": False,
        "case_manifests": rosters, "seam_smoke": asdict(smoke),
    }


def _route_hops_to_sink(runtime: CaseRuntime) -> tuple[int, ...]:
    neighbors = runtime.episode.graph.topology.neighbors
    distances = [99] * 20
    distances[0] = 0
    queue = [0]
    for node in queue:
        for value in neighbors[node]:
            peer = int(value)
            if peer >= 0 and distances[peer] == 99:
                distances[peer] = distances[node] + 1
                queue.append(peer)
    if any(value > 3 for value in distances):
        raise ValueError("every actor must have a fixed H<=3 path to sink 0")
    return tuple(distances)


def _dry_run_seam_smoke(runtime: CaseRuntime) -> EngineeringSmokeResult:
    episode = runtime.episode
    hops = _route_hops_to_sink(runtime)
    source = next(node for node in range(1, 20) if hops[node] == 2)
    sink_neighbors = {
        int(value) for value in episode.graph.topology.neighbors[0] if int(value) >= 0
    }
    relay = next(
        int(value) for value in episode.graph.topology.neighbors[source]
        if int(value) in sink_neighbors
    )
    path = (source, relay, 0)
    episode.begin_step()
    intents = [PowerIntent.sleeping() for _ in range(20)]
    for node in path:
        intents[node] = PowerIntent(
            sleep=False, sense=node == source, compute_tier="tiny", radio_on=True,
            listen_us=100000, relay_ready=node == relay, hop_limit=2,
        )
    post = episode.commit_power_intents(tuple(intents))
    sample = post[source].observation.current_sample_q7
    if sample is None:
        raise RuntimeError("paid smoke sample was not exposed after its intent")
    decisions = [FastDecision.silent() for _ in range(20)]
    decisions[source] = FastDecision(
        bytes((sample & 0xFF, source)), 0, source, "task", 2
    )
    receipt = episode.commit_fast_decisions(tuple(decisions))
    following = episode.begin_step()
    messages = following[0].observation.messages
    feedback = following[source].observation.hop_feedback
    if not messages or not feedback:
        raise RuntimeError("smoke did not release a delayed routed payload and hop feedback")
    return EngineeringSmokeResult(
        path=path, packet_step=messages[0].packet_step,
        message_available_step=messages[0].available_step,
        feedback_records=len(feedback), receipt=asdict(receipt),
    )


__all__ = ["EngineeringSmokeResult", "dry_run_plan"]
