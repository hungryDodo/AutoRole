"""Truth-free rollout and sealed evaluator facades for event-region headroom."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Callable
import weakref

import numpy as np

from autorole.experiment.persistent_event_region_headroom import (
    CaseRuntime,
    EventHeadroomContract,
    TrainCase,
    build_case_runtime,
)
from autorole.sim.causal_physical_episode_types import (
    CausalEpisodeStepResult,
    CausalStepReceipt,
)
from autorole.sim.episode_types import FastDecision, PostSenseContext, PowerIntent, PreSenseContext
from autorole.sim.persistent_fault_tapes import PersistentFaultTape
from autorole.sim.persistent_link_tapes import PersistentLinkAvailabilityTape
from autorole.sim.persistent_physical_tasks import EventRegionTape


@dataclass(frozen=True)
class FrozenEventPrediction:
    target_step: int
    issued_cut: str | None
    consumer: int
    consumer_available: bool
    issued: bool
    application_age: int
    presence_probability: float
    region_probability: tuple[float, ...]
    center_m: tuple[float, float]

    def __post_init__(self) -> None:
        if type(self.consumer_available) is not bool or type(self.issued) is not bool:
            raise ValueError("consumer availability and issue flags must be booleans")
        if type(self.application_age) is not int or self.application_age < 0:
            raise ValueError("application_age must be a non-negative integer")
        if self.consumer != 0 or self.issued != self.consumer_available:
            raise ValueError("node 0 must issue exactly when its consumer is available")
        if self.issued:
            if self.issued_cut != f"post_sense:{self.target_step}" or self.application_age:
                raise ValueError("issued prediction must be current node-0 post-sense output")
        elif self.issued_cut is not None or self.application_age < 1:
            raise ValueError("unavailable consumer must apply an aged unissued hold")
        values = (self.presence_probability, *self.region_probability, *self.center_m)
        if len(self.region_probability) != 20 or any(
            not math.isfinite(float(value)) for value in values
        ):
            raise ValueError("prediction has the wrong shape or a non-finite value")
        if not 0.0 <= self.presence_probability <= 1.0 or any(
            not 0.0 <= value <= 1.0 for value in self.region_probability
        ):
            raise ValueError("probabilities must be in [0, 1]")


_RELEASE_ISSUER = object()


@dataclass(frozen=True)
class ReleasedEventEvaluation:
    """Truth-bearing values released once, only after a complete frozen rollout."""

    _issuer: object = field(repr=False, compare=False)
    case_id: str
    contract_sha256: str
    extent_m: tuple[float, float]
    task_tape: EventRegionTape
    fault_tape: PersistentFaultTape
    link_tape: PersistentLinkAvailabilityTape
    expected_recovery_intervals: tuple[int, int, int]
    predictions: tuple[FrozenEventPrediction, ...]
    results: tuple[CausalEpisodeStepResult, ...]
    environment_json: str
    environment_sha256: str
    episode_spec_sha256: str
    step_duration_us: int

    def __post_init__(self) -> None:
        if self._issuer is not _RELEASE_ISSUER:
            raise TypeError(
                "ReleasedEventEvaluation can only be issued by SealedEventEvaluator"
            )
        document = json.loads(self.environment_json)
        canonical = json.dumps(
            document, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        episode = document.get("episode") if isinstance(document, dict) else None
        spec = episode.get("spec") if isinstance(episode, dict) else None
        spec_json = json.dumps(
            spec, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        if (
            canonical != self.environment_json
            or hashlib.sha256(canonical.encode()).hexdigest() != self.environment_sha256
            or hashlib.sha256(spec_json.encode()).hexdigest() != self.episode_spec_sha256
            or not isinstance(spec, dict)
            or document.get("case_id") != self.case_id
            or spec.get("step_duration_us") != self.step_duration_us
            or self.step_duration_us != 100000
        ):
            raise ValueError("released environment/spec identity or deadline is malformed")

    @property
    def environment_manifest(self) -> dict[str, object]:
        return json.loads(self.environment_json)


_ISSUED_RELEASES: weakref.WeakValueDictionary[int, ReleasedEventEvaluation] = (
    weakref.WeakValueDictionary()
)


def _issue_released_evaluation(**values: object) -> ReleasedEventEvaluation:
    released = ReleasedEventEvaluation(_issuer=_RELEASE_ISSUER, **values)
    _ISSUED_RELEASES[id(released)] = released
    return released


def require_evaluator_issued_release(released: object) -> ReleasedEventEvaluation:
    """Reject copied, replaced, hand-built, or otherwise unsigned truth bundles."""

    if not isinstance(released, ReleasedEventEvaluation):
        raise TypeError("scientific access requires a sealed ReleasedEventEvaluation")
    if _ISSUED_RELEASES.get(id(released)) is not released:
        raise ValueError("scientific access requires the evaluator-issued release capability")
    return released


class _PredictionRegistry:
    __slots__ = ("steps", "rows", "committed", "sealed", "last_committed")

    def __init__(self, steps: int) -> None:
        self.steps = steps
        self.rows: list[FrozenEventPrediction] = []
        self.committed: set[int] = set()
        self.sealed = False
        self.last_committed: FrozenEventPrediction | None = None

    def freeze(self, row: FrozenEventPrediction, *, step: int, phase: str) -> None:
        if self.sealed or phase != "post_sense" or step != len(self.rows):
            raise RuntimeError("prediction must freeze once at the current post-sense cut")
        if (
            not isinstance(row, FrozenEventPrediction) or row.target_step != step
            or not row.issued or not row.consumer_available
        ):
            raise ValueError("current available consumer must issue the prediction")
        self.rows.append(row)

    def freeze_consumer(
        self,
        producer: Callable[[], FrozenEventPrediction],
        *,
        consumer_available: bool,
        step: int,
        phase: str,
    ) -> FrozenEventPrediction:
        if type(consumer_available) is not bool or not callable(producer):
            raise TypeError("consumer liveness and lazy prediction producer are required")
        if consumer_available:
            row = producer()
            self.freeze(row, step=step, phase=phase)
            return row
        if self.sealed or phase != "post_sense" or step != len(self.rows):
            raise RuntimeError("prediction hold must freeze at the current post-sense cut")
        previous = self.last_committed
        row = FrozenEventPrediction(
            target_step=step, issued_cut=None, consumer=0,
            consumer_available=False, issued=False,
            application_age=1 if previous is None else previous.application_age + 1,
            presence_probability=(0.0 if previous is None else previous.presence_probability),
            region_probability=((0.0,) * 20 if previous is None else previous.region_probability),
            center_m=((0.0, 0.0) if previous is None else previous.center_m),
        )
        self.rows.append(row)
        return row

    def require_before_commit(self, step: int) -> None:
        if self.sealed or len(self.rows) != step + 1 or self.rows[-1].target_step != step:
            raise RuntimeError("freeze the current prediction before fast commit")

    def mark_committed(self, step: int) -> None:
        if step != len(self.committed) or len(self.rows) != step + 1:
            raise RuntimeError("fast commit has no matching frozen prediction")
        self.committed.add(step)
        self.last_committed = self.rows[-1]

    def complete(self) -> tuple[FrozenEventPrediction, ...]:
        if self.sealed or len(self.rows) != self.steps or len(self.committed) != self.steps:
            raise RuntimeError("prediction registry is incomplete or already sealed")
        self.sealed = True
        return tuple(self.rows)


class EventRolloutRuntime:
    """Actor-safe facade: no case, seed, tape, manifest, or evaluator access."""

    __slots__ = (
        "__consumer_issue_available", "__episode", "__node_available",
        "__predictions", "__positions", "__pre", "route_hops_to_sink",
    )

    def __init__(
        self, runtime: CaseRuntime, predictions: _PredictionRegistry,
        route_hops_to_sink: tuple[int, ...], node_available: tuple[bool, ...],
    ) -> None:
        positions = np.asarray(runtime.world.positions_m, dtype=np.float64)
        self.__positions = np.frombuffer(positions.tobytes(), dtype=np.float64).reshape(20, 2)
        self.__episode = runtime.episode
        self.__predictions = predictions
        if len(node_available) != runtime.episode.steps or any(
            type(value) is not bool for value in node_available
        ):
            raise ValueError("source-native node liveness must cover every episode step")
        self.__node_available = node_available
        self.__consumer_issue_available: bool | None = None
        self.__pre: tuple[PreSenseContext, ...] = ()
        self.route_hops_to_sink = route_hops_to_sink

    @property
    def node_count(self) -> int:
        return self.__episode.node_count

    @property
    def steps(self) -> int:
        return self.__episode.steps

    @property
    def step(self) -> int:
        return self.__episode.step

    @property
    def phase(self) -> str:
        return self.__episode.phase

    @property
    def step_duration_us(self) -> int:
        return self.__episode.spec.step_duration_us

    @property
    def positions_m(self) -> np.ndarray:
        return self.__positions.copy()

    def begin_step(self) -> tuple[PreSenseContext, ...]:
        self.__consumer_issue_available = None
        self.__pre = self.__episode.begin_step()
        return self.__pre

    def commit_power_intents(
        self, intents: tuple[PowerIntent, ...]
    ) -> tuple[PostSenseContext, ...]:
        posts = self.__episode.commit_power_intents(intents)
        self.__consumer_issue_available = consumer_issue_available(
            self.__pre[0], posts[0],
            node_available=self.__node_available[self.step],
        )
        return posts

    @property
    def consumer_issue_available(self) -> bool:
        if self.phase != "post_sense" or self.__consumer_issue_available is None:
            raise RuntimeError("consumer issue availability exists only at post-sense")
        return self.__consumer_issue_available

    def freeze_consumer_prediction(
        self, producer: Callable[[], FrozenEventPrediction]
    ) -> FrozenEventPrediction:
        return self.__predictions.freeze_consumer(
            producer, consumer_available=self.consumer_issue_available,
            step=self.step, phase=self.phase,
        )

    def commit_fast_decisions(
        self, decisions: tuple[FastDecision, ...]
    ) -> CausalStepReceipt:
        self.__predictions.require_before_commit(self.step)
        receipt = self.__episode.commit_fast_decisions(decisions)
        self.__predictions.mark_committed(receipt.step)
        return receipt


class SealedEventEvaluator:
    __slots__ = (
        "__actual_authorized", "__contract_sha256", "__runtime", "__predictions",
        "__released",
    )

    def __init__(
        self,
        runtime: CaseRuntime,
        predictions: _PredictionRegistry,
        contract: EventHeadroomContract,
    ) -> None:
        if runtime.case not in contract.all_cases:
            raise ValueError("evaluator runtime is not bound to its contract")
        self.__runtime = runtime
        self.__predictions = predictions
        self.__actual_authorized = contract.actual_authorized
        self.__contract_sha256 = contract.document_sha256
        self.__released = False

    def release(self) -> ReleasedEventEvaluation:
        if not self.__actual_authorized:
            raise RuntimeError(
                "scientific evaluator release requires review_status=go and "
                "scientific_run_authorized=true"
            )
        if self.__released or self.__runtime.episode.phase != "complete":
            raise RuntimeError("event evaluation remains sealed until one complete rollout")
        predictions = self.__predictions.complete()
        results = self.__runtime.episode.take_evaluator_results()
        _validate_issue_provenance(predictions, results)
        self.__released = True
        case = self.__runtime.case
        return _issue_released_evaluation(
            case_id=case.case_id,
            contract_sha256=self.__contract_sha256,
            extent_m=self.__runtime.world.spec.extent_m,
            task_tape=self.__runtime.task_tape,
            fault_tape=self.__runtime.fault_tape,
            link_tape=self.__runtime.link_tape,
            expected_recovery_intervals=(
                case.expected_sensor_intervals, case.expected_node_intervals,
                case.expected_link_intervals,
            ),
            predictions=predictions, results=results,
            **_environment_identity(
                self.__runtime.episode.manifest(), case_id=case.case_id
            ),
        )

    def release_future_truth_ceiling(self) -> ReleasedEventEvaluation:
        """Issue the authorized, rollout-free noncausal diagnostic capability."""

        if not self.__actual_authorized:
            raise RuntimeError(
                "scientific evaluator release requires review_status=go and "
                "scientific_run_authorized=true"
            )
        if self.__released or self.__runtime.episode.phase != "ready":
            raise RuntimeError("future truth ceiling requires one untouched evaluator")
        self.__released = True
        case = self.__runtime.case
        return _issue_released_evaluation(
            case_id=case.case_id,
            contract_sha256=self.__contract_sha256,
            extent_m=self.__runtime.world.spec.extent_m,
            task_tape=self.__runtime.task_tape,
            fault_tape=self.__runtime.fault_tape,
            link_tape=self.__runtime.link_tape,
            expected_recovery_intervals=(
                case.expected_sensor_intervals, case.expected_node_intervals,
                case.expected_link_intervals,
            ),
            predictions=(), results=(),
            **_environment_identity(
                self.__runtime.episode.manifest(), case_id=case.case_id
            ),
        )


def build_event_handles(
    contract: EventHeadroomContract, case: TrainCase
) -> tuple[EventRolloutRuntime, SealedEventEvaluator]:
    if case.split != "admission":
        raise ValueError("rollout/evaluator handles are admission-case only")
    runtime = build_case_runtime(contract, case)
    hops = _route_hops(runtime)
    predictions = _PredictionRegistry(runtime.episode.steps)
    node_available = tuple(
        not bool(runtime.fault_tape.node_fault[step, 0])
        for step in range(runtime.episode.steps)
    )
    return (
        EventRolloutRuntime(runtime, predictions, hops, node_available),
        SealedEventEvaluator(runtime, predictions, contract),
    )


def _route_hops(runtime: CaseRuntime) -> tuple[int, ...]:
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
        raise ValueError("every admission actor must have one fixed H<=3 path to sink")
    return tuple(distances)


def _validate_issue_provenance(
    predictions: tuple[FrozenEventPrediction, ...],
    results: tuple[CausalEpisodeStepResult, ...],
) -> None:
    if len(predictions) != len(results):
        raise ValueError("prediction and evaluator result rosters differ")
    for row, result in zip(predictions, results):
        expected = consumer_issue_realized(result)
        if row.target_step != result.step or row.consumer_available != expected:
            raise ValueError("consumer issue flag differs from realized paid compute provenance")


def consumer_issue_realized(result: CausalEpisodeStepResult) -> bool:
    """Recompute node-0 issue feasibility from sealed paid-compute provenance."""

    if not isinstance(result, CausalEpisodeStepResult) or not result.resources:
        raise TypeError("consumer issue provenance requires one evaluator step result")
    pre = result.pre_sense[0]
    post = result.post_sense[0]
    resource = result.resources[0]
    return bool(
        consumer_issue_available(
            pre, post, node_available=resource.fault_state.node_available
        )
        and resource.fault_state.compute_available
        and resource.accounting.realized.compute_units >= 1
    )


def consumer_issue_available(
    pre: PreSenseContext,
    post: PostSenseContext,
    *,
    node_available: bool,
) -> bool:
    """Decide the fixed event decoder's paid-compute cut without using task truth."""

    if (
        not isinstance(pre, PreSenseContext) or not isinstance(post, PostSenseContext)
        or type(node_available) is not bool
    ):
        raise TypeError("consumer issue check requires its local contexts and liveness")
    if pre.observation.node_id != 0 or post.observation.node_id != 0:
        raise ValueError("consumer issue check is fixed to node 0")
    return bool(
        node_available
        and "tiny" in pre.action_mask.compute_tiers
        and post.intent.compute_tier == "tiny"
    )


def _environment_identity(
    manifest: dict[str, object], *, case_id: str,
) -> dict[str, object]:
    document = {"case_id": case_id, "episode": manifest}
    environment_json = json.dumps(
        document, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    spec_json = json.dumps(
        manifest["spec"], sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    spec = manifest["spec"]
    if not isinstance(spec, dict):
        raise TypeError("episode manifest spec must be an object")
    return {
        "environment_json": environment_json,
        "environment_sha256": hashlib.sha256(environment_json.encode()).hexdigest(),
        "episode_spec_sha256": hashlib.sha256(spec_json.encode()).hexdigest(),
        "step_duration_us": int(spec["step_duration_us"]),
    }


__all__ = [
    "EventRolloutRuntime", "FrozenEventPrediction", "ReleasedEventEvaluation",
    "SealedEventEvaluator", "build_event_handles", "consumer_issue_available",
    "consumer_issue_realized", "require_evaluator_issued_release",
]
