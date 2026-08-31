"""Arm-independent physical episode and sealed spatial-sketch evaluator."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import weakref

from autorole.experiment.persistent_signed_spatial_sketch_basis import (
    FixedSpatialSketchDecoder,
)
from autorole.experiment.persistent_signed_spatial_sketch_codec import (
    IntegerLinearSketchCodec,
)
from autorole.experiment.persistent_signed_spatial_sketch_contract import (
    DirectCandidateContract,
    SeedCase,
)
from autorole.experiment.persistent_signed_spatial_sketch_prediction import (
    ScientificPredictionRegistry,
    SpatialStepEndPrediction,
)
from autorole.experiment.persistent_signed_spatial_sketch_step_end import (
    project_step_end_sink_input,
)
from autorole.experiment.persistent_signed_spatial_sketch_topology import (
    RootedPhysicalTree,
)
from autorole.sim.causal_physical_episode import CausalPhysicalEpisode
from autorole.sim.causal_physical_episode_types import (
    CausalEpisodeStepResult,
    CausalStepReceipt,
)
from autorole.sim.episode_types import (
    FastDecision,
    PostSenseContext,
    PowerIntent,
    PreSenseContext,
    ResourceState,
)
from autorole.sim.persistent_physical_tasks import (
    SignedMultiEventTape,
)


CONTROL_DECODER = "signed_q7_sample_hold_same_step_delivery_v1"


def _canonical(document: dict[str, object]) -> tuple[str, str]:
    encoded = json.dumps(
        document, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return encoded, hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True, eq=False, slots=True, weakref_slot=True)
class ReleasedSpatialEvaluation:
    """Truth-bearing result issued once by the sealed scientific evaluator."""

    case_id: str
    case_roster: str
    arm_name: str
    candidate_name: str | None
    static_reporters: tuple[int, ...] | None
    contract_config_sha256: str
    task_tape: SignedMultiEventTape
    predictions: tuple[SpatialStepEndPrediction, ...]
    results: tuple[CausalEpisodeStepResult, ...]
    environment_json: str
    environment_sha256: str
    tree_manifest_json: str
    decoder_manifest_json: str

    @property
    def environment_manifest(self) -> dict[str, object]:
        value = json.loads(self.environment_json)
        if not isinstance(value, dict):
            raise ValueError("sealed environment must be a JSON object")
        return value

    @property
    def tree_manifest(self) -> dict[str, object]:
        value = json.loads(self.tree_manifest_json)
        if not isinstance(value, dict):
            raise ValueError("sealed tree manifest must be a JSON object")
        return value

    @property
    def decoder_manifest(self) -> dict[str, object]:
        value = json.loads(self.decoder_manifest_json)
        if not isinstance(value, dict):
            raise ValueError("sealed decoder manifest must be a JSON object")
        return value


_ISSUED_RELEASES: weakref.WeakSet[ReleasedSpatialEvaluation] = weakref.WeakSet()


def require_issued_spatial_evaluation(value: object) -> ReleasedSpatialEvaluation:
    if not isinstance(value, ReleasedSpatialEvaluation) or value not in _ISSUED_RELEASES:
        raise TypeError("scientific scoring requires an evaluator-issued release capability")
    return value


class SpatialRolloutRuntime:
    """Actor-facing episode wrapper containing only public geometry and contexts."""

    __slots__ = ("__config_sha256", "__episode", "codec", "decoder", "tree")

    def __init__(
        self,
        episode: CausalPhysicalEpisode,
        tree: RootedPhysicalTree,
        config_sha256: str,
        *,
        codec: IntegerLinearSketchCodec | None,
        decoder: FixedSpatialSketchDecoder | None,
    ) -> None:
        tree.require_physical_graph(episode.graph)
        if (codec is None) != (decoder is None):
            raise ValueError("candidate codec and decoder must be present together")
        self.__episode = episode
        self.tree = tree
        self.codec = codec
        self.decoder = decoder
        self.__config_sha256 = config_sha256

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

    def require_contract(self, config_sha256: str) -> None:
        if config_sha256 != self.__config_sha256:
            raise ValueError("runtime belongs to a different spatial-sketch contract")

    def set_resource_states(
        self, states: tuple[ResourceState, ...], *, effective_step: int
    ) -> None:
        self.__episode.set_resource_states(states, effective_step=effective_step)

    def begin_step(self) -> tuple[PreSenseContext, ...]:
        return self.__episode.begin_step()

    def commit_power_intents(
        self, intents: tuple[PowerIntent, ...]
    ) -> tuple[PostSenseContext, ...]:
        return self.__episode.commit_power_intents(intents)

    def commit_fast_decisions(
        self, decisions: tuple[FastDecision, ...]
    ) -> CausalStepReceipt:
        return self.__episode.commit_fast_decisions(decisions)


class SealedSpatialEvaluator:
    """Own truth/results and run only the fixed reviewed decoder after completion."""

    __slots__ = (
        "__actual_authorized", "__arm_name", "__candidate", "__case_id",
        "__case_roster", "__config_sha256", "__decoder", "__decoder_manifest",
        "__decoder_sha256", "__environment_json", "__environment_sha256",
        "__episode", "__released", "__static_reporters", "__task", "__tree",
    )

    def __init__(
        self,
        *,
        case: SeedCase,
        case_roster: str,
        arm_name: str,
        candidate: DirectCandidateContract | None,
        config_sha256: str,
        episode: CausalPhysicalEpisode,
        task: SignedMultiEventTape,
        tree: RootedPhysicalTree,
        decoder: FixedSpatialSketchDecoder | None,
        environment: dict[str, object],
        actual_authorized: bool,
        static_reporters: tuple[int, ...] | None,
    ) -> None:
        self.__case_id = case.case_id
        self.__case_roster = case_roster
        self.__arm_name = arm_name
        self.__candidate = candidate
        self.__config_sha256 = config_sha256
        self.__episode = episode
        self.__task = task
        self.__tree = tree
        self.__decoder = decoder
        self.__static_reporters = static_reporters
        if decoder is None:
            decoder_document = {
                "schema": "autorole.signed-sample-hold-decoder.v1",
                "name": CONTROL_DECODER,
                "coordinate_sha256": task.coordinate_sha256,
                "tree_sha256": tree.tree_sha256,
            }
        else:
            decoder_document = decoder.manifest()
            decoder_document["tree_sha256"] = tree.tree_sha256
        _, decoder_sha = _canonical(decoder_document)
        decoder_document["decoder_sha256"] = decoder_sha
        self.__decoder_manifest = decoder_document
        self.__decoder_sha256 = decoder_sha
        self.__environment_json, self.__environment_sha256 = _canonical(environment)
        self.__actual_authorized = actual_authorized
        self.__released = False

    def readiness_manifest(self) -> dict[str, object]:
        environment = json.loads(self.__environment_json)
        episode = environment["episode"]
        assert isinstance(episode, dict)
        return {
            "case_id": self.__case_id,
            "case_roster": self.__case_roster,
            "coordinate_sha256": episode["coordinate_sha256"],
            "graph_sha256": episode["graph_sha256"],
            "task_tape_sha256": episode["task_tape_sha256"],
            "fault_tape_sha256": episode["fault_tape_sha256"],
            "link_tape_sha256": episode["link_tape_sha256"],
            "resource_tape_sha256": episode["resource_tape_sha256"],
            "tree_sha256": self.__tree.tree_sha256,
            "decoder_sha256": self.__decoder_sha256,
        }

    def require_contract(self, config_sha256: str) -> None:
        if config_sha256 != self.__config_sha256:
            raise ValueError("evaluator belongs to a different spatial-sketch contract")

    def require_policy(
        self,
        *,
        arm_name: str,
        candidate: DirectCandidateContract | None,
        static_reporters: tuple[int, ...] | None,
    ) -> None:
        if arm_name != self.__arm_name or candidate is not self.__candidate:
            raise ValueError("evaluator belongs to a different direct-screen arm")
        if static_reporters != self.__static_reporters:
            raise ValueError("evaluator belongs to a different static reporter set")

    def release_after_complete(self) -> ReleasedSpatialEvaluation:
        if not self.__actual_authorized:
            raise RuntimeError("spatial tune scoring requires tune-screen GO authority")
        if self.__released:
            raise RuntimeError("sealed spatial evaluator was already consumed")
        if self.__episode.phase != "complete":
            raise RuntimeError("spatial evaluator remains sealed until episode completion")
        results = self.__episode.take_evaluator_results()
        predictions = self.__decode_results(results)
        released = ReleasedSpatialEvaluation(
            case_id=self.__case_id,
            case_roster=self.__case_roster,
            arm_name=self.__arm_name,
            candidate_name=(None if self.__candidate is None else self.__candidate.name),
            static_reporters=self.__static_reporters,
            contract_config_sha256=self.__config_sha256,
            task_tape=self.__task,
            predictions=predictions,
            results=results,
            environment_json=self.__environment_json,
            environment_sha256=self.__environment_sha256,
            tree_manifest_json=json.dumps(
                self.__tree.manifest(), sort_keys=True, separators=(",", ":"),
                allow_nan=False,
            ),
            decoder_manifest_json=json.dumps(
                self.__decoder_manifest, sort_keys=True, separators=(",", ":"),
                allow_nan=False,
            ),
        )
        _ISSUED_RELEASES.add(released)
        self.__released = True
        return released

    def __decode_results(
        self, results: tuple[CausalEpisodeStepResult, ...]
    ) -> tuple[SpatialStepEndPrediction, ...]:
        if tuple(row.step for row in results) != tuple(range(64)):
            raise ValueError("sealed result roster must cover all 64 steps")
        registry = ScientificPredictionRegistry(
            20,
            64,
            tree_sha256=self.__tree.tree_sha256,
            decoder_sha256=self.__decoder_sha256,
        )
        control_values = [0] * 20
        control_steps: list[int | None] = [None] * 20
        for result in results:
            sink_input = project_step_end_sink_input(
                result,
                public_tree_sha256=self.__tree.tree_sha256,
                public_basis_sha256=self.__decoder_sha256,
                expected_decoder_compute_units=4,
            )
            if self.__decoder is None:
                decoded, count, maximum_age = self.__decode_control(
                    sink_input, control_values, control_steps
                )
                registry.append(
                    sink_input,
                    decoded_values_q7=decoded,
                    contributor_count=count,
                    maximum_contribution_age=maximum_age,
                    saturated_input=False,
                )
            else:
                decoded, count, saturated = self.__decode_candidate(sink_input)
                registry.append(
                    sink_input,
                    decoded_values_q7=decoded,
                    contributor_count=count,
                    maximum_contribution_age=0,
                    saturated_input=saturated,
                )
        return registry.complete()

    @staticmethod
    def __decode_control(
        sink_input, values: list[int], update_steps: list[int | None]
    ) -> tuple[tuple[int, ...] | None, int, int]:
        if sink_input.local_reset:
            values[:] = [0] * len(values)
            update_steps[:] = [None] * len(values)
        if not sink_input.consumer_compute_realized:
            return None, 0, 0
        if sink_input.local_sample_q7 is not None:
            values[0] = sink_input.local_sample_q7
            update_steps[0] = sink_input.step
        for delivery in sink_input.task_deliveries:
            if delivery.semantic_slot != delivery.source or len(delivery.payload) != 1:
                raise ValueError("sample-hold control received a non-scalar task payload")
            byte = delivery.payload[0]
            values[delivery.source] = byte if byte < 128 else byte - 256
            update_steps[delivery.source] = sink_input.step
        known = tuple(step for step in update_steps if step is not None)
        if not known:
            return None, 0, 0
        return tuple(values), len(known), max(sink_input.step - step for step in known)

    def __decode_candidate(
        self, sink_input
    ) -> tuple[tuple[int, ...] | None, int, bool]:
        decoder = self.__decoder
        assert decoder is not None
        if not sink_input.consumer_compute_realized:
            return None, 0, False
        codec = decoder.codec
        step = sink_input.step
        if sink_input.local_sample_q7 is None:
            local = codec.empty_frame(reset_epoch=0, source_step=step, source_depth=0)
        else:
            local = codec.local_frame(
                node=0,
                source_step=step,
                source_depth=0,
                reset_epoch=0,
                contribution_age=0,
                components=decoder.local_components(0, sink_input.local_sample_q7),
            )
        frames = []
        for delivery in sink_input.task_deliveries:
            if delivery.semantic_slot != delivery.source:
                raise ValueError("direct payload semantic slot differs from its source")
            frame = codec.decode(delivery.payload)
            if frame.contributor_bitmap != 1 << delivery.source:
                raise ValueError("direct payload contributor differs from its source")
            frames.append((delivery.source, frame))
        folded = codec.fold_direct_step_end(
            local,
            frames,
            sink_node=0,
            source_depths=self.__tree.depths,
            source_step=step,
            reset_epoch=0,
        )
        count = folded.contributor_bitmap.bit_count()
        if not folded.valid or folded.saturated:
            return None, count, folded.saturated
        return decoder.decode_frame(folded), count, False


__all__ = [
    "CONTROL_DECODER",
    "ReleasedSpatialEvaluation",
    "SealedSpatialEvaluator",
    "SpatialRolloutRuntime",
    "require_issued_spatial_evaluation",
]
