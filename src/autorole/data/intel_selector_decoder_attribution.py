"""Pure selector-by-decoder attribution over frozen Intel action traces.

This module does not build or select an action policy.  It applies paired full and
diagonal Kalman decoders to exactly the same named source trace, either through the
aggregate-IID directed transport sensitivity or through an explicit no-loss cut.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np

from autorole.data.intel_directed_link import AggregatePacket, DirectedDataTree
from autorole.data.intel_event_attribution import ActionTrace, DecodedTrace, decode_action_trace
from autorole.data.intel_event_link_mechanisms import (
    LinkMechanism, LinkMechanismRun, run_link_mechanism,
)
from autorole.data.intel_event_mechanisms import TriggerCalibration
from autorole.data.intel_event_model import IntelEventModel
from autorole.data.intel_material_error_age import (
    MaterialTolerance, material_error_age_metrics, metric_row,
)


SOURCE_TRACE_SELECTORS = MappingProxyType({
    "periodic_k4": "periodic_k4",
    "event_r20_joint_expected_value": "event_r20",
    "event_r20_joint_expected_value_h12": "event_r20",
    "event_r20_receiver_mixture_budgeted": "event_r20",
})
SOURCE_TRACE_IDS = tuple(SOURCE_TRACE_SELECTORS)
DECODERS = ("full", "diagonal")
TRANSPORT_CUT = "aggregate_iid_directed_transport"
NO_LOSS_CUT = "pre_transport_no_loss"
FOUR_HOUR_BLOCK_STEPS = 48
REQUIRED_TRANSPORT_SEEDS = 8
WORK_AXES = (
    "requested_network_reports", "logical_payload_bytes", "data_frame_bytes",
    "ack_frame_bytes", "tx_bytes", "rx_bytes", "hop_attempts", "retries",
    "listener_opportunity_units", "maximum_node_tx_bytes", "maximum_node_rx_bytes",
    "delivered_packets", "failed_packets", "deadline_failures",
    "deadline_failure_rate", "maximum_source_deadline_failure_rate",
    "p95_censored_latency_us",
)


def _sha256(document: object) -> str:
    raw = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def validate_transport_seeds(seeds: Sequence[int]) -> tuple[int, ...]:
    """Validate the frozen eight-seed diagnostic axis without choosing its values."""

    result = tuple(seeds)
    if (
        len(result) != REQUIRED_TRANSPORT_SEEDS
        or len(set(result)) != len(result)
        or any(type(seed) is not int or seed < 0 for seed in result)
    ):
        raise ValueError("Intel attribution requires eight unique non-negative seeds")
    return result


def action_trace_sha256(trace: ActionTrace) -> str:
    """Hash the complete trace structure, not only its selected-node tuples."""

    if not isinstance(trace, ActionTrace):
        raise TypeError("trace must be an Intel ActionTrace")
    return _sha256({
        "selector": trace.selector,
        "steps": [{
            "ordinal": step.ordinal, "current_step": step.current_step,
            "target_step": step.target_step, "selected": step.selected,
            "silent": step.silent,
            "silent_centers": step.silent_centers,
            "silent_noise": step.silent_noise,
        } for step in trace.steps],
        "reports": trace.reports,
        "steady_reports": trace.steady_reports,
        "sensing_ops": trace.sensing_ops,
        "missing_status_frames": trace.missing_status_frames,
        "availability_probe_frames": trace.availability_probe_frames,
        "action_sha256": trace.action_sha256,
    })


@dataclass(frozen=True)
class NamedActionTrace:
    """Keep logical policy identity separate from ActionTrace's decoder-family tag."""

    source_trace_id: str
    trace: ActionTrace

    def __post_init__(self) -> None:
        if (self.source_trace_id not in SOURCE_TRACE_SELECTORS
            or not isinstance(self.trace, ActionTrace)
            or self.trace.selector != SOURCE_TRACE_SELECTORS.get(self.source_trace_id)
        ):
            raise ValueError("Intel attribution source trace identity is invalid")

    @property
    def trace_sha256(self) -> str:
        return action_trace_sha256(self.trace)


@dataclass(frozen=True)
class AttributionTransport:
    payload_bytes: int = 2
    frame_overhead_bytes: int = 9
    ack_bytes: int = 4
    bitrate_bps: int = 250_000
    propagation_delay_us: int = 1
    ack_turnaround_us: int = 192
    retry_backoff_us: int = 320
    deadline_us: int = 100_000
    max_retries: int = 1

    def __post_init__(self) -> None:
        positive = (self.payload_bytes, self.ack_bytes, self.bitrate_bps,
                    self.deadline_us)
        nonnegative = (self.frame_overhead_bytes, self.propagation_delay_us,
                       self.ack_turnaround_us, self.retry_backoff_us)
        if (
            any(type(value) is not int or value <= 0 for value in positive)
            or any(type(value) is not int or value < 0 for value in nonnegative)
            or type(self.max_retries) is not int
            or self.max_retries not in (0, 1)
        ):
            raise ValueError("Intel attribution transport parameters are invalid")


@dataclass(frozen=True)
class AttributionCell:
    source_trace_id: str
    trace_selector: str
    decoder: str
    cut: str
    mechanism_id: str | None
    source_action_sha256: str
    source_trace_sha256: str
    packet_identity_sha256: str
    delivered_selection_sha256: str
    transport_network_sha256: str | None
    full_mse: float
    full_denominator: int
    q90_tolerance_c: float
    q90_age_weighted_excess_c_steps: float
    q90_mean_material_age_all_observed_steps: float
    q90_observed_cells: int
    requested_network_reports: int
    root_local_report_uses: int
    work: Mapping[str, int | float] | None
    decoded: DecodedTrace

    def __post_init__(self) -> None:
        digests = (self.source_action_sha256, self.source_trace_sha256,
                   self.packet_identity_sha256, self.delivered_selection_sha256)
        if (
            self.source_trace_id not in SOURCE_TRACE_SELECTORS
            or self.trace_selector != SOURCE_TRACE_SELECTORS[self.source_trace_id]
            or self.decoder not in DECODERS
            or self.cut not in {TRANSPORT_CUT, NO_LOSS_CUT}
            or any(len(value) != 64 for value in digests)
            or not math.isfinite(self.full_mse)
            or self.full_mse < 0.0
            or self.full_denominator <= 0
            or not math.isfinite(self.q90_tolerance_c)
            or self.q90_tolerance_c <= 0.0
            or not math.isfinite(self.q90_age_weighted_excess_c_steps)
            or self.q90_age_weighted_excess_c_steps < 0.0
            or not math.isfinite(self.q90_mean_material_age_all_observed_steps)
            or self.q90_mean_material_age_all_observed_steps < 0.0
            or self.q90_observed_cells != self.full_denominator
            or self.requested_network_reports < 0
            or self.root_local_report_uses < 0
            or not isinstance(self.decoded, DecodedTrace)
        ):
            raise ValueError("Intel attribution decoder cell is invalid")
        if self.cut == TRANSPORT_CUT:
            if (
                not self.mechanism_id
                or self.transport_network_sha256 is None
                or len(self.transport_network_sha256) != 64
                or self.work is None
                or set(self.work) != set(WORK_AXES)
            ):
                raise ValueError("Intel transport attribution cell is incomplete")
            object.__setattr__(self, "work", MappingProxyType(dict(self.work)))
        elif (
            self.mechanism_id is not None
            or self.transport_network_sha256 is not None
            or self.work is not None
        ):
            raise ValueError("Intel no-loss cell must not claim transport work")


@dataclass(frozen=True)
class DecoderPair:
    source_trace_id: str
    cut: str
    full: AttributionCell
    diagonal: AttributionCell
    pair_sha256: str
    exact_source_trace_across_decoders: bool = True
    exact_transport_trace_across_decoders: bool = True

    def __post_init__(self) -> None:
        left, right = self.full, self.diagonal
        if (
            self.source_trace_id != left.source_trace_id
            or self.source_trace_id != right.source_trace_id
            or self.cut != left.cut
            or self.cut != right.cut
            or left.decoder != "full"
            or right.decoder != "diagonal"
            or left.source_action_sha256 != right.source_action_sha256
            or left.source_trace_sha256 != right.source_trace_sha256
            or left.packet_identity_sha256 != right.packet_identity_sha256
            or left.delivered_selection_sha256 != right.delivered_selection_sha256
            or left.transport_network_sha256 != right.transport_network_sha256
            or left.work != right.work
            or self.pair_sha256 != _pair_sha256(left, right)
            or self.exact_source_trace_across_decoders is not True
            or self.exact_transport_trace_across_decoders is not True
        ):
            raise ValueError("Intel attribution decoders did not share an exact trace")

@dataclass(frozen=True)
class SelectorDecoderAttribution:
    transport_pairs: tuple[DecoderPair, ...]
    no_loss_pairs: tuple[DecoderPair, ...]
    transport_seed: int
    outcome_namespace: str
    diagnostic_sha256: str
    aggregate_iid_sensitivity_not_native_trace: bool = True
    mechanism_select_reference_selection_allowed: bool = True
    deployment_or_system_admission_allowed: bool = False

    def __post_init__(self) -> None:
        expected = SOURCE_TRACE_IDS
        if (
            tuple(pair.source_trace_id for pair in self.transport_pairs) != expected
            or (self.no_loss_pairs and tuple(
                pair.source_trace_id for pair in self.no_loss_pairs) != expected)
            or any(pair.cut != TRANSPORT_CUT for pair in self.transport_pairs)
            or any(pair.cut != NO_LOSS_CUT for pair in self.no_loss_pairs)
            or type(self.transport_seed) is not int
            or self.transport_seed < 0
            or not self.outcome_namespace
            or self.aggregate_iid_sensitivity_not_native_trace is not True
            or self.mechanism_select_reference_selection_allowed is not True
            or self.deployment_or_system_admission_allowed is not False
            or self.diagnostic_sha256 != _diagnostic_sha256(
                self.transport_pairs, self.no_loss_pairs, self.transport_seed,
                self.outcome_namespace,
            )
        ):
            raise ValueError("Intel selector-decoder attribution result is invalid")


def _selection_sha256(decoded: DecodedTrace) -> str:
    digest = hashlib.sha256(b"autorole.intel-attribution-delivered-selection.v1")
    digest.update(np.asarray(decoded.target_steps, dtype="<i8").tobytes())
    digest.update(np.asarray(decoded.selected.shape, dtype="<i8").tobytes())
    digest.update(np.packbits(decoded.selected, axis=None).tobytes())
    return digest.hexdigest()


def _packets(
    source: NamedActionTrace, node_ids: Sequence[str], root: str, payload_bytes: int,
) -> tuple[AggregatePacket, ...]:
    nodes = tuple(map(str, node_ids))
    return tuple(
        AggregatePacket(step.current_step, "temperature_measurement", nodes[node], payload_bytes)
        for step in source.trace.steps
        for node in step.selected
        if nodes[node] != root
    )


def _packet_sha256(packets: Sequence[AggregatePacket]) -> str:
    return _sha256([packet.semantic_key for packet in packets])


def _compact_work(network: Mapping[str, object]) -> dict[str, int | float]:
    maximum = network.get("maximum_per_node")
    if not isinstance(maximum, Mapping):
        raise ValueError("Intel attribution maximum-node work is missing")
    output: dict[str, int | float] = {}
    for axis in WORK_AXES:
        if axis == "maximum_node_tx_bytes":
            value = maximum.get("tx_bytes")
        elif axis == "maximum_node_rx_bytes":
            value = maximum.get("rx_bytes")
        else:
            value = network.get(axis)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f"Intel attribution work axis is invalid: {axis}")
        output[axis] = value
    return output


def _q90(
    decoded: DecodedTrace, raw_values: np.ndarray, observed: np.ndarray,
    model: IntelEventModel, tolerances: Sequence[MaterialTolerance], block_steps: int,
) -> Mapping[str, object]:
    fitted = tuple(tolerances)
    if sum(row.id == "fit_q90" for row in fitted) != 1:
        raise ValueError("Intel attribution requires exactly one fit_q90 tolerance")
    metrics = material_error_age_metrics(
        decoded, raw_values, observed, model, fitted, block_steps=block_steps
    )
    return metric_row(metrics, "fit_q90")


def _cell(
    *,
    source: NamedActionTrace,
    decoder: str,
    cut: str,
    decoded: DecodedTrace,
    packets: Sequence[AggregatePacket],
    raw_values: np.ndarray,
    observed: np.ndarray,
    model: IntelEventModel,
    tolerances: Sequence[MaterialTolerance],
    block_steps: int,
    root_index: int,
    mechanism_id: str | None = None,
    network: Mapping[str, object] | None = None,
) -> AttributionCell:
    q90 = _q90(decoded, raw_values, observed, model, tolerances, block_steps)
    work = None if network is None else _compact_work(network)
    packet_sha256 = _packet_sha256(packets)
    if network is not None and (
        network.get("transport_action_sha256") != packet_sha256
        or network.get("requested_network_reports") != len(packets)
    ):
        raise AssertionError("Intel transport changed the semantic packet roster")
    return AttributionCell(
        source.source_trace_id,
        source.trace.selector,
        decoder,
        cut,
        mechanism_id,
        source.trace.action_sha256,
        source.trace_sha256,
        packet_sha256,
        _selection_sha256(decoded),
        None if network is None else _sha256(network),
        float(decoded.summary["full_mse"]),
        int(decoded.summary["denominators"]["full"]),
        float(q90["tolerance_c"]),
        float(q90["mean_age_weighted_excess_c_steps"]),
        float(q90["mean_material_age_all_observed_steps"]),
        int(q90["observed_cells"]),
        len(packets),
        sum(root_index in step.selected for step in source.trace.steps),
        work,
        decoded,
    )


def _pair_sha256(left: AttributionCell, right: AttributionCell) -> str:
    return _sha256({
        "schema": "autorole.intel-selector-decoder-pair.v1",
        "source_trace_id": left.source_trace_id,
        "cut": left.cut,
        "source_trace_sha256": left.source_trace_sha256,
        "source_action_sha256": left.source_action_sha256,
        "packet_identity_sha256": left.packet_identity_sha256,
        "delivered_selection_sha256": left.delivered_selection_sha256,
        "transport_network_sha256": left.transport_network_sha256,
        "full_mse": left.full_mse,
        "diagonal_mse": right.full_mse,
        "full_q90_weighted": left.q90_age_weighted_excess_c_steps,
        "diagonal_q90_weighted": right.q90_age_weighted_excess_c_steps,
        "full_q90_age": left.q90_mean_material_age_all_observed_steps,
        "diagonal_q90_age": right.q90_mean_material_age_all_observed_steps,
    })


def _make_pair(left: AttributionCell, right: AttributionCell) -> DecoderPair:
    return DecoderPair(left.source_trace_id, left.cut, left, right,
                       _pair_sha256(left, right))


def decode_no_loss_pair(
    source: NamedActionTrace,
    *,
    raw_values: np.ndarray,
    observed: np.ndarray,
    model: IntelEventModel,
    tree: DirectedDataTree,
    node_ids: Sequence[str],
    tolerances: Sequence[MaterialTolerance],
    block_steps: int,
    payload_bytes: int = 2,
) -> DecoderPair:
    """Decode one source trace directly, before loss or deadline censoring."""

    nodes = tuple(map(str, node_ids))
    if (
        not isinstance(source, NamedActionTrace)
        or not isinstance(tree, DirectedDataTree)
        or set(nodes) != set(tree.matrix.node_ids)
        or len(nodes) != len(set(nodes))
        or tree.root not in nodes
        or type(payload_bytes) is not int
        or payload_bytes <= 0
    ):
        raise ValueError("Intel no-loss attribution inputs are invalid")
    packets = _packets(source, nodes, tree.root, payload_bytes)
    root_index = nodes.index(tree.root)
    cells = []
    for decoder in DECODERS:
        decoded = decode_action_trace(
            raw_values, observed, model, source.trace, f"{decoder}_received",
            block_steps=block_steps,
        )
        cells.append(_cell(
            source=source,
            decoder=decoder,
            cut=NO_LOSS_CUT,
            decoded=decoded,
            packets=packets,
            raw_values=raw_values,
            observed=observed,
            model=model,
            tolerances=tolerances,
            block_steps=block_steps,
            root_index=root_index,
        ))
    return _make_pair(cells[0], cells[1])


def run_transport_pair(
    source: NamedActionTrace,
    *,
    raw_values: np.ndarray,
    observed: np.ndarray,
    model: IntelEventModel,
    calibration: TriggerCalibration,
    tree: DirectedDataTree,
    node_ids: Sequence[str],
    fit_availability: np.ndarray,
    tolerances: Sequence[MaterialTolerance],
    transport: AttributionTransport,
    transport_seed: int,
    outcome_namespace: str,
    block_steps: int,
) -> DecoderPair:
    """Run an exact paired transport trace and vary only Kalman covariance mode."""

    if not isinstance(source, NamedActionTrace) or not isinstance(transport, AttributionTransport):
        raise TypeError("Intel transport attribution requires frozen input types")
    nodes = tuple(map(str, node_ids))
    packets = _packets(source, nodes, tree.root, transport.payload_bytes)
    root_index = nodes.index(tree.root)
    runs: list[tuple[str, str, LinkMechanismRun]] = []
    for decoder in DECODERS:
        mechanism_id = f"{source.source_trace_id}__attribution_{decoder}"
        mechanism = LinkMechanism(
            mechanism_id, source.source_trace_id, decoder, "received",
            transport.max_retries, False, False, True, "deployable_sensitivity",
        )
        run = run_link_mechanism(
            raw_values=raw_values,
            observed=observed,
            model=model,
            calibration=calibration,
            source_trace=source.trace,
            source_trace_id=source.source_trace_id,
            tree=tree,
            node_ids=nodes,
            fit_availability=fit_availability,
            mechanism=mechanism,
            transport_seed=transport_seed,
            outcome_namespace=outcome_namespace,
            payload_bytes=transport.payload_bytes,
            frame_overhead_bytes=transport.frame_overhead_bytes,
            ack_bytes=transport.ack_bytes,
            bitrate_bps=transport.bitrate_bps,
            propagation_delay_us=transport.propagation_delay_us,
            ack_turnaround_us=transport.ack_turnaround_us,
            retry_backoff_us=transport.retry_backoff_us,
            deadline_us=transport.deadline_us,
            block_steps=block_steps,
            transport_key_schema="edge_v2",
        )
        runs.append((decoder, mechanism_id, run))
    if runs[0][2].summary["network"] != runs[1][2].summary["network"]:
        raise AssertionError("decoder choice changed paired Intel transport outcomes")
    cells = [
        _cell(
            source=source,
            decoder=decoder,
            cut=TRANSPORT_CUT,
            decoded=run.decoded,
            packets=packets,
            raw_values=raw_values,
            observed=observed,
            model=model,
            tolerances=tolerances,
            block_steps=block_steps,
            root_index=root_index,
            mechanism_id=mechanism_id,
            network=run.summary["network"],
        )
        for decoder, mechanism_id, run in runs
    ]
    return _make_pair(cells[0], cells[1])


def _diagnostic_sha256(
    transport_pairs: Sequence[DecoderPair],
    no_loss_pairs: Sequence[DecoderPair],
    transport_seed: int,
    outcome_namespace: str,
) -> str:
    return _sha256({
        "schema": "autorole.intel-selector-decoder-attribution.v1",
        "source_trace_ids": SOURCE_TRACE_IDS,
        "transport_pairs": [row.pair_sha256 for row in transport_pairs],
        "no_loss_pairs": [row.pair_sha256 for row in no_loss_pairs],
        "transport_seed": transport_seed,
        "outcome_namespace": outcome_namespace,
        "transport_key_schema": "edge_v2",
        "mechanism_select_reference_selection_allowed": True,
        "deployment_or_system_admission_allowed": False,
    })


def run_selector_decoder_attribution(
    sources: Sequence[NamedActionTrace],
    *,
    raw_values: np.ndarray,
    observed: np.ndarray,
    model: IntelEventModel,
    calibration: TriggerCalibration,
    tree: DirectedDataTree,
    node_ids: Sequence[str],
    fit_availability: np.ndarray,
    tolerances: Sequence[MaterialTolerance],
    transport: AttributionTransport,
    transport_seed: int,
    outcome_namespace: str,
    block_steps: int,
    include_no_loss: bool = True,
) -> SelectorDecoderAttribution:
    """Evaluate one seed of the frozen four-selector, two-decoder diagnostic."""

    source_map = {row.source_trace_id: row for row in sources}
    if (
        len(source_map) != len(tuple(sources))
        or set(source_map) != set(SOURCE_TRACE_IDS)
        or type(include_no_loss) is not bool
        or block_steps != FOUR_HOUR_BLOCK_STEPS
    ):
        raise ValueError("Intel attribution source roster is incomplete or duplicated")
    ordered = tuple(source_map[name] for name in SOURCE_TRACE_IDS)
    common = dict(
        raw_values=raw_values, observed=observed, model=model, tree=tree,
        node_ids=node_ids, tolerances=tolerances, block_steps=block_steps,
    )
    transport_pairs = tuple(
        run_transport_pair(
            source,
            calibration=calibration,
            fit_availability=fit_availability,
            transport=transport,
            transport_seed=transport_seed,
            outcome_namespace=outcome_namespace,
            **common,
        )
        for source in ordered
    )
    no_loss_pairs = (
        tuple(
            decode_no_loss_pair(
                source, payload_bytes=transport.payload_bytes, **common
            )
            for source in ordered
        )
        if include_no_loss
        else ()
    )
    digest = _diagnostic_sha256(
        transport_pairs, no_loss_pairs, transport_seed, outcome_namespace
    )
    return SelectorDecoderAttribution(
        transport_pairs, no_loss_pairs, transport_seed, outcome_namespace, digest
    )
