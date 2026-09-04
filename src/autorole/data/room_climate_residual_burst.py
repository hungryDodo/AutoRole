"""One-byte causal residual codes and persistent reporting for Room Climate."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml

from autorole.data.room_climate import RoomClimateMeasurement
from autorole.data.room_climate_event_code import EventCodeBasis
from autorole.data.room_climate_reporting import ReportingDynamics
from autorole.data.room_climate_timing_content import (
    EventFeatureTrace,
    SparseReportTrace,
    sparse_trace_from_reports,
)


DEFAULT_CONFIG = Path("configs/tasks/room_climate_residual_burst_factorial.yaml")
MAXIMUM_NODES = 4
REPRESENTATIONS = (
    "legacy_state_direction",
    "signed_delta_int4x2",
    "signed_ewma_residual_int4x2",
)
SCHEDULES = ("periodic", "stateless_innovation", "persistent_burst_30s")


def _canonical(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def load_residual_burst_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    value = _canonical(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    if not isinstance(value, dict):
        raise ValueError("Room Climate residual-burst config is not a mapping")
    expected = {
        "schema": "autorole.room_climate_residual_burst_factorial",
        "schema_version": 1,
        "id": "room_climate_residual_burst_factorial_v1",
    }
    if any(value.get(key) != item for key, item in expected.items()):
        raise ValueError("Room Climate residual-burst identity changed")
    expected_split = {
        "model_fit": {"location": "A", "measurement_ids": "1-30"},
        "mechanism_select": {"location": "A", "measurement_ids": "31-40"},
        "validation": {"location": "A", "measurement_ids": "41-60"},
        "development_transfer": {"location": "B", "measurement_ids": "1-44"},
        "held_evaluation": {
            "location": "C",
            "measurement_ids": "1-40",
            "opened": False,
        },
        "reset_unit": "complete_measurement_file",
    }
    if value.get("split") != expected_split:
        raise ValueError("Room Climate residual-burst split changed")
    if value.get("source", {}).get("held_location_C_opened") is not False:
        raise ValueError("Room Climate held location C was opened")
    budget = value.get("budget", {})
    if (
        budget.get("report_rate_ceilings") != [0.1, 0.16, 0.25]
        or float(budget.get("token_bucket_capacity_reports", -1.0)) != 4.0
        or int(budget.get("payload_bytes_per_report", -1)) != 1
        or budget.get("required_work_axes")
        != ["source_sensor_reads", "reports", "payload_bytes", "reporter_switches"]
    ):
        raise ValueError("Room Climate residual-burst budget changed")
    representations = value.get("representations", {})
    if (
        representations.get("roster") != list(REPRESENTATIONS)
        or float(representations.get("residual_scale_absolute_quantile", -1.0))
        != 0.995
        or representations.get("signed_levels") != [-7, 7]
        or float(representations.get("ewma_half_life_seconds", -1.0)) != 60.0
    ):
        raise ValueError("Room Climate residual-code roster changed")
    schedules = value.get("schedules", {})
    if (
        schedules.get("roster") != list(SCHEDULES)
        or float(schedules.get("trigger_score_absolute_quantile", -1.0)) != 0.9
        or float(schedules.get("persistent_burst_seconds", -1.0)) != 30.0
        or int(schedules.get("periodic_phase", -1)) != 0
    ):
        raise ValueError("Room Climate residual schedule roster changed")
    if value.get("model", {}).get("decoder_transition_row_weights") != [1.0, 4.0]:
        raise ValueError("Room Climate residual decoder roster changed")
    if value.get("limits", {}).get("no_location_C_access") is not True:
        raise ValueError("Room Climate residual held boundary changed")
    return value


@dataclass(frozen=True)
class SignedInt4Codebook:
    scales: np.ndarray

    def __post_init__(self) -> None:
        if (
            self.scales.shape != (2,)
            or not np.isfinite(self.scales).all()
            or np.any(self.scales <= 0.0)
        ):
            raise ValueError("Room Climate residual codebook is invalid")

    def encode(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
            raise ValueError("Room Climate residual values are invalid")
        raw = np.rint(values / self.scales).astype(np.int64)
        saturated = np.any((raw < -7) | (raw > 7), axis=1)
        quantized = np.clip(raw, -7, 7)
        wire = (((quantized[:, 0] + 7) << 4) | (quantized[:, 1] + 7)).astype(
            np.uint8
        )
        decoded = quantized.astype(np.float64) * self.scales
        return wire, decoded, saturated

    def decode(self, wire: np.ndarray) -> np.ndarray:
        wire = np.asarray(wire)
        if wire.ndim != 1 or wire.dtype != np.uint8:
            raise ValueError("Room Climate residual wire vector is invalid")
        high = (wire >> 4).astype(np.int64)
        low = (wire & 0x0F).astype(np.int64)
        if np.any(high > 14) or np.any(low > 14):
            raise ValueError("Room Climate residual wire byte contains a reserved nibble")
        return np.column_stack((high - 7, low - 7)).astype(np.float64) * self.scales

    def manifest(self) -> dict:
        return {
            "scheme": "signed_int4x2_offset_binary",
            "scales": self.scales.tolist(),
            "levels": [-7, 7],
            "zero_code": 7,
        }


@dataclass(frozen=True)
class ResidualBasis:
    item: RoomClimateMeasurement
    representation: str
    wire_code: np.ndarray
    payload_values: np.ndarray
    selector_score: np.ndarray
    saturated: np.ndarray

    def __post_init__(self) -> None:
        rows = len(self.item.event_id)
        if (
            self.representation not in REPRESENTATIONS
            or self.wire_code.shape != (rows,)
            or self.wire_code.dtype != np.uint8
            or self.payload_values.shape != (rows, 2)
            or self.selector_score.shape != (rows,)
            or self.saturated.shape != (rows,)
            or self.saturated.dtype != bool
            or not np.isfinite(self.payload_values).all()
            or not np.isfinite(self.selector_score).all()
            or np.any(self.selector_score < 0.0)
        ):
            raise ValueError("Room Climate residual basis is invalid")


@dataclass(frozen=True)
class ResidualPolicy:
    representation: str
    schedule: str
    rate: float
    threshold: float
    burst_seconds: float = 30.0
    phase: int = 0

    def __post_init__(self) -> None:
        if (
            self.representation not in REPRESENTATIONS
            or self.schedule not in SCHEDULES
            or self.rate not in (0.1, 0.16, 0.25)
            or not np.isfinite(self.threshold)
            or self.threshold < 0.0
            or self.burst_seconds <= 0.0
            or self.phase < 0
        ):
            raise ValueError("Room Climate residual policy is invalid")

    @property
    def family(self) -> str:
        return f"{self.representation}__{self.schedule}"

    @property
    def name(self) -> str:
        return f"{self.family}__rate_{self.rate:.2f}"

    def manifest(self) -> dict:
        return {
            "representation": self.representation,
            "schedule": self.schedule,
            "rate": self.rate,
            "threshold": self.threshold,
            "burst_seconds": self.burst_seconds,
            "phase": self.phase,
        }


def local_residuals(
    item: RoomClimateMeasurement,
    dynamics: ReportingDynamics,
    representation: str,
    *,
    ewma_half_life_seconds: float,
) -> np.ndarray:
    if representation not in REPRESENTATIONS[1:]:
        raise ValueError("legacy event code has no numeric climate residual")
    standardized = dynamics.normalizer.transform(item.climate)
    prior = np.zeros((MAXIMUM_NODES, 2), dtype=np.float64)
    initialized = np.zeros(MAXIMUM_NODES, dtype=bool)
    prior_time = np.zeros(MAXIMUM_NODES, dtype=np.int64)
    result = np.zeros_like(standardized)
    for row, source_node in enumerate(item.node_id):
        node = int(source_node) - 1
        current = standardized[row]
        if initialized[node]:
            result[row] = current - prior[node]
            if representation == "signed_delta_int4x2":
                prior[node] = current
            else:
                elapsed = max(0.0, (int(item.absolute_time_ms[row]) - prior_time[node]) / 1000.0)
                alpha = 1.0 - np.exp(-np.log(2.0) * elapsed / ewma_half_life_seconds)
                prior[node] += alpha * (current - prior[node])
        else:
            prior[node] = current
            initialized[node] = True
        prior_time[node] = int(item.absolute_time_ms[row])
    if not np.isfinite(result).all():
        raise RuntimeError("Room Climate local residual became nonfinite")
    return result


def fit_codebook(
    measurements: Sequence[RoomClimateMeasurement],
    dynamics: ReportingDynamics,
    representation: str,
    config: Mapping[str, object],
) -> SignedInt4Codebook:
    if not measurements or representation not in REPRESENTATIONS[1:]:
        raise ValueError("Room Climate residual codebook fit roster is invalid")
    section = config["representations"]
    values = np.concatenate(
        [
            local_residuals(
                item,
                dynamics,
                representation,
                ewma_half_life_seconds=float(section["ewma_half_life_seconds"]),
            )
            for item in measurements
        ]
    )
    quantile = float(section["residual_scale_absolute_quantile"])
    scales = np.maximum(np.quantile(np.abs(values), quantile, axis=0) / 7.0, 1.0e-8)
    scales.setflags(write=False)
    return SignedInt4Codebook(scales)


def build_residual_basis(
    item: RoomClimateMeasurement,
    dynamics: ReportingDynamics,
    representation: str,
    config: Mapping[str, object],
    *,
    codebook: SignedInt4Codebook | None = None,
    legacy: EventCodeBasis | None = None,
) -> ResidualBasis:
    if representation == "legacy_state_direction":
        if legacy is None or codebook is not None or legacy.item is not item:
            raise ValueError("Room Climate legacy basis binding is invalid")
        return ResidualBasis(
            item,
            representation,
            legacy.wire_code,
            legacy.payload_values,
            legacy.innovation_score,
            np.zeros(len(item.event_id), dtype=bool),
        )
    if codebook is None or legacy is not None:
        raise ValueError("Room Climate numeric residual basis lacks its codebook")
    raw = local_residuals(
        item,
        dynamics,
        representation,
        ewma_half_life_seconds=float(config["representations"]["ewma_half_life_seconds"]),
    )
    wire, decoded, saturated = codebook.encode(raw)
    if not np.array_equal(codebook.decode(wire), decoded):
        raise RuntimeError("Room Climate residual codec does not round-trip exactly")
    score = np.max(np.abs(raw) / codebook.scales, axis=1)
    return ResidualBasis(item, representation, wire, decoded, score, saturated)


def fit_trigger_threshold(
    bases: Sequence[ResidualBasis], config: Mapping[str, object]
) -> float:
    if not bases:
        raise ValueError("Room Climate residual trigger fit is empty")
    representation = bases[0].representation
    if any(item.representation != representation for item in bases):
        raise ValueError("Room Climate residual trigger mixes representations")
    return float(
        np.quantile(
            np.concatenate([item.selector_score for item in bases]),
            float(config["schedules"]["trigger_score_absolute_quantile"]),
        )
    )


def rollout_residual_policy(
    basis: ResidualBasis, policy: ResidualPolicy, config: Mapping[str, object]
) -> SparseReportTrace:
    if policy.representation != basis.representation:
        raise ValueError("Room Climate residual policy and payload representation differ")
    item = basis.item
    capacity = float(config["budget"]["token_bucket_capacity_reports"])
    tokens = np.zeros(MAXIMUM_NODES, dtype=np.float64)
    opportunities = np.zeros(MAXIMUM_NODES, dtype=np.int64)
    burst_until_ms = np.full(MAXIMUM_NODES, -1, dtype=np.int64)
    reports = np.zeros(len(item.event_id), dtype=bool)
    interval = max(1, int(round(1.0 / policy.rate)))
    for row, source_node in enumerate(item.node_id):
        node = int(source_node) - 1
        now = int(item.absolute_time_ms[row])
        tokens[node] = min(capacity, tokens[node] + policy.rate)
        eligible = tokens[node] + 1.0e-12 >= 1.0
        trigger = basis.selector_score[row] >= policy.threshold
        if policy.schedule == "periodic":
            report = eligible and (int(opportunities[node]) - policy.phase) % interval == 0
        elif policy.schedule == "stateless_innovation":
            report = eligible and trigger
        else:
            if trigger:
                burst_until_ms[node] = max(
                    int(burst_until_ms[node]), now + int(policy.burst_seconds * 1000.0)
                )
            report = eligible and now <= int(burst_until_ms[node])
        if report:
            reports[row] = True
            tokens[node] -= 1.0
        opportunities[node] += 1
    return sparse_trace_from_reports(
        item,
        reports=reports,
        selector_scores=basis.selector_score,
        payload_values=basis.payload_values,
        payload_bytes_per_report=int(config["budget"]["payload_bytes_per_report"]),
    )


def build_residual_history_trace(
    trace: SparseReportTrace, config: Mapping[str, object]
) -> EventFeatureTrace:
    """Build a sink view from received numeric marks and elapsed time only."""
    taus = np.asarray(config["model"]["history_decay_seconds"], dtype=np.float64)
    last = np.zeros((MAXIMUM_NODES, 2), dtype=np.float64)
    initialized = np.zeros(MAXIMUM_NODES, dtype=bool)
    last_time = np.zeros(MAXIMUM_NODES, dtype=np.int64)
    signed = np.zeros((len(taus), MAXIMUM_NODES, 2), dtype=np.float64)
    absolute = np.zeros_like(signed)
    counts = np.zeros((len(taus), MAXIMUM_NODES), dtype=np.float64)
    rows = []
    previous_time = int(trace.absolute_time_ms[0])
    for row, raw_now in enumerate(trace.absolute_time_ms):
        now = int(raw_now)
        elapsed = max(0.0, (now - previous_time) / 1000.0)
        previous_time = now
        decay = np.exp(-elapsed / taus)
        signed *= decay[:, None, None]
        absolute *= decay[:, None, None]
        counts *= decay[:, None]
        current_node = np.zeros(MAXIMUM_NODES, dtype=np.float64)
        current_payload = np.zeros(2, dtype=np.float64)
        if trace.reports[row]:
            node = int(trace.native_node_id[row]) - 1
            payload = trace.payload_values[row]
            last[node] = payload
            initialized[node] = True
            last_time[node] = now
            signed[:, node] += payload
            absolute[:, node] += np.abs(payload)
            counts[:, node] += 1.0
            current_node[node] = 1.0
            current_payload = payload
        age = np.zeros(MAXIMUM_NODES, dtype=np.float64)
        age[initialized] = np.log1p(
            np.maximum(0.0, (now - last_time[initialized]) / 1000.0)
        )
        rows.append(
            np.concatenate(
                (
                    last.ravel(),
                    signed.ravel(),
                    absolute.ravel(),
                    counts.ravel(),
                    initialized.astype(np.float64),
                    age,
                    current_node,
                    current_payload,
                )
            )
        )
    features = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(features).all():
        raise RuntimeError("Room Climate residual history became nonfinite")
    return EventFeatureTrace(
        trace.case_id,
        trace.location,
        trace.measurement_id,
        features,
        trace.labels,
        trace.native_node_id,
        trace.absolute_time_ms,
        trace.reports,
        trace.report_count,
        trace.payload_bytes,
        trace.reporter_switches,
    )


__all__ = [
    "DEFAULT_CONFIG",
    "REPRESENTATIONS",
    "SCHEDULES",
    "ResidualBasis",
    "ResidualPolicy",
    "SignedInt4Codebook",
    "build_residual_basis",
    "build_residual_history_trace",
    "fit_codebook",
    "fit_trigger_threshold",
    "load_residual_burst_config",
    "local_residuals",
    "rollout_residual_policy",
]
