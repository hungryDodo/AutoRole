"""Deterministic public-geometry A-optimal reporter schedule.

The schedule is computed from the public Q12 geometry kernel only.  It never
uses task values, faults, link outcomes, resources, case identifiers, or an
evaluator result.  Runtime nodes consume the resulting small epoch table.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json

from autorole.experiment.persistent_signed_kernel_filter_decoder import (
    KernelGeometry,
    signed_round_half_even,
)


@dataclass(frozen=True)
class AOptimalScheduleSpec:
    node_count: int = 20
    epoch_count: int = 8
    cadence_steps: int = 8
    reporter_quota: int = 4
    measurement_noise_q12: int = 256
    process_noise_q12_per_step: int = 128

    def __post_init__(self) -> None:
        if (
            self.node_count != 20
            or self.epoch_count != 8
            or self.cadence_steps != 8
            or self.reporter_quota != 4
            or self.measurement_noise_q12 != 256
            or self.process_noise_q12_per_step != 128
        ):
            raise ValueError("A-optimal schedule constants differ from the frozen rule")


@dataclass(frozen=True)
class AOptimalScheduleWork:
    offline_score_numerator_terms: int
    offline_rank_one_update_terms: int
    runtime_table_bytes: int
    runtime_membership_lookups: int

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError("schedule work values must be non-negative integers")


@dataclass(frozen=True)
class AOptimalReporterSchedule:
    coordinate_sha256: str
    kernel_decoder_sha256: str
    spec: AOptimalScheduleSpec
    reporter_sets: tuple[tuple[int, ...], ...]
    work: AOptimalScheduleWork
    schedule_sha256: str

    def __post_init__(self) -> None:
        for name in ("coordinate_sha256", "kernel_decoder_sha256", "schedule_sha256"):
            value = getattr(self, name)
            if type(value) is not str or len(value) != 64:
                raise ValueError(f"{name} must be one lowercase SHA-256")
            try:
                canonical = bytes.fromhex(value).hex()
            except ValueError as error:
                raise ValueError(f"{name} must be one lowercase SHA-256") from error
            if canonical != value:
                raise ValueError(f"{name} must be one lowercase SHA-256")
        if len(self.reporter_sets) != self.spec.epoch_count:
            raise ValueError("schedule must contain one reporter set per epoch")
        for reporters in self.reporter_sets:
            if (
                len(reporters) != self.spec.reporter_quota
                or tuple(sorted(reporters)) != reporters
                or len(set(reporters)) != len(reporters)
                or any(not 1 <= node < self.spec.node_count for node in reporters)
            ):
                raise ValueError("each epoch needs four unique sorted remote reporters")
        expected = _schedule_sha(
            self.coordinate_sha256,
            self.kernel_decoder_sha256,
            self.spec,
            self.reporter_sets,
            self.work,
        )
        if self.schedule_sha256 != expected:
            raise ValueError("schedule SHA differs from its canonical public table")

    def reporters(self, epoch: int) -> tuple[int, ...]:
        if type(epoch) is not int or not 0 <= epoch < self.spec.epoch_count:
            raise ValueError("epoch is outside the frozen schedule")
        return self.reporter_sets[epoch]

    def is_reporter(self, node: int, epoch: int) -> bool:
        if type(node) is not int or not 0 <= node < self.spec.node_count:
            raise ValueError("node is outside the frozen schedule")
        return node in self.reporters(epoch)

    def manifest(self) -> dict[str, object]:
        return {
            "schema": "autorole.public-geometry-a-optimal-schedule.v1",
            "coordinate_sha256": self.coordinate_sha256,
            "kernel_decoder_sha256": self.kernel_decoder_sha256,
            "spec": asdict(self.spec),
            "reporter_sets": [list(row) for row in self.reporter_sets],
            "work": asdict(self.work),
            "schedule_sha256": self.schedule_sha256,
            "causal_inputs": "public_geometry_fixed_constants_and_epoch_only",
            "runtime_form": "precomputed_8_by_4_node_id_table",
        }


def _schedule_sha(
    coordinate_sha256: str,
    kernel_decoder_sha256: str,
    spec: AOptimalScheduleSpec,
    reporter_sets: tuple[tuple[int, ...], ...],
    work: AOptimalScheduleWork,
) -> str:
    document = {
        "schema": "autorole.public-geometry-a-optimal-schedule.v1",
        "coordinate_sha256": coordinate_sha256,
        "kernel_decoder_sha256": kernel_decoder_sha256,
        "spec": asdict(spec),
        "reporter_sets": [list(row) for row in reporter_sets],
        "work": asdict(work),
    }
    canonical = json.dumps(
        document, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _trace_reduction_score(
    covariance_q12: list[list[int]], node: int, measurement_noise_q12: int
) -> tuple[int, int]:
    denominator = covariance_q12[node][node] + measurement_noise_q12
    if denominator <= 0:
        raise ValueError("A-optimal score denominator must be positive")
    numerator = sum(covariance_q12[target][node] ** 2 for target in range(20))
    return numerator, denominator


def _rank_one_update(
    covariance_q12: list[list[int]], node: int, measurement_noise_q12: int
) -> None:
    denominator = covariance_q12[node][node] + measurement_noise_q12
    if denominator <= 0:
        raise ValueError("covariance update denominator must be positive")
    column = tuple(covariance_q12[row][node] for row in range(20))
    for left in range(20):
        for right in range(left, 20):
            reduction = signed_round_half_even(
                column[left] * column[right], denominator
            )
            value = covariance_q12[left][right] - reduction
            if left == right:
                value = max(value, 0)
            covariance_q12[left][right] = value
            covariance_q12[right][left] = value


def _best_remote(
    covariance_q12: list[list[int]], selected: set[int], noise: int
) -> int:
    best_node: int | None = None
    best_numerator = best_denominator = 0
    for node in range(1, 20):
        if node in selected:
            continue
        numerator, denominator = _trace_reduction_score(
            covariance_q12, node, noise
        )
        if (
            best_node is None
            or numerator * best_denominator > best_numerator * denominator
            or (
                numerator * best_denominator == best_numerator * denominator
                and node < best_node
            )
        ):
            best_node = node
            best_numerator, best_denominator = numerator, denominator
    if best_node is None:
        raise RuntimeError("A-optimal selection exhausted remote nodes")
    return best_node


def build_a_optimal_schedule(
    geometry: KernelGeometry,
    spec: AOptimalScheduleSpec | None = None,
) -> AOptimalReporterSchedule:
    """Build one fixed schedule without reading any dynamic episode state."""

    if not isinstance(geometry, KernelGeometry):
        raise TypeError("schedule construction requires a fixed KernelGeometry")
    fixed = AOptimalScheduleSpec() if spec is None else spec
    if not isinstance(fixed, AOptimalScheduleSpec):
        raise TypeError("spec must be AOptimalScheduleSpec")
    if len(geometry.weights_q) != fixed.node_count:
        raise ValueError("kernel and schedule node counts differ")
    covariance = [list(row) for row in geometry.weights_q]
    reporter_sets: list[tuple[int, ...]] = []
    score_terms = update_terms = 0
    for _epoch in range(fixed.epoch_count):
        # Greedy batch selection needs a temporary posterior so the four
        # public reporters are not redundant.  Do not carry those four
        # hypothetical one-shot updates into the next epoch: the actual
        # forecast below already applies all eight planned observations.
        selection_covariance = [row.copy() for row in covariance]
        selected: set[int] = set()
        for _slot in range(fixed.reporter_quota):
            # Every remaining remote contributes one N-term score numerator.
            score_terms += (fixed.node_count - 1 - len(selected)) * fixed.node_count
            node = _best_remote(
                selection_covariance, selected, fixed.measurement_noise_q12
            )
            selected.add(node)
            _rank_one_update(
                selection_covariance, node, fixed.measurement_noise_q12
            )
            update_terms += fixed.node_count * (fixed.node_count + 1) // 2
        reporters = tuple(sorted(selected))
        reporter_sets.append(reporters)
        # Forecast the planned next-epoch information state.  The sink and the
        # four public reporters are expected once per step; no realized outcome
        # is read back into this public schedule.
        for _step in range(fixed.cadence_steps):
            for node in (0,) + reporters:
                _rank_one_update(
                    covariance, node, fixed.measurement_noise_q12
                )
                update_terms += fixed.node_count * (fixed.node_count + 1) // 2
            for node in range(fixed.node_count):
                covariance[node][node] += fixed.process_noise_q12_per_step
    rows = tuple(reporter_sets)
    work = AOptimalScheduleWork(
        offline_score_numerator_terms=score_terms,
        offline_rank_one_update_terms=update_terms,
        runtime_table_bytes=fixed.epoch_count * fixed.reporter_quota,
        runtime_membership_lookups=fixed.node_count * fixed.epoch_count,
    )
    digest = _schedule_sha(
        geometry.coordinate_sha256,
        geometry.decoder_sha256,
        fixed,
        rows,
        work,
    )
    return AOptimalReporterSchedule(
        coordinate_sha256=geometry.coordinate_sha256,
        kernel_decoder_sha256=geometry.decoder_sha256,
        spec=fixed,
        reporter_sets=rows,
        work=work,
        schedule_sha256=digest,
    )


__all__ = [
    "AOptimalReporterSchedule",
    "AOptimalScheduleSpec",
    "AOptimalScheduleWork",
    "build_a_optimal_schedule",
]
