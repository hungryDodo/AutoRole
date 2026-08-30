"""Exploratory Intel Lab UTC-grid child with no test-payload decoding."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import math
import os
import tempfile

import numpy as np

from autorole.data.n1_real_timebase_v3 import _intel_structural
from autorole.data.paths import resolve_data_root
from autorole.experiment.n1_indoor_intel_prepared_v3_contract import (
    GRID_PERIOD_US,
    grid_center_us,
    grid_index,
    intel_split_name,
)


CHANNELS = ("temperature", "humidity", "light", "voltage")
NODE_COUNT = 54
BLOCK_STEPS = 512
MISSING_OFFSET = -1


@dataclass(frozen=True)
class IntelUtc30sConfig:
    raw_root_name: str
    output_path: str
    train_blocks: tuple[tuple[int, int], ...]
    validation_blocks: tuple[tuple[int, int], ...]
    q7_percentile: float = 99.0
    q7_target_code: int = 120

    def __post_init__(self) -> None:
        if self.raw_root_name != "intel_lab_data":
            raise ValueError("the exploratory adapter is bound to intel_lab_data")
        if not self.train_blocks or len(self.validation_blocks) < 3:
            raise ValueError("train blocks and at least three validation blocks are required")
        if set(self.train_blocks) & set(self.validation_blocks):
            raise ValueError("train and validation block rosters must be disjoint")
        if any(intel_split_name(segment) != "train" for segment, _ in self.train_blocks):
            raise ValueError("a declared train block is outside a train segment")
        if any(
            intel_split_name(segment) != "val"
            for segment, _ in self.validation_blocks
        ):
            raise ValueError("a declared validation block is outside a validation segment")
        if any(segment < 0 or block < 0 for segment, block in (
            *self.train_blocks, *self.validation_blocks
        )):
            raise ValueError("segment and block ordinals must be non-negative")
        if not 50.0 <= self.q7_percentile <= 100.0:
            raise ValueError("Q7 percentile must be in [50, 100]")
        if not 1 <= self.q7_target_code <= 127:
            raise ValueError("Q7 target code must be in [1, 127]")


@dataclass(frozen=True)
class SelectedBlock:
    split: str
    segment_ordinal: int
    block_ordinal: int
    bin_indices: tuple[int, ...]

    @property
    def reset_id(self) -> str:
        return (
            f"data.txt\x1ftime_grid_30s\x1f{self.segment_ordinal}"
            f"\x1f{self.block_ordinal}"
        )


def materialize_intel_utc30s(
    config: IntelUtc30sConfig, *, project_root: Path
) -> dict[str, object]:
    raw_path = resolve_data_root() / config.raw_root_name / "data.txt"
    if not raw_path.is_file() or raw_path.is_symlink():
        raise FileNotFoundError(f"canonical Intel data.txt is unavailable: {raw_path}")
    output = project_root / config.output_path
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"exploratory output already exists: {output}")
    with tempfile.TemporaryDirectory(prefix="autorole-intel-utc30s-") as temporary:
        workspace = Path(temporary)
        index = build_structural_index(raw_path, workspace)
        blocks = select_blocks(index["segments"], config)
        decoded = {
            split: decode_blocks(raw_path, index["offsets"], index["minimum_bin"], rows)
            for split, rows in (
                ("train", blocks["train"]), ("val", blocks["val"])
            )
        }
        center, denominator = fit_train_q7(
            decoded["train"]["values"], decoded["train"]["mask"], config
        )
        quantized = {
            split: quantize_payload(
                decoded[split]["values"], decoded[split]["mask"], center, denominator
            )
            for split in ("train", "val")
        }
        stage = output.parent / f".{output.name}.tmp-{os.getpid()}"
        if stage.exists():
            raise FileExistsError(f"temporary output already exists: {stage}")
        stage.mkdir(parents=True)
        try:
            for split in ("train", "val"):
                np.savez_compressed(
                    stage / f"{split}.npz",
                    q7=quantized[split]["q7"],
                    mask=decoded[split]["mask"].astype(np.uint8),
                    timestamps_us=decoded[split]["timestamps_us"],
                    segment_ordinals=np.asarray(
                        [row.segment_ordinal for row in blocks[split]], dtype=np.int16
                    ),
                    block_ordinals=np.asarray(
                        [row.block_ordinal for row in blocks[split]], dtype=np.int16
                    ),
                )
            report: dict[str, object] = {
                "schema": "autorole.intel-utc30s-reset-safe.exploration.v1",
                "config": asdict(config),
                "source": {
                    "path": str(raw_path),
                    "size_bytes": raw_path.stat().st_size,
                    "physical_rows": index["physical_rows"],
                    "structurally_eligible_rows": index["eligible_rows"],
                    "structurally_excluded_rows": index["excluded_rows"],
                    "duplicate_rows_dropped": index["duplicates"],
                    "occupied_bin_count": index["occupied_bin_count"],
                    "contiguous_segment_count": len(index["segments"]),
                    "complete_block_count": sum(
                        len(segment) // BLOCK_STEPS for segment in index["segments"]
                    ),
                },
                "timebase": {
                    "parse": "ASCII date/time interpreted as UTC",
                    "period_us": GRID_PERIOD_US,
                    "duplicate_choice": (
                        "nearest_to_30s_bin_center_then_timestamp_then_source_offset"
                    ),
                    "segment_boundary": "nonconsecutive_occupied_bin",
                    "block_steps": BLOCK_STEPS,
                    "reset": "every_materialized_block_start",
                    "interpolation": False,
                },
                "splits": {
                    split: [
                        {
                            "segment_ordinal": row.segment_ordinal,
                            "block_ordinal": row.block_ordinal,
                            "reset_id": row.reset_id,
                            "observed_channel_count": int(
                                np.sum(decoded[split]["mask"][position])
                            ),
                        }
                        for position, row in enumerate(blocks[split])
                    ]
                    for split in ("train", "val")
                },
                "normalization": {
                    "fit_scope": "selected_train_blocks_observed_finite_values_only",
                    "validation_used_for_fit_or_selection": False,
                    "center_method": "per_channel_train_median",
                    "denominator_method": "train_p99_absolute_deviation_for_q7_target",
                    "center": center.tolist(),
                    "denominator": denominator.tolist(),
                    "q7_target_code": config.q7_target_code,
                    "representable_codes": [-127, 127],
                    "extreme_finite_policy": "saturate_and_count_never_refit_on_validation",
                    "nonfinite_policy": "missing_mask",
                    "train_saturation_fraction_by_channel": quantized["train"]["saturation"],
                    "validation_saturation_fraction_by_channel": quantized["val"]["saturation"],
                },
                "test_boundary": {
                    "test_blocks_materialized": 0,
                    "test_payload_values_parsed": False,
                    "structural_metadata_scan_includes_all_rows": True,
                },
                "claim_boundary": (
                    "exploratory_real_payload_timebase_and_Q7_data_smoke_only_no_task_"
                    "Pareto_no_physical_radio_no_final_anomaly_semantics"
                ),
            }
            (stage / "metadata.json").write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            stage.rename(output)
        except BaseException:
            _remove_stage(stage)
            raise
        finally:
            del index["offsets"]
    return report


def build_structural_index(raw_path: Path, workspace: Path) -> dict[str, object]:
    low: int | None = None
    high: int | None = None
    physical = eligible = excluded = 0
    with raw_path.open("rb") as stream:
        for line in stream:
            physical += 1
            parsed = _intel_structural(line.split())
            if parsed is None:
                excluded += 1
                continue
            eligible += 1
            index = grid_index(parsed[0])
            low = index if low is None else min(low, index)
            high = index if high is None else max(high, index)
    if low is None or high is None:
        raise ValueError("Intel source has no eligible UTC-grid rows")
    shape = (high - low + 1, NODE_COUNT)
    offsets = np.memmap(
        workspace / "offsets.i8", mode="w+", dtype=np.int64, shape=shape
    )
    residuals = np.memmap(
        workspace / "residuals.i4", mode="w+", dtype=np.int32, shape=shape
    )
    offsets.fill(MISSING_OFFSET)
    residuals.fill(0)
    duplicates = 0
    with raw_path.open("rb") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            parsed = _intel_structural(line.split())
            if parsed is None:
                continue
            timestamp, _, mote = parsed
            bin_index = grid_index(timestamp)
            position = (bin_index - low, mote - 1)
            residual = timestamp - bin_index * GRID_PERIOD_US
            prior_offset = int(offsets[position])
            if prior_offset == MISSING_OFFSET:
                offsets[position] = offset
                residuals[position] = residual
                continue
            duplicates += 1
            prior_residual = int(residuals[position])
            if (
                abs(residual - GRID_PERIOD_US // 2), residual, offset
            ) < (
                abs(prior_residual - GRID_PERIOD_US // 2),
                prior_residual,
                prior_offset,
            ):
                offsets[position] = offset
                residuals[position] = residual
    occupied_local = np.flatnonzero(np.any(offsets >= 0, axis=1)).tolist()
    occupied = [low + int(value) for value in occupied_local]
    segments: list[list[int]] = []
    for value in occupied:
        if not segments or value != segments[-1][-1] + 1:
            segments.append([])
        segments[-1].append(value)
    del residuals
    return {
        "offsets": offsets,
        "minimum_bin": low,
        "segments": segments,
        "physical_rows": physical,
        "eligible_rows": eligible,
        "excluded_rows": excluded,
        "duplicates": duplicates,
        "occupied_bin_count": len(occupied),
    }


def select_blocks(
    segments: list[list[int]], config: IntelUtc30sConfig
) -> dict[str, list[SelectedBlock]]:
    result: dict[str, list[SelectedBlock]] = {"train": [], "val": []}
    for split, requested in (
        ("train", config.train_blocks), ("val", config.validation_blocks)
    ):
        for segment_ordinal, block_ordinal in requested:
            if segment_ordinal >= len(segments):
                raise ValueError("requested segment is absent")
            segment = segments[segment_ordinal]
            start = block_ordinal * BLOCK_STEPS
            bins = tuple(segment[start : start + BLOCK_STEPS])
            if len(bins) != BLOCK_STEPS:
                raise ValueError("requested block is incomplete")
            if any(right != left + 1 for left, right in zip(bins, bins[1:])):
                raise ValueError("requested block crosses an occupied-bin reset")
            result[split].append(
                SelectedBlock(split, segment_ordinal, block_ordinal, bins)
            )
    return result


def decode_blocks(
    raw_path: Path,
    offsets: np.memmap,
    minimum_bin: int,
    blocks: list[SelectedBlock],
) -> dict[str, np.ndarray]:
    values = np.zeros((len(blocks), BLOCK_STEPS, NODE_COUNT, len(CHANNELS)), np.float32)
    mask = np.zeros_like(values, dtype=bool)
    timestamps = np.zeros((len(blocks), BLOCK_STEPS), np.int64)
    with raw_path.open("rb") as stream:
        for group, block in enumerate(blocks):
            timestamps[group] = [grid_center_us(index) for index in block.bin_indices]
            for step, bin_index in enumerate(block.bin_indices):
                for node in np.flatnonzero(offsets[bin_index - minimum_bin] >= 0):
                    source_offset = int(offsets[bin_index - minimum_bin, node])
                    stream.seek(source_offset)
                    fields = stream.readline().split()
                    parsed = _intel_structural(fields)
                    if (
                        parsed is None or grid_index(parsed[0]) != bin_index
                        or parsed[2] != int(node) + 1
                    ):
                        raise ValueError("selected Intel row changed during payload decode")
                    for channel, raw in enumerate(fields[4:8]):
                        try:
                            value = float(raw)
                        except (ValueError, OverflowError):
                            continue
                        if math.isfinite(value) and abs(value) <= np.finfo(np.float32).max:
                            values[group, step, node, channel] = value
                            mask[group, step, node, channel] = True
    return {"values": values, "mask": mask, "timestamps_us": timestamps}


def fit_train_q7(
    values: np.ndarray, mask: np.ndarray, config: IntelUtc30sConfig
) -> tuple[np.ndarray, np.ndarray]:
    center = np.zeros(len(CHANNELS), np.float64)
    denominator = np.ones(len(CHANNELS), np.float64)
    for channel in range(len(CHANNELS)):
        observed = values[..., channel][mask[..., channel]].astype(np.float64)
        if not observed.size:
            raise ValueError(f"train channel {CHANNELS[channel]} is empty")
        center[channel] = np.median(observed)
        absolute = np.abs(observed - center[channel])
        robust = np.percentile(absolute, config.q7_percentile)
        denominator[channel] = max(
            robust / (config.q7_target_code / 128.0), 1e-6
        )
    return center, denominator


def quantize_payload(
    values: np.ndarray, mask: np.ndarray, center: np.ndarray, denominator: np.ndarray
) -> dict[str, object]:
    normalized = (values - center.reshape(1, 1, 1, -1)) / denominator.reshape(
        1, 1, 1, -1
    )
    scaled = normalized * 128.0
    q7 = np.clip(np.rint(scaled), -127, 127).astype(np.int8)
    q7[~mask] = 0
    saturation = []
    for channel in range(len(CHANNELS)):
        observed = mask[..., channel]
        saturation.append(
            float(np.mean(np.abs(scaled[..., channel][observed]) > 127.0))
            if np.any(observed) else 0.0
        )
    return {"q7": q7, "saturation": saturation}


def _remove_stage(path: Path) -> None:
    if not path.exists() or path.is_symlink():
        return
    for child in path.iterdir():
        if child.is_file() and not child.is_symlink():
            child.unlink()
        else:
            raise RuntimeError("unexpected exploratory staging entry")
    path.rmdir()


__all__ = [
    "BLOCK_STEPS", "CHANNELS", "IntelUtc30sConfig", "SelectedBlock",
    "build_structural_index", "decode_blocks", "fit_train_q7",
    "materialize_intel_utc30s", "quantize_payload", "select_blocks",
]
