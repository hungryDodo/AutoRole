"""All-train-block Q7 calibration for the exploratory Intel UTC grid."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import os
import tempfile

import numpy as np

from autorole.data.intel_utc30s_exploratory import (
    BLOCK_STEPS,
    CHANNELS,
    SelectedBlock,
    _remove_stage,
    build_structural_index,
    decode_blocks,
    quantize_payload,
)
from autorole.data.paths import resolve_data_root
from autorole.experiment.n1_indoor_intel_prepared_v3_contract import intel_split_name


@dataclass(frozen=True)
class IntelUtc30sCalibrationV2Config:
    raw_root_name: str
    output_path: str
    replay_train_blocks: tuple[tuple[int, int], ...]
    validation_blocks: tuple[tuple[int, int], ...]
    expected_all_train_block_count: int = 125
    q7_percentile: float = 99.0
    q7_target_code: int = 120
    validation_saturation_stop: float = 0.02
    maximum_channel_spool_bytes: int = 64 * 1024 * 1024

    def __post_init__(self) -> None:
        if self.raw_root_name != "intel_lab_data":
            raise ValueError("v2 is bound to intel_lab_data")
        if not self.replay_train_blocks or len(self.validation_blocks) != 3:
            raise ValueError("v2 requires replay train blocks and exactly three validation blocks")
        if any(intel_split_name(segment) != "train" for segment, _ in self.replay_train_blocks):
            raise ValueError("replay train block is not train-owned")
        if any(intel_split_name(segment) != "val" for segment, _ in self.validation_blocks):
            raise ValueError("validation block is not validation-owned")
        if set(self.replay_train_blocks) & set(self.validation_blocks):
            raise ValueError("replay train and validation block rosters overlap")
        if self.expected_all_train_block_count != 125:
            raise ValueError("v2 expects the frozen 125 complete train blocks")
        if not 50.0 <= self.q7_percentile <= 100.0:
            raise ValueError("Q7 percentile must be in [50, 100]")
        if not 1 <= self.q7_target_code <= 127:
            raise ValueError("Q7 target code must be in [1, 127]")
        if not 0.0 < self.validation_saturation_stop < 1.0:
            raise ValueError("validation saturation stop must be in (0, 1)")
        if self.maximum_channel_spool_bytes < 1024:
            raise ValueError("channel spool bound is too small")


def materialize_intel_utc30s_calibration_v2(
    config: IntelUtc30sCalibrationV2Config, *, project_root: Path
) -> dict[str, object]:
    raw_path = resolve_data_root() / config.raw_root_name / "data.txt"
    if not raw_path.is_file() or raw_path.is_symlink():
        raise FileNotFoundError(f"canonical Intel data.txt is unavailable: {raw_path}")
    output = project_root / config.output_path
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"v2 output already exists: {output}")
    with tempfile.TemporaryDirectory(prefix="autorole-intel-q7-v2-") as temporary:
        workspace = Path(temporary)
        index = build_structural_index(raw_path, workspace)
        all_train = all_train_blocks(index["segments"])
        if len(all_train) != config.expected_all_train_block_count:
            raise ValueError("complete train block count differs from the frozen v2 expectation")
        spool = spool_all_train_values(
            raw_path, index["offsets"], index["minimum_bin"], all_train,
            workspace, config.maximum_channel_spool_bytes,
        )
        calibration = fit_spooled_q7(spool, workspace, config)
        replay = {
            "train": requested_blocks(
                index["segments"], config.replay_train_blocks, "train"
            ),
            "val": requested_blocks(
                index["segments"], config.validation_blocks, "val"
            ),
        }
        decoded = {
            split: decode_blocks(
                raw_path, index["offsets"], index["minimum_bin"], replay[split]
            )
            for split in ("train", "val")
        }
        quantized = {
            split: quantize_payload(
                decoded[split]["values"], decoded[split]["mask"],
                calibration["center"], calibration["denominator"],
            )
            for split in ("train", "val")
        }
        decision = (
            "AUTHORIZE_INTEL_TRIGGER_DESIGN_ONLY"
            if max(quantized["val"]["saturation"]) <= config.validation_saturation_stop
            else "STOP_INTEL_TRIGGER_CALIBRATION_SHIFT"
        )
        stage = output.parent / f".{output.name}.tmp-{os.getpid()}"
        if stage.exists():
            raise FileExistsError(f"temporary v2 output already exists: {stage}")
        stage.mkdir(parents=True)
        try:
            for split in ("train", "val"):
                np.savez_compressed(
                    stage / f"{split}.npz",
                    q7=quantized[split]["q7"],
                    mask=decoded[split]["mask"].astype(np.uint8),
                    timestamps_us=decoded[split]["timestamps_us"],
                    segment_ordinals=np.asarray(
                        [row.segment_ordinal for row in replay[split]], dtype=np.int16
                    ),
                    block_ordinals=np.asarray(
                        [row.block_ordinal for row in replay[split]], dtype=np.int16
                    ),
                )
            report: dict[str, object] = {
                "schema": "autorole.intel-utc30s-all-train-q7.exploration.v2",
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
                "calibration": {
                    "fit_scope": "all_125_train_blocks_observed_finite_values_only",
                    "all_train_block_count": len(all_train),
                    "payload_passes": 1,
                    "spool_quantile_passes": 2,
                    "bounded_memory_method": (
                        "per_channel_float32_disk_spool_then_chunked_absolute_deviation"
                    ),
                    "observed_counts": spool["counts"],
                    "spool_bytes": spool["bytes"],
                    "maximum_channel_spool_bytes": config.maximum_channel_spool_bytes,
                    "center": calibration["center"].tolist(),
                    "denominator": calibration["denominator"].tolist(),
                    "raw_min": calibration["raw_min"],
                    "raw_max": calibration["raw_max"],
                    "q7_target_code": config.q7_target_code,
                    "train_saturation_count": calibration["saturation_count"],
                    "train_saturation_fraction": calibration["saturation_fraction"],
                    "validation_used_for_fit_or_selection": False,
                },
                "replay": {
                    split: {
                        "blocks": [
                            {
                                "segment_ordinal": row.segment_ordinal,
                                "block_ordinal": row.block_ordinal,
                                "reset_id": row.reset_id,
                            }
                            for row in replay[split]
                        ],
                        "observed_channel_count": int(np.sum(decoded[split]["mask"])),
                        "saturation_fraction_by_channel": quantized[split]["saturation"],
                    }
                    for split in ("train", "val")
                },
                "test_boundary": {
                    "test_blocks_materialized": 0,
                    "test_payload_values_parsed": False,
                    "structural_metadata_scan_includes_all_rows": True,
                },
                "admission": {
                    "validation_saturation_stop": config.validation_saturation_stop,
                    "all_validation_channels_no_higher_than_stop": max(
                        quantized["val"]["saturation"]
                    ) <= config.validation_saturation_stop,
                    "decision": decision,
                    "trigger_executed": False,
                },
                "claim_boundary": (
                    "all_train_block_Q7_calibration_and_fixed_validation_replay_only_"
                    "no_trigger_no_task_Pareto_no_radio_no_runtime_or_energy"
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


def all_train_blocks(segments: list[list[int]]) -> list[SelectedBlock]:
    result = []
    for segment_ordinal, segment in enumerate(segments):
        if len(segment) < BLOCK_STEPS:
            continue
        if intel_split_name(segment_ordinal) != "train":
            continue
        for block_ordinal in range(len(segment) // BLOCK_STEPS):
            start = block_ordinal * BLOCK_STEPS
            bins = tuple(segment[start : start + BLOCK_STEPS])
            result.append(
                SelectedBlock("train", segment_ordinal, block_ordinal, bins)
            )
    return result


def requested_blocks(
    segments: list[list[int]], requested: tuple[tuple[int, int], ...], split: str
) -> list[SelectedBlock]:
    result = []
    for segment_ordinal, block_ordinal in requested:
        if segment_ordinal >= len(segments) or intel_split_name(segment_ordinal) != split:
            raise ValueError(f"requested {split} segment is absent or split-mismatched")
        start = block_ordinal * BLOCK_STEPS
        bins = tuple(segments[segment_ordinal][start : start + BLOCK_STEPS])
        if len(bins) != BLOCK_STEPS or any(
            right != left + 1 for left, right in zip(bins, bins[1:])
        ):
            raise ValueError(f"requested {split} block is incomplete or crosses reset")
        result.append(SelectedBlock(split, segment_ordinal, block_ordinal, bins))
    return result


def spool_all_train_values(
    raw_path: Path,
    offsets: np.memmap,
    minimum_bin: int,
    blocks: list[SelectedBlock],
    workspace: Path,
    maximum_channel_spool_bytes: int,
) -> dict[str, object]:
    paths = [workspace / f"train-channel-{channel}.f4" for channel in range(len(CHANNELS))]
    streams = [path.open("wb") for path in paths]
    counts = [0] * len(CHANNELS)
    try:
        for block in blocks:
            decoded = decode_blocks(raw_path, offsets, minimum_bin, [block])
            for channel, stream in enumerate(streams):
                observed = decoded["values"][..., channel][decoded["mask"][..., channel]]
                payload = np.asarray(observed, dtype="<f4").tobytes()
                stream.write(payload)
                counts[channel] += int(observed.size)
                if counts[channel] * 4 > maximum_channel_spool_bytes:
                    raise ValueError("train channel spool exceeds its frozen byte bound")
    finally:
        for stream in streams:
            stream.close()
    if any(count == 0 for count in counts):
        raise ValueError("all train channels must have finite observed values")
    return {
        "paths": paths,
        "counts": counts,
        "bytes": [path.stat().st_size for path in paths],
    }


def fit_spooled_q7(
    spool: dict[str, object], workspace: Path,
    config: IntelUtc30sCalibrationV2Config,
) -> dict[str, object]:
    centers, denominators = [], []
    raw_min, raw_max = [], []
    saturation_count, saturation_fraction = [], []
    for channel, (path, count) in enumerate(zip(spool["paths"], spool["counts"], strict=True)):
        values = np.memmap(path, mode="r", dtype="<f4", shape=(count,))
        center = float(np.percentile(values, 50.0, method="linear"))
        deviations_path = workspace / f"train-channel-{channel}-deviation.f4"
        deviations = np.memmap(deviations_path, mode="w+", dtype="<f4", shape=(count,))
        for start in range(0, count, 262_144):
            stop = min(start + 262_144, count)
            deviations[start:stop] = np.abs(values[start:stop] - center)
        deviation = float(
            np.percentile(deviations, config.q7_percentile, method="linear")
        )
        denominator = max(deviation / (config.q7_target_code / 128.0), 1e-6)
        threshold = denominator * (127.0 / 128.0)
        saturated = 0
        for start in range(0, count, 262_144):
            stop = min(start + 262_144, count)
            saturated += int(np.count_nonzero(deviations[start:stop] > threshold))
        centers.append(center)
        denominators.append(denominator)
        raw_min.append(float(np.min(values)))
        raw_max.append(float(np.max(values)))
        saturation_count.append(saturated)
        saturation_fraction.append(saturated / count)
        del deviations, values
        deviations_path.unlink()
    return {
        "center": np.asarray(centers, dtype=np.float64),
        "denominator": np.asarray(denominators, dtype=np.float64),
        "raw_min": raw_min,
        "raw_max": raw_max,
        "saturation_count": saturation_count,
        "saturation_fraction": saturation_fraction,
    }


__all__ = [
    "IntelUtc30sCalibrationV2Config", "all_train_blocks", "fit_spooled_q7",
    "materialize_intel_utc30s_calibration_v2", "requested_blocks",
    "spool_all_train_values",
]
