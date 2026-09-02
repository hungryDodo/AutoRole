from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from typing import Any, Mapping

import torch

from autorole.export.int8_export import export_model_header
from autorole.hardware.runtime_board_profile import sha256_path
from autorole.hardware.runtime_profile import RuntimeProfileCapture
from autorole.models.cell import AutoRoleCell
from autorole.utils.config import load_config


@dataclass(frozen=True)
class RuntimeShapeSpec:
    label: str
    seed: int
    sensor_dim: int
    task_dim: int
    hidden_dim: int
    message_dim: int
    sensor_embed_dim: int
    message_embed_dim: int

    def __post_init__(self) -> None:
        if not self.label.startswith("shape_"):
            raise ValueError("runtime shape labels must use the shape_ prefix")
        for field, value in asdict(self).items():
            if field != "label" and (not isinstance(value, int) or value <= 0):
                raise ValueError(f"{field} must be a positive integer")


@dataclass(frozen=True)
class MaterializedRuntimeShape:
    spec: RuntimeShapeSpec
    generated_dir: Path
    checkpoint_sha256: str
    header_sha256: str
    checkpoint_bytes: int
    header_bytes: int


SHAPES = (
    RuntimeShapeSpec("shape_small", 91001, 2, 2, 8, 4, 8, 8),
    RuntimeShapeSpec("shape_current", 91002, 2, 2, 16, 8, 16, 16),
    RuntimeShapeSpec("shape_wide", 91003, 2, 2, 32, 16, 32, 32),
)
OCCUPANCIES = (1, 2, 4, 6)
BATCHES = (1, 2)


def _shape_config(spec: RuntimeShapeSpec, *, max_neighbors: int) -> dict[str, Any]:
    if max_neighbors <= 0:
        raise ValueError("max_neighbors must be positive")
    config = deepcopy(load_config("configs/qat_q7_smoke.yaml"))
    config["seed"] = spec.seed
    config["model"].update(
        sensor_dim=spec.sensor_dim,
        task_dim=spec.task_dim,
        hidden_dim=spec.hidden_dim,
        message_dim=spec.message_dim,
        sensor_embed_dim=spec.sensor_embed_dim,
        msg_embed_dim=spec.message_embed_dim,
        state_depth=2,
        role_count=5,
        meta_dim=4,
    )
    config["graph"]["max_neighbors"] = max_neighbors
    config["hardware"]["max_mailbox_neighbors"] = max_neighbors
    return config


def materialize_runtime_shape_specs(
    root: Path,
    specs: tuple[RuntimeShapeSpec, ...],
    *,
    max_neighbors: int,
) -> tuple[MaterializedRuntimeShape, ...]:
    root = root.resolve()
    if not specs or len({spec.label for spec in specs}) != len(specs):
        raise ValueError("runtime shape roster must be nonempty with unique labels")
    if max_neighbors <= 0:
        raise ValueError("max_neighbors must be positive")
    if root.exists() and (root.is_symlink() or not root.is_dir()):
        raise ValueError("runtime shape root must be a real directory")
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rows = []
    for spec in specs:
        directory = root / spec.label
        if directory.exists() and (directory.is_symlink() or not directory.is_dir()):
            raise ValueError(f"unsafe runtime shape directory: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
        checkpoint = directory / "checkpoint.pt"
        header = directory / "weights_autorole.h"
        if checkpoint.is_symlink() or header.is_symlink():
            raise ValueError("runtime shape artifacts must not be symlinks")
        config = _shape_config(spec, max_neighbors=max_neighbors)
        torch.manual_seed(spec.seed)
        model = AutoRoleCell(config)
        torch.save(
            {
                "cfg": config,
                "model": model.state_dict(),
                "stage": "deterministic_runtime_shape_benchmark",
                "data_fingerprint": "synthetic_no_task_data",
            },
            checkpoint,
        )
        export_model_header(config, checkpoint, header)
        checkpoint_sha = sha256_path(checkpoint)
        text = header.read_text(encoding="utf-8")
        if f'#define AUTOROLE_EXPORT_CHECKPOINT_SHA256 "{checkpoint_sha}"' not in text:
            raise RuntimeError("exported runtime shape header does not bind its checkpoint")
        rows.append(
            MaterializedRuntimeShape(
                spec=spec,
                generated_dir=directory,
                checkpoint_sha256=checkpoint_sha,
                header_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                checkpoint_bytes=checkpoint.stat().st_size,
                header_bytes=header.stat().st_size,
            )
        )
    return tuple(rows)


def materialize_runtime_shapes(root: Path) -> tuple[MaterializedRuntimeShape, ...]:
    return materialize_runtime_shape_specs(
        root,
        SHAPES,
        max_neighbors=max(OCCUPANCIES),
    )


def summarize_shape_occupancy_matrix(
    captures: Mapping[str, Mapping[int, Mapping[int, RuntimeProfileCapture]]],
    resources: Mapping[str, Mapping[int, Mapping[int, Mapping[str, int]]]],
    *,
    expected_operator: str = "two_layer_relu_mean_max",
) -> dict[str, Any]:
    expected_shapes = {spec.label for spec in SHAPES}
    if captures.keys() != expected_shapes or resources.keys() != expected_shapes:
        raise ValueError("shape matrix does not match the frozen shape roster")
    rows: dict[str, dict[str, Any]] = {}
    all_exact = True
    all_resource_bounded = True
    all_flash_bounded = True
    all_under_deadline = True
    full_occupancy_passes: list[bool] = []
    mid_occupancy_passes: list[bool] = []
    global_profile_hz: int | None = None

    for shape in (spec.label for spec in SHAPES):
        if captures[shape].keys() != set(OCCUPANCIES):
            raise ValueError(f"{shape} does not contain the frozen occupancies")
        if resources[shape].keys() != set(OCCUPANCIES):
            raise ValueError(f"{shape} resource rows do not match occupancies")
        shape_rows: dict[str, Any] = {}
        checkpoint_values: set[str] = set()
        for occupancy in OCCUPANCIES:
            if captures[shape][occupancy].keys() != set(BATCHES):
                raise ValueError("each shape/occupancy cell requires batches 1 and 2")
            if resources[shape][occupancy].keys() != set(BATCHES):
                raise ValueError("each resource cell requires batches 1 and 2")
            reference = captures[shape][occupancy][1]
            target = captures[shape][occupancy][2]
            for batch, capture in ((1, reference), (2, target)):
                if (
                    capture.artifact != shape
                    or capture.kernel != "cmsis_s8_s32_tile"
                    or capture.message_batch != batch
                    or capture.neighbors != occupancy
                    or capture.output_tile != 64
                    or capture.message_operator != expected_operator
                ):
                    raise ValueError("runtime capture metadata disagrees with matrix cell")
                if global_profile_hz is None:
                    global_profile_hz = capture.profile_hz
                elif capture.profile_hz != global_profile_hz:
                    raise ValueError("runtime shape matrix profile frequency changed")
                checkpoint_values.add(capture.checkpoint_sha256)
            if (
                reference.warmup_steps != target.warmup_steps
                or reference.scored_steps != target.scored_steps
            ):
                raise ValueError("matched matrix cells use different horizons")
            reference_summary = reference.summary()
            target_summary = target.summary()
            median_ratio = (
                target_summary["median_cycles"] / reference_summary["median_cycles"]
            )
            p95_ratio = (
                target_summary["p95_cycles_nearest_rank"]
                / reference_summary["p95_cycles_nearest_rank"]
            )
            reference_resource = {
                key: int(value) for key, value in resources[shape][occupancy][1].items()
            }
            target_resource = {
                key: int(value) for key, value in resources[shape][occupancy][2].items()
            }
            if reference_resource.keys() != {"flash_bytes", "static_ram_bytes"}:
                raise ValueError("reference resource row has unexpected keys")
            if target_resource.keys() != {"flash_bytes", "static_ram_bytes"}:
                raise ValueError("target resource row has unexpected keys")
            flash_delta = target_resource["flash_bytes"] - reference_resource["flash_bytes"]
            ram_delta = (
                target_resource["static_ram_bytes"]
                - reference_resource["static_ram_bytes"]
            )
            exact = reference.checksum == target.checksum
            worst_cycles = max(
                reference_summary["max_cycles"], target_summary["max_cycles"]
            )
            assert global_profile_hz is not None
            worst_us = worst_cycles * 1_000_000 / global_profile_hz
            all_exact &= exact
            all_resource_bounded &= ram_delta <= 1024
            all_flash_bounded &= flash_delta <= 5120
            all_under_deadline &= worst_us < 20_000
            if occupancy == 6:
                full_occupancy_passes.append(median_ratio <= 0.95 and p95_ratio <= 0.95)
            if occupancy in (2, 4):
                mid_occupancy_passes.append(median_ratio <= 1.0)
            shape_rows[str(occupancy)] = {
                "batch1": reference_summary,
                "batch2": target_summary,
                "batch2_over_batch1": {
                    "median_cycle_ratio": median_ratio,
                    "median_reduction_fraction": 1.0 - median_ratio,
                    "p95_cycle_ratio": p95_ratio,
                    "p95_reduction_fraction": 1.0 - p95_ratio,
                    "flash_delta_bytes": flash_delta,
                    "static_ram_delta_bytes": ram_delta,
                },
                "exact_output": exact,
                "worst_profiled_step_us": worst_us,
                "resources": {
                    "batch1": reference_resource,
                    "batch2": target_resource,
                },
                "checksums": [reference.checksum, target.checksum],
            }
        if len(checkpoint_values) != 1:
            raise ValueError(f"{shape} cells do not share one checkpoint")
        rows[shape] = {
            "checkpoint_sha256": next(iter(checkpoint_values)),
            "occupancies": shape_rows,
        }

    gates = {
        "exact_output_in_every_cell": all_exact,
        "occupancy6_median_and_p95_gain_at_least_5_percent_all_shapes": all(
            full_occupancy_passes
        ),
        "occupancy2_and_4_median_nonregression_all_shapes": all(
            mid_occupancy_passes
        ),
        "static_ram_delta_at_most_1024_bytes_every_cell": all_resource_bounded,
        "flash_delta_at_most_5120_bytes_every_cell": all_flash_bounded,
        "every_profiled_step_under_20_ms": all_under_deadline,
    }
    return {
        "profile_hz": global_profile_hz,
        "message_operator": expected_operator,
        "shapes": rows,
        "gates": gates,
        "primary_gate_passed": all(gates.values()),
    }


__all__ = [
    "BATCHES",
    "OCCUPANCIES",
    "SHAPES",
    "MaterializedRuntimeShape",
    "RuntimeShapeSpec",
    "materialize_runtime_shape_specs",
    "materialize_runtime_shapes",
    "summarize_shape_occupancy_matrix",
]
