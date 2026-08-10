#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.export.int8_export import export_model_header
from autorole.hardware.capacity_estimates import (
    canonical_sha256,
    classify_build_failure,
    deployment_config_sha256,
    deployment_io_contract,
    deployment_quantization_contract,
    deployment_role_contract,
    estimate_candidate,
    quantization_contract,
    resource_frontier,
)
from autorole.hardware.capacity_artifacts import (
    bind_checkpoint_sensor_input,
    checkpoint_weight_source,
)
from autorole.hardware.capacity_build import west_build_command
from autorole.hardware.capacity_layout import single_image_flash_contract
from autorole.hardware.capacity_space import (
    ModelShape,
    candidate_config,
    candidate_config_shape,
    exact_parameter_count,
    generate_multiaxis_shapes,
    shape_from_config,
)
from autorole.hardware.firmware_report import analyze_firmware
from autorole.hardware.flash_layout import SINGLE_PROFILE
from autorole.models.cell import AutoRoleCell
from autorole.utils.config import load_config
from autorole.utils.provenance import (
    file_evidence,
    source_snapshot,
    zephyr_build_environment,
)


DEFAULT_WIDTHS = (16, 32, 64, 96, 128, 160, 192, 224, 256, 272, 288, 304)
CAPACITY_SOURCE_PATHS = (
    "configs/hardware/nrf52840dk_flash_layout.json",
    "scripts/hardware/audit_slot_capacity.py",
    "scripts/hardware/search_capacity.py",
    "firmware/nrf52840",
    "src/autorole/export",
    "src/autorole/models",
    "src/autorole/hardware/capacity_estimates.py",
    "src/autorole/hardware/capacity_build.py",
    "src/autorole/hardware/capacity_layout.py",
    "src/autorole/hardware/compute_graph.py",
    "src/autorole/hardware/flash_layout.py",
    "src/autorole/hardware/firmware_report.py",
    "src/autorole/hardware/kernel_contracts.py",
    "src/autorole/hardware/memory_planner.py",
    "src/autorole/hardware/slot_capacity.py",
    "src/autorole/utils/config.py",
    "src/autorole/utils/provenance.py",
)
DEFAULT_LAYOUT_MANIFEST = ROOT / "configs/hardware/nrf52840dk_flash_layout.json"
SLOT_AUDIT_TOOL = ROOT / "scripts/hardware/audit_slot_capacity.py"


def flash_layout_contract(args) -> dict[str, object]:
    manifest = Path(
        getattr(args, "layout_manifest", DEFAULT_LAYOUT_MANIFEST)
        or DEFAULT_LAYOUT_MANIFEST
    )
    return single_image_flash_contract(
        manifest,
        release_margin_bytes=int(getattr(args, "release_margin_bytes", 0)),
        acceptance_tool=SLOT_AUDIT_TOOL,
    )


def parse_shape(text: str) -> ModelShape:
    values = {}
    aliases = {
        "h": "hidden_dim",
        "se": "sensor_embed_dim",
        "me": "msg_embed_dim",
        "m": "message_dim",
        "d": "state_depth",
    }
    for item in text.split(","):
        key, separator, value = item.partition("=")
        if not separator or key.strip() not in aliases:
            raise argparse.ArgumentTypeError(
                "shape must be h=<int>,se=<int>,me=<int>,m=<int>[,d=2..4]"
            )
        values[aliases[key.strip()]] = int(value)
    required = {"hidden_dim", "sensor_embed_dim", "msg_embed_dim", "message_dim"}
    if not required.issubset(values) or any(value <= 0 for value in values.values()):
        raise argparse.ArgumentTypeError("shape needs four positive h,se,me,m dimensions")
    values.setdefault("state_depth", 2)
    if values["state_depth"] not in {2, 3, 4}:
        raise argparse.ArgumentTypeError("state depth must be 2, 3, or 4")
    return ModelShape(**values)


def inference_stack_bytes_for_shape(shape: ModelShape) -> int:
    # Model-sized intermediates live in the explicit static activation arena.
    # The remaining inference call chain is shape-independent; 1,536 B linked
    # for the largest host-built point, while runtime high-water remains a
    # board acceptance gate rather than an analytical promise.
    del shape
    return 1536


def inference_stack_bytes(width: int) -> int:
    return inference_stack_bytes_for_shape(ModelShape(width, width, width, 8))


def run_search(args) -> dict:
    if args.cmsis_nn and args.direct_dsp:
        raise ValueError("--cmsis-nn and --direct-dsp are mutually exclusive")
    base = load_config(args.config)
    checkpoint = getattr(args, "checkpoint", None)
    if checkpoint is not None:
        base = bind_checkpoint_sensor_input(base, Path(checkpoint))
    explicit_shapes = tuple(getattr(args, "shape", ()) or ())
    multiaxis_trials = int(getattr(args, "multiaxis_trials", 0))
    inference_strides = tuple(int(value) for value in getattr(args, "inference_strides", (1,)))
    communication_rounds = tuple(
        int(value) for value in getattr(args, "communication_rounds", (1,))
    )
    base_period_ms = int(getattr(args, "base_period_ms", 20))
    node_id = int(getattr(args, "node_id", 0))
    cmsis_message_batch = int(getattr(args, "cmsis_message_batch", 1))
    max_neighbors = int(base.get("hardware", {}).get("max_mailbox_neighbors", 6))
    if (
        not inference_strides
        or not communication_rounds
        or min(inference_strides) <= 0
        or min(communication_rounds) <= 0
        or base_period_ms <= 0
        or not 0 <= node_id <= 65535
        or cmsis_message_batch <= 0
        or cmsis_message_batch > max_neighbors
    ):
        raise ValueError(
            "schedule values must be positive, node ID must fit uint16, and message batch "
            "must fit the mailbox"
        )
    if not args.cmsis_nn and cmsis_message_batch != 1:
        raise ValueError("--cmsis-message-batch requires --cmsis-nn")
    if explicit_shapes:
        shapes = explicit_shapes
        axis = "explicit multi-axis shapes"
    elif multiaxis_trials:
        shapes = generate_multiaxis_shapes(
            base,
            multiaxis_trials,
            int(getattr(args, "target_params", 1_015_000)),
            int(getattr(args, "seed", 0)),
        )
        axis = "hidden_dim,sensor_embed_dim,msg_embed_dim,message_dim,state_depth"
    else:
        shapes = tuple(
            ModelShape(
                width,
                width,
                width,
                int(base["model"]["message_dim"]),
                int(base["model"].get("state_depth", 2)),
            )
            for width in args.widths
        )
        axis = "hidden_dim=sensor_embed_dim=msg_embed_dim=width"
    if checkpoint is not None and (
        len(shapes) != 1
        or len(inference_strides) != 1
        or len(communication_rounds) != 1
    ):
        raise ValueError("--checkpoint requires exactly one shape and one schedule")
    zephyr_base_text = os.environ.get("ZEPHYR_BASE")
    if not zephyr_base_text and not args.dry_run:
        raise RuntimeError("ZEPHYR_BASE must point to the pinned Zephyr source")
    zephyr_base = Path(zephyr_base_text or "/path/to/zephyr")
    build_sources = source_snapshot(ROOT, CAPACITY_SOURCE_PATHS)
    build_environment = (
        {"schema": "autorole.zephyr-build-environment-v1", "mode": "dry_run"}
        if args.dry_run
        else zephyr_build_environment(zephyr_base)
    )
    layout_contract = flash_layout_contract(args)
    compiler = build_environment.get("compiler") or {}
    build_identity = {
        "source_snapshot_sha256": build_sources["sha256"],
        "module_revisions": build_environment.get("module_revisions"),
        "west_version": build_environment.get("west_version"),
        "sdk_version": build_environment.get("sdk_version"),
        "compiler_sha256": compiler.get("sha256"),
        "compiler_version": compiler.get("version"),
    }
    candidates = []
    resolved_config_sha256 = canonical_sha256(base)
    kernel_id = (
        "direct_smlad_q7"
        if args.direct_dsp
        else "cmsis_s8_s32_tile" if args.cmsis_nn else "scalar_q7"
    )
    effective_tile = int(args.cmsis_output_tile) if args.cmsis_nn else None
    compile_tile = effective_tile if effective_tile is not None else 1
    report = {
        "schema": "autorole.capacity-search",
        "schema_version": 2,
        "contract": quantization_contract(base),
        "board": "nrf52840dk/nrf52840",
        "firmware_node_id": node_id,
        "source_config": str(Path(args.config).resolve()),
        "resolved_config_sha256": resolved_config_sha256,
        "deployment_config_sha256": deployment_config_sha256(base),
        "model_io_contract": deployment_io_contract(base),
        "role_contract": deployment_role_contract(base),
        "quantization_runtime_contract": deployment_quantization_contract(base),
        "training_quantization_config": dict(
            base["model"].get("quantization", {})
        ),
        "axis": f"{axis},inference_stride; communication_rounds=analytical_only",
        "kernel": kernel_id,
        "cmsis_output_tile": effective_tile,
        "cmsis_message_batch": cmsis_message_batch,
        "artifact_identity_schema": "autorole.capacity-artifact-v2",
        "artifact_file_schema": "autorole.capacity-files-v2",
        "flash_layout_contract": layout_contract,
        "build_source_snapshot": build_sources,
        "build_environment": build_environment,
        "candidates": candidates,
        "resource_frontier": [],
        "frontier_scope": (
            "build-only resource frontier: maximize parameters while minimizing linked Flash, "
            "static SRAM, and estimated tensor scratch; no task quality or board stability"
        ),
        "limitations": [
            "build_passed is not boot/run stability",
            (
                "generated weights are deterministic untrained capacity probes"
                if checkpoint is None
                else "the QAT checkpoint is export/parity/build evidence, not boot/run evidence"
            ),
            "runtime acceptance requires verified flash, STEP telemetry, and stack high-water",
            "the near-1MiB boundary is an unmargined single-image/no-OTA link result; "
            "it is never evidence for the MCUboot dual-slot profile",
            "communication_rounds changes analytical traffic/compute only; the USB relay "
            "does not implement synchronized multi-round exchange",
            "inference_stride is compiled and changes cadence, but latency and deadline "
            "margin require runtime traces",
        ],
    }
    # Fail before an expensive build if the requested report location is not
    # writable, then checkpoint each completed candidate for interruption safety.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    stop = False
    for shape in shapes:
        for inference_stride in inference_strides:
            for rounds in communication_rounds:
                cfg = candidate_config_shape(base, shape)
                schedule_slug = (
                    f"n{node_id}_bp{base_period_ms}_is{inference_stride}_r{rounds}"
                )
                variant = (
                    "direct_dsp_mb1"
                    if args.direct_dsp
                    else (
                        f"cmsis_nn_t{effective_tile}_mb{cmsis_message_batch}"
                        if args.cmsis_nn
                        else "scalar_mb1"
                    )
                )
                deployment_contract = {
                    "schema": "autorole.deployment-resource-contract",
                    "schema_version": 1,
                    "resolved_config_sha256": resolved_config_sha256,
                    "candidate_config_sha256": canonical_sha256(cfg),
                    "deployment_config_sha256": deployment_config_sha256(cfg),
                    "quantization_contract": quantization_contract(cfg),
                    "quantization_runtime_contract": (
                        deployment_quantization_contract(cfg)
                    ),
                    "training_quantization_config": dict(
                        cfg["model"].get("quantization", {})
                    ),
                    "role_contract": deployment_role_contract(cfg),
                    "model_io_contract": deployment_io_contract(cfg),
                    "flash_layout_profile": SINGLE_PROFILE,
                    "flash_layout_contract_sha256": layout_contract[
                        "contract_sha256"
                    ],
                    "kernel": kernel_id,
                    "cmsis_output_tile": effective_tile,
                    "cmsis_message_batch": cmsis_message_batch,
                }
                if checkpoint is None:
                    weight_source = weight_source_identity = {
                        "schema": "autorole.capacity-weight-source-v1",
                        "kind": "deterministic_untrained",
                        "seed": int(cfg.get("seed", 0)),
                    }
                else:
                    weight_source, weight_source_identity = checkpoint_weight_source(
                        Path(checkpoint), cfg
                    )
                identity_payload = {
                    "schema": report["artifact_identity_schema"],
                    "build_inputs": build_identity,
                    "deployment_contract": deployment_contract,
                    "weight_source": weight_source_identity,
                    "shape": shape.as_dict(),
                    "schedule": {
                        "firmware_node_id": node_id,
                        "base_period_ms": base_period_ms,
                        "inference_stride": inference_stride,
                        "communication_rounds": rounds,
                    },
                }
                artifact_identity_sha256 = canonical_sha256(identity_payload)
                candidate_id = (
                    f"{shape.slug}_{schedule_slug}_a{artifact_identity_sha256[:12]}"
                )
                generated_dir = (
                    args.work_dir / "generated" / variant / artifact_identity_sha256
                )
                build_dir = args.work_dir / "build" / variant / artifact_identity_sha256
                stack_bytes = inference_stack_bytes_for_shape(shape)
                model = AutoRoleCell(cfg)
                parameters = sum(parameter.numel() for parameter in model.parameters())
                if parameters != exact_parameter_count(cfg):
                    raise RuntimeError("analytical parameter count diverged from PyTorch model")
                command = west_build_command(
                    cfg,
                    generated_dir,
                    build_dir,
                    zephyr_base,
                    stack_bytes,
                    args.cmsis_nn,
                    compile_tile,
                    cmsis_message_batch,
                    args.direct_dsp,
                    inference_stride=inference_stride,
                    base_period_ms=base_period_ms,
                    node_id=node_id,
                )
                row = {
                    "candidate_id": candidate_id,
                    "artifact_identity_sha256": artifact_identity_sha256,
                    "artifact_identity": identity_payload,
                    "deployment_contract": deployment_contract,
                    "weight_source": weight_source,
                    "weight_source_identity": weight_source_identity,
                    "width": shape.hidden_dim
                    if shape.hidden_dim == shape.sensor_embed_dim == shape.msg_embed_dim
                    else None,
                    "shape": shape.as_dict(),
                    "schedule": {
                        "firmware_node_id": node_id,
                        "base_period_ms": base_period_ms,
                        "inference_stride": inference_stride,
                        "communication_rounds": rounds,
                        "best_case_inference_period_ms": base_period_ms * inference_stride,
                    },
                    "parameters": parameters,
                    "inference_stack_bytes": stack_bytes,
                    "estimates": estimate_candidate(
                        cfg,
                        shape,
                        cmsis_output_tile=compile_tile,
                        cmsis_message_batch=cmsis_message_batch,
                        use_cmsis_nn=args.cmsis_nn,
                        use_direct_dsp=args.direct_dsp,
                        inference_stride=inference_stride,
                        communication_rounds=rounds,
                    ),
                    "generated_dir": str(generated_dir),
                    "build_dir": str(build_dir),
                    "command": command,
                    "build_passed": None,
                }
                if args.dry_run:
                    candidates.append(row)
                    args.output.write_text(
                        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                    )
                    continue

                generated_dir.mkdir(parents=True, exist_ok=True)
                weights_header = generated_dir / "weights_autorole.h"
                export_model_header(cfg, checkpoint, weights_header)
                row["artifact_files"] = {
                    "schema": report["artifact_file_schema"],
                    "weights_header": file_evidence(
                        weights_header,
                        purpose="quantized_weights_c_header",
                        reproducible=True,
                    ),
                }
                try:
                    result = subprocess.run(
                        command,
                        cwd=ROOT,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        timeout=args.timeout,
                    )
                    output = result.stdout
                    row["build_passed"] = result.returncode == 0
                except subprocess.TimeoutExpired as error:
                    output = error.stdout or "build timed out"
                    if isinstance(output, bytes):
                        output = output.decode(errors="replace")
                    row["build_passed"] = False
                row["build_log_tail"] = output.splitlines()[-30:]
                if row["build_passed"]:
                    row["resources"] = analyze_firmware(build_dir)
                    used_flash = int(row["resources"]["flash"]["used_bytes"])
                    row["release_budget_fit"] = (
                        used_flash <= layout_contract["release_budget_bytes"]
                    )
                    row["artifact_files"].update(
                        {
                            "diagnostic_elf": file_evidence(
                                build_dir / "zephyr" / "zephyr.elf",
                                purpose="section_symbol_and_stack_diagnostics",
                                reproducible=False,
                            ),
                            "firmware_image": {
                                **file_evidence(
                                    build_dir / "zephyr" / "zephyr.hex",
                                    purpose="flashable_firmware_identity",
                                    reproducible=True,
                                ),
                                "format": "intel_hex",
                            },
                        }
                    )
                else:
                    row["failure_kind"] = classify_build_failure(output)
                candidates.append(row)
                report["resource_frontier"] = resource_frontier(candidates)
                args.output.write_text(
                    json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
                files = row.get("artifact_files", {})
                resources = row.get("resources", {})
                print(json.dumps({
                    "candidate_id": row["candidate_id"],
                    "shape": row["shape"],
                    "parameters": row["parameters"],
                    "build_passed": row["build_passed"],
                    "flash_bytes": resources.get("flash", {}).get("used_bytes"),
                    "static_ram_bytes": resources.get("ram", {}).get("static_used_bytes"),
                    "workspace_bytes": row["estimates"]["inference_scratch_bytes_estimate"],
                    "failure_kind": row.get("failure_kind"),
                    "artifact_identity_sha256": row["artifact_identity_sha256"],
                    "weights_sha256": files.get("weights_header", {}).get("sha256"),
                    "firmware_image_sha256": files.get("firmware_image", {}).get("sha256"),
                    "diagnostic_elf_sha256": files.get("diagnostic_elf", {}).get("sha256"),
                }, sort_keys=True))
                if not row["build_passed"] and args.stop_on_failure:
                    stop = True
                    break
            if stop:
                break
        if stop:
            break

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile multi-axis Zephyr model candidates toward the nRF52840 boundary"
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument(
        "--widths",
        type=lambda value: tuple(int(item) for item in value.split(",")),
        default=DEFAULT_WIDTHS,
    )
    parser.add_argument(
        "--shape",
        type=parse_shape,
        action="append",
        help="repeatable shape h=<int>,se=<int>,me=<int>,m=<int>[,d=2..4]",
    )
    parser.add_argument("--multiaxis-trials", type=int, default=0)
    parser.add_argument("--target-params", type=int, default=1_015_000)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument(
        "--inference-strides",
        type=lambda value: tuple(int(item) for item in value.split(",")),
        default=(1,),
    )
    parser.add_argument(
        "--communication-rounds",
        type=lambda value: tuple(int(item) for item in value.split(",")),
        default=(1,),
        help="analytical traffic/compute scenarios; not a synchronized firmware protocol",
    )
    parser.add_argument("--base-period-ms", type=int, default=20)
    parser.add_argument(
        "--node-id",
        type=int,
        default=0,
        help="firmware node identity compiled into BOOT, relay, and message metadata",
    )
    parser.add_argument(
        "--layout-manifest", type=Path, default=DEFAULT_LAYOUT_MANIFEST
    )
    parser.add_argument(
        "--release-margin-bytes",
        type=int,
        default=0,
        help="explicit single-image budget margin; zero is a capacity-boundary probe",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="build one exact shape from a deployment-matched QAT checkpoint",
    )
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/autorole_capacity"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/autorole_capacity/capacity-search.json"),
    )
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--stop-on-failure", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--cmsis-nn",
        action="store_true",
        help="use Cortex-M DSP matrix accumulation",
    )
    parser.add_argument("--cmsis-output-tile", type=int, default=64)
    parser.add_argument("--cmsis-message-batch", type=int, default=1)
    parser.add_argument(
        "--direct-dsp",
        action="store_true",
        help="use zero-scratch Cortex-M4 SMLAD dots",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run_search(args)


if __name__ == "__main__":
    main()
