"""Bounded host-only resource measurements for the executable N0 roster.

The static MAC counts are exact for the explicitly named affine/attention
operations.  Timings and CUDA allocation are measurements of this Python/fp32
host workload, never estimates of int8 or nRF52840 execution.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import statistics
import time
from typing import Any, Final

import torch

from autorole.models.n0_candidates import (
    N0CoreState,
    build_n0_candidate,
    n0_candidate_specs,
    shared_parameter_count,
)


PROJECT_ROOT: Final = Path(__file__).resolve().parents[3]
CONFIG_PATH: Final = PROJECT_ROOT / "configs" / "experiments" / "n0_executable_resource_screen_v1.json"
EXPECTED_CONFIG_RAW_SHA256: Final = "636cb162a731493fc98c178db11286d43b51109a60f04e296fd689c32c0f1a4a"
EXPECTED_CONFIG_SEMANTIC_SHA256: Final = "3acb4fce680a81ab50d2cd8ca4829cf4822f849d5628f80e36b66e22b1f1c5e3"
_TOP_KEYS = {
    "schema", "schema_version", "screen_id", "classification", "candidate_ids",
    "workload", "measurements", "selection_policy", "claims_denied",
}
_WORKLOAD_KEYS = {
    "seed", "batch_size", "node_count", "mailbox_slots", "sequence_steps",
    "cpu_threads", "warmup_sequences", "inference_repeats", "training_repeats", "devices",
}
_MEASUREMENTS = [
    "exact_shared_parameter_count", "projected_int8_weight_bytes",
    "full_and_empty_mailbox_affine_macs_per_node_step",
    "host_fp32_inference_median_and_p95",
    "host_fp32_forward_backward_median_and_p95", "cuda_peak_allocated_bytes",
    "operator_and_current_runtime_lowering_status",
]
_DENIED = [
    "task_quality", "nas_optimum", "int8_parity", "nrf52840_latency",
    "linked_flash_or_sram", "measured_energy", "marl_or_role_benefit",
]
_EXPECTED_WORKLOAD = {
    "seed": 97, "batch_size": 8, "node_count": 5, "mailbox_slots": 6,
    "sequence_steps": 8, "cpu_threads": 1, "warmup_sequences": 10,
    "inference_repeats": 50, "training_repeats": 20,
    "devices": ["cpu", "cuda"],
}
_SOURCE_ENTRY_MODULES = (
    "autorole.models.n0_resource_screen",
    "autorole.models.n0_candidates",
)
_STATIC_SOURCE_PATHS = (
    "configs/experiments/n0_executable_resource_screen_v1.json",
    "configs/experiments/n0_structure_registry_v1.json",
    "configs/experiments/multistage_nas_crossdata_marl_design_v1.yaml",
    "scripts/profile_n0_candidates.py",
    "uv.lock",
)


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _exact_int(value: Any, name: str, *, zero: bool = False) -> int:
    if type(value) is not int or value < (0 if zero else 1):
        raise ValueError(f"{name} must be an exact {'nonnegative' if zero else 'positive'} integer")
    return value


def _module_index() -> dict[str, Path]:
    modules: dict[str, Path] = {}
    for path in (PROJECT_ROOT / "src").rglob("*.py"):
        parts = path.relative_to(PROJECT_ROOT / "src").with_suffix("").parts
        modules[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = path
    return modules


def _resolve_import(current: str, level: int, name: str) -> str:
    if level == 0:
        return name
    parts = current.split(".")[:-1]
    return ".".join(parts[: len(parts) - level + 1] + ([name] if name else []))


def _source_paths() -> tuple[Path, ...]:
    modules = _module_index()
    pending = list(_SOURCE_ENTRY_MODULES)
    visited: set[str] = set()
    while pending:
        module = pending.pop()
        if module in visited or module not in modules:
            continue
        visited.add(module)
        parts = module.split(".")
        pending.extend(
            name for end in range(1, len(parts))
            if (name := ".".join(parts[:end])) in modules
        )
        tree = ast.parse(modules[module].read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                pending.extend(alias.name for alias in node.names if alias.name.startswith("autorole."))
            elif isinstance(node, ast.ImportFrom):
                base = _resolve_import(module, node.level, node.module or "")
                if base.startswith("autorole."):
                    pending.append(base)
                pending.extend(
                    f"{base}.{alias.name}" for alias in node.names
                    if f"{base}.{alias.name}" in modules
                )
    paths = {modules[name] for name in visited}
    paths.update(PROJECT_ROOT / relative for relative in _STATIC_SOURCE_PATHS)
    return tuple(sorted(paths, key=lambda path: path.relative_to(PROJECT_ROOT).as_posix()))


def _source_manifest() -> list[dict[str, Any]]:
    result = []
    for path in _source_paths():
        raw = path.read_bytes()
        result.append({
            "path": path.relative_to(PROJECT_ROOT).as_posix(),
            "size_bytes": len(raw), "sha256": sha256(raw).hexdigest(),
        })
    return result


def _environment() -> dict[str, Any]:
    cpu_model = platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    driver = None
    try:
        first = Path("/proc/driver/nvidia/version").read_text(encoding="utf-8").splitlines()[0]
        driver = first.strip()
    except (OSError, IndexError):
        pass
    cuda_index = torch.cuda.current_device() if torch.cuda.is_available() else None
    properties = torch.cuda.get_device_properties(cuda_index) if cuda_index is not None else None
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "machine": platform.machine(), "cpu_model": cpu_model,
        "logical_cpu_count": os.cpu_count(), "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda, "nvidia_driver": driver,
        "cuda_device_index": cuda_index,
        "cuda_device": None if properties is None else properties.name,
        "cuda_device_uuid": None if properties is None else str(properties.uuid),
        "cuda_pci_bus_id": None if properties is None else str(properties.pci_bus_id),
        "cuda_total_memory_bytes": None if properties is None else properties.total_memory,
        "cuda_compute_capability": None if properties is None else [properties.major, properties.minor],
    }


@dataclass(frozen=True)
class ScreenWorkload:
    seed: int
    batch_size: int
    node_count: int
    mailbox_slots: int
    sequence_steps: int
    cpu_threads: int
    warmup_sequences: int
    inference_repeats: int
    training_repeats: int
    devices: tuple[str, ...]

    def __post_init__(self) -> None:
        _exact_int(self.seed, "seed", zero=True)
        if self.seed > (1 << 63) - 1:
            raise ValueError("seed exceeds the frozen signed 64-bit torch range")
        _exact_int(self.mailbox_slots, "mailbox_slots", zero=True)
        _exact_int(self.warmup_sequences, "warmup_sequences", zero=True)
        for name in (
            "batch_size", "node_count", "sequence_steps", "cpu_threads",
            "inference_repeats", "training_repeats",
        ):
            _exact_int(getattr(self, name), name)
        if (
            type(self.devices) is not tuple or not self.devices
            or len(set(self.devices)) != len(self.devices)
            or any(device not in {"cpu", "cuda"} for device in self.devices)
        ):
            raise ValueError("devices must be a unique non-empty tuple drawn from cpu/cuda")


def _validate_config(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != _TOP_KEYS:
        raise ValueError("resource-screen top-level schema changed")
    expected_ids = tuple(n0_candidate_specs())
    if (
        value["schema"] != "autorole.n0-executable-resource-screen.config"
        or type(value["schema_version"]) is not int or value["schema_version"] != 1
        or value["screen_id"] != "n0_executable_resource_screen_v1"
        or value["classification"] != "exploratory_host_software_measurement"
        or tuple(value["candidate_ids"]) != expected_ids
        or value["measurements"] != _MEASUREMENTS
        or value["claims_denied"] != _DENIED
        or value["selection_policy"] != {
            "quality_selection_permitted": False,
            "resource_only_global_winner_permitted": False,
            "next_action": "retain_family_balanced_feasible_tiers_for_matched_quality_training",
        }
    ):
        raise ValueError("resource-screen frozen semantics changed")
    workload = value["workload"]
    if not isinstance(workload, dict) or set(workload) != _WORKLOAD_KEYS:
        raise ValueError("resource-screen workload schema changed")
    if workload != _EXPECTED_WORKLOAD:
        raise ValueError("resource-screen workload differs from its independent exact freeze")
    ScreenWorkload(**{**workload, "devices": tuple(workload["devices"])})
    return value


def load_screen_config(
    path: Path | str = CONFIG_PATH, *, require_canonical_path: bool = True
) -> dict[str, Any]:
    candidate = Path(path)
    if require_canonical_path and candidate.resolve() != CONFIG_PATH.resolve():
        raise ValueError("resource-screen config must use its canonical path")
    try:
        raw = candidate.read_bytes()
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("resource-screen config must be strict UTF-8 JSON") from error
    if (
        sha256(raw).hexdigest() != EXPECTED_CONFIG_RAW_SHA256
        or sha256(_canonical_bytes(value)).hexdigest() != EXPECTED_CONFIG_SEMANTIC_SHA256
    ):
        raise ValueError("resource-screen config digest changed")
    return _validate_config(value)


def workload_from_config(config: dict[str, Any]) -> ScreenWorkload:
    _validate_config(config)
    return ScreenWorkload(**{**config["workload"], "devices": tuple(config["workload"]["devices"])})


def _macs(family: str, hidden: int, message: int, slots: int) -> tuple[int, int]:
    # Counts only matrix/conv products and the set attention dot/weighted sum.
    if family == "gru_mlp":
        value = 7 * hidden * hidden + hidden * message + 11 * hidden
        return value, value
    if family == "tcn_gru":
        value = 8 * hidden * hidden + hidden * message + 14 * hidden
        return value, value
    if family == "set_message_gru":
        empty = 8 * hidden * hidden + 3 * hidden * message + 11 * hidden
        if slots == 0:
            return empty, empty
        full = 8 * hidden * hidden + (2 * slots + 4) * hidden * message
        full += 2 * slots * message + 11 * hidden
        return empty, full
    raise ValueError("unknown N0 family")


def static_candidate_profile(candidate_id: str, *, mailbox_slots: int) -> dict[str, Any]:
    _exact_int(mailbox_slots, "mailbox_slots", zero=True)
    try:
        spec = n0_candidate_specs()[candidate_id]
    except KeyError as error:
        raise ValueError("candidate is outside the exact N0 roster") from error
    model = build_n0_candidate(candidate_id)
    actual = shared_parameter_count(model)
    if actual != spec.exact_shared_parameter_count:
        raise RuntimeError("executable candidate differs from its exact parameter roster")
    empty, full = _macs(spec.family, spec.hidden_dim, spec.message_dim, mailbox_slots)
    operators = {
        "gru_mlp": ["linear", "gru_cell", "tanh"],
        "tcn_gru": ["linear", "depthwise_conv1d_k3", "pointwise_conv1d", "gru_cell", "tanh"],
        "set_message_gru": ["linear", "gru_cell", "chebyshev_lift", "masked_softmax", "tanh"],
    }[spec.family]
    return {
        "candidate_id": candidate_id, "family": spec.family, "tier": spec.tier,
        "hidden_dim": spec.hidden_dim, "message_dim": spec.message_dim,
        "kernel_size": spec.kernel_size, "exact_shared_parameter_count": actual,
        "fp32_weight_bytes": actual * 4, "projected_int8_weight_bytes": actual,
        "mailbox_slots": mailbox_slots,
        "empty_mailbox_affine_macs_per_node_step": empty,
        "full_mailbox_affine_macs_per_node_step": full,
        "mac_scope": "linear_conv_gru_and_attention_multiply_accumulates_only",
        "operators": operators,
        "current_n0_int8_exporter_registered": False,
        "runtime_status": "requires_separate_int8_lowering_and_linked_resource_validation",
    }


def build_dry_plan() -> dict[str, Any]:
    config = load_screen_config()
    workload = workload_from_config(config)
    return {
        "schema": "autorole.n0-executable-resource-screen.plan",
        "screen_id": config["screen_id"], "dry_run": True,
        "execution_authorized": True,
        "config_raw_sha256": EXPECTED_CONFIG_RAW_SHA256,
        "config_semantic_sha256": EXPECTED_CONFIG_SEMANTIC_SHA256,
        "candidate_ids": list(config["candidate_ids"]),
        "workload": {**asdict(workload), "devices": list(workload.devices)},
        "static_profiles": [
            static_candidate_profile(candidate, mailbox_slots=workload.mailbox_slots)
            for candidate in config["candidate_ids"]
        ],
        "claims_denied": list(config["claims_denied"]),
    }


def _inputs(model: Any, workload: ScreenWorkload, device: torch.device) -> list[tuple[torch.Tensor, ...]]:
    generator = torch.Generator().manual_seed(workload.seed)
    result = []
    for _ in range(workload.sequence_steps):
        sensor = torch.randn(
            workload.batch_size, workload.node_count, model.hidden_dim, generator=generator,
        ).to(device)
        mailbox = torch.randn(
            workload.batch_size, workload.node_count, workload.mailbox_slots,
            model.message_dim, generator=generator,
        ).to(device)
        sensor_mask = torch.ones_like(sensor, dtype=torch.bool)
        mailbox_mask = torch.ones(mailbox.shape[:-1], dtype=torch.bool, device=device)
        sender_ids = torch.arange(workload.mailbox_slots, dtype=torch.int64, device=device)
        sender_ids = sender_ids.view(1, 1, -1).expand(*mailbox.shape[:-1])
        result.append((sensor, sensor_mask, mailbox, mailbox_mask, sender_ids))
    return result


def _rollout(model: Any, inputs: list[tuple[torch.Tensor, ...]], workload: ScreenWorkload) -> tuple[Any, N0CoreState]:
    state = model.reset_state(workload.batch_size, workload.node_count, device=inputs[0][0].device)
    output = None
    for sensor, sensor_mask, mailbox, mailbox_mask, sender_ids in inputs:
        output, state = model(sensor, sensor_mask, state, mailbox, mailbox_mask, sender_ids)
    assert output is not None
    return output, state


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _summary(samples: list[float], workload: ScreenWorkload) -> dict[str, float]:
    if not samples or any(not math.isfinite(value) or value < 0 for value in samples):
        raise RuntimeError("resource-screen timing sample is non-finite or negative")
    ordered = sorted(samples)
    p95 = ordered[max(0, (95 * len(ordered) + 99) // 100 - 1)]
    median = float(statistics.median(ordered))
    denominator = workload.batch_size * workload.node_count * workload.sequence_steps
    return {
        "median_sequence_us": median, "p95_sequence_us": float(p95),
        "median_us_per_node_step": median / denominator,
    }


def _signature(output: Any, state: N0CoreState) -> str:
    tensors = [output.message, output.role_logits, output.action_logits, state.hidden]
    if state.temporal is not None:
        tensors.append(state.temporal)
    digest = sha256()
    for tensor in tensors:
        value = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def benchmark_candidate(
    candidate_id: str, device_name: str, workload: ScreenWorkload
) -> dict[str, Any]:
    if device_name not in workload.devices:
        raise ValueError("device is outside the workload")
    device = torch.device(
        "cuda", torch.cuda.current_device()
    ) if device_name == "cuda" and torch.cuda.is_available() else torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA resource screen requested but CUDA is unavailable")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(workload.cpu_threads)
    try:
        torch.manual_seed(workload.seed)
        model = build_n0_candidate(candidate_id).to(device)
        inputs = _inputs(model, workload, device)
        model.eval()
        with torch.inference_mode():
            for _ in range(workload.warmup_sequences):
                _rollout(model, inputs, workload)
            _sync(device)
            inference_us = []
            output = state = None
            for _ in range(workload.inference_repeats):
                start = time.perf_counter_ns()
                output, state = _rollout(model, inputs, workload)
                _sync(device)
                inference_us.append((time.perf_counter_ns() - start) / 1_000.0)
        assert output is not None and state is not None
        output_sha = _signature(output, state)

        model.train()
        forward_backward_us = []
        for _ in range(workload.training_repeats):
            model.zero_grad(set_to_none=True)
            start = time.perf_counter_ns()
            train_output, train_state = _rollout(model, inputs, workload)
            loss = (
                train_output.message.square().mean() + train_output.role_logits.square().mean()
                + train_output.action_logits.square().mean() + train_state.hidden.square().mean()
            )
            loss.backward()
            _sync(device)
            forward_backward_us.append((time.perf_counter_ns() - start) / 1_000.0)
        if not torch.isfinite(loss):
            raise RuntimeError("resource-screen training loss is non-finite")

        memory: dict[str, int] | None = None
        if device.type == "cuda":
            model.zero_grad(set_to_none=True); _sync(device)
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            with torch.inference_mode():
                _rollout(model.eval(), inputs, workload)
            _sync(device)
            inference_peak = torch.cuda.max_memory_allocated(device)
            model.train(); model.zero_grad(set_to_none=True); _sync(device)
            training_baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            peak_output, peak_state = _rollout(model, inputs, workload)
            peak_loss = (
                peak_output.message.square().mean() + peak_output.role_logits.square().mean()
                + peak_output.action_logits.square().mean() + peak_state.hidden.square().mean()
            )
            peak_loss.backward(); _sync(device)
            training_peak = torch.cuda.max_memory_allocated(device)
            memory = {
                "inference_baseline_allocated_bytes": baseline,
                "inference_peak_allocated_bytes": inference_peak,
                "inference_incremental_peak_bytes": inference_peak - baseline,
                "training_baseline_allocated_bytes": training_baseline,
                "training_peak_allocated_bytes": training_peak,
                "training_incremental_peak_bytes": training_peak - training_baseline,
            }
            if any(type(value) is not int or value < 0 for value in memory.values()):
                raise RuntimeError("CUDA allocation measurement is invalid")
        return {
            **static_candidate_profile(candidate_id, mailbox_slots=workload.mailbox_slots),
            "device": str(device), "workload": {**asdict(workload), "devices": list(workload.devices)},
            "inference": _summary(inference_us, workload),
            "forward_backward": _summary(forward_backward_us, workload),
            "cuda_memory": memory, "output_sha256": output_sha,
            "claim_scope": "host_fp32_exploratory_resource_screen_not_mcu_or_task_quality",
        }
    finally:
        torch.set_num_threads(previous_threads)


def run_screen() -> dict[str, Any]:
    config = load_screen_config()
    workload = workload_from_config(config)
    source_manifest = _source_manifest()
    environment = _environment()
    rows = [
        benchmark_candidate(candidate, device, workload)
        for device in workload.devices for candidate in config["candidate_ids"]
    ]
    if _source_manifest() != source_manifest:
        raise RuntimeError("resource-screen source closure changed during measurement")
    return {
        "schema": "autorole.n0-executable-resource-screen.result",
        "screen_id": config["screen_id"], "classification": config["classification"],
        "config_raw_sha256": EXPECTED_CONFIG_RAW_SHA256,
        "config_semantic_sha256": EXPECTED_CONFIG_SEMANTIC_SHA256,
        "environment": environment,
        "source_closure": source_manifest,
        "source_closure_sha256": sha256(_canonical_bytes(source_manifest)).hexdigest(),
        "workload": {**asdict(workload), "devices": list(workload.devices)},
        "rows": rows, "selection_made": False,
        "claims_denied": list(config["claims_denied"]),
    }


__all__ = [
    "CONFIG_PATH", "EXPECTED_CONFIG_RAW_SHA256", "EXPECTED_CONFIG_SEMANTIC_SHA256",
    "ScreenWorkload", "benchmark_candidate", "build_dry_plan", "load_screen_config",
    "run_screen", "static_candidate_profile", "workload_from_config",
]
