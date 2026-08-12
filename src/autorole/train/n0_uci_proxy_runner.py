"""Execute the bounded train/validation-only N0 UCI proxy quality screen."""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
from typing import Any, Mapping

import numpy as np
import torch

from autorole.models.n0_candidates import n0_candidate_specs
from autorole.train.n0_uci_proxy_contract import (
    EXPECTED_CONFIG_RAW_SHA256,
    EXPECTED_CONFIG_SEMANTIC_SHA256,
    PROJECT_ROOT,
    canonical_bytes,
    load_config,
    load_resource_rows,
)
from autorole.train.n0_uci_proxy_data import UciProxyCycles, load_uci_proxy_cycles
from autorole.train.n0_uci_proxy_model import (
    N0UciProxyModel,
    deterministic_reconstruction_mask,
    proxy_cycle_metrics,
    proxy_losses,
)


_SOURCE_ENTRY_MODULES = (
    "autorole.train.n0_uci_proxy_contract",
    "autorole.train.n0_uci_proxy_data",
    "autorole.train.n0_uci_proxy_model",
    "autorole.train.n0_uci_proxy_runner",
    "autorole.train.n0_uci_proxy_validation",
)
_STATIC_SOURCE_PATHS = (
    "configs/experiments/n0_uci_proxy_quality_screen_v1.json",
    "configs/experiments/n0_executable_resource_screen_v1.json",
    "configs/experiments/n0_structure_registry_v1.json",
    "configs/experiments/multistage_nas_crossdata_marl_design_v1.yaml",
    "scripts/run_n0_uci_proxy_quality.py",
    "uv.lock",
)


@dataclass(frozen=True)
class ProxyContext:
    train_values: torch.Tensor
    train_observed: torch.Tensor
    validation_values: torch.Tensor
    validation_observed: torch.Tensor
    train_cycle_ids: tuple[str, ...]
    validation_cycle_ids: tuple[str, ...]
    schedule: torch.Tensor
    train_hidden: torch.Tensor
    validation_hidden: torch.Tensor
    schedule_sha256: str
    train_mask_sha256: str
    validation_mask_sha256: str


def _module_index() -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in (PROJECT_ROOT / "src").rglob("*.py"):
        parts = path.relative_to(PROJECT_ROOT / "src").with_suffix("").parts
        result[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = path
    return result


def _resolve_import(current: str, level: int, name: str) -> str:
    if level == 0:
        return name
    parts = current.split(".")[:-1]
    return ".".join(parts[: len(parts) - level + 1] + ([name] if name else []))


def _source_paths() -> tuple[Path, ...]:
    modules, pending, visited = _module_index(), list(_SOURCE_ENTRY_MODULES), set()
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
    return tuple(sorted(paths, key=lambda item: item.relative_to(PROJECT_ROOT).as_posix()))


def source_manifest() -> list[dict[str, Any]]:
    rows = []
    for path in _source_paths():
        raw = path.read_bytes()
        rows.append({
            "path": path.relative_to(PROJECT_ROOT).as_posix(),
            "size_bytes": len(raw),
            "sha256": sha256(raw).hexdigest(),
        })
    return rows


def _tensor_sha(tensor: torch.Tensor) -> str:
    value = tensor.detach().to(device="cpu").contiguous()
    digest = sha256()
    digest.update(str(value.dtype).encode())
    digest.update(canonical_bytes(list(value.shape)))
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _state_sha(model: torch.nn.Module) -> str:
    digest = sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(bytes.fromhex(_tensor_sha(value)))
    return digest.hexdigest()


def _role_action_sha(model: N0UciProxyModel) -> str:
    digest = sha256()
    for prefix, module in (("role", model.core.role_head), ("action", model.core.action_head)):
        for name, value in sorted(module.state_dict().items()):
            digest.update(f"{prefix}.{name}".encode())
            digest.update(bytes.fromhex(_tensor_sha(value)))
    return digest.hexdigest()


def _schedule(count: int, updates: int, batch: int, seed: int) -> torch.Tensor:
    if count <= 0 or updates <= 0 or batch <= 0:
        raise ValueError("proxy schedule dimensions must be positive")
    generator = np.random.default_rng(seed)
    indices: list[int] = []
    while len(indices) < updates * batch:
        indices.extend(generator.permutation(count).tolist())
    array = np.asarray(indices[: updates * batch], dtype=np.int64).reshape(updates, batch)
    return torch.from_numpy(array)


def _schedule_sha(schedule: torch.Tensor, cycle_ids: tuple[str, ...]) -> str:
    rows = [[cycle_ids[int(index)] for index in batch] for batch in schedule.tolist()]
    return sha256(canonical_bytes(rows)).hexdigest()


def _context(data: UciProxyCycles, config: Mapping[str, Any], seed: int) -> ProxyContext:
    training, evaluation = config["training"], config["evaluation"]
    train_values = torch.tensor(np.asarray(data.train_values), dtype=torch.float32)
    train_observed = torch.tensor(np.asarray(data.train_mask), dtype=torch.bool)
    validation_values = torch.tensor(np.asarray(data.validation_values), dtype=torch.float32)
    validation_observed = torch.tensor(np.asarray(data.validation_mask), dtype=torch.bool)
    schedule = _schedule(
        len(data.train_cycle_ids), training["updates"], training["batch_cycles"], seed
    )
    train_hidden = deterministic_reconstruction_mask(
        data.train_cycle_ids, steps=60, nodes=6, ratio=training["mask_ratio"],
        seed=training["mask_seed"] + seed,
    )
    validation_hidden = deterministic_reconstruction_mask(
        data.validation_cycle_ids, steps=60, nodes=6, ratio=training["mask_ratio"],
        seed=evaluation["validation_mask_seed"],
    )
    return ProxyContext(
        train_values, train_observed, validation_values, validation_observed,
        data.train_cycle_ids, data.validation_cycle_ids, schedule, train_hidden,
        validation_hidden, _schedule_sha(schedule, data.train_cycle_ids),
        _tensor_sha(train_hidden), _tensor_sha(validation_hidden),
    )


def _mean(values: list[float]) -> float:
    if not values or any(not math.isfinite(value) or value < 0 for value in values):
        raise RuntimeError("proxy metric list is empty, negative, or non-finite")
    return math.fsum(values) / len(values)


def _evaluate(
    model: N0UciProxyModel, context: ProxyContext, batch_size: int,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    rows: list[dict[str, Any]] = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(context.validation_cycle_ids), batch_size):
            stop = min(start + batch_size, len(context.validation_cycle_ids))
            values = context.validation_values[start:stop]
            observed = context.validation_observed[start:stop]
            hidden = context.validation_hidden[start:stop]
            visible = observed & ~hidden
            full = model.rollout(values, observed, visible, zero_mailbox=False)
            zero = model.rollout(values, observed, visible, zero_mailbox=True)
            full_reconstruction, full_forecast = proxy_cycle_metrics(full, values, hidden)
            zero_reconstruction, zero_forecast = proxy_cycle_metrics(zero, values, hidden)
            for offset, cycle_id in enumerate(context.validation_cycle_ids[start:stop]):
                full_r, full_f = float(full_reconstruction[offset]), float(full_forecast[offset])
                zero_r, zero_f = float(zero_reconstruction[offset]), float(zero_forecast[offset])
                rows.append({
                    "cycle_id": cycle_id,
                    "reconstruction_rmse": full_r,
                    "forecast_rmse": full_f,
                    "primary": (full_r + full_f) / 2.0,
                    "zero_mailbox_reconstruction_rmse": zero_r,
                    "zero_mailbox_forecast_rmse": zero_f,
                    "zero_mailbox_primary": (zero_r + zero_f) / 2.0,
                })
    aggregate = {
        "reconstruction_rmse": _mean([row["reconstruction_rmse"] for row in rows]),
        "forecast_rmse": _mean([row["forecast_rmse"] for row in rows]),
        "primary": _mean([row["primary"] for row in rows]),
        "zero_mailbox_reconstruction_rmse": _mean([
            row["zero_mailbox_reconstruction_rmse"] for row in rows
        ]),
        "zero_mailbox_forecast_rmse": _mean([
            row["zero_mailbox_forecast_rmse"] for row in rows
        ]),
        "zero_mailbox_primary": _mean([row["zero_mailbox_primary"] for row in rows]),
    }
    aggregate["message_relative_gain"] = (
        aggregate["zero_mailbox_primary"] - aggregate["primary"]
    ) / max(aggregate["zero_mailbox_primary"], 1e-12)
    if any(not math.isfinite(value) for value in aggregate.values()):
        raise RuntimeError("proxy validation aggregate is non-finite")
    return rows, aggregate


def _train_candidate(
    candidate_id: str,
    seed: int,
    context: ProxyContext,
    config: Mapping[str, Any],
    resource: Mapping[str, int],
) -> dict[str, Any]:
    training = config["training"]
    torch.manual_seed(seed)
    model = N0UciProxyModel(candidate_id)
    for parameter in (*model.core.role_head.parameters(), *model.core.action_head.parameters()):
        parameter.requires_grad_(False)
    initial_sha = _state_sha(model)
    role_action_initial_sha = _role_action_sha(model)
    optimized = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        optimized, lr=training["learning_rate"], weight_decay=training["weight_decay"]
    )
    history = []
    model.train()
    for update, indices in enumerate(context.schedule):
        values = context.train_values[indices]
        observed = context.train_observed[indices]
        hidden = context.train_hidden[indices]
        rollout = model.rollout(values, observed, observed & ~hidden)
        reconstruction, forecast = proxy_losses(rollout, values, hidden)
        loss = (reconstruction + forecast) / 2.0
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            optimized, training["gradient_clip_norm"], error_if_nonfinite=True
        )
        optimizer.step()
        history.append({
            "update": update + 1,
            "reconstruction_mse": float(reconstruction.detach()),
            "forecast_mse": float(forecast.detach()),
            "loss": float(loss.detach()),
            "preclip_gradient_norm": float(gradient_norm.detach()),
        })
    cycles, validation = _evaluate(model, context, training["batch_cycles"])
    spec = n0_candidate_specs()[candidate_id]
    role_action_count = sum(
        parameter.numel()
        for module in (model.core.role_head, model.core.action_head)
        for parameter in module.parameters()
    )
    role_action_final_sha = _role_action_sha(model)
    if role_action_final_sha != role_action_initial_sha:
        raise RuntimeError("frozen role/action heads changed during N0 proxy training")
    return {
        "candidate_id": candidate_id,
        "family": spec.family,
        "tier": spec.tier,
        "seed": seed,
        "exact_shared_parameter_count": resource["exact_shared_parameter_count"],
        "dataset_specific_parameter_count": model.dataset_specific_parameter_count,
        "role_action_parameter_count_frozen": role_action_count,
        "role_action_initial_sha256": role_action_initial_sha,
        "role_action_final_sha256": role_action_final_sha,
        "optimized_parameter_count": sum(parameter.numel() for parameter in optimized),
        "projected_int8_weight_bytes": resource["projected_int8_weight_bytes"],
        "full_mailbox_affine_macs_per_node_step": resource[
            "full_mailbox_affine_macs_per_node_step"
        ],
        "initial_state_sha256": initial_sha,
        "final_state_sha256": _state_sha(model),
        "training_schedule_sha256": context.schedule_sha256,
        "training_mask_sha256": context.train_mask_sha256,
        "validation_mask_sha256": context.validation_mask_sha256,
        "training_history": history,
        "validation_cycles": cycles,
        "validation": validation,
    }


def select_family_shortlist(rows: list[Mapping[str, Any]], tolerance: float) -> list[dict[str, Any]]:
    if type(tolerance) is not float or tolerance != 0.02:
        raise ValueError("proxy shortlist tolerance must remain exactly 0.02")
    roster = n0_candidate_specs()
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["candidate_id"]), []).append(row)
    if tuple(grouped) != tuple(roster) or any(len(values) != 2 for values in grouped.values()):
        raise ValueError("proxy shortlist requires exactly two runs for every roster candidate")
    means = {
        candidate: _mean([float(row["validation"]["primary"]) for row in values])
        for candidate, values in grouped.items()
    }
    result = []
    for family in ("gru_mlp", "tcn_gru", "set_message_gru"):
        members = [candidate for candidate, spec in roster.items() if spec.family == family]
        best = min(means[candidate] for candidate in members)
        eligible = [candidate for candidate in members if means[candidate] <= best * (1 + tolerance)]
        selected = min(
            eligible,
            key=lambda candidate: (roster[candidate].exact_shared_parameter_count, candidate),
        )
        result.append({
            "family": family,
            "candidate_id": selected,
            "mean_primary": means[selected],
            "family_best_primary": best,
            "relative_tolerance": tolerance,
            "provisional": True,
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
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": cpu_model,
        "logical_cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "numpy": np.__version__,
    }


def run_screen() -> dict[str, Any]:
    config = load_config()
    source = source_manifest()
    resource_sha, resource_projection_sha, resources = load_resource_rows(config)
    data = load_uci_proxy_cycles(config)
    previous_threads = torch.get_num_threads()
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        torch.set_num_threads(config["training"]["cpu_threads"])
        torch.use_deterministic_algorithms(True)
        contexts = {seed: _context(data, config, seed) for seed in config["training"]["seeds"]}
        rows = [
            _train_candidate(candidate, seed, contexts[seed], config, resources[candidate])
            for candidate in config["candidate_ids"] for seed in config["training"]["seeds"]
        ]
    finally:
        torch.use_deterministic_algorithms(previous_deterministic)
        torch.set_num_threads(previous_threads)
    if source_manifest() != source:
        raise RuntimeError("N0 UCI proxy source closure changed during execution")
    result: dict[str, Any] = {
        "schema": "autorole.n0-uci-proxy-quality-screen.result",
        "screen_id": config["screen_id"],
        "classification": config["classification"],
        "config_raw_sha256": EXPECTED_CONFIG_RAW_SHA256,
        "config_semantic_sha256": EXPECTED_CONFIG_SEMANTIC_SHA256,
        "resource_screen_sha256": resource_sha,
        "resource_static_projection_sha256": resource_projection_sha,
        "data_evidence": dict(data.evidence),
        "environment": _environment(),
        "source_closure": source,
        "source_closure_sha256": sha256(canonical_bytes(source)).hexdigest(),
        "protocol": {
            "training": dict(config["training"]),
            "evaluation": dict(config["evaluation"]),
            "model_boundary": dict(config["model_boundary"]),
        },
        "rows": rows,
        "provisional_family_shortlist": select_family_shortlist(
            rows, config["evaluation"]["relative_tolerance"]
        ),
        "test_metrics_computed": False,
        "claims_denied": list(config["claims_denied"]),
    }
    result["result_sha256"] = sha256(canonical_bytes(result)).hexdigest()
    return result


__all__ = ["run_screen", "select_family_shortlist", "source_manifest"]
