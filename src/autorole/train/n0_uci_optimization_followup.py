"""Frozen N0 UCI optimization/capacity follow-up, disabled pending review."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import stat
from typing import Any, Final, Mapping

import numpy as np
import torch

from autorole.models.n0_candidates import n0_candidate_specs
from autorole.train.n0_uci_proxy_contract import (
    EXPECTED_RESOURCE_FILE_SHA256,
    EXPECTED_RESOURCE_PROJECTION_SHA256,
    load_config as load_parent_config,
    load_resource_rows,
)
from autorole.train.n0_uci_proxy_data import UciProxyCycles, load_uci_proxy_cycles
from autorole.train.n0_uci_proxy_model import (
    N0UciProxyModel,
    deterministic_reconstruction_mask,
    proxy_cycle_metrics,
    proxy_losses,
)
from autorole.train.n0_uci_proxy_runner import source_manifest as parent_source_manifest


PROJECT_ROOT: Final = Path(__file__).resolve().parents[3]
CONFIG_PATH: Final = PROJECT_ROOT / "configs/experiments/n0_uci_optimization_followup_v1.json"
PARENT_RESULT_PATH: Final = PROJECT_ROOT / "runs/n0/_exploratory/n0_uci_proxy_quality_screen_v1.json"
OUTPUT_NAME: Final = "n0_uci_optimization_capacity_followup_v1.json"
EXPECTED_CONFIG_RAW_SHA256: Final = "c83f941df4665f74dd5c3fa84d43ab527db77c21803c0e1ba90c58260e755277"
EXPECTED_CONFIG_SEMANTIC_SHA256: Final = "fa58212811601324b491ee109ece8bfa9a88f838f0a337bbc491e1efc76d55a7"
EXPECTED_PARENT_FILE_SHA256: Final = "fcee054baced36a2efc55197b0a0f5e4939d855e5abeeac44d5145be6763d6f0"
EXPECTED_PARENT_RESULT_SHA256: Final = "78642f60bfc7b52e20b1c50a5c31cccf65245ccef8170d3e066be55ee7126b1a"
_CANDIDATES = (
    "gru_mlp_base", "gru_mlp_large", "tcn_gru_base", "tcn_gru_large",
    "set_message_gru_base", "set_message_gru_large",
)
_SEEDS = (31, 47, 73)
_CHECKPOINTS = (128, 256, 384, 512)
_SOURCE_ENTRIES = (
    "autorole.train.n0_uci_optimization_followup",
    "autorole.train.n0_uci_optimization_authority",
)
_STATIC_SOURCES = (
    "configs/experiments/n0_uci_optimization_followup_v1.json",
    "configs/experiments/n0_uci_optimization_followup_authorized_v1.json",
    "configs/experiments/n0_uci_proxy_quality_screen_v1.json",
    "configs/experiments/n0_executable_resource_screen_v1.json",
    "configs/experiments/n0_structure_registry_v1.json",
    "configs/experiments/multistage_nas_crossdata_marl_design_v1.yaml",
    "docs/planning/n0_uci_optimization_followup_authorization_v1.json",
    "scripts/run_n0_uci_optimization_followup.py", "uv.lock",
)
def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

def _pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result

def _exact(value: object, keys: set[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != keys:
        raise ValueError(f"{label} schema changed")
    return value

def _int(value: object, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an exact integer >= {minimum}")
    return value

def _finite(value: object, label: str, *, nonnegative: bool = True) -> float:
    if type(value) is not float or not math.isfinite(value) or (nonnegative and value < 0):
        raise ValueError(f"{label} must be a finite{' nonnegative' if nonnegative else ''} float")
    return value

def _sha(value: object, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or set(value) - frozenset("0123456789abcdef"):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value

def _strict_json(raw: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_pairs,
            parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"{label} must be strict finite UTF-8 JSON") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value

def validate_config(value: Mapping[str, Any]) -> dict[str, Any]:
    record = _exact(value, {
        "schema", "schema_version", "experiment_id", "classification", "execution",
        "parent", "resource_binding", "candidate_ids", "data", "task", "training",
        "evaluation", "analysis", "claims_denied",
    }, "follow-up config")
    execution = _exact(record["execution"], {
        "execute_authorized", "formal_run_count", "output_relative_path", "publication",
    }, "follow-up execution")
    training = _exact(record["training"], {
        "seeds", "updates", "batch_cycles", "mask_ratio", "mask_seed", "optimizer",
        "learning_rate", "weight_decay", "gradient_clip_norm", "device", "cpu_threads",
        "early_stopping", "mixed_precision", "extra_updates_or_seeds_after_results",
    }, "follow-up training")
    evaluation = _exact(record["evaluation"], {
        "checkpoint_updates", "validation_mask_seed", "primary_metric", "aggregation",
        "test_metrics", "training_tail_early_updates_inclusive",
        "training_tail_late_updates_inclusive",
    }, "follow-up evaluation")
    analysis = _exact(record["analysis"], {
        "question", "unit", "late_improvement", "late_improvement_threshold",
        "family_unresolved_if", "capacity_relative_gain", "plateau_relative_tolerance",
        "allowed_statuses", "cross_family_winner_permitted", "final_nas_winner_permitted",
    }, "follow-up analysis")
    if (
        record["schema"] != "autorole.n0-uci-optimization-capacity-followup.config"
        or _int(record["schema_version"], "schema version", 1) != 1
        or not isinstance(record["candidate_ids"], list) or tuple(record["candidate_ids"]) != _CANDIDATES
        or execution["execute_authorized"] is not False
        or _int(execution["formal_run_count"], "formal run count", 1) != 18
        or not isinstance(training["seeds"], list) or tuple(training["seeds"]) != _SEEDS
        or _int(training["updates"], "updates", 1) != 512
        or _int(training["batch_cycles"], "batch cycles", 1) != 16
        or not isinstance(evaluation["checkpoint_updates"], list) or tuple(evaluation["checkpoint_updates"]) != _CHECKPOINTS
        or evaluation["test_metrics"] is not False
        or type(analysis["late_improvement_threshold"]) is not float
        or analysis["late_improvement_threshold"] != 0.01
        or type(analysis["plateau_relative_tolerance"]) is not float
        or analysis["plateau_relative_tolerance"] != 0.02
        or analysis["cross_family_winner_permitted"] is not False
        or analysis["final_nas_winner_permitted"] is not False
        or sha256(canonical_bytes(record)).hexdigest() != EXPECTED_CONFIG_SEMANTIC_SHA256
    ):
        raise ValueError("follow-up frozen semantics changed")
    return json.loads(json.dumps(record))

def load_config(path: Path | str = CONFIG_PATH, *, require_canonical: bool = True) -> dict[str, Any]:
    candidate = Path(path)
    if require_canonical and (candidate.is_symlink() or candidate.resolve() != CONFIG_PATH.resolve()):
        raise ValueError("follow-up config must use its canonical non-symlink path")
    try:
        raw = candidate.read_bytes()
    except OSError as error:
        raise ValueError("follow-up config is unavailable") from error
    value = _strict_json(raw, "follow-up config")
    if sha256(raw).hexdigest() != EXPECTED_CONFIG_RAW_SHA256:
        raise ValueError("follow-up raw config identity changed")
    return validate_config(value)

def _read_pinned(path: Path, expected: str, label: str) -> bytes:
    if path.is_symlink() or path.parent.resolve() != path.parent:
        raise ValueError(f"{label} path is not canonical")
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise ValueError(f"{label} is unavailable") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"{label} must be a regular file")
        digest = sha256(); chunks = []
        while chunk := os.read(descriptor, 1024 * 1024):
            digest.update(chunk); chunks.append(chunk)
        after = os.fstat(descriptor)
        if digest.hexdigest() != expected or (
            before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns
        ) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError(f"{label} identity or bytes changed")
        return b"".join(chunks)
    finally:
        os.close(descriptor)

def load_parent_result() -> dict[str, Any]:
    config = load_config()
    binding = config["parent"]
    if binding["relative_path"] != PARENT_RESULT_PATH.relative_to(PROJECT_ROOT).as_posix():
        raise ValueError("parent result path changed")
    raw = _read_pinned(PARENT_RESULT_PATH, EXPECTED_PARENT_FILE_SHA256, "parent result")
    result = _strict_json(raw, "parent result")
    unsigned = {key: value for key, value in result.items() if key != "result_sha256"}
    if (
        binding["file_sha256"] != EXPECTED_PARENT_FILE_SHA256
        or binding["result_sha256"] != EXPECTED_PARENT_RESULT_SHA256
        or result.get("schema") != "autorole.n0-uci-proxy-quality-screen.result"
        or result.get("result_sha256") != EXPECTED_PARENT_RESULT_SHA256
        or result.get("result_sha256") != sha256(canonical_bytes(unsigned)).hexdigest()
        or result.get("config_raw_sha256") != binding["config_raw_sha256"]
        or result.get("config_semantic_sha256") != binding["config_semantic_sha256"]
        or result.get("test_metrics_computed") is not False
        or not isinstance(result.get("rows"), list) or len(result["rows"]) != 24
    ):
        raise ValueError("parent result evidence binding changed")
    return result

def load_resource_binding() -> tuple[str, str, dict[str, dict[str, int]]]:
    config = load_config(); parent_config = load_parent_config()
    file_sha, projection_sha, rows = load_resource_rows(parent_config)
    binding = config["resource_binding"]
    if (
        file_sha != EXPECTED_RESOURCE_FILE_SHA256
        or projection_sha != EXPECTED_RESOURCE_PROJECTION_SHA256
        or binding["file_sha256"] != file_sha
        or binding["static_projection_sha256"] != projection_sha
        or binding["selection_uses_host_timing"] is not False
    ):
        raise ValueError("follow-up resource evidence binding changed")
    return file_sha, projection_sha, rows

def schedule(count: int, updates: int, batch: int, seed: int) -> torch.Tensor:
    for value, label in ((count, "count"), (updates, "updates"), (batch, "batch"), (seed, "seed")):
        _int(value, label, 0 if label == "seed" else 1)
    generator = np.random.default_rng(seed); indices: list[int] = []
    while len(indices) < updates * batch:
        indices.extend(generator.permutation(count).tolist())
    return torch.from_numpy(np.asarray(indices[:updates * batch], dtype=np.int64).reshape(updates, batch))

def schedule_sha256(value: torch.Tensor, cycle_ids: tuple[str, ...]) -> str:
    if value.dtype != torch.int64 or value.ndim != 2:
        raise ValueError("schedule must be rank-two int64")
    rows = [[cycle_ids[int(index)] for index in batch] for batch in value.tolist()]
    return sha256(canonical_bytes(rows)).hexdigest()

def _module_index() -> dict[str, Path]:
    result = {}
    for path in (PROJECT_ROOT / "src").rglob("*.py"):
        parts = path.relative_to(PROJECT_ROOT / "src").with_suffix("").parts
        result[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = path
    return result

def _source_paths() -> tuple[Path, ...]:
    modules, pending, visited = _module_index(), list(_SOURCE_ENTRIES), set()
    while pending:
        module = pending.pop()
        if module in visited or module not in modules:
            continue
        visited.add(module); parts = module.split("."); pending.extend(".".join(parts[:end]) for end in range(1, len(parts)))
        tree = ast.parse(modules[module].read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                pending.extend(alias.name for alias in node.names if alias.name.startswith("autorole."))
            elif isinstance(node, ast.ImportFrom):
                parts = module.split(".")[:-1]
                base = node.module or ""
                if node.level:
                    base = ".".join(parts[:len(parts) - node.level + 1] + ([base] if base else []))
                if base.startswith("autorole."):
                    pending.append(base)
                pending.extend(f"{base}.{alias.name}" for alias in node.names if f"{base}.{alias.name}" in modules)
    paths = {modules[name] for name in visited}
    paths.update(PROJECT_ROOT / relative for relative in _STATIC_SOURCES)
    return tuple(sorted(paths, key=lambda item: item.relative_to(PROJECT_ROOT).as_posix()))

def source_manifest() -> list[dict[str, Any]]:
    result = []
    for path in _source_paths():
        raw = path.read_bytes()
        result.append({"path": path.relative_to(PROJECT_ROOT).as_posix(), "size_bytes": len(raw), "sha256": sha256(raw).hexdigest()})
    return result

def _environment() -> dict[str, Any]:
    cpu = platform.processor()
    try:
        cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(), "cpu_model": cpu, "logical_cpu_count": os.cpu_count(), "torch": torch.__version__, "numpy": np.__version__}

def _tensor_sha(value: torch.Tensor) -> str:
    tensor = value.detach().cpu().contiguous(); digest = sha256()
    digest.update(str(tensor.dtype).encode()); digest.update(canonical_bytes(list(tensor.shape))); digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()

def _state_sha(model: torch.nn.Module) -> str:
    digest = sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode()); digest.update(bytes.fromhex(_tensor_sha(value)))
    return digest.hexdigest()

def _role_action_sha(model: N0UciProxyModel) -> str:
    digest = sha256()
    for prefix, module in (("role", model.core.role_head), ("action", model.core.action_head)):
        for name, value in sorted(module.state_dict().items()):
            digest.update(f"{prefix}.{name}".encode()); digest.update(bytes.fromhex(_tensor_sha(value)))
    return digest.hexdigest()


@dataclass(frozen=True)
class _Context:
    train_values: torch.Tensor; train_observed: torch.Tensor
    validation_values: torch.Tensor; validation_observed: torch.Tensor
    train_ids: tuple[str, ...]; validation_ids: tuple[str, ...]
    schedule: torch.Tensor; train_hidden: torch.Tensor; validation_hidden: torch.Tensor
    full_schedule_sha: str; prefix_schedule_sha: str; train_mask_sha: str; validation_mask_sha: str


def _context(data: UciProxyCycles, config: Mapping[str, Any], seed: int) -> _Context:
    training, evaluation = config["training"], config["evaluation"]
    full = schedule(len(data.train_cycle_ids), training["updates"], training["batch_cycles"], seed)
    train_hidden = deterministic_reconstruction_mask(data.train_cycle_ids, steps=60, nodes=6, ratio=training["mask_ratio"], seed=training["mask_seed"] + seed)
    validation_hidden = deterministic_reconstruction_mask(data.validation_cycle_ids, steps=60, nodes=6, ratio=training["mask_ratio"], seed=evaluation["validation_mask_seed"])
    return _Context(
        torch.tensor(np.asarray(data.train_values), dtype=torch.float32), torch.tensor(np.asarray(data.train_mask), dtype=torch.bool),
        torch.tensor(np.asarray(data.validation_values), dtype=torch.float32), torch.tensor(np.asarray(data.validation_mask), dtype=torch.bool),
        data.train_cycle_ids, data.validation_cycle_ids, full, train_hidden, validation_hidden,
        schedule_sha256(full, data.train_cycle_ids), schedule_sha256(full[:128], data.train_cycle_ids),
        _tensor_sha(train_hidden), _tensor_sha(validation_hidden),
    )


def _mean(values: list[float]) -> float:
    if not values or any(type(value) is not float or not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("metric list is empty, negative, or non-finite")
    return math.fsum(values) / len(values)


def _evaluate(model: N0UciProxyModel, context: _Context, batch: int) -> tuple[list[dict[str, Any]], dict[str, float]]:
    rows = []; model.eval()
    with torch.inference_mode():
        for start in range(0, len(context.validation_ids), batch):
            stop = min(start + batch, len(context.validation_ids)); values = context.validation_values[start:stop]
            observed = context.validation_observed[start:stop]; hidden = context.validation_hidden[start:stop]
            full = model.rollout(values, observed, observed & ~hidden); zero = model.rollout(values, observed, observed & ~hidden, zero_mailbox=True)
            full_r, full_f = proxy_cycle_metrics(full, values, hidden); zero_r, zero_f = proxy_cycle_metrics(zero, values, hidden)
            for offset, cycle_id in enumerate(context.validation_ids[start:stop]):
                r, f, zr, zf = map(float, (full_r[offset], full_f[offset], zero_r[offset], zero_f[offset]))
                rows.append({"cycle_id": cycle_id, "reconstruction_rmse": r, "forecast_rmse": f, "primary": (r + f) / 2.0, "zero_mailbox_reconstruction_rmse": zr, "zero_mailbox_forecast_rmse": zf, "zero_mailbox_primary": (zr + zf) / 2.0})
    aggregate = {key: _mean([row[key] for row in rows]) for key in (
        "reconstruction_rmse", "forecast_rmse", "primary", "zero_mailbox_reconstruction_rmse", "zero_mailbox_forecast_rmse", "zero_mailbox_primary",
    )}
    aggregate["message_relative_gain"] = (aggregate["zero_mailbox_primary"] - aggregate["primary"]) / max(aggregate["zero_mailbox_primary"], 1e-12)
    return rows, aggregate


def _parent_prefixes(parent: Mapping[str, Any]) -> dict[int, tuple[str, str, str]]:
    result = {}
    for seed in (31, 47):
        rows = [row for row in parent["rows"] if row.get("seed") == seed]
        triples = {(row.get("training_schedule_sha256"), row.get("training_mask_sha256"), row.get("validation_mask_sha256")) for row in rows}
        if len(rows) != 12 or len(triples) != 1:
            raise ValueError("parent paired schedule/mask evidence changed")
        result[seed] = next(iter(triples))
    return result


def _train_candidate(candidate: str, seed: int, context: _Context, config: Mapping[str, Any], resource: Mapping[str, int]) -> dict[str, Any]:
    training = config["training"]; torch.manual_seed(seed); model = N0UciProxyModel(candidate)
    for parameter in (*model.core.role_head.parameters(), *model.core.action_head.parameters()):
        parameter.requires_grad_(False)
    role_initial = _role_action_sha(model); initial = _state_sha(model)
    optimized = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(optimized, lr=training["learning_rate"], weight_decay=training["weight_decay"])
    history = []; checkpoints = []
    for update, indices in enumerate(context.schedule, start=1):
        model.train(); values = context.train_values[indices]; observed = context.train_observed[indices]; hidden = context.train_hidden[indices]
        rollout = model.rollout(values, observed, observed & ~hidden); reconstruction, forecast = proxy_losses(rollout, values, hidden)
        loss = (reconstruction + forecast) / 2.0; optimizer.zero_grad(set_to_none=True); loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(optimized, training["gradient_clip_norm"], error_if_nonfinite=True); optimizer.step()
        history.append({"update": update, "reconstruction_mse": float(reconstruction.detach()), "forecast_mse": float(forecast.detach()), "loss": float(loss.detach()), "preclip_gradient_norm": float(gradient.detach())})
        if update in _CHECKPOINTS:
            cycles, aggregate = _evaluate(model, context, training["batch_cycles"])
            checkpoints.append({"update": update, "state_sha256": _state_sha(model), "validation_cycles": cycles, "validation": aggregate})
    early = _mean([row["loss"] for row in history[384:448]]); late = _mean([row["loss"] for row in history[448:512]])
    primary384, primary512 = checkpoints[-2]["validation"]["primary"], checkpoints[-1]["validation"]["primary"]
    role_final = _role_action_sha(model)
    if role_initial != role_final:
        raise RuntimeError("frozen role/action heads changed")
    spec = n0_candidate_specs()[candidate]
    return {
        "candidate_id": candidate, "family": spec.family, "tier": spec.tier, "seed": seed,
        "exact_shared_parameter_count": resource["exact_shared_parameter_count"], "projected_int8_weight_bytes": resource["projected_int8_weight_bytes"],
        "full_mailbox_affine_macs_per_node_step": resource["full_mailbox_affine_macs_per_node_step"],
        "initial_state_sha256": initial, "final_state_sha256": _state_sha(model), "role_action_initial_sha256": role_initial, "role_action_final_sha256": role_final,
        "training_schedule_sha256": context.full_schedule_sha, "parent_128_prefix_schedule_sha256": context.prefix_schedule_sha,
        "training_mask_sha256": context.train_mask_sha, "validation_mask_sha256": context.validation_mask_sha,
        "training_history": history, "checkpoints": checkpoints,
        "primary_384": primary384, "primary_512": primary512,
        "late_validation_relative_improvement": (primary384 - primary512) / max(primary384, 1e-12),
        "training_tail_early_mean_loss": early, "training_tail_late_mean_loss": late,
        "training_tail_relative_improvement": (early - late) / max(early, 1e-12),
    }


def classify_family(family: str, rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    expected = {f"{family}_base", f"{family}_large"}
    if family not in {"gru_mlp", "tcn_gru", "set_message_gru"} or not isinstance(rows, list) or len(rows) != 6:
        raise ValueError("family analysis requires one exact paired six-run roster")
    by_key = {(row.get("candidate_id"), row.get("seed")): row for row in rows}
    if set(by_key) != {(candidate, seed) for candidate in expected for seed in _SEEDS}:
        raise ValueError("family analysis roster changed")
    paired = []; late_rows = []
    for seed in _SEEDS:
        base, large = by_key[(f"{family}_base", seed)], by_key[(f"{family}_large", seed)]
        for candidate, row in ((f"{family}_base", base), (f"{family}_large", large)):
            if row.get("family") != family or type(row.get("seed")) is not int:
                raise ValueError("family analysis identity changed")
            p384 = _finite(row.get("primary_384"), "primary 384"); p512 = _finite(row.get("primary_512"), "primary 512")
            derived = (p384 - p512) / max(p384, 1e-12)
            reported = _finite(row.get("late_validation_relative_improvement"), "late improvement", nonnegative=False)
            tail = _finite(row.get("training_tail_relative_improvement"), "training tail", nonnegative=False)
            if not math.isclose(reported, derived, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError("late validation improvement was not re-derived")
            late_rows.append({"candidate_id": candidate, "seed": seed, "primary_384": p384, "primary_512": p512, "relative_improvement": derived, "training_tail_relative_improvement": tail})
        base_primary, large_primary = base["primary_512"], large["primary_512"]
        paired.append({"seed": seed, "base_primary_512": base_primary, "large_primary_512": large_primary, "large_relative_gain": (base_primary - large_primary) / max(base_primary, 1e-12)})
    base_mean = _mean([row["base_primary_512"] for row in paired]); large_mean = _mean([row["large_primary_512"] for row in paired])
    capacity_gain = (base_mean - large_mean) / max(base_mean, 1e-12); max_late = max(row["relative_improvement"] for row in late_rows)
    if max_late > 0.01:
        status, selected = "optimization_unresolved", None
    elif capacity_gain > 0.02:
        status, selected = "capacity_extension_warranted", None
    else:
        status, selected = "smallest_plateau_candidate", f"{family}_base"
    return {"family": family, "status": status, "selected_candidate": selected, "paired_seed_rows": paired, "late_seed_rows": late_rows, "base_mean_primary_512": base_mean, "large_mean_primary_512": large_mean, "large_relative_gain": capacity_gain, "maximum_late_validation_relative_improvement": max_late}


def audit_pairing_prerequisite() -> dict[str, Any]:
    """Bind canonical schedules/masks without constructing or training a model."""
    config, parent, parent_config = load_config(), load_parent_result(), load_parent_config()
    data = load_uci_proxy_cycles(parent_config); prefixes = _parent_prefixes(parent); rows = []
    for seed in _SEEDS:
        context = _context(data, config, seed)
        if seed in prefixes and (
            context.prefix_schedule_sha, context.train_mask_sha, context.validation_mask_sha
        ) != prefixes[seed]:
            raise ValueError("follow-up first 128 updates differ from parent pairing")
        rows.append({
            "seed": seed, "full_schedule_sha256": context.full_schedule_sha,
            "parent_128_prefix_schedule_sha256": context.prefix_schedule_sha,
            "training_mask_sha256": context.train_mask_sha,
            "validation_mask_sha256": context.validation_mask_sha,
            "candidate_ids_sharing_schedule_and_masks": list(_CANDIDATES),
        })
    return {"schema": "autorole.n0-uci-optimization-pairing-audit.v1", "model_constructed": False, "training_executed": False, "test_decoded": False, "rows": rows}


def validate_result(result: Mapping[str, Any]) -> dict[str, Any]:
    """Mandatory full deterministic replay; there is intentionally no bypass."""
    from autorole.train.n0_uci_optimization_validation import validate_result as replay

    return replay(result)


def build_dry_plan() -> dict[str, Any]:
    config = load_config()
    return {"schema": "autorole.n0-uci-optimization-capacity-followup.plan", "experiment_id": config["experiment_id"], "dry_run": True, "execution_authorized": False, "data_access": False, "parent_access": False, "resource_access": False, "test_access": False, "candidate_ids": list(_CANDIDATES), "seeds": list(_SEEDS), "updates": 512, "checkpoint_updates": list(_CHECKPOINTS), "formal_run_count": 18, "config_raw_sha256": EXPECTED_CONFIG_RAW_SHA256, "config_semantic_sha256": EXPECTED_CONFIG_SEMANTIC_SHA256, "claims_denied": list(config["claims_denied"])}
def execution_authorized() -> bool:
    return load_config()["execution"]["execute_authorized"] is True


def _run_followup(config: Mapping[str, Any]) -> dict[str, Any]:
    from autorole.train.n0_uci_optimization_authority import (
        EXPECTED_AUTHORIZATION_BASIS_SHA256, EXPECTED_AUTHORIZED_RAW_SHA256,
        EXPECTED_AUTHORIZED_SEMANTIC_SHA256,
        load_authorized_config,
    )

    if canonical_bytes(config) != canonical_bytes(load_authorized_config()):
        raise PermissionError("execution requires the exact versioned authorized config")
    source = source_manifest(); parent = load_parent_result(); resource_sha, projection_sha, resources = load_resource_binding()
    parent_config = load_parent_config()
    if any(config["data"][key] != parent_config["data"][key] for key in (
        "dataset_id", "source_manifest_sha256", "split_manifest_sha256", "graph_manifest_sha256", "normalization_manifest_sha256", "anchor_bundle_sha256", "prepared_data_sha256", "prepared_metadata_sha256",
    )):
        raise ValueError("follow-up data binding differs from parent")
    inherited = {key: value for key, value in config["training"].items() if key not in {"seeds", "updates", "extra_updates_or_seeds_after_results"}}
    expected_inherited = {key: value for key, value in parent["protocol"]["training"].items() if key not in {"seeds", "updates", "loss", "loss_arithmetic"}}
    if canonical_bytes(inherited) != canonical_bytes(expected_inherited) or config["task"]["loss"] != parent["protocol"]["training"]["loss"] or config["task"]["loss_arithmetic"] != parent["protocol"]["training"]["loss_arithmetic"]:
        raise ValueError("follow-up optimizer/task protocol differs from parent")
    if canonical_bytes(parent["source_closure"]) != canonical_bytes(parent_source_manifest()):
        raise ValueError("parent result no longer joins current parent source")
    data = load_uci_proxy_cycles(parent_config); contexts = {seed: _context(data, config, seed) for seed in _SEEDS}; prefixes = _parent_prefixes(parent)
    for seed in (31, 47):
        if (contexts[seed].prefix_schedule_sha, contexts[seed].train_mask_sha, contexts[seed].validation_mask_sha) != prefixes[seed]:
            raise ValueError("follow-up first 128 updates differ from parent pairing")
    old_threads, old_deterministic = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    try:
        torch.set_num_threads(config["training"]["cpu_threads"]); torch.use_deterministic_algorithms(True)
        rows = [_train_candidate(candidate, seed, contexts[seed], config, resources[candidate]) for candidate in _CANDIDATES for seed in _SEEDS]
    finally:
        torch.use_deterministic_algorithms(old_deterministic); torch.set_num_threads(old_threads)
    analyses = [classify_family(family, [row for row in rows if row["family"] == family]) for family in ("gru_mlp", "tcn_gru", "set_message_gru")]
    result: dict[str, Any] = {
        "schema": "autorole.n0-uci-optimization-capacity-followup.result", "experiment_id": config["experiment_id"], "classification": config["classification"],
        "config_raw_sha256": EXPECTED_CONFIG_RAW_SHA256, "config_semantic_sha256": EXPECTED_CONFIG_SEMANTIC_SHA256,
        "authorized_config_raw_sha256": EXPECTED_AUTHORIZED_RAW_SHA256,
        "authorized_config_semantic_sha256": EXPECTED_AUTHORIZED_SEMANTIC_SHA256,
        "authorization_basis_sha256": EXPECTED_AUTHORIZATION_BASIS_SHA256,
        "parent_result_file_sha256": EXPECTED_PARENT_FILE_SHA256, "parent_result_sha256": EXPECTED_PARENT_RESULT_SHA256,
        "resource_screen_file_sha256": resource_sha, "resource_static_projection_sha256": projection_sha,
        "data_evidence": dict(data.evidence), "environment": _environment(), "source_closure": source, "source_closure_sha256": sha256(canonical_bytes(source)).hexdigest(),
        "protocol": {key: config[key] for key in ("candidate_ids", "task", "training", "evaluation", "analysis")},
        "rows": rows, "family_analyses": analyses, "cross_family_winner_selected": False, "test_metrics_computed": False, "claims_denied": list(config["claims_denied"]),
    }
    result["result_sha256"] = sha256(canonical_bytes(result)).hexdigest()
    if canonical_bytes(source_manifest()) != canonical_bytes(source):
        raise RuntimeError("follow-up source closure changed during execution")
    return validate_result(result)


def execute_followup() -> dict[str, Any]:
    config = load_config()
    if config["execution"]["execute_authorized"] is not True:
        raise PermissionError("N0 UCI optimization follow-up is not independently authorized")
    return _run_followup(config)
__all__ = [
    "CONFIG_PATH", "EXPECTED_CONFIG_RAW_SHA256", "EXPECTED_CONFIG_SEMANTIC_SHA256",
    "EXPECTED_PARENT_FILE_SHA256", "EXPECTED_PARENT_RESULT_SHA256", "OUTPUT_NAME",
    "PARENT_RESULT_PATH", "audit_pairing_prerequisite", "build_dry_plan", "canonical_bytes", "classify_family", "execution_authorized",
    "execute_followup", "load_config", "load_parent_result", "load_resource_binding",
    "schedule", "schedule_sha256", "source_manifest", "validate_config", "validate_result",
]
