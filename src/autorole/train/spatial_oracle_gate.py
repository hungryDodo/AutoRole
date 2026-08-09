"""Validation-only dynamic-reporter upper-bound gate on seeded spatial fire events."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import yaml

from autorole.data.types import SensorGraphData, SplitInfo, load_sensor_graph, validated_split_info
from autorole.graph.topology import is_connected, knn_topology
from autorole.hardware.capacity_estimates import canonical_sha256
from autorole.train.checkpoints import processed_fingerprint
from autorole.utils.provenance import file_evidence


SCHEMA = "autorole.indoor-fire-spatial-oracle-gate"
CLAIM_SCOPE = (
    "target_aware_dynamic_k_upper_bound_on_seeded_spatial_task_not_actor_realizability"
)
PASS_ACTION = "allow_one_train_fitted_local_observation_selector_gate"
FAIL_ACTION = "stop_without_seed_k_sigma_or_threshold_tuning"
_SPLIT_CODE = {"train": 0x74726169, "val": 0x76616C}


@dataclass(frozen=True)
class SpatialOracleConfig:
    event_label: str
    channel: int
    coordinate_seed: int
    coordinate_area_m: tuple[float, float]
    knn_k: int
    field_sigma_m: float
    field_amplitude_train_std: float
    center_step_std_fraction_of_sigma: float
    reporter_budget_k: int
    min_oracle_relative_rmse_gain: float
    min_winning_validation_groups: int
    required_positive_validation_groups: int
    min_within_group_subset_change_fraction: float

    def validate(self, *, nodes: int | None = None) -> None:
        if not self.event_label or self.channel < 0:
            raise ValueError("spatial oracle event label/channel is invalid")
        if len(self.coordinate_area_m) != 2 or min(self.coordinate_area_m) <= 0:
            raise ValueError("spatial oracle coordinate area is invalid")
        if self.knn_k <= 0 or self.reporter_budget_k <= 0:
            raise ValueError("spatial oracle graph/reporter budgets must be positive")
        positive = (
            self.field_sigma_m,
            self.field_amplitude_train_std,
            self.center_step_std_fraction_of_sigma,
        )
        if any(not np.isfinite(value) or value <= 0 for value in positive):
            raise ValueError("spatial oracle field values must be finite and positive")
        fractions = (
            self.min_oracle_relative_rmse_gain,
            self.min_within_group_subset_change_fraction,
        )
        if any(not 0.0 <= value <= 1.0 for value in fractions):
            raise ValueError("spatial oracle fraction thresholds must be in [0, 1]")
        if self.min_winning_validation_groups < 0 or self.required_positive_validation_groups <= 0:
            raise ValueError("spatial oracle group thresholds are invalid")
        if self.min_winning_validation_groups > self.required_positive_validation_groups:
            raise ValueError("winning-group threshold exceeds required group count")
        if nodes is not None and (
            self.knn_k >= nodes or self.reporter_budget_k > nodes
        ):
            raise ValueError("spatial oracle budget exceeds available nodes")


@dataclass(frozen=True)
class SeededSpatialTask:
    coords: np.ndarray
    centers: np.ndarray
    field: np.ndarray
    active: np.ndarray
    groups: np.ndarray
    topology_neighbors: np.ndarray
    topology_connected: bool


def _stable_group_seed(seed: int, split: str, group: str) -> int:
    digest = hashlib.sha256(f"{seed}:{split}:{group}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _groups(data: SensorGraphData) -> np.ndarray:
    values = np.asarray(data.metadata.get("groups_by_time"), dtype=object)
    if values.ndim != 1 or len(values) != data.x.shape[0]:
        raise ValueError("spatial oracle requires one source group per time step")
    return values.astype(str)


def _validated_groups(data: SensorGraphData) -> tuple[SplitInfo, np.ndarray]:
    if data.split is None:
        raise ValueError("spatial oracle requires explicit source splits")
    split = validated_split_info(data.split, data.x.shape[0])
    groups = _groups(data)
    owners: dict[str, str] = {}
    for name in ("train", "val", "test"):
        for group in np.unique(groups[getattr(split, name)]):
            previous = owners.setdefault(str(group), name)
            if previous != name:
                raise ValueError(f"source group {group!r} crosses {previous}/{name} splits")
    return split, groups


def _activity(
    data: SensorGraphData, config: SpatialOracleConfig, split: SplitInfo
) -> np.ndarray:
    labels = np.asarray(data.labels.get(config.event_label))
    if labels.shape != data.x.shape[:2]:
        raise ValueError("spatial oracle event label must have shape [time, nodes]")
    active = np.zeros(data.x.shape[0], dtype=bool)
    for name in ("train", "val"):
        indices = np.asarray(getattr(split, name), dtype=np.int64)
        active[indices] = np.any(labels[indices] > 0, axis=1)
    return active


def build_seeded_spatial_task(
    data: SensorGraphData, config: SpatialOracleConfig
) -> SeededSpatialTask:
    """Build train/validation fields; held-out test rows remain untouched and inactive."""

    nodes = int(data.x.shape[1])
    config.validate(nodes=nodes)
    if config.channel >= data.x.shape[2]:
        raise ValueError("spatial oracle channel is out of range")
    split_info, groups = _validated_groups(data)
    active = _activity(data, config, split_info)
    rng = np.random.default_rng(config.coordinate_seed)
    width, height = config.coordinate_area_m
    coords = rng.uniform((0.0, 0.0), (width, height), size=(nodes, 2)).astype(np.float32)
    topology = knn_topology(coords, config.knn_k)
    connected = bool(is_connected(topology))
    if not connected:
        raise ValueError("seeded spatial kNN topology is not connected")
    centers = np.full((data.x.shape[0], 2), np.nan, dtype=np.float32)
    field = np.zeros((data.x.shape[0], nodes), dtype=np.float32)
    lo, hi = np.zeros(2, dtype=np.float32), np.asarray((width, height), dtype=np.float32)
    step_std = config.field_sigma_m * config.center_step_std_fraction_of_sigma
    for split in ("train", "val"):
        split_indices = np.asarray(getattr(split_info, split), dtype=np.int64)
        for group in dict.fromkeys(groups[split_indices].tolist()):
            indices = np.sort(split_indices[groups[split_indices] == group])
            center: np.ndarray | None = None
            onset_rng: np.random.Generator | None = None
            previous = -2
            for index in indices:
                index = int(index)
                if not active[index]:
                    center = None
                    previous = index
                    continue
                if center is None or index != previous + 1:
                    onset_rng = np.random.default_rng(
                        np.random.SeedSequence(
                            [
                                config.coordinate_seed,
                                _SPLIT_CODE[split],
                                _stable_group_seed(config.coordinate_seed, split, group),
                                index,
                            ]
                        )
                    )
                    center = onset_rng.uniform(lo, hi).astype(np.float32)
                else:
                    assert onset_rng is not None
                    center = np.clip(
                        center + onset_rng.normal(0.0, step_std, size=2), lo, hi
                    ).astype(np.float32)
                centers[index] = center
                distance_sq = np.sum(np.square(coords - center), axis=1)
                field[index] = config.field_amplitude_train_std * np.exp(
                    -distance_sq / (2.0 * config.field_sigma_m**2)
                )
                previous = index
    return SeededSpatialTask(
        coords=coords,
        centers=centers,
        field=field,
        active=active,
        groups=groups,
        topology_neighbors=topology.neighbors.copy(),
        topology_connected=connected,
    )


def _errors(
    task: SeededSpatialTask, indices: np.ndarray, subsets: np.ndarray
) -> np.ndarray:
    weights = task.field[indices][:, subsets]
    subset_coords = task.coords[subsets]
    predictions = np.einsum("tsk,skd->tsd", weights, subset_coords)
    predictions /= weights.sum(axis=-1)[..., None]
    return np.linalg.norm(predictions - task.centers[indices, None, :], axis=-1)


def _rmse(errors: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(errors))))


def _active_indices(data: SensorGraphData, task: SeededSpatialTask, split: str) -> np.ndarray:
    split_info = validated_split_info(data.split, data.x.shape[0])
    indices = np.asarray(getattr(split_info, split), dtype=np.int64)
    selected = indices[task.active[indices]]
    if not len(selected):
        raise ValueError(f"spatial oracle split {split} has no positive event steps")
    return selected


def run_spatial_oracle_gate(data: SensorGraphData, config: SpatialOracleConfig) -> dict:
    """Compare one train-frozen K-subset with a target-aware validation oracle."""

    task = build_seeded_spatial_task(data, config)
    nodes = len(data.node_ids)
    subsets = np.asarray(
        list(itertools.combinations(range(nodes), config.reporter_budget_k)),
        dtype=np.int64,
    )
    train_indices = _active_indices(data, task, "train")
    validation_indices = _active_indices(data, task, "val")
    train_errors = _errors(task, train_indices, subsets)
    train_rmse = np.sqrt(np.mean(np.square(train_errors), axis=0))
    static_choice = int(np.argmin(train_rmse))
    validation_errors = _errors(task, validation_indices, subsets)
    oracle_choices = np.argmin(validation_errors, axis=1)
    oracle_errors = validation_errors[np.arange(len(validation_indices)), oracle_choices]
    static_errors = validation_errors[:, static_choice]
    all_errors = _errors(
        task, validation_indices, np.arange(nodes, dtype=np.int64)[None, :]
    )[:, 0]
    static_rmse = _rmse(static_errors)
    oracle_rmse = _rmse(oracle_errors)
    relative_gain = (static_rmse - oracle_rmse) / static_rmse if static_rmse else 0.0
    group_rows = []
    changes = comparisons = 0
    for group in dict.fromkeys(task.groups[validation_indices].tolist()):
        positions = np.flatnonzero(task.groups[validation_indices] == group)
        group_indices = validation_indices[positions]
        group_static = _rmse(static_errors[positions])
        group_oracle = _rmse(oracle_errors[positions])
        consecutive = np.diff(group_indices) == 1
        if len(positions) > 1:
            selected_changes = np.any(
                subsets[oracle_choices[positions[1:]]]
                != subsets[oracle_choices[positions[:-1]]],
                axis=1,
            )
            changes += int(np.sum(selected_changes & consecutive))
            comparisons += int(np.sum(consecutive))
        group_rows.append(
            {
                "group": group,
                "active_steps": int(len(positions)),
                "static_rmse": group_static,
                "oracle_rmse": group_oracle,
                "oracle_wins": bool(group_oracle < group_static),
            }
        )
    change_fraction = changes / comparisons if comparisons else 0.0
    winning_groups = sum(row["oracle_wins"] for row in group_rows)
    passed = (
        len(group_rows) == config.required_positive_validation_groups
        and relative_gain >= config.min_oracle_relative_rmse_gain
        and winning_groups >= config.min_winning_validation_groups
        and change_fraction >= config.min_within_group_subset_change_fraction
    )
    edges = [
        [int(source), destination]
        for destination, row in enumerate(task.topology_neighbors)
        for source in row
        if int(source) >= 0
    ]
    return {
        "schema": "autorole.indoor-fire-spatial-oracle-result.v1",
        "claim_scope": CLAIM_SCOPE,
        "held_out_test_consulted": False,
        "config": asdict(config),
        "nodes": nodes,
        "candidate_subset_count": int(len(subsets)),
        "train_active_steps": int(len(train_indices)),
        "validation_active_steps": int(len(validation_indices)),
        "positive_validation_groups": int(len(group_rows)),
        "coordinates": task.coords.tolist(),
        "topology": {"kind": "knn", "k": config.knn_k, "connected": True, "edges": edges},
        "train_static_subset": subsets[static_choice].tolist(),
        "train_static_selection_rmse": float(train_rmse[static_choice]),
        "arms": {
            "train_static": {"reporter_budget": config.reporter_budget_k, "rmse": static_rmse},
            "dynamic_oracle": {"reporter_budget": config.reporter_budget_k, "rmse": oracle_rmse},
            "all_nodes_diagnostic": {"reporter_budget": nodes, "rmse": _rmse(all_errors)},
        },
        "oracle_relative_rmse_gain": float(relative_gain),
        "winning_validation_groups": int(winning_groups),
        "within_group_subset_change_fraction": float(change_fraction),
        "within_group_subset_changes": int(changes),
        "within_group_subset_change_comparisons": int(comparisons),
        "uses_validation_target": True,
        "deployable": False,
        "switch_cost_charged": False,
        "graph_used_in_scoring": False,
        "validation_groups": group_rows,
        "validation_oracle_steps": [
            {
                "source_index": int(index),
                "group": str(task.groups[index]),
                "subset": subsets[int(choice)].tolist(),
                "localization_error_m": float(error),
            }
            for index, choice, error in zip(
                validation_indices, oracle_choices, oracle_errors, strict=True
            )
        ],
        "decision": {"passed": bool(passed), "action": PASS_ACTION if passed else FAIL_ACTION},
    }


def _resolve_config(contract: Mapping) -> SpatialOracleConfig:
    if not isinstance(contract, Mapping) or contract.get("schema") != SCHEMA:
        raise ValueError("unsupported spatial oracle gate schema")
    if contract.get("schema_version") != 1 or contract.get("status") != "frozen_exploratory":
        raise ValueError("spatial oracle gate must use frozen schema v1")
    if contract.get("paper_eligible") is not False or contract.get("claim_scope") != CLAIM_SCOPE:
        raise ValueError("spatial oracle claim scope is invalid")
    source_cfg = contract.get("source", {})
    task_cfg = contract.get("synthetic_spatial_task", {})
    selection = contract.get("selection", {})
    gate = contract.get("gate", {})
    if source_cfg.get("held_out_test_consulted") is not False:
        raise ValueError("spatial oracle must keep test held out")
    fixed = {
        "source": {
            "event_activity": "any_node_positive",
            "train_split": "train",
            "evaluation_split": "val",
        },
        "synthetic_spatial_task": {
            "topology": "knn",
            "reset_on_group_and_event_onset": True,
            "provenance": "real_event_timing_plus_seeded_geometry_field_and_graph_not_physical_geometry",
        },
        "selection": {
            "static_baseline": "exhaustive_train_rmse_minimizer_frozen_for_validation",
            "dynamic_oracle": "exhaustive_target_aware_validation_step_minimizer",
            "localization": "weighted_centroid_of_true_injected_field_at_selected_nodes",
            "all_node_arm": "diagnostic_only",
        },
        "gate": {"on_pass": PASS_ACTION, "on_failure": FAIL_ACTION},
    }
    sections = {
        "source": source_cfg,
        "synthetic_spatial_task": task_cfg,
        "selection": selection,
        "gate": gate,
    }
    for section, fields in fixed.items():
        for key, value in fields.items():
            if sections[section].get(key) != value:
                raise ValueError(f"spatial oracle contract drifted at {section}.{key}")
    config = SpatialOracleConfig(
        event_label=str(source_cfg["event_label"]),
        channel=int(source_cfg["channel"]),
        coordinate_seed=int(task_cfg["coordinate_seed"]),
        coordinate_area_m=tuple(float(value) for value in task_cfg["coordinate_area_m"]),
        knn_k=int(task_cfg["knn_k"]),
        field_sigma_m=float(task_cfg["field_sigma_m"]),
        field_amplitude_train_std=float(task_cfg["field_amplitude_train_std"]),
        center_step_std_fraction_of_sigma=float(task_cfg["center_step_std_fraction_of_sigma"]),
        reporter_budget_k=int(selection["reporter_budget_k"]),
        min_oracle_relative_rmse_gain=float(gate["min_oracle_relative_rmse_gain"]),
        min_winning_validation_groups=int(gate["min_winning_validation_groups"]),
        required_positive_validation_groups=int(gate["required_positive_validation_groups"]),
        min_within_group_subset_change_fraction=float(gate["min_within_group_subset_change_fraction"]),
    )
    config.validate()
    return config


def load_spatial_oracle_contract(path: str | Path) -> tuple[dict, dict]:
    source = Path(path).resolve()
    contract = yaml.safe_load(source.read_bytes()) or {}
    config = _resolve_config(contract)
    provenance = {
        **file_evidence(source, purpose="frozen_spatial_oracle_gate_contract"),
        "contract_sha256": canonical_sha256(contract),
    }
    return dict(contract), {**provenance, "resolved_config": config}


def spatial_oracle_plan(contract: Mapping, provenance: Mapping) -> dict:
    contract_path = Path(str(provenance["path"]))
    current_bytes = contract_path.read_bytes()
    current_contract = yaml.safe_load(current_bytes) or {}
    current_evidence = file_evidence(
        contract_path, purpose="frozen_spatial_oracle_gate_contract"
    )
    if (
        current_contract != contract
        or current_evidence["sha256"] != provenance.get("sha256")
        or canonical_sha256(contract) != provenance.get("contract_sha256")
    ):
        raise ValueError("spatial oracle contract changed after validation")
    resolved_config = _resolve_config(contract)
    if provenance.get("resolved_config") != resolved_config:
        raise ValueError("spatial oracle resolved config changed after validation")
    bound_contract_evidence = {
        **current_evidence,
        "contract_sha256": canonical_sha256(contract),
    }
    source = contract["source"]
    processed = Path(str(source["processed"]))
    fingerprint = processed_fingerprint(processed)
    if fingerprint != source.get("fingerprint"):
        raise ValueError("spatial oracle source fingerprint changed")
    data = load_sensor_graph(processed)
    if data.normalization is None or data.normalization.contract.get("fit_split") != "train_only":
        raise ValueError("spatial oracle requires train-only source normalization")
    config = resolved_config
    config.validate(nodes=len(data.node_ids))
    report = Path(str(contract["outputs"]["report"]))
    allowed_root = (Path.cwd() / "runs" / "fire_cv" / "_exploratory").resolve()
    if report.is_absolute() or report.parts[:3] != ("runs", "fire_cv", "_exploratory"):
        raise ValueError("spatial oracle output must remain under runs/fire_cv/_exploratory")
    resolved_report = (Path.cwd() / report).resolve()
    if not resolved_report.is_relative_to(allowed_root):
        raise ValueError("spatial oracle output escapes its exploratory directory")
    return {
        "schema": "autorole.indoor-fire-spatial-oracle-plan.v1",
        "contract": bound_contract_evidence,
        "source": {"processed": str(processed), "fingerprint": fingerprint, "shape": list(data.x.shape)},
        "config": asdict(config),
        "output": str(report),
        "held_out_test_consulted": False,
    }


def execute_spatial_oracle_gate(contract: Mapping, provenance: Mapping) -> dict:
    plan = spatial_oracle_plan(contract, provenance)
    output = Path(plan["output"])
    if output.exists():
        raise ValueError("spatial oracle gate refuses to overwrite an existing report")
    data = load_sensor_graph(plan["source"]["processed"])
    result = {**plan, **run_spatial_oracle_gate(data, _resolve_config(contract))}
    result["result_sha256"] = canonical_sha256(result)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output)
    return result


__all__ = [
    "SeededSpatialTask",
    "SpatialOracleConfig",
    "build_seeded_spatial_task",
    "execute_spatial_oracle_gate",
    "load_spatial_oracle_contract",
    "run_spatial_oracle_gate",
    "spatial_oracle_plan",
]
