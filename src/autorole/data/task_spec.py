"""Serializable P1 task, information-set, and budget contracts."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import yaml

from autorole.data.registry import DatasetRegistry, load_dataset_registry


SCHEMA = "autorole.task_spec"
SCHEMA_VERSION = 1
INFO_SCHEMA = "autorole.information_sets"
BUDGET_SCHEMA = "autorole.budget_specs"
INFO_IDS = {"O0", "O1", "O2_LITE"}
BUDGET_MODES = {"fixed_k", "fixed_fraction"}
ROOT = Path(__file__).resolve().parents[3]


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def _strings(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value or any(
        not isinstance(item, str) or not item for item in value
    ):
        raise ValueError(f"{label} must be a non-empty string list")
    return tuple(value)


@dataclass(frozen=True)
class InfoSet:
    id: str
    decision_cut: str
    available: tuple[str, ...]
    forbidden: tuple[str, ...]
    privileged: bool
    admission_eligible: bool


@dataclass(frozen=True)
class BudgetSpec:
    id: str
    mode: str
    value: float
    unit: str
    active_resource: str
    inactive_resources: tuple[str, ...]

    def reporters(self, node_count: int) -> int:
        if node_count <= 1:
            raise ValueError("node_count must exceed one")
        if self.mode == "fixed_k":
            count = int(self.value)
        else:
            count = int(round(node_count * self.value))
        return min(node_count - 1, max(1, count))


@dataclass(frozen=True)
class TaskSpec:
    path: Path
    task_id: str
    dataset_ids: tuple[str, ...]
    state: dict[str, Any]
    observation: dict[str, Any]
    action: dict[str, Any]
    transition: dict[str, Any]
    target: dict[str, Any]
    metric: dict[str, Any]
    info_sets: tuple[str, ...]
    budgets: tuple[BudgetSpec, ...]
    forbidden_inputs: tuple[str, ...]
    graphs: dict[str, Any]

    def canonical_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(yaml.safe_load(self.path.read_text(encoding="utf-8"))))


def load_information_sets(path: str | Path) -> dict[str, InfoSet]:
    payload = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")), "information sets")
    if set(payload) != {"schema", "schema_version", "information_sets"} or (
        payload["schema"] != INFO_SCHEMA or payload["schema_version"] != 1
    ):
        raise ValueError("information-set schema is unsupported")
    output: dict[str, InfoSet] = {}
    for raw in payload["information_sets"]:
        row = _mapping(raw, "information set")
        if set(row) != {
            "id",
            "decision_cut",
            "available",
            "forbidden",
            "privileged",
            "admission_eligible",
        }:
            raise ValueError("information-set keys are invalid")
        info = InfoSet(
            id=str(row["id"]),
            decision_cut=str(row["decision_cut"]),
            available=_strings(row["available"], "available inputs"),
            forbidden=_strings(row["forbidden"], "forbidden inputs"),
            privileged=row["privileged"],
            admission_eligible=row["admission_eligible"],
        )
        if (
            info.id not in INFO_IDS
            or not isinstance(info.privileged, bool)
            or not isinstance(info.admission_eligible, bool)
            or (info.privileged and info.admission_eligible)
        ):
            raise ValueError("information-set semantics are invalid")
        if info.id in output:
            raise ValueError("duplicate information-set id")
        output[info.id] = info
    if set(output) != INFO_IDS:
        raise ValueError("P1 requires exactly O0, O1, and O2_LITE")
    return output


def load_budget_specs(path: str | Path) -> dict[str, BudgetSpec]:
    payload = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")), "budget specs")
    if set(payload) != {"schema", "schema_version", "budgets"} or (
        payload["schema"] != BUDGET_SCHEMA or payload["schema_version"] != 1
    ):
        raise ValueError("budget schema is unsupported")
    output: dict[str, BudgetSpec] = {}
    for raw in payload["budgets"]:
        row = _mapping(raw, "budget")
        if set(row) != {
            "id",
            "mode",
            "value",
            "unit",
            "active_resource",
            "inactive_resources",
        }:
            raise ValueError("budget keys are invalid")
        if (
            row["mode"] not in BUDGET_MODES
            or isinstance(row["value"], bool)
            or not isinstance(row["value"], (int, float))
            or float(row["value"]) <= 0
        ):
            raise ValueError("budget mode/value is invalid")
        budget = BudgetSpec(
            id=str(row["id"]),
            mode=str(row["mode"]),
            value=float(row["value"]),
            unit=str(row["unit"]),
            active_resource=str(row["active_resource"]),
            inactive_resources=_strings(row["inactive_resources"], "inactive resources"),
        )
        if budget.id in output:
            raise ValueError("duplicate budget id")
        output[budget.id] = budget
    if {value.mode for value in output.values()} != BUDGET_MODES:
        raise ValueError("P1 requires fixed_k and fixed_fraction budgets")
    return output


def load_task_spec(
    path: str | Path,
    *,
    registry: DatasetRegistry | None = None,
    information_sets_path: str | Path = ROOT / "configs/tasks/information_sets.yaml",
    budgets_path: str | Path = ROOT / "configs/tasks/budgets.yaml",
) -> TaskSpec:
    spec_path = Path(path)
    row = _mapping(yaml.safe_load(spec_path.read_text(encoding="utf-8")), "task spec")
    required = {
        "schema",
        "schema_version",
        "task_id",
        "dataset_ids",
        "state",
        "observation",
        "action",
        "transition",
        "target",
        "metric",
        "info_sets",
        "budgets",
        "forbidden_inputs",
        "graphs",
    }
    if set(row) != required or row["schema"] != SCHEMA or row["schema_version"] != SCHEMA_VERSION:
        raise ValueError("task-spec schema or keys are unsupported")
    dataset_ids = _strings(row["dataset_ids"], "dataset ids")
    catalog = registry or load_dataset_registry()
    for dataset_id in dataset_ids:
        catalog.by_id(dataset_id)
    info_catalog = load_information_sets(information_sets_path)
    info_ids = _strings(row["info_sets"], "task information sets")
    if set(info_ids) != set(info_catalog):
        raise ValueError("task must bind the complete P1 information-set roster")
    budget_catalog = load_budget_specs(budgets_path)
    budget_ids = _strings(row["budgets"], "task budgets")
    if any(value not in budget_catalog for value in budget_ids):
        raise ValueError("task references an unknown budget")
    graphs = _mapping(row["graphs"], "task graphs")
    if set(graphs) != {"g_sense", "g_radio", "g_interact"}:
        raise ValueError("task must distinguish all three graph semantics")
    action = _mapping(row["action"], "task action")
    if set(action) != {"active", "declared_inactive"}:
        raise ValueError("task action must separate active and inactive dimensions")
    forbidden = _strings(row["forbidden_inputs"], "forbidden inputs")
    if not {"future_values", "current_unselected_values", "test_fit_statistics"} <= set(forbidden):
        raise ValueError("task does not close the minimum leakage channels")
    return TaskSpec(
        path=spec_path,
        task_id=str(row["task_id"]),
        dataset_ids=dataset_ids,
        state=_mapping(row["state"], "state"),
        observation=_mapping(row["observation"], "observation"),
        action=action,
        transition=_mapping(row["transition"], "transition"),
        target=_mapping(row["target"], "target"),
        metric=_mapping(row["metric"], "metric"),
        info_sets=info_ids,
        budgets=tuple(budget_catalog[value] for value in budget_ids),
        forbidden_inputs=forbidden,
        graphs=graphs,
    )


__all__ = [
    "BudgetSpec",
    "InfoSet",
    "TaskSpec",
    "load_budget_specs",
    "load_information_sets",
    "load_task_spec",
]
