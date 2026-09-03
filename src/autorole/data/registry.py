"""Authoritative semantic registry joined to the source download catalog."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
import json
from pathlib import Path
from typing import Any, Callable

import yaml


SCHEMA = "autorole.dataset_registry"
SCHEMA_VERSION = 1
TIERS = {"T1", "T2", "T3", "LINK"}
FAMILIES = {"environment", "body", "process", "link"}
RIGHTS = {"verified", "restricted", "unclear"}
ADMISSION = {"candidate", "admitted", "fallback", "rejected"}
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REGISTRY = ROOT / "configs" / "datasets" / "registry.yaml"
DEFAULT_SOURCES = ROOT / "configs" / "datasets" / "sources.yaml"

_REQUIRED = {
    "id",
    "tier",
    "family",
    "title",
    "source_id",
    "rights",
    "native_units",
    "clock",
    "missingness",
    "labels",
    "structure",
    "split",
    "normalization",
    "tasks",
    "implementation",
    "admission",
}
_OPTIONAL = {"version", "doi_or_record", "source_page"}
_STRUCTURE_KEYS = {"g_sense", "g_radio", "g_interact", "coordinates"}
_PORTFOLIO_KEYS = {
    "spatial",
    "representation",
    "process_controls",
    "link",
    "fallbacks",
}


@dataclass(frozen=True)
class ResolvedDataset:
    semantic: dict[str, Any]
    source: dict[str, Any]

    @property
    def id(self) -> str:
        return str(self.semantic["id"])

    @property
    def adapter(self) -> str | None:
        value = self.semantic["implementation"]["adapter"]
        return None if value is None else str(value)

    def resolved_dict(self) -> dict[str, Any]:
        return {**json.loads(json.dumps(self.semantic)), "source": json.loads(json.dumps(self.source))}


@dataclass(frozen=True)
class DatasetRegistry:
    path: Path
    source_path: Path
    portfolio: dict[str, tuple[str, ...]]
    records: tuple[ResolvedDataset, ...]

    def by_id(self, dataset_id: str) -> ResolvedDataset:
        matches = [record for record in self.records if record.id == dataset_id]
        if len(matches) != 1:
            raise KeyError(dataset_id)
        return matches[0]

    def selected(self, group: str) -> tuple[ResolvedDataset, ...]:
        if group not in self.portfolio:
            raise KeyError(group)
        return tuple(self.by_id(value) for value in self.portfolio[group])

    def resolved_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "schema_version": SCHEMA_VERSION,
            "source_catalog": str(self.source_path),
            "portfolio": {key: list(value) for key, value in self.portfolio.items()},
            "datasets": [record.resolved_dict() for record in self.records],
        }


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def _strings(value: Any, label: str, *, allow_empty: bool = False) -> list[str]:
    if not isinstance(value, list) or (not value and not allow_empty):
        raise ValueError(f"{label} must be a {'possibly empty ' if allow_empty else ''}list")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{label} must contain non-empty strings")
    return value


def _validate_source(source_id: str, source: Any) -> dict[str, Any]:
    row = _mapping(source, f"source {source_id}")
    for key in ("title", "root_dir", "access", "source_page", "rights_note"):
        if not isinstance(row.get(key), str) or not str(row[key]).strip():
            raise ValueError(f"source {source_id} lacks {key}")
    files = row.get("files")
    if not isinstance(files, list):
        raise ValueError(f"source {source_id} files must be a list")
    for index, file_row in enumerate(files):
        item = _mapping(file_row, f"source {source_id} file {index}")
        if not isinstance(item.get("name"), str) or not isinstance(item.get("destination"), str):
            raise ValueError(f"source {source_id} file {index} lacks identity")
        digest = item.get("sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"source {source_id} file {index} lacks SHA-256")
    return row


def _validate_record(raw: Any, sources: dict[str, Any]) -> ResolvedDataset:
    row = _mapping(raw, "dataset record")
    keys = set(row)
    if not _REQUIRED <= keys or keys - (_REQUIRED | _OPTIONAL):
        raise ValueError(f"dataset record keys are invalid: missing={sorted(_REQUIRED-keys)} extra={sorted(keys-(_REQUIRED|_OPTIONAL))}")
    dataset_id = row["id"]
    if not isinstance(dataset_id, str) or not dataset_id or any(
        char not in "abcdefghijklmnopqrstuvwxyz0123456789_" for char in dataset_id
    ):
        raise ValueError("dataset id must be lowercase snake_case")
    if row["tier"] not in TIERS or row["family"] not in FAMILIES:
        raise ValueError(f"dataset {dataset_id} has invalid tier/family")
    source_id = row["source_id"]
    if source_id is None:
        if (
            row.get("source_page") != "https://zenodo.org/records/2654726"
            or row.get("id") != "sensorscope"
        ):
            raise ValueError(f"dataset {dataset_id} has an unsupported unbound source")
        source = {
            "title": row["title"],
            "root_dir": "",
            "access": "manual",
            "source_page": row["source_page"],
            "rights_note": row["rights"]["note"],
            "files": [],
            "registry_binding": "deferred_until_license_and_deployment_selection",
        }
    else:
        if source_id not in sources:
            raise ValueError(f"dataset {dataset_id} references unknown source {source_id}")
        source = _validate_source(str(source_id), sources[source_id])
    rights = _mapping(row["rights"], f"dataset {dataset_id} rights")
    if rights.get("status") not in RIGHTS or not isinstance(rights.get("note"), str):
        raise ValueError(f"dataset {dataset_id} rights are invalid")
    native = _mapping(row["native_units"], f"dataset {dataset_id} native_units")
    if not isinstance(native.get("node_meaning"), str):
        raise ValueError(f"dataset {dataset_id} lacks node meaning")
    _strings(native.get("channels"), f"dataset {dataset_id} channels", allow_empty=True)
    clock = _mapping(row["clock"], f"dataset {dataset_id} clock")
    for key in ("timestamp_semantics", "synchronization", "gap_policy"):
        if not isinstance(clock.get(key), str) or not clock[key]:
            raise ValueError(f"dataset {dataset_id} clock lacks {key}")
    rate = clock.get("sampling_rate_hz")
    if rate is not None and (isinstance(rate, bool) or not isinstance(rate, (int, float)) or rate <= 0):
        raise ValueError(f"dataset {dataset_id} sampling rate is invalid")
    structure = _mapping(row["structure"], f"dataset {dataset_id} structure")
    if set(structure) != _STRUCTURE_KEYS:
        raise ValueError(f"dataset {dataset_id} must distinguish all three graphs and coordinates")
    split = _mapping(row["split"], f"dataset {dataset_id} split")
    for key in ("raw_unit", "policy", "sealed_boundary"):
        if not isinstance(split.get(key), str) or not split[key]:
            raise ValueError(f"dataset {dataset_id} split lacks {key}")
    normalization = _mapping(row["normalization"], f"dataset {dataset_id} normalization")
    if normalization.get("fit_on") != "train_only" or not isinstance(normalization.get("grouping"), str):
        raise ValueError(f"dataset {dataset_id} normalization is not train-only")
    tasks = _mapping(row["tasks"], f"dataset {dataset_id} tasks")
    _strings(tasks.get("allowed"), f"dataset {dataset_id} allowed tasks")
    _strings(tasks.get("forbidden_claims"), f"dataset {dataset_id} forbidden claims")
    implementation = _mapping(row["implementation"], f"dataset {dataset_id} implementation")
    if set(implementation) != {"adapter", "profile_artifact"}:
        raise ValueError(f"dataset {dataset_id} implementation keys are invalid")
    for key in ("adapter", "profile_artifact"):
        if implementation[key] is not None and not isinstance(implementation[key], str):
            raise ValueError(f"dataset {dataset_id} implementation {key} is invalid")
    admission = _mapping(row["admission"], f"dataset {dataset_id} admission")
    if admission.get("status") not in ADMISSION:
        raise ValueError(f"dataset {dataset_id} admission status is invalid")
    _strings(admission.get("reasons"), f"dataset {dataset_id} admission reasons")
    if admission["status"] == "admitted" and implementation["adapter"] is None:
        raise ValueError(f"admitted dataset {dataset_id} lacks adapter")
    if source_id is None and (
        admission["status"] not in {"fallback", "rejected"}
        or rights.get("status") != "unclear"
        or implementation["adapter"] is not None
    ):
        raise ValueError("unbound sources may only be rights-unclear inactive fallbacks")
    return ResolvedDataset(json.loads(json.dumps(row)), json.loads(json.dumps(source)))


def load_dataset_registry(
    path: str | Path = DEFAULT_REGISTRY,
    *,
    sources_path: str | Path | None = None,
) -> DatasetRegistry:
    registry_path = Path(path)
    payload = _mapping(yaml.safe_load(registry_path.read_text(encoding="utf-8")), "registry")
    if set(payload) != {"schema", "schema_version", "source_catalog", "portfolio", "datasets"}:
        raise ValueError("dataset registry top-level keys are invalid")
    if payload["schema"] != SCHEMA or payload["schema_version"] != SCHEMA_VERSION:
        raise ValueError("dataset registry schema is unsupported")
    declared_source = Path(str(payload["source_catalog"]))
    source_path = Path(sources_path) if sources_path is not None else (
        declared_source if declared_source.is_absolute() else ROOT / declared_source
    )
    source_payload = _mapping(yaml.safe_load(source_path.read_text(encoding="utf-8")), "source catalog")
    sources = _mapping(source_payload.get("datasets"), "source catalog datasets")
    records = tuple(_validate_record(row, sources) for row in payload["datasets"])
    ids = [record.id for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("dataset registry IDs must be unique")
    portfolio_raw = _mapping(payload["portfolio"], "portfolio")
    if set(portfolio_raw) != _PORTFOLIO_KEYS:
        raise ValueError("portfolio keys are invalid")
    portfolio = {key: tuple(_strings(value, f"portfolio {key}")) for key, value in portfolio_raw.items()}
    selected = [value for values in portfolio.values() for value in values]
    if len(selected) != len(set(selected)) or set(selected) != set(ids):
        raise ValueError("portfolio must reference every dataset exactly once")
    registry = DatasetRegistry(registry_path, source_path, portfolio, records)
    expected = {"spatial": 4, "representation": 3, "process_controls": 2, "link": 1, "fallbacks": 2}
    if {key: len(value) for key, value in portfolio.items()} != expected:
        raise ValueError("portfolio cardinality is not the registered 4/3/2/1/2 selection")
    for group in ("spatial", "representation", "process_controls", "link"):
        if any(record.semantic["admission"]["status"] != "admitted" for record in registry.selected(group)):
            raise ValueError(f"portfolio group {group} contains a non-admitted dataset")
    if any(record.semantic["admission"]["status"] != "fallback" for record in registry.selected("fallbacks")):
        raise ValueError("fallback portfolio contains a non-fallback dataset")
    return registry


def resolve_adapter(record: ResolvedDataset) -> Callable[..., Any] | None:
    if record.adapter is None:
        return None
    module_name, separator, attribute = record.adapter.rpartition(".")
    if not separator:
        raise ValueError(f"adapter path is invalid: {record.adapter}")
    value = getattr(import_module(module_name), attribute)
    if not callable(value):
        raise ValueError(f"adapter is not callable: {record.adapter}")
    return value


__all__ = [
    "DatasetRegistry",
    "ResolvedDataset",
    "load_dataset_registry",
    "resolve_adapter",
]
