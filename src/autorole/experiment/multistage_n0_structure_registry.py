"""Pure N0 structural registry; it deliberately has no data or training entry point."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from autorole.experiment.multistage_nas_marl_contract import (
    EXPECTED_SEMANTIC_SHA256,
    validate_multistage_contract,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
REGISTRY_CONFIG_PATH = PROJECT_ROOT / "configs" / "experiments" / "n0_structure_registry_v1.json"
EXPECTED_N0_CONFIG_RAW_SHA256 = "7d0135939099b1e88c57d12d0793034f4a860aa9390c887965b3c4a0723200e0"
EXPECTED_N0_CONFIG_SEMANTIC_SHA256 = "964b494c66abf83eaeb7238e5174961c955497ea9361a0cd5930211dcc06e46b"
FAMILIES = ("gru_mlp", "tcn_gru", "set_message_gru")
TIERS = ("micro", "small", "base", "large")
GRAPH_SLOTS = (
    ("uci_anchor_pretraining", "uci_hydraulic_ps1"),
    ("indoor_anchor_pretraining", "indoor_fire"),
    ("intel_anchor_pretraining", "intel_lab"),
)
EXACT_N0_ROSTER = (
    ("gru_mlp", "micro", (("hidden_dim", 32), ("message_dim", 8)), 8019),
    ("gru_mlp", "small", (("hidden_dim", 80), ("message_dim", 16)), 47547),
    ("gru_mlp", "base", (("hidden_dim", 128), ("message_dim", 16)), 119067),
    ("gru_mlp", "large", (("hidden_dim", 176), ("message_dim", 24)), 224259),
    ("tcn_gru", "micro", (("hidden_dim", 32), ("message_dim", 8), ("kernel_size", 3)), 9203),
    ("tcn_gru", "small", (("hidden_dim", 72), ("message_dim", 16), ("kernel_size", 3)), 44307),
    ("tcn_gru", "base", (("hidden_dim", 120), ("message_dim", 16), ("kernel_size", 3)), 119907),
    ("tcn_gru", "large", (("hidden_dim", 168), ("message_dim", 24), ("kernel_size", 3)), 233723),
    ("set_message_gru", "micro", (("hidden_dim", 24), ("message_dim", 8)), 6059),
    ("set_message_gru", "small", (("hidden_dim", 64), ("message_dim", 16)), 39163),
    ("set_message_gru", "base", (("hidden_dim", 112), ("message_dim", 24)), 116003),
    ("set_message_gru", "large", (("hidden_dim", 160), ("message_dim", 32)), 233547),
)
CONFIG_KEYS = frozenset(
    {
        "schema", "schema_version", "registry_id", "execution", "source_contract_id",
        "construction_seed", "forbidden", "family_tier_shapes",
    }
)


def _exact(value: Any, expected: frozenset[str], name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != expected:
        actual = set(value) if isinstance(value, Mapping) else set()
        raise ValueError(f"{name} has unexpected keys; missing={sorted(expected - actual)}, extra={sorted(actual - expected)}")
    return value


def _list(value: Any, name: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a sequence")
    return value


def _positive_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _integer(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    return value


def _canonical_sha(value: Mapping[str, Any]) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in pairs:
        if key in output:
            raise ValueError(f"duplicate JSON key: {key!r}")
        output[key] = value
    return output


def _validate_config_document(value: Any) -> dict[str, Any]:
    config = _exact(value, CONFIG_KEYS, "N0 config")
    if (
        not isinstance(config["schema_version"], int)
        or isinstance(config["schema_version"], bool)
        or config["schema_version"] != 1
    ):
        raise ValueError("schema_version must be integer 1")
    if (
        config["schema"] != "autorole.n0-structure-registry.config"
        or config["registry_id"] != "autorole_n0_structure_registry_v1"
        or config["execution"] != "design_only_no_data_io"
        or config["source_contract_id"] != "autorole_multistage_nas_crossdata_marl_design_v1"
        or config["forbidden"] != ["opportunity", "marl", "training", "topology_search"]
    ):
        raise ValueError("N0 config identity or forbidden scope changed")
    _positive_int(config["construction_seed"], "construction_seed")
    templates = _exact(config["family_tier_shapes"], frozenset(FAMILIES), "family_tier_shapes")
    for family in FAMILIES:
        rows = _list(templates[family], f"family_tier_shapes.{family}")
        if len(rows) != 4:
            raise ValueError("each family must have exactly four tiers")
        expected = frozenset({"tier", "hidden_dim", "message_dim", "kernel_size", "exact_shared_parameter_count"}) if family == "tcn_gru" else frozenset({"tier", "hidden_dim", "message_dim", "exact_shared_parameter_count"})
        for index, row in enumerate(rows):
            shape = _exact(row, expected, f"{family}[{index}]")
            if shape["tier"] != TIERS[index]:
                raise ValueError("family tiers must be micro/small/base/large in order")
            _positive_int(shape["hidden_dim"], "hidden_dim")
            _positive_int(shape["message_dim"], "message_dim")
            _positive_int(shape["exact_shared_parameter_count"], "exact_shared_parameter_count")
            if family == "tcn_gru":
                _positive_int(shape["kernel_size"], "kernel_size")
                if shape["kernel_size"] != 3:
                    raise ValueError("TCN kernel_size is frozen at 3")
    roster = tuple(
        (
            family,
            str(shape["tier"]),
            tuple(
                (key, int(shape[key]))
                for key in ("hidden_dim", "message_dim", "kernel_size")
                if key in shape
            ),
            int(shape["exact_shared_parameter_count"]),
        )
        for family in FAMILIES
        for shape in templates[family]
    )
    if roster != EXACT_N0_ROSTER:
        raise ValueError("N0 config does not match the independent exact frozen roster")
    return dict(config)


def load_n0_registry_config(path: Path | str = REGISTRY_CONFIG_PATH) -> dict[str, Any]:
    """Load the small structural-template artifact only; it never opens a dataset."""

    config_path = Path(path).resolve()
    if config_path != REGISTRY_CONFIG_PATH.resolve():
        raise ValueError("N0 registry config must use its canonical path")
    try:
        raw = config_path.read_bytes()
        value = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_reject_duplicate_pairs
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("N0 registry config must be readable JSON") from exc
    if sha256(raw).hexdigest() != EXPECTED_N0_CONFIG_RAW_SHA256:
        raise ValueError("N0 config raw SHA-256 does not match the code-side pin")
    config = _exact(value, CONFIG_KEYS, "N0 config")
    if _canonical_sha(config) != EXPECTED_N0_CONFIG_SEMANTIC_SHA256:
        raise ValueError("N0 config semantic SHA-256 does not match the code-side pin")
    return _validate_config_document(config)


def _parameter_count(family: str, shape: Mapping[str, Any]) -> int:
    h, m = int(shape["hidden_dim"]), int(shape["message_dim"])
    projection = h * h + h
    gru = 3 * h * (2 * h + 2)
    heads = h * 5 + 5 + h * 6 + 6
    if family == "gru_mlp":
        return projection + gru + h * m + m + heads
    if family == "tcn_gru":
        return projection + h * 3 + h + h * h + h + gru + h * m + m + heads
    if family == "set_message_gru":
        return projection + 3 * (h * m + m) + (h + 2 * m) * h + h + gru + heads
    raise ValueError("unregistered family")


def _tier_ranges(contract: Mapping[str, Any]) -> dict[str, tuple[int, int]]:
    return {
        str(item["id"]): (int(item["minimum_shared_parameters"]), int(item["maximum_shared_parameters"]))
        for item in contract["nas"]["parameter_tiers"]
    }


def _slots() -> list[dict[str, Any]]:
    return [
        {
            "experiment_scope": scope,
            "dataset_id": dataset,
            "graph_sha256": None,
            "hash_state": "required_in_approved_child_before_experiment",
        }
        for scope, dataset in GRAPH_SLOTS
    ]


def _entry(family: str, shape: Mapping[str, Any], tier_ranges: Mapping[str, tuple[int, int]], seed: int) -> dict[str, Any]:
    tier = str(shape["tier"])
    count = _parameter_count(family, shape)
    if count != shape["exact_shared_parameter_count"]:
        raise ValueError(f"{family}_{tier} planned parameter count does not match closed-form count")
    minimum, maximum = tier_ranges[tier]
    if not minimum <= count <= maximum:
        raise ValueError(f"{family}_{tier} parameter count lies outside its frozen tier")
    artifact_shape = {key: value for key, value in shape.items() if key not in {"tier", "exact_shared_parameter_count"}}
    return {
        "id": f"{family}_{tier}",
        "family": family,
        "tier": tier,
        "shape": artifact_shape,
        "exact_shared_parameter_count": count,
        "parameter_count_method": "closed_form_shared_core_v1",
        "adapter_parameter_policy": "dataset_specific_excluded_from_shared_count",
        "static_graph_slots": _slots(),
        "seed": seed,
        "resource_planning_inputs": {
            "weight_format": "int8_q7",
            "int8_weight_bytes": count,
            "aligned_int8_weight_bytes": ((count + 15) // 16) * 16,
            "resource_status": "planning_only_not_measured",
        },
    }


def build_n0_structure_registry(contract: Mapping[str, Any], config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Enumerate the frozen 3-by-4 templates without training, NAS, or data I/O."""

    report = validate_multistage_contract(contract)
    if config is None:
        config = load_n0_registry_config()
    config = _validate_config_mapping(config)
    if report["contract_id"] != config["source_contract_id"]:
        raise ValueError("N0 registry source contract identity mismatch")
    ranges = _tier_ranges(contract)
    entries = [
        _entry(family, shape, ranges, int(config["construction_seed"]))
        for family in FAMILIES
        for shape in config["family_tier_shapes"][family]
    ]
    registry = {
        "schema": "autorole.n0-structure-registry",
        "schema_version": 1,
        "registry_id": config["registry_id"],
        "execution": "design_only_no_data_io",
        "source_contract_id": report["contract_id"],
        "source_contract_semantic_sha256": report["semantic_sha256"],
        "config_raw_sha256": EXPECTED_N0_CONFIG_RAW_SHA256,
        "config_semantic_sha256": EXPECTED_N0_CONFIG_SEMANTIC_SHA256,
        "construction_seed": config["construction_seed"],
        "entry_count": len(entries),
        "entries": entries,
        "claims": {"nas_executed": False, "quality_claim": False, "marl_claim": False, "topology_search": False},
    }
    validate_n0_structure_registry(registry, contract=contract, config=config)
    return registry


def _validate_config_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    """Validate injected config with the same strict shape as the on-disk loader."""

    if not isinstance(value, Mapping):
        raise ValueError("N0 config must be a mapping")
    # Serializing to JSON provides a deterministic, data-free copy and rejects non-JSON values.
    copied = json.loads(json.dumps(value))
    # Reuse the strict loader checks without depending on filesystem input.
    if _canonical_sha(copied) != EXPECTED_N0_CONFIG_SEMANTIC_SHA256:
        raise ValueError("injected N0 config must match the code-side semantic pin")
    return _validate_config_document(copied)


def _validate_entry_schema(entry: Any, family: str, shape: Mapping[str, Any]) -> None:
    item = _exact(entry, frozenset({
        "id", "family", "tier", "shape", "exact_shared_parameter_count",
        "parameter_count_method", "adapter_parameter_policy", "static_graph_slots", "seed",
        "resource_planning_inputs",
    }), "registry entry")
    expected_shape_keys = frozenset(key for key in shape if key not in {"tier", "exact_shared_parameter_count"})
    entry_shape = _exact(item["shape"], expected_shape_keys, "registry entry.shape")
    for key, value in entry_shape.items():
        _positive_int(value, f"registry entry.shape.{key}")
    _positive_int(item["exact_shared_parameter_count"], "registry entry exact parameter count")
    _positive_int(item["seed"], "registry entry seed")
    slots = _list(item["static_graph_slots"], "registry entry.static_graph_slots")
    if len(slots) != len(GRAPH_SLOTS):
        raise ValueError("registry entry must retain all static graph slots")
    for slot in slots:
        _exact(slot, frozenset({"experiment_scope", "dataset_id", "graph_sha256", "hash_state"}), "registry entry.static_graph_slots[]")
    resources = _exact(item["resource_planning_inputs"], frozenset({
        "weight_format", "int8_weight_bytes", "aligned_int8_weight_bytes", "resource_status",
    }), "registry entry.resource_planning_inputs")
    _positive_int(resources["int8_weight_bytes"], "registry entry int8_weight_bytes")
    _positive_int(resources["aligned_int8_weight_bytes"], "registry entry aligned_int8_weight_bytes")


def validate_n0_structure_registry(registry: Mapping[str, Any], *, contract: Mapping[str, Any] | None = None, config: Mapping[str, Any] | None = None) -> None:
    """Fail closed on structural, resource, graph-slot, or forbidden-claim drift."""

    if contract is None:
        from autorole.experiment.multistage_nas_marl_contract import load_multistage_contract
        contract = load_multistage_contract()["contract"]
    report = validate_multistage_contract(contract)
    if config is None:
        config = load_n0_registry_config()
    config = _validate_config_mapping(config)
    keys = frozenset({"schema", "schema_version", "registry_id", "execution", "source_contract_id", "source_contract_semantic_sha256", "config_raw_sha256", "config_semantic_sha256", "construction_seed", "entry_count", "entries", "claims"})
    item = _exact(registry, keys, "N0 registry")
    if _integer(item["schema_version"], "registry schema_version") != 1:
        raise ValueError("registry schema_version must be integer 1")
    _positive_int(item["construction_seed"], "registry construction_seed")
    _positive_int(item["entry_count"], "registry entry_count")
    if (item["schema"], item["registry_id"], item["execution"]) != ("autorole.n0-structure-registry", config["registry_id"], "design_only_no_data_io"):
        raise ValueError("registry identity changed")
    if item["source_contract_id"] != report["contract_id"] or item["source_contract_semantic_sha256"] != EXPECTED_SEMANTIC_SHA256:
        raise ValueError("registry source contract pin changed")
    if (
        item["config_raw_sha256"] != EXPECTED_N0_CONFIG_RAW_SHA256
        or item["config_semantic_sha256"] != EXPECTED_N0_CONFIG_SEMANTIC_SHA256
    ):
        raise ValueError("registry N0 config digest binding changed")
    if item["construction_seed"] != config["construction_seed"] or item["entry_count"] != 12:
        raise ValueError("registry must have exactly 12 entries and frozen seed")
    entries = _list(item["entries"], "entries")
    if len(entries) != 12:
        raise ValueError("registry must have exactly 12 entries")
    expected = [
        _entry(family, shape, _tier_ranges(contract), int(config["construction_seed"]))
        for family in FAMILIES for shape in config["family_tier_shapes"][family]
    ]
    for actual, expected_item in zip(entries, expected, strict=True):
        _validate_entry_schema(actual, str(expected_item["family"]), expected_item["shape"])
    if list(entries) != expected:
        raise ValueError("registry entry parameter count, static graph slots, or resource planning inputs changed")
    claims = _exact(item["claims"], frozenset({"nas_executed", "quality_claim", "marl_claim", "topology_search"}), "claims")
    if any(value is not False for value in claims.values()):
        raise ValueError("claims must remain false")


__all__ = [
    "EXPECTED_N0_CONFIG_RAW_SHA256",
    "EXPECTED_N0_CONFIG_SEMANTIC_SHA256",
    "REGISTRY_CONFIG_PATH",
    "build_n0_structure_registry",
    "load_n0_registry_config",
    "validate_n0_structure_registry",
]
