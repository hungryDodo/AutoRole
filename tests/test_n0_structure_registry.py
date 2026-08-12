from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import pytest

import autorole.experiment.multistage_n0_structure_registry as n0_registry

from autorole.experiment.multistage_n0_structure_registry import (
    EXPECTED_N0_CONFIG_RAW_SHA256,
    EXPECTED_N0_CONFIG_SEMANTIC_SHA256,
    REGISTRY_CONFIG_PATH,
    build_n0_structure_registry,
    load_n0_registry_config,
    validate_n0_structure_registry,
)
from autorole.experiment.multistage_nas_marl_contract import load_multistage_contract


def _registry() -> dict:
    return build_n0_structure_registry(load_multistage_contract()["contract"])


def test_registry_is_exact_twelve_family_tier_entries() -> None:
    registry = _registry()

    assert registry["entry_count"] == 12
    assert registry["config_raw_sha256"] == EXPECTED_N0_CONFIG_RAW_SHA256
    assert registry["config_semantic_sha256"] == EXPECTED_N0_CONFIG_SEMANTIC_SHA256
    assert [entry["id"] for entry in registry["entries"]] == [
        f"{family}_{tier}"
        for family in ("gru_mlp", "tcn_gru", "set_message_gru")
        for tier in ("micro", "small", "base", "large")
    ]
    assert all(entry["exact_shared_parameter_count"] > 0 for entry in registry["entries"])
    assert all(entry["adapter_parameter_policy"] == "dataset_specific_excluded_from_shared_count" for entry in registry["entries"])


def test_registry_is_deterministic_and_data_free(monkeypatch: pytest.MonkeyPatch) -> None:
    contract = load_multistage_contract()["contract"]
    config = load_n0_registry_config()

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("N0 registry must not open data or training inputs")

    # A real repository data-root resolver is a sentinel: N0 only receives the
    # already-loaded design contract and must never attempt dataset discovery.
    import autorole.data.paths as data_paths

    monkeypatch.setattr(data_paths, "resolve_data_root", forbidden)
    monkeypatch.setattr(Path, "read_bytes", forbidden)
    first = build_n0_structure_registry(contract, config=config)
    second = build_n0_structure_registry(contract, config=config)

    assert first == second
    assert first["claims"]["nas_executed"] is False
    assert first["claims"]["quality_claim"] is False


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda r: r.update(unknown=True), "unexpected keys"),
        (lambda r: r["entries"].pop(), "exactly 12"),
        (lambda r: r["entries"][0].update(exact_shared_parameter_count=1), "parameter count"),
        (lambda r: r["entries"][0]["static_graph_slots"].pop(), "static graph slots"),
        (lambda r: r["claims"].update(nas_executed=True), "claims"),
        (lambda r: r.update(config_raw_sha256="0" * 64), "config digest"),
        (lambda r: r.update(config_semantic_sha256="0" * 64), "config digest"),
        (lambda r: r["entries"][0]["resource_planning_inputs"].update(measured_energy_uj=1.0), "unexpected keys"),
    ],
)
def test_unknown_and_semantic_mutations_fail_closed(mutation, message: str) -> None:
    registry = deepcopy(_registry())
    mutation(registry)
    with pytest.raises(ValueError, match=message):
        validate_n0_structure_registry(registry)


def test_config_is_strict_and_does_not_name_opportunity_or_training() -> None:
    config = load_n0_registry_config(REGISTRY_CONFIG_PATH)
    assert config["execution"] == "design_only_no_data_io"
    assert config["forbidden"] == ["opportunity", "marl", "training", "topology_search"]


def test_code_side_pin_rejects_in_range_shape_and_count_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = REGISTRY_CONFIG_PATH.read_bytes()
    drifted = raw.replace(
        b'"hidden_dim": 32, "message_dim": 8, "exact_shared_parameter_count": 8019',
        b'"hidden_dim": 33, "message_dim": 8, "exact_shared_parameter_count": 8500',
        1,
    )
    assert drifted != raw
    monkeypatch.setattr(Path, "read_bytes", lambda *args, **kwargs: drifted)

    with pytest.raises(ValueError, match="raw SHA-256"):
        load_n0_registry_config()


def test_duplicate_json_key_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = REGISTRY_CONFIG_PATH.read_bytes()
    duplicated = raw.replace(
        b'"hidden_dim": 32', b'"hidden_dim": 31, "hidden_dim": 32', 1
    )
    assert duplicated != raw
    monkeypatch.setattr(Path, "read_bytes", lambda *args, **kwargs: duplicated)

    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_n0_registry_config()


def test_independent_roster_rejects_drift_even_if_both_digest_pins_are_replaced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = REGISTRY_CONFIG_PATH.read_bytes()
    drifted = raw.replace(
        b'"hidden_dim": 32, "message_dim": 8, "exact_shared_parameter_count": 8019',
        b'"hidden_dim": 33, "message_dim": 8, "exact_shared_parameter_count": 8500',
        1,
    )
    document = json.loads(drifted)
    semantic = sha256(
        json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    monkeypatch.setattr(Path, "read_bytes", lambda *args, **kwargs: drifted)
    monkeypatch.setattr(n0_registry, "EXPECTED_N0_CONFIG_RAW_SHA256", sha256(drifted).hexdigest())
    monkeypatch.setattr(n0_registry, "EXPECTED_N0_CONFIG_SEMANTIC_SHA256", semantic)

    with pytest.raises(ValueError, match="exact frozen roster"):
        load_n0_registry_config()


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r.update(schema_version=True),
        lambda r: r.update(schema_version=2),
        lambda r: r.update(entry_count=True),
        lambda r: r["entries"][0]["shape"].update(hidden_dim=True),
        lambda r: r["entries"][0].update(seed=True),
        lambda r: r["entries"][0]["resource_planning_inputs"].update(
            int8_weight_bytes=True
        ),
    ],
)
def test_registry_integer_fields_reject_bool(mutation) -> None:
    registry = deepcopy(_registry())
    mutation(registry)
    with pytest.raises(ValueError, match="integer"):
        validate_n0_structure_registry(registry)


@pytest.mark.parametrize(
    ("field_mutation", "message"),
    [
        (lambda d: d.update(schema_version=True), "schema_version must be integer 1"),
        (lambda d: d.update(schema_version=2), "schema_version must be integer 1"),
        (lambda d: d.update(construction_seed=True), "positive integer"),
        (
            lambda d: d["family_tier_shapes"]["gru_mlp"][0].update(
                hidden_dim=True
            ),
            "positive integer",
        ),
        (
            lambda d: d["family_tier_shapes"]["gru_mlp"][0].update(
                message_dim=True
            ),
            "positive integer",
        ),
        (
            lambda d: d["family_tier_shapes"]["gru_mlp"][0].update(
                exact_shared_parameter_count=True
            ),
            "positive integer",
        ),
        (
            lambda d: d["family_tier_shapes"]["tcn_gru"][0].update(
                kernel_size=True
            ),
            "positive integer",
        ),
    ],
)
def test_config_integer_fields_reject_bool_and_schema_version_drift(
    monkeypatch: pytest.MonkeyPatch,
    field_mutation,
    message: str,
) -> None:
    document = json.loads(REGISTRY_CONFIG_PATH.read_bytes())
    field_mutation(document)
    drifted = (json.dumps(document, indent=2) + "\n").encode()
    semantic = sha256(
        json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    monkeypatch.setattr(Path, "read_bytes", lambda *args, **kwargs: drifted)
    monkeypatch.setattr(n0_registry, "EXPECTED_N0_CONFIG_RAW_SHA256", sha256(drifted).hexdigest())
    monkeypatch.setattr(n0_registry, "EXPECTED_N0_CONFIG_SEMANTIC_SHA256", semantic)

    with pytest.raises(ValueError, match=message):
        load_n0_registry_config()
