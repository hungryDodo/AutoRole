"""Fixture-only tests for N1 runtime prerequisites; no datasets or training are used."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
import pytest


def test_n1_runtime_modules_exist() -> None:
    from autorole.train.n1_anchor_adapters import build_anchor_adapter  # noqa: F401
    from autorole.train.n1_anchor_context import build_received_context  # noqa: F401
    from autorole.train.n1_anchor_lineage import build_cross_dataset_parent_lineage  # noqa: F401
    from autorole.train.n1_anchor_optimizer import validate_adamw_config  # noqa: F401
    from autorole.train.n1_anchor_scheduler import EqualDatasetGroupBatchScheduler  # noqa: F401


def test_dataset_specific_adapters_have_exact_raw_dims_and_one_shared_output() -> None:
    from autorole.train.n1_anchor_adapters import (
        ANCHOR_INPUT_DIMS,
        SHARED_FEATURE_DIM,
        build_anchor_adapter,
        build_anchor_adapter_bundle,
    )

    adapters = build_anchor_adapter_bundle(seed=41)
    assert {key: adapter.input_dim for key, adapter in adapters.items()} == {
        "uci_hydraulic_ps1": 1, "indoor_fire": 5, "intel_lab": 4,
    }
    assert all(adapter.shared_feature_dim == SHARED_FEATURE_DIM for adapter in adapters.values())
    assert all(
        adapter.transform(np.ones((3, adapter.input_dim), dtype=np.float32)).shape == (3, SHARED_FEATURE_DIM)
        for adapter in adapters.values()
    )
    assert np.array_equal(adapters["indoor_fire"].weight, build_anchor_adapter("indoor_fire", seed=41).weight)
    assert not np.array_equal(adapters["uci_hydraulic_ps1"].weight, adapters["intel_lab"].weight)
    assert adapters["uci_hydraulic_ps1"].weight.flags.writeable is False
    with pytest.raises(ValueError):
        adapters["uci_hydraulic_ps1"].weight.setflags(write=True)
    with pytest.raises(ValueError):
        adapters["uci_hydraulic_ps1"].bias.setflags(write=True)
    adapter_output = adapters["uci_hydraulic_ps1"].transform(np.ones((1, 1), dtype=np.float32))
    with pytest.raises(ValueError):
        adapter_output.setflags(write=True)
    assert adapters["uci_hydraulic_ps1"].transform(np.ones((1, 1), dtype=np.float32)).flags.writeable is False
    with pytest.raises(TypeError):
        adapters["uci_hydraulic_ps1"] = adapters["uci_hydraulic_ps1"]  # type: ignore[index]


def test_adapter_copies_float32_weights_and_rejects_float_or_dimension_drift() -> None:
    from autorole.train.n1_anchor_adapters import AnchorFeatureAdapter, SHARED_FEATURE_DIM

    weight = np.ones((1, SHARED_FEATURE_DIM), dtype=np.float32)
    bias = np.zeros(SHARED_FEATURE_DIM, dtype=np.float32)
    adapter = AnchorFeatureAdapter("uci_hydraulic_ps1", 1, SHARED_FEATURE_DIM, 41, weight, bias)
    weight[0, 0] = 99.0
    assert adapter.weight[0, 0] == 1.0
    assert adapter.transform(np.ones((1, 1), dtype=np.float32)).dtype == np.float32
    with pytest.raises(ValueError, match="float32"):
        AnchorFeatureAdapter("uci_hydraulic_ps1", 1, SHARED_FEATURE_DIM, 41, weight.astype(np.float64), bias)
    with pytest.raises(ValueError, match="float32"):
        adapter.transform(np.ones((1, 1), dtype=np.float64))


@pytest.mark.parametrize(
    ("dataset_id", "feature_dim"),
    [("unknown", 7), ("uci_hydraulic_ps1", True), ("intel_lab", 0)],
)
def test_adapter_rejects_unapproved_or_boolean_dimensions(dataset_id: str, feature_dim: object) -> None:
    from autorole.train.n1_anchor_adapters import AnchorFeatureAdapter, SHARED_FEATURE_DIM, build_anchor_adapter

    if dataset_id == "unknown":
        with pytest.raises(ValueError):
            build_anchor_adapter(dataset_id, seed=41)
    else:
        with pytest.raises(ValueError):
            AnchorFeatureAdapter(
                dataset_id, feature_dim, SHARED_FEATURE_DIM, 41,  # type: ignore[arg-type]
                np.zeros((1 if dataset_id == "uci_hydraulic_ps1" else 4, SHARED_FEATURE_DIM), dtype=np.float32),
                np.zeros(SHARED_FEATURE_DIM, dtype=np.float32),
            )


def _scheduler():
    from autorole.train.n1_anchor_scheduler import EqualDatasetGroupBatchScheduler

    return EqualDatasetGroupBatchScheduler(
        {
            "uci_hydraulic_ps1": ["u0", "u1"],
            "indoor_fire": ["i0", "i1", "i2"],
            "intel_lab": ["l0", "l1", "l2", "l3"],
        },
        held_or_test_groups={
            "uci_hydraulic_ps1": ["u-held"],
            "indoor_fire": ["i-held"],
            "intel_lab": ["l-held"],
        },
        seed=31,
    )


def test_scheduler_is_deterministic_equal_dataset_then_group_balanced() -> None:
    rows = _scheduler().schedule(36)
    repeat = _scheduler().schedule(36)
    assert rows == repeat
    counts = {dataset: sum(row.dataset_id == dataset for row in rows) for dataset in (
        "uci_hydraulic_ps1", "indoor_fire", "intel_lab",
    )}
    assert counts == {"uci_hydraulic_ps1": 12, "indoor_fire": 12, "intel_lab": 12}
    for dataset_id, groups in {
        "uci_hydraulic_ps1": ["u0", "u1"],
        "indoor_fire": ["i0", "i1", "i2"],
        "intel_lab": ["l0", "l1", "l2", "l3"],
    }.items():
        group_counts = [sum(row.dataset_id == dataset_id and row.group_id == group for row in rows) for group in groups]
        assert max(group_counts) - min(group_counts) <= 1
    assert all(not row.group_id.endswith("held") for row in rows)


def test_scheduler_rejects_overlap_and_roster_attacks() -> None:
    from autorole.train.n1_anchor_scheduler import EqualDatasetGroupBatchScheduler

    with pytest.raises(ValueError, match="overlap"):
        EqualDatasetGroupBatchScheduler(
            {"uci_hydraulic_ps1": ["same"], "indoor_fire": ["i0"], "intel_lab": ["l0"]},
            held_or_test_groups={"uci_hydraulic_ps1": ["same"], "indoor_fire": ["i-held"], "intel_lab": ["l-held"]},
            seed=31,
        )

    with pytest.raises(ValueError, match="seed"):
        EqualDatasetGroupBatchScheduler(
            {"uci_hydraulic_ps1": ["u0"], "indoor_fire": ["i0"], "intel_lab": ["l0"]},
            held_or_test_groups={"uci_hydraulic_ps1": ["u-held"], "indoor_fire": ["i-held"], "intel_lab": ["l-held"]},
            seed=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="exactly"):
        EqualDatasetGroupBatchScheduler(
            {"uci_hydraulic_ps1": ["u0"], "indoor_fire": ["i0"]},
            held_or_test_groups={"uci_hydraulic_ps1": ["u-held"], "indoor_fire": ["i-held"]},
            seed=31,
        )


def test_received_context_is_prior_delivery_only_with_masks_age_and_ttl() -> None:
    from autorole.train.n1_anchor_context import DeliveredMessage, build_received_context

    context = build_received_context(
        [
            DeliveredMessage("a", "target", 0, 2, 4, np.asarray((1.0, 2.0), dtype=np.float32)),
            DeliveredMessage("b", "target", 1, 3, 4, np.asarray((3.0, 4.0), dtype=np.float32)),
            DeliveredMessage("expired", "target", 0, 1, 2, np.asarray((5.0, 6.0), dtype=np.float32)),
        ],
        recipient_id="target", current_step=5, message_dim=2, max_slots=3,
    )
    assert context.valid_mask.tolist() == [True, True, False]
    assert context.sender_ids == ("b", "a", None)
    assert context.age_steps.tolist() == [2, 3, 0]
    assert context.ttl_remaining_steps.tolist() == [2, 1, 0]
    assert context.values[2].tolist() == [0.0, 0.0]
    assert context.values.flags.writeable is False
    assert context.valid_mask.flags.writeable is False
    assert context.age_steps.flags.writeable is False
    assert context.ttl_remaining_steps.flags.writeable is False
    for array in (context.values, context.valid_mask, context.age_steps, context.ttl_remaining_steps):
        with pytest.raises(ValueError):
            array.setflags(write=True)


@pytest.mark.parametrize("delivery_step", [5, 6])
def test_received_context_rejects_same_time_and_future_delivery(delivery_step: int) -> None:
    from autorole.train.n1_anchor_context import DeliveredMessage, build_received_context

    message = DeliveredMessage("a", "target", 1, delivery_step, 4, np.asarray((1.0,), dtype=np.float32))
    with pytest.raises(ValueError, match="same-time or future"):
        build_received_context([message], recipient_id="target", current_step=5, message_dim=1, max_slots=1)


def test_received_context_rejects_noncausal_or_cross_recipient_messages() -> None:
    from autorole.train.n1_anchor_context import DeliveredMessage, build_received_context

    with pytest.raises(ValueError, match="strictly after"):
        DeliveredMessage("a", "target", 2, 2, 1, np.asarray((1.0,), dtype=np.float32))
    message = DeliveredMessage("a", "other", 1, 2, 1, np.asarray((1.0,), dtype=np.float32))
    with pytest.raises(ValueError, match="another recipient"):
        build_received_context([message], recipient_id="target", current_step=3, message_dim=1, max_slots=1)
    with pytest.raises(ValueError, match="current step"):
        build_received_context([], recipient_id="target", current_step=True, message_dim=1, max_slots=1)  # type: ignore[arg-type]


def test_received_context_copies_float32_payload_and_expires_after_ttl() -> None:
    from autorole.train.n1_anchor_context import DeliveredMessage, build_received_context

    raw = np.asarray((7.0,), dtype=np.float32)
    message = DeliveredMessage("a", "target", 0, 1, 2, raw)
    raw[0] = 99.0
    at_ttl = build_received_context([message], recipient_id="target", current_step=3, message_dim=1, max_slots=1)
    after_ttl = build_received_context([message], recipient_id="target", current_step=4, message_dim=1, max_slots=1)
    assert message.payload.flags.writeable is False
    with pytest.raises(ValueError):
        message.payload.setflags(write=True)
    assert at_ttl.valid_mask.tolist() == [True]
    assert at_ttl.values.tolist() == [[7.0]]
    assert at_ttl.ttl_remaining_steps.tolist() == [0]
    assert after_ttl.valid_mask.tolist() == [False]
    with pytest.raises(ValueError, match="float32"):
        DeliveredMessage("a", "target", 0, 1, 1, np.asarray((1.0,), dtype=np.float64))
    object.__setattr__(message, "payload", np.asarray((np.nan,), dtype=np.float32))
    with pytest.raises(ValueError, match="remain finite"):
        build_received_context([message], recipient_id="target", current_step=3, message_dim=1, max_slots=1)


@pytest.mark.parametrize(
    "values",
    [
        np.zeros((1, 1), dtype=np.float64),
        np.asarray([[np.nan]], dtype=np.float32),
        np.zeros((1, 1), dtype=np.float32),
    ],
)
def test_direct_received_context_construction_fails_closed(values: np.ndarray) -> None:
    from autorole.train.n1_anchor_context import ReceivedContext

    valid = np.asarray([True], dtype=bool)
    ages = np.asarray([0], dtype=np.int64)
    ttl = np.asarray([1], dtype=np.int64)
    senders: tuple[str | None, ...] = ("a",)
    if values.dtype == np.float32 and np.isfinite(values).all():
        valid = np.asarray([False], dtype=bool)
        senders = ("a",)
    with pytest.raises(ValueError):
        ReceivedContext(values, valid, ages, ttl, senders)


def test_direct_received_context_rejects_age_zero_valid_and_non_none_invalid_sender() -> None:
    from autorole.train.n1_anchor_context import ReceivedContext

    with pytest.raises(ValueError, match="age"):
        ReceivedContext(
            np.asarray([[1.0]], dtype=np.float32), np.asarray([True]),
            np.asarray([0], dtype=np.int64), np.asarray([1], dtype=np.int64), ("a",),
        )
    with pytest.raises(ValueError, match="sender"):
        ReceivedContext(
            np.asarray([[0.0]], dtype=np.float32), np.asarray([False]),
            np.asarray([0], dtype=np.int64), np.asarray([0], dtype=np.int64), (123,),  # type: ignore[arg-type]
        )


def _sha(char: str) -> str:
    return char * 64


def _lineage():
    from autorole.train.n1_anchor_lineage import build_cross_dataset_parent_lineage

    manifests = {
        "source_manifest_sha256": _sha("a"),
        "split_manifest_sha256": _sha("b"),
        "graph_manifest_sha256": _sha("c"),
        "normalization_manifest_sha256": _sha("d"),
    }
    return build_cross_dataset_parent_lineage(
        parent_contract_sha256=_sha("d"), parent_n0_roster_sha256=_sha("e"),
        parent_checkpoint_sha256=_sha("f"), parent_source_contract_sha256=_sha("0"),
        parent_config_sha256=_sha("a"), parent_training_fingerprint=_sha("1"),
        parent_manifest_hashes=manifests, child_dataset_id="indoor_fire",
        child_data_fingerprint=_sha("2"), child_manifest_hashes=manifests,
        child_initialization_id="child-001",
    )


def _parent_bindings(lineage: dict) -> dict:
    return {
        key: deepcopy(lineage[key])
        for key in (
            "parent_checkpoint_sha256", "parent_source_contract_sha256", "parent_config_sha256",
            "parent_contract_sha256", "parent_n0_roster_sha256", "parent_training_fingerprint",
            "parent_manifest_hashes",
        )
    }


def _child_bindings(lineage: dict) -> dict:
    return {
        key: deepcopy(lineage[key])
        for key in (
            "child_dataset_id", "child_data_fingerprint", "child_manifest_hashes",
            "child_initialization_id",
        )
    }


def test_cross_dataset_lineage_binds_parent_and_all_manifests() -> None:
    from autorole.train.n1_anchor_lineage import validate_cross_dataset_parent_lineage

    lineage = _lineage()
    assert validate_cross_dataset_parent_lineage(
        lineage, expected_parent_bindings=_parent_bindings(lineage),
        expected_child_bindings=_child_bindings(lineage),
    ) == lineage
    assert lineage["transfer_scope"] == "shared_core_only"


def test_cross_dataset_lineage_rejects_resigned_parent_binding_substitution() -> None:
    from autorole.train.n1_anchor_lineage import validate_cross_dataset_parent_lineage

    lineage = _lineage()
    expected = _parent_bindings(lineage)
    substituted = deepcopy(lineage)
    substituted["parent_checkpoint_sha256"] = _sha("9")
    unsigned = dict(substituted)
    unsigned.pop("lineage_sha256")
    substituted["lineage_sha256"] = sha256(
        json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    with pytest.raises(ValueError, match="substituted"):
        validate_cross_dataset_parent_lineage(
            substituted,
            expected_parent_bindings=expected,
            expected_child_bindings=_child_bindings(lineage),
        )


def test_cross_dataset_lineage_rejects_resigned_contract_roster_and_child_substitution() -> None:
    from autorole.train.n1_anchor_lineage import validate_cross_dataset_parent_lineage

    lineage = _lineage()
    for key, replacement, expected_message in (
        ("parent_contract_sha256", _sha("8"), "parent binding"),
        ("parent_n0_roster_sha256", _sha("7"), "parent binding"),
        ("child_data_fingerprint", _sha("6"), "child binding"),
    ):
        substituted = deepcopy(lineage)
        substituted[key] = replacement
        unsigned = dict(substituted)
        unsigned.pop("lineage_sha256")
        substituted["lineage_sha256"] = sha256(
            json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        with pytest.raises(ValueError, match=expected_message):
            validate_cross_dataset_parent_lineage(
                substituted,
                expected_parent_bindings=_parent_bindings(lineage),
                expected_child_bindings=_child_bindings(lineage),
            )


def test_cross_dataset_lineage_rejects_same_dataset_bypass_manifest_loss_and_child_reuse() -> None:
    from autorole.train.n1_anchor_lineage import (
        build_cross_dataset_parent_lineage,
        check_child_initialization_reservation_snapshot,
        validate_cross_dataset_parent_lineage,
    )

    lineage = _lineage()
    with pytest.raises(ValueError, match="reservation snapshot"):
        check_child_initialization_reservation_snapshot(
            lineage, expected_parent_bindings=_parent_bindings(lineage),
            expected_child_bindings=_child_bindings(lineage),
            reserved_child_initialization_ids=["child-001"],
        )
    for root in ("parent_manifest_hashes", "child_manifest_hashes"):
        broken = deepcopy(lineage)
        broken[root].pop("normalization_manifest_sha256")
        with pytest.raises(ValueError, match="unexpected keys"):
            validate_cross_dataset_parent_lineage(
                broken,
                expected_parent_bindings=_parent_bindings(lineage),
                expected_child_bindings=_child_bindings(lineage),
            )


def test_cross_dataset_lineage_rejects_resigned_normalization_manifest_substitution() -> None:
    from autorole.train.n1_anchor_lineage import (
        build_cross_dataset_parent_lineage,
        validate_cross_dataset_parent_lineage,
    )

    lineage = _lineage()
    for root in ("parent_manifest_hashes", "child_manifest_hashes"):
        substituted = deepcopy(lineage)
        substituted[root]["normalization_manifest_sha256"] = _sha("9")
        unsigned = dict(substituted)
        unsigned.pop("lineage_sha256")
        substituted["lineage_sha256"] = sha256(
            json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        with pytest.raises(ValueError, match="binding"):
            validate_cross_dataset_parent_lineage(
                substituted,
                expected_parent_bindings=_parent_bindings(lineage),
                expected_child_bindings=_child_bindings(lineage),
            )
    with pytest.raises(ValueError, match="same-dataset"):
        build_cross_dataset_parent_lineage(
            parent_contract_sha256=_sha("d"), parent_n0_roster_sha256=_sha("e"),
            parent_checkpoint_sha256=_sha("f"), parent_source_contract_sha256=_sha("0"),
            parent_config_sha256=_sha("a"), parent_training_fingerprint=_sha("1"),
            parent_manifest_hashes={"source_manifest_sha256": _sha("a"), "split_manifest_sha256": _sha("b"), "graph_manifest_sha256": _sha("c"), "normalization_manifest_sha256": _sha("d")},
            child_dataset_id="indoor_fire", child_data_fingerprint=_sha("1"),
            child_manifest_hashes={"source_manifest_sha256": _sha("a"), "split_manifest_sha256": _sha("b"), "graph_manifest_sha256": _sha("c"), "normalization_manifest_sha256": _sha("d")},
            child_initialization_id="child-002",
        )
    ordinary = deepcopy(lineage)
    ordinary["parent_kind"] = "ordinary_same_dataset_checkpoint"
    unsigned = dict(ordinary)
    unsigned.pop("lineage_sha256")
    ordinary["lineage_sha256"] = sha256(json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    with pytest.raises(ValueError, match="ordinary same-dataset"):
        validate_cross_dataset_parent_lineage(
            ordinary,
            expected_parent_bindings=_parent_bindings(lineage),
            expected_child_bindings=_child_bindings(lineage),
        )


@pytest.mark.parametrize(
    "config",
    [
        {"learning_rate": 0.0003, "weight_decay": 0.0001, "gradient_clip_norm": 1.0},
        {"learning_rate": True, "weight_decay": 0.0001, "gradient_clip_norm": 1.0},
        {"learning_rate": 0.0003, "weight_decay": 0.0, "gradient_clip_norm": 1.0},
    ],
)
def test_adamw_config_factory_is_validated_only(config: dict[str, object]) -> None:
    from autorole.train.n1_anchor_optimizer import adamw_factory_kwargs, validate_adamw_config

    if config["learning_rate"] is True or config["weight_decay"] == 0.0:
        with pytest.raises(ValueError):
            validate_adamw_config(config)
    else:
        assert validate_adamw_config(config) == config
        assert adamw_factory_kwargs(config) == {"lr": 0.0003, "weight_decay": 0.0001}


@pytest.mark.parametrize(
    ("exported_name", "drifted_key", "drifted_value"),
    [
        ("N1_ADAMW_LEARNING_RATE", "learning_rate", 0.5),
        ("N1_ADAMW_WEIGHT_DECAY", "weight_decay", 0.5),
        ("N1_GRADIENT_CLIP_NORM", "gradient_clip_norm", 2.0),
    ],
)
def test_adamw_exported_constant_monkeypatch_cannot_authorize_drift(
    monkeypatch: pytest.MonkeyPatch, exported_name: str, drifted_key: str, drifted_value: float,
) -> None:
    import autorole.train.n1_anchor_optimizer as optimizer

    monkeypatch.setattr(optimizer, exported_name, drifted_value)
    config = {"learning_rate": 0.0003, "weight_decay": 0.0001, "gradient_clip_norm": 1.0}
    config[drifted_key] = drifted_value
    with pytest.raises(ValueError, match="immutable N1 AdamW scalar"):
        optimizer.validate_adamw_config(config)


def test_adamw_synchronous_exported_constant_monkeypatch_cannot_authorize_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import autorole.train.n1_anchor_optimizer as optimizer

    monkeypatch.setattr(optimizer, "N1_ADAMW_LEARNING_RATE", 0.5)
    monkeypatch.setattr(optimizer, "N1_ADAMW_WEIGHT_DECAY", 0.5)
    monkeypatch.setattr(optimizer, "N1_GRADIENT_CLIP_NORM", 2.0)
    with pytest.raises(ValueError, match="immutable N1 AdamW scalar"):
        optimizer.validate_adamw_config(
            {"learning_rate": 0.5, "weight_decay": 0.5, "gradient_clip_norm": 2.0}
        )
