"""Strict contract and dry plan for the bounded N0 UCI proxy quality screen."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Final, Mapping

from autorole.models.n0_candidates import n0_candidate_specs


PROJECT_ROOT: Final = Path(__file__).resolve().parents[3]
CONFIG_PATH: Final = PROJECT_ROOT / "configs" / "experiments" / "n0_uci_proxy_quality_screen_v1.json"
RESOURCE_PATH: Final = PROJECT_ROOT / "runs" / "n0" / "_exploratory" / "n0_executable_resource_screen_v1.json"
EXPECTED_CONFIG_RAW_SHA256: Final = "1bb8a37c86aaca1d34dfa9519120957bbee5ad2782c307d7972f090533188e6c"
EXPECTED_CONFIG_SEMANTIC_SHA256: Final = "32dbe13fad7c8ea1eb85cb1476a9b8eba94899af97b806da1d3d8ebf3e55eb2e"
EXPECTED_RESOURCE_FILE_SHA256: Final = "66b4da04126bda8a88cf1e06b3ecbb4fe2b0953b16e0274e279ea171d25a1de8"
EXPECTED_RESOURCE_PROJECTION_SHA256: Final = "afa5a2a5488969adeec9b509e62009a4fc253c35658e7a215a0fca18334be803"


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in pairs:
        if key in output:
            raise ValueError(f"duplicate JSON key {key!r}")
        output[key] = value
    return output


def _exact(value: object, keys: set[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != keys:
        raise ValueError(f"{label} schema changed")
    return value


def _exact_int(value: object, label: str, *, positive: bool = True) -> int:
    if type(value) is not int or (value <= 0 if positive else value < 0):
        raise ValueError(f"{label} must be an exact {'positive' if positive else 'nonnegative'} integer")
    return value


def _exact_float(value: object, expected: float, label: str) -> None:
    if type(value) is not float or value != expected:
        raise ValueError(f"{label} differs from its frozen float")


def validate_config(config: Mapping[str, Any]) -> dict[str, Any]:
    top = _exact(config, {
        "schema", "schema_version", "screen_id", "classification", "candidate_ids",
        "data", "model_boundary", "resource_binding", "training", "evaluation", "claims_denied",
    }, "N0 UCI proxy config")
    candidates = tuple(n0_candidate_specs())
    if (
        top["schema"] != "autorole.n0-uci-proxy-quality-screen.config"
        or type(top["schema_version"]) is not int
        or top["schema_version"] != 1
        or top["screen_id"] != "n0_uci_proxy_quality_screen_v1"
        or top["classification"] != "exploratory_train_validation_only_not_n1_or_marl"
        or tuple(top["candidate_ids"]) != candidates
    ):
        raise ValueError("N0 UCI proxy identity or roster changed")

    data = _exact(top["data"], {
        "dataset_id", "prepared_relative_root", "source_manifest_sha256",
        "split_manifest_sha256", "graph_manifest_sha256", "normalization_manifest_sha256",
        "anchor_bundle_sha256", "prepared_data_sha256", "prepared_metadata_sha256",
        "node_ids", "cycle_steps", "allowed_namespaces", "forbidden_namespaces", "graph",
        "message_timing", "link_model", "semantic_access",
    }, "N0 UCI proxy data")
    expected_data = {
        "dataset_id": "uci_hydraulic_ps1",
        "prepared_relative_root": "data/processed/official/uci_hydraulic_pressure",
        "source_manifest_sha256": "e3dc56dec50613bb24e52223e2e447b9dae261b30a5fb03c7823114a9dc19c05",
        "split_manifest_sha256": "c880b664f244db345c8bc3de3223daac239e03e9e57878f2b30615e3d764ad2d",
        "graph_manifest_sha256": "8526657ffa17db61a710a9e03b3c3eb25bb4bf89f47953ccce24bb8554ca198d",
        "normalization_manifest_sha256": "562e2f7c4c5804c6699db52c1ffa5d99e9fd43877bfc9acca038e27f32875d97",
        "anchor_bundle_sha256": "5573053b3d070dea5610d18139c790a82c690a7a68922aef67c50c3e11b27677",
        "prepared_data_sha256": "677db02b9f5146939c758e674bbca829631f56c6f7672c68c8dc1a10d9581970",
        "prepared_metadata_sha256": "2e8292568237ffb5319df3ca31a2a31add71f1d5c37c52fa1bd7435c3cb0268e",
        "node_ids": ["PS1", "PS2", "PS3", "PS4", "PS5", "PS6"],
        "cycle_steps": 60,
        "allowed_namespaces": ["train", "val"],
        "forbidden_namespaces": ["test"],
        "graph": "fixed_undirected_ps1_to_ps6_path_not_physical_radio",
        "message_timing": "previous_step_delivery_only",
        "link_model": "all_fixed_path_messages_deliver_without_radio_claim",
        "semantic_access": {
            "decoded_namespaces": ["train", "val"],
            "test_member_policy": "x_mask_bytes_traversed_to_eof_for_crc_but_never_decoded_selected_summarized_or_returned",
            "opened_npz_members": ["x.npy", "mask.npy"],
            "label_members_opened": False,
        },
    }
    if dict(data) != expected_data:
        raise ValueError("N0 UCI proxy data semantics changed")

    boundary = _exact(top["model_boundary"], {
        "raw_adapter", "shared_core", "task_heads", "role_action_heads_optimized",
        "max_mailbox_slots", "dataset_specific_parameters_reported_separately",
    }, "N0 UCI proxy model boundary")
    if dict(boundary) != {
        "raw_adapter": "dataset_specific_linear_1_to_candidate_hidden",
        "shared_core": "exact_n0_roster_member",
        "task_heads": ["hidden_to_masked_reconstruction", "hidden_to_next_step_forecast"],
        "role_action_heads_optimized": False,
        "max_mailbox_slots": 6,
        "dataset_specific_parameters_reported_separately": True,
    }:
        raise ValueError("N0 UCI proxy model boundary changed")

    resource = _exact(top["resource_binding"], {
        "relative_path", "artifact_file_sha256", "static_projection_sha256",
        "artifact_requirement", "required_fields", "selection_uses_host_timing",
    }, "N0 UCI proxy resource binding")
    if dict(resource) != {
        "relative_path": "runs/n0/_exploratory/n0_executable_resource_screen_v1.json",
        "artifact_file_sha256": EXPECTED_RESOURCE_FILE_SHA256,
        "static_projection_sha256": EXPECTED_RESOURCE_PROJECTION_SHA256,
        "artifact_requirement": "local_reviewed_n0_host_screen_with_exact_static_projection",
        "required_fields": [
            "exact_shared_parameter_count", "projected_int8_weight_bytes",
            "full_mailbox_affine_macs_per_node_step",
        ],
        "selection_uses_host_timing": False,
    }:
        raise ValueError("N0 UCI proxy resource binding changed")

    training = _exact(top["training"], {
        "seeds", "updates", "batch_cycles", "mask_ratio", "mask_seed", "optimizer",
        "learning_rate", "weight_decay", "gradient_clip_norm", "loss", "loss_arithmetic",
        "device", "cpu_threads", "early_stopping", "mixed_precision",
    }, "N0 UCI proxy training")
    if (
        training["seeds"] != [31, 47]
        or _exact_int(training["updates"], "training updates") != 128
        or _exact_int(training["batch_cycles"], "batch cycles") != 16
        or _exact_int(training["mask_seed"], "mask seed") != 20260812
        or training["optimizer"] != "adamw"
        or training["loss"] != "equal_mean_of_masked_reconstruction_mse_and_next_step_mse"
        or training["loss_arithmetic"] != "torch_float32_add_then_divide_by_two"
        or training["device"] != "cpu"
        or _exact_int(training["cpu_threads"], "CPU threads") != 4
        or training["early_stopping"] is not False
        or training["mixed_precision"] is not False
    ):
        raise ValueError("N0 UCI proxy training protocol changed")
    _exact_float(training["mask_ratio"], 0.25, "mask ratio")
    _exact_float(training["learning_rate"], 0.0003, "learning rate")
    _exact_float(training["weight_decay"], 0.0001, "weight decay")
    _exact_float(training["gradient_clip_norm"], 1.0, "gradient clip")

    evaluation = _exact(top["evaluation"], {
        "validation_mask_seed", "primary_metric", "aggregation", "metric_units",
        "message_ablation", "test_metrics", "selection", "relative_tolerance",
        "selection_is_provisional",
    }, "N0 UCI proxy evaluation")
    if dict(evaluation) != {
        "validation_mask_seed": 20260813,
        "primary_metric": "mean_of_cycle_macro_masked_reconstruction_rmse_and_next_step_rmse",
        "aggregation": "per_cycle_rmse_then_macro_mean_per_task_then_equal_task_mean",
        "metric_units": "frozen_train_fit_q7_headroom_normalized_pressure",
        "message_ablation": "same_model_zero_prior_mailbox",
        "test_metrics": False,
        "selection": "per_family_smallest_candidate_with_mean_primary_within_2_percent_of_family_best",
        "relative_tolerance": 0.02,
        "selection_is_provisional": True,
    }:
        raise ValueError("N0 UCI proxy evaluation protocol changed")
    if top["claims_denied"] != [
        "final_nas_winner", "cross_dataset_transfer", "foundation_model", "test_quality",
        "marl_or_role_benefit", "robustness", "physical_radio", "int8_or_mcu_runtime",
        "linked_flash_or_sram", "measured_energy",
    ]:
        raise ValueError("N0 UCI proxy claim boundary changed")
    return json.loads(json.dumps(top))


def load_config(path: Path | str = CONFIG_PATH, *, require_canonical: bool = True) -> dict[str, Any]:
    candidate = Path(path)
    if require_canonical and candidate.resolve() != CONFIG_PATH.resolve():
        raise ValueError("N0 UCI proxy config must use its canonical path")
    try:
        raw = candidate.read_bytes()
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("N0 UCI proxy config must be strict UTF-8 JSON") from error
    if (
        sha256(raw).hexdigest() != EXPECTED_CONFIG_RAW_SHA256
        or sha256(canonical_bytes(value)).hexdigest() != EXPECTED_CONFIG_SEMANTIC_SHA256
    ):
        raise ValueError("N0 UCI proxy config digest changed")
    return validate_config(value)


def load_resource_rows(config: Mapping[str, Any]) -> tuple[str, str, dict[str, dict[str, int]]]:
    validate_config(config)
    path = PROJECT_ROOT / config["resource_binding"]["relative_path"]
    if path.resolve() != RESOURCE_PATH.resolve():
        raise ValueError("N0 UCI proxy resource path changed")
    try:
        raw = path.read_bytes()
        report = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("N0 resource screen is unavailable") from error
    file_sha = sha256(raw).hexdigest()
    if file_sha != EXPECTED_RESOURCE_FILE_SHA256:
        raise ValueError("reviewed N0 resource artifact bytes changed")
    if (
        not isinstance(report, Mapping)
        or report.get("schema") != "autorole.n0-executable-resource-screen.result"
        or report.get("selection_made") is not False
        or not isinstance(report.get("rows"), list)
    ):
        raise ValueError("N0 resource screen schema changed")
    rows: dict[str, dict[str, int]] = {}
    for row in report["rows"]:
        if not isinstance(row, Mapping) or row.get("device") != "cpu":
            continue
        candidate = row.get("candidate_id")
        if candidate not in n0_candidate_specs() or candidate in rows:
            raise ValueError("N0 resource screen CPU roster changed")
        fields = {
            name: _exact_int(row.get(name), f"resource {name}")
            for name in config["resource_binding"]["required_fields"]
        }
        rows[str(candidate)] = fields
    if tuple(rows) != tuple(n0_candidate_specs()):
        raise ValueError("N0 resource screen lacks the exact CPU roster")
    projection = [{"candidate_id": candidate, **values} for candidate, values in rows.items()]
    projection_sha = sha256(canonical_bytes(projection)).hexdigest()
    if projection_sha != EXPECTED_RESOURCE_PROJECTION_SHA256:
        raise ValueError("N0 resource screen static projection changed")
    return file_sha, projection_sha, rows


def build_dry_plan() -> dict[str, Any]:
    config = load_config()
    return {
        "schema": "autorole.n0-uci-proxy-quality-screen.plan",
        "screen_id": config["screen_id"],
        "dry_run": True,
        "execution_authorized": True,
        "data_access": False,
        "resource_access": False,
        "test_access": False,
        "candidate_count": len(config["candidate_ids"]),
        "candidate_ids": list(config["candidate_ids"]),
        "seeds": list(config["training"]["seeds"]),
        "updates_per_run": config["training"]["updates"],
        "config_raw_sha256": EXPECTED_CONFIG_RAW_SHA256,
        "config_semantic_sha256": EXPECTED_CONFIG_SEMANTIC_SHA256,
        "provisional_selection_rule": config["evaluation"]["selection"],
        "claims_denied": list(config["claims_denied"]),
    }


__all__ = [
    "CONFIG_PATH", "EXPECTED_CONFIG_RAW_SHA256", "EXPECTED_CONFIG_SEMANTIC_SHA256",
    "EXPECTED_RESOURCE_FILE_SHA256", "EXPECTED_RESOURCE_PROJECTION_SHA256", "PROJECT_ROOT",
    "RESOURCE_PATH", "build_dry_plan",
    "canonical_bytes", "load_config", "load_resource_rows", "validate_config",
]
