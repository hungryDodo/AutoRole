"""Strict structural and arithmetic validation for N0 UCI proxy results."""

from __future__ import annotations

from hashlib import sha256
import json
import math
from typing import Any, Mapping

import torch

from autorole.models.n0_candidates import n0_candidate_specs
from autorole.train.n0_uci_proxy_contract import (
    EXPECTED_CONFIG_RAW_SHA256,
    EXPECTED_CONFIG_SEMANTIC_SHA256,
    canonical_bytes,
    load_config,
    load_resource_rows,
)
from autorole.train.n0_uci_proxy_data import load_uci_proxy_cycles
from autorole.train.n0_uci_proxy_runner import (
    _context,
    _environment,
    _mean,
    _train_candidate,
    select_family_shortlist,
    source_manifest,
)


_HEX = frozenset("0123456789abcdef")


def _exact(value: object, keys: set[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != keys:
        raise ValueError(f"{label} schema changed")
    return value


def _sha(value: object, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or set(value) - _HEX:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _finite(value: object, label: str, *, nonnegative: bool = True) -> float:
    if type(value) is not float or not math.isfinite(value) or (nonnegative and value < 0):
        raise ValueError(f"{label} must be a finite{' nonnegative' if nonnegative else ''} float")
    return value


def _training_loss_float32(reconstruction: float, forecast: float) -> float:
    """Reproduce the scalar torch.float32 arithmetic used by the optimizer."""

    values = torch.tensor((reconstruction, forecast), dtype=torch.float32)
    return float((values[0] + values[1]) / 2.0)


def _validate_cycle_rows(
    rows: object, cycle_ids: tuple[str, ...], label: str,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    if not isinstance(rows, list) or len(rows) != len(cycle_ids):
        raise ValueError(f"{label} validation cycle roster changed")
    checked = []
    keys = {
        "cycle_id", "reconstruction_rmse", "forecast_rmse", "primary",
        "zero_mailbox_reconstruction_rmse", "zero_mailbox_forecast_rmse",
        "zero_mailbox_primary",
    }
    for expected_id, raw in zip(cycle_ids, rows, strict=True):
        row = _exact(raw, keys, f"{label} validation cycle")
        if row["cycle_id"] != expected_id:
            raise ValueError(f"{label} validation cycle order changed")
        reconstruction = _finite(row["reconstruction_rmse"], "reconstruction RMSE")
        forecast = _finite(row["forecast_rmse"], "forecast RMSE")
        zero_reconstruction = _finite(
            row["zero_mailbox_reconstruction_rmse"], "zero-mailbox reconstruction RMSE"
        )
        zero_forecast = _finite(
            row["zero_mailbox_forecast_rmse"], "zero-mailbox forecast RMSE"
        )
        if (
            row["primary"] != (reconstruction + forecast) / 2.0
            or row["zero_mailbox_primary"] != (zero_reconstruction + zero_forecast) / 2.0
        ):
            raise ValueError(f"{label} per-cycle primary metric was not re-derived")
        checked.append(dict(row))
    aggregate = {
        "reconstruction_rmse": _mean([row["reconstruction_rmse"] for row in checked]),
        "forecast_rmse": _mean([row["forecast_rmse"] for row in checked]),
        "primary": _mean([row["primary"] for row in checked]),
        "zero_mailbox_reconstruction_rmse": _mean([
            row["zero_mailbox_reconstruction_rmse"] for row in checked
        ]),
        "zero_mailbox_forecast_rmse": _mean([
            row["zero_mailbox_forecast_rmse"] for row in checked
        ]),
        "zero_mailbox_primary": _mean([row["zero_mailbox_primary"] for row in checked]),
    }
    aggregate["message_relative_gain"] = (
        aggregate["zero_mailbox_primary"] - aggregate["primary"]
    ) / max(aggregate["zero_mailbox_primary"], 1e-12)
    return checked, aggregate


def _validate_run(
    raw: object,
    candidate: str,
    seed: int,
    context: Any,
    resource: Mapping[str, int],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    row = _exact(raw, {
        "candidate_id", "family", "tier", "seed", "exact_shared_parameter_count",
        "dataset_specific_parameter_count", "role_action_parameter_count_frozen",
        "role_action_initial_sha256", "role_action_final_sha256",
        "optimized_parameter_count", "projected_int8_weight_bytes",
        "full_mailbox_affine_macs_per_node_step", "initial_state_sha256",
        "final_state_sha256", "training_schedule_sha256", "training_mask_sha256",
        "validation_mask_sha256", "training_history", "validation_cycles", "validation",
    }, "N0 UCI proxy run")
    spec = n0_candidate_specs()[candidate]
    count_fields = (
        "exact_shared_parameter_count", "dataset_specific_parameter_count",
        "role_action_parameter_count_frozen", "optimized_parameter_count",
        "projected_int8_weight_bytes", "full_mailbox_affine_macs_per_node_step",
    )
    if any(type(row[name]) is not int or row[name] < 0 for name in count_fields):
        raise ValueError("N0 UCI proxy count fields must be exact nonnegative integers")
    if (
        row["candidate_id"] != candidate
        or row["family"] != spec.family
        or row["tier"] != spec.tier
        or type(row["seed"]) is not int
        or row["seed"] != seed
        or row["exact_shared_parameter_count"] != resource["exact_shared_parameter_count"]
        or row["projected_int8_weight_bytes"] != resource["projected_int8_weight_bytes"]
        or row["full_mailbox_affine_macs_per_node_step"]
        != resource["full_mailbox_affine_macs_per_node_step"]
        or row["dataset_specific_parameter_count"] != 4 * spec.hidden_dim + 2
        or row["role_action_parameter_count_frozen"] != 11 * spec.hidden_dim + 11
        or row["optimized_parameter_count"]
        != spec.exact_shared_parameter_count + 4 * spec.hidden_dim + 2 - (11 * spec.hidden_dim + 11)
    ):
        raise ValueError("N0 UCI proxy model/resource identity changed")
    for name in (
        "initial_state_sha256", "final_state_sha256", "training_schedule_sha256",
        "training_mask_sha256", "validation_mask_sha256", "role_action_initial_sha256",
        "role_action_final_sha256",
    ):
        _sha(row[name], name)
    if (
        row["training_schedule_sha256"] != context.schedule_sha256
        or row["training_mask_sha256"] != context.train_mask_sha256
        or row["validation_mask_sha256"] != context.validation_mask_sha256
        or row["role_action_initial_sha256"] != row["role_action_final_sha256"]
    ):
        raise ValueError("N0 UCI proxy schedule/mask/frozen-head evidence changed")
    history = row["training_history"]
    updates = config["training"]["updates"]
    if not isinstance(history, list) or len(history) != updates:
        raise ValueError("N0 UCI proxy training history length changed")
    for update, item in enumerate(history, start=1):
        record = _exact(item, {
            "update", "reconstruction_mse", "forecast_mse", "loss", "preclip_gradient_norm",
        }, "N0 UCI proxy training row")
        if type(record["update"]) is not int or record["update"] != update:
            raise ValueError("N0 UCI proxy update order changed")
        reconstruction = _finite(record["reconstruction_mse"], "training reconstruction MSE")
        forecast = _finite(record["forecast_mse"], "training forecast MSE")
        _finite(record["preclip_gradient_norm"], "preclip gradient norm")
        if _finite(record["loss"], "training loss") != _training_loss_float32(
            reconstruction, forecast
        ):
            raise ValueError("N0 UCI proxy training loss was not re-derived")
    _, expected_validation = _validate_cycle_rows(
        row["validation_cycles"], context.validation_cycle_ids, candidate
    )
    validation = _exact(row["validation"], set(expected_validation), "proxy validation aggregate")
    if dict(validation) != expected_validation:
        raise ValueError("N0 UCI proxy validation aggregate was not re-derived")
    return json.loads(json.dumps(row))


def validate_result(result: Mapping[str, Any]) -> dict[str, Any]:
    record = _exact(result, {
        "schema", "screen_id", "classification", "config_raw_sha256",
        "config_semantic_sha256", "resource_screen_sha256", "resource_static_projection_sha256",
        "data_evidence", "environment",
        "source_closure", "source_closure_sha256", "protocol", "rows",
        "provisional_family_shortlist", "test_metrics_computed", "claims_denied", "result_sha256",
    }, "N0 UCI proxy result")
    config = load_config()
    resource_sha, resource_projection_sha, resources = load_resource_rows(config)
    data = load_uci_proxy_cycles(config)
    if (
        record["schema"] != "autorole.n0-uci-proxy-quality-screen.result"
        or record["screen_id"] != config["screen_id"]
        or record["classification"] != config["classification"]
        or record["config_raw_sha256"] != EXPECTED_CONFIG_RAW_SHA256
        or record["config_semantic_sha256"] != EXPECTED_CONFIG_SEMANTIC_SHA256
        or record["resource_screen_sha256"] != resource_sha
        or record["resource_static_projection_sha256"] != resource_projection_sha
        or canonical_bytes(record["data_evidence"]) != canonical_bytes(dict(data.evidence))
        or record["test_metrics_computed"] is not False
        or canonical_bytes(record["claims_denied"]) != canonical_bytes(config["claims_denied"])
        or canonical_bytes(record["protocol"]) != canonical_bytes({
            "training": config["training"], "evaluation": config["evaluation"],
            "model_boundary": config["model_boundary"],
        })
    ):
        raise ValueError("N0 UCI proxy result contract binding changed")
    if canonical_bytes(record["environment"]) != canonical_bytes(_environment()):
        raise ValueError("N0 UCI proxy environment differs from current validation host")
    source = record["source_closure"]
    if (
        not isinstance(source, list)
        or record["source_closure_sha256"] != sha256(canonical_bytes(source)).hexdigest()
        or canonical_bytes(source) != canonical_bytes(source_manifest())
    ):
        raise ValueError("N0 UCI proxy source closure changed")
    rows = record["rows"]
    expected_order = [
        (candidate, seed)
        for candidate in config["candidate_ids"] for seed in config["training"]["seeds"]
    ]
    if not isinstance(rows, list) or len(rows) != len(expected_order):
        raise ValueError("N0 UCI proxy result run roster changed")
    contexts = {seed: _context(data, config, seed) for seed in config["training"]["seeds"]}
    checked_rows = [
        _validate_run(raw, candidate, seed, contexts[seed], resources[candidate], config)
        for raw, (candidate, seed) in zip(rows, expected_order, strict=True)
    ]
    expected_shortlist = select_family_shortlist(
        checked_rows, config["evaluation"]["relative_tolerance"]
    )
    if canonical_bytes(record["provisional_family_shortlist"]) != canonical_bytes(expected_shortlist):
        raise ValueError("N0 UCI proxy provisional shortlist was not re-derived")
    unsigned = {key: value for key, value in record.items() if key != "result_sha256"}
    if record["result_sha256"] != sha256(canonical_bytes(unsigned)).hexdigest():
        raise ValueError("N0 UCI proxy result SHA-256 changed")
    previous_threads = torch.get_num_threads()
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        torch.set_num_threads(config["training"]["cpu_threads"])
        torch.use_deterministic_algorithms(True)
        replay = [
            _train_candidate(candidate, seed, contexts[seed], config, resources[candidate])
            for candidate, seed in expected_order
        ]
    finally:
        torch.use_deterministic_algorithms(previous_deterministic)
        torch.set_num_threads(previous_threads)
    if canonical_bytes(replay) != canonical_bytes(checked_rows):
        raise ValueError("N0 UCI proxy deterministic training replay differs from result")
    if canonical_bytes(source_manifest()) != canonical_bytes(source):
        raise ValueError("N0 UCI proxy source closure changed during deterministic replay")
    return json.loads(json.dumps(record))


__all__ = ["validate_result"]
