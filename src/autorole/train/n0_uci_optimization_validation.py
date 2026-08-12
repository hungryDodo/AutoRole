"""Deterministic replay validation for the N0 optimization follow-up."""

from __future__ import annotations

from hashlib import sha256
import json
from typing import Any, Mapping

import torch

from autorole.train.n0_uci_optimization_authority import (
    EXPECTED_AUTHORIZATION_BASIS_SHA256,
    EXPECTED_AUTHORIZED_RAW_SHA256,
    EXPECTED_AUTHORIZED_SEMANTIC_SHA256,
    load_authorized_config,
)
from autorole.train.n0_uci_proxy_contract import load_config as load_parent_config
from autorole.train.n0_uci_proxy_data import load_uci_proxy_cycles
from autorole.train.n0_uci_proxy_runner import source_manifest as parent_source_manifest
from autorole.train.n0_uci_optimization_followup import (
    EXPECTED_CONFIG_RAW_SHA256,
    EXPECTED_CONFIG_SEMANTIC_SHA256,
    EXPECTED_PARENT_FILE_SHA256,
    EXPECTED_PARENT_RESULT_SHA256,
    _CANDIDATES,
    _SEEDS,
    _context,
    _environment,
    _parent_prefixes,
    _train_candidate,
    canonical_bytes,
    classify_family,
    load_config,
    load_parent_result,
    load_resource_binding,
    source_manifest,
)


_RESULT_KEYS = {
    "schema", "experiment_id", "classification", "config_raw_sha256",
    "config_semantic_sha256", "authorized_config_raw_sha256",
    "authorized_config_semantic_sha256", "authorization_basis_sha256",
    "parent_result_file_sha256",
    "parent_result_sha256",
    "resource_screen_file_sha256", "resource_static_projection_sha256",
    "data_evidence", "environment", "source_closure", "source_closure_sha256",
    "protocol", "rows", "family_analyses", "cross_family_winner_selected",
    "test_metrics_computed", "claims_denied", "result_sha256",
}


def _exact(value: object, keys: set[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != keys:
        raise ValueError(f"{label} schema changed")
    return value


def _parent_rows(parent: Mapping[str, Any]) -> dict[tuple[str, int], Mapping[str, Any]]:
    expected = {(candidate, seed) for candidate in _CANDIDATES for seed in (31, 47)}
    selected: dict[tuple[str, int], Mapping[str, Any]] = {}
    for raw in parent["rows"]:
        key = (raw.get("candidate_id"), raw.get("seed"))
        if key in expected:
            if key in selected:
                raise ValueError("parent extension row is duplicated")
            selected[key] = raw
    if set(selected) != expected:
        raise ValueError("parent extension row roster changed")
    return selected


def _require_parent_extension(
    replay: list[dict[str, Any]], parent: Mapping[str, Any], contexts: Mapping[int, Any],
) -> None:
    """Prove each 512-update run exactly extends its reviewed 128-update parent."""
    prefixes = _parent_prefixes(parent)
    parent_rows = _parent_rows(parent)
    replay_rows = {(row["candidate_id"], row["seed"]): row for row in replay}
    for seed in (31, 47):
        context = contexts[seed]
        if (
            context.prefix_schedule_sha,
            context.train_mask_sha,
            context.validation_mask_sha,
        ) != prefixes[seed]:
            raise ValueError("follow-up schedule/masks do not extend parent")
        for candidate in _CANDIDATES:
            row = replay_rows[(candidate, seed)]
            parent_row = parent_rows[(candidate, seed)]
            checkpoint = row["checkpoints"][0]
            if (
                canonical_bytes(row["training_history"][:128])
                != canonical_bytes(parent_row["training_history"])
                or checkpoint["update"] != 128
                or checkpoint["state_sha256"] != parent_row["final_state_sha256"]
                or canonical_bytes(checkpoint["validation_cycles"])
                != canonical_bytes(parent_row["validation_cycles"])
                or canonical_bytes(checkpoint["validation"])
                != canonical_bytes(parent_row["validation"])
                or row["initial_state_sha256"] != parent_row["initial_state_sha256"]
                or row["role_action_initial_sha256"]
                != parent_row["role_action_initial_sha256"]
            ):
                raise ValueError("follow-up 128-update prefix differs from reviewed parent")


def _require_data_and_protocol(
    record: Mapping[str, Any], config: Mapping[str, Any], parent: Mapping[str, Any],
    data: Any, resource_sha: str, projection_sha: str, source: list[dict[str, Any]],
) -> None:
    parent_config = load_parent_config()
    data_keys = (
        "dataset_id", "source_manifest_sha256", "split_manifest_sha256",
        "graph_manifest_sha256", "normalization_manifest_sha256",
        "anchor_bundle_sha256", "prepared_data_sha256", "prepared_metadata_sha256",
    )
    inherited = {
        key: value for key, value in config["training"].items()
        if key not in {"seeds", "updates", "extra_updates_or_seeds_after_results"}
    }
    expected_inherited = {
        key: value for key, value in parent["protocol"]["training"].items()
        if key not in {"seeds", "updates", "loss", "loss_arithmetic"}
    }
    expected_protocol = {
        key: config[key]
        for key in ("candidate_ids", "task", "training", "evaluation", "analysis")
    }
    unsigned = {key: value for key, value in record.items() if key != "result_sha256"}
    if (
        any(config["data"][key] != parent_config["data"][key] for key in data_keys)
        or canonical_bytes(inherited) != canonical_bytes(expected_inherited)
        or config["task"]["loss"] != parent["protocol"]["training"]["loss"]
        or config["task"]["loss_arithmetic"]
        != parent["protocol"]["training"]["loss_arithmetic"]
        or canonical_bytes(parent["source_closure"])
        != canonical_bytes(parent_source_manifest())
        or record["schema"]
        != "autorole.n0-uci-optimization-capacity-followup.result"
        or record["experiment_id"] != config["experiment_id"]
        or record["classification"] != config["classification"]
        or record["config_raw_sha256"] != EXPECTED_CONFIG_RAW_SHA256
        or record["config_semantic_sha256"] != EXPECTED_CONFIG_SEMANTIC_SHA256
        or record["authorized_config_raw_sha256"] != EXPECTED_AUTHORIZED_RAW_SHA256
        or record["authorized_config_semantic_sha256"]
        != EXPECTED_AUTHORIZED_SEMANTIC_SHA256
        or record["authorization_basis_sha256"] != EXPECTED_AUTHORIZATION_BASIS_SHA256
        or record["parent_result_file_sha256"] != EXPECTED_PARENT_FILE_SHA256
        or record["parent_result_sha256"] != EXPECTED_PARENT_RESULT_SHA256
        or record["resource_screen_file_sha256"] != resource_sha
        or record["resource_static_projection_sha256"] != projection_sha
        or canonical_bytes(record["data_evidence"])
        != canonical_bytes(dict(data.evidence))
        or canonical_bytes(record["environment"]) != canonical_bytes(_environment())
        or canonical_bytes(record["source_closure"]) != canonical_bytes(source)
        or record["source_closure_sha256"]
        != sha256(canonical_bytes(source)).hexdigest()
        or canonical_bytes(record["protocol"]) != canonical_bytes(expected_protocol)
        or record["cross_family_winner_selected"] is not False
        or record["test_metrics_computed"] is not False
        or canonical_bytes(record["claims_denied"])
        != canonical_bytes(config["claims_denied"])
        or record["result_sha256"] != sha256(canonical_bytes(unsigned)).hexdigest()
    ):
        raise ValueError("follow-up result evidence binding changed")


def validate_result(result: Mapping[str, Any]) -> dict[str, Any]:
    """Replay all 18 runs and reject any reported byte-level evidence difference."""
    record = _exact(result, _RESULT_KEYS, "follow-up result")
    config = load_config()
    authorized = load_authorized_config()
    if canonical_bytes({**authorized, "execution": config["execution"]}) != canonical_bytes(config):
        raise ValueError("authorized config scientific semantics differ from design")
    parent = load_parent_result()
    resource_sha, projection_sha, resources = load_resource_binding()
    data = load_uci_proxy_cycles(load_parent_config())
    source = source_manifest()
    _require_data_and_protocol(
        record, config, parent, data, resource_sha, projection_sha, source,
    )
    order = [(candidate, seed) for candidate in _CANDIDATES for seed in _SEEDS]
    if not isinstance(record["rows"], list) or len(record["rows"]) != len(order):
        raise ValueError("follow-up result run roster changed")
    contexts = {seed: _context(data, config, seed) for seed in _SEEDS}
    previous_threads = torch.get_num_threads()
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        torch.set_num_threads(config["training"]["cpu_threads"])
        torch.use_deterministic_algorithms(True)
        replay = [
            _train_candidate(candidate, seed, contexts[seed], config, resources[candidate])
            for candidate, seed in order
        ]
    finally:
        torch.use_deterministic_algorithms(previous_deterministic)
        torch.set_num_threads(previous_threads)
    if canonical_bytes(record["rows"]) != canonical_bytes(replay):
        raise ValueError("follow-up deterministic optimization replay differs from result")
    _require_parent_extension(replay, parent, contexts)
    analyses = [
        classify_family(family, [row for row in replay if row["family"] == family])
        for family in ("gru_mlp", "tcn_gru", "set_message_gru")
    ]
    if canonical_bytes(record["family_analyses"]) != canonical_bytes(analyses):
        raise ValueError("follow-up family analysis differs from replay")
    if canonical_bytes(source_manifest()) != canonical_bytes(source):
        raise ValueError("follow-up source closure changed during deterministic replay")
    return json.loads(json.dumps(record))


__all__ = ["validate_result"]
