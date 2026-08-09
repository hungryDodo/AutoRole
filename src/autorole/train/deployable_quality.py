"""File-bound validation-quality evidence for deployable Pareto selection."""

from __future__ import annotations

import json
import math
import statistics
from typing import Iterable, Mapping

import torch

from autorole.train.checkpoints import config_fingerprint
from autorole.train.deployable_contracts import (
    quality_deployment_contract,
    validate_quality_contracts,
)
from autorole.train.evaluation import EVALUATION_PROTOCOL
from autorole.utils.provenance import verify_file_evidence


_DIRECT_PROVENANCE_FIELDS = (
    "stage",
    "task",
    "data_fingerprint",
    "split_id",
    "chain_id",
    "config_fingerprint",
)
_SELECTION_POLICIES = {
    "all_split_steps",
    "centered_contiguous_causal_window",
    "class_balanced_contiguous_causal_window",
}
_RECURRENT_STATE_PROTOCOL = "causal_order_reset_on_index_gap_or_sequence_reset"


def _require_sha256(value: object, field: str) -> str:
    text = str(value)
    if len(text) != 64 or any(
        character not in "0123456789abcdef" for character in text.lower()
    ):
        raise ValueError(f"quality {field} must be a SHA-256")
    return text.lower()


def quality_axis_evidence(
    runs: Iterable[Mapping[str, object]],
) -> list[dict[str, object]] | None:
    """Retain the exact evaluation/manifest/checkpoint evidence behind QAT quality."""

    runs = list(runs)
    provenances = [run.get("training_provenance") for run in runs]
    if not any(provenance is not None for provenance in provenances):
        return None
    if not all(isinstance(provenance, Mapping) for provenance in provenances):
        raise ValueError("quality runs cannot mix file-bound and unbound provenance")
    return [
        {
            "seed": int(run["seed"]),
            "qat_val_auprc": float(run["qat_val_auprc"]),
            "training_provenance": dict(provenance),
        }
        for run, provenance in zip(runs, provenances, strict=True)
    ]


def validate_quality_axis(
    row: Mapping[str, object],
    *,
    require_file_evidence: bool,
) -> dict[str, object]:
    """Reload validation files and re-derive the quality value used for dominance."""

    records = row.get("quality_axis_evidence")
    if records is None:
        if require_file_evidence:
            raise ValueError("deployable Pareto requires file-bound quality evidence")
        return {
            "mean_qat_val_auprc": float(row["mean_qat_val_auprc"]),
            "comparison_contract": None,
            "checkpoint_sha256s": [],
        }
    if not isinstance(records, list) or not records:
        raise ValueError("quality axis evidence must be a non-empty list")

    values: list[float] = []
    seeds: list[int] = []
    source_config_sha256s = row.get("quality_source_config_sha256s")
    if (
        not isinstance(source_config_sha256s, list)
        or len(source_config_sha256s) != len(records)
    ):
        raise ValueError("quality source-config evidence is incomplete")
    row_contract = row.get("quality_deployment_contract")
    if not isinstance(row_contract, Mapping):
        raise ValueError("quality deployment contract is missing")
    comparison_contract: dict[str, object] | None = None
    checkpoint_sha256s: list[str] = []
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("quality axis evidence records must be objects")
        provenance = record.get("training_provenance")
        if (
            not isinstance(provenance, Mapping)
            or provenance.get("schema") != "autorole.quality-run-provenance-v1"
        ):
            raise ValueError("quality axis evidence has invalid training provenance")
        checkpoint_path = verify_file_evidence(provenance.get("checkpoint"))
        evaluation_path = verify_file_evidence(provenance.get("evaluation"))
        manifest_path = verify_file_evidence(provenance.get("run_manifest"))
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(evaluation, Mapping) or not isinstance(manifest, Mapping):
            raise ValueError("quality evidence files must contain JSON objects")
        if (
            manifest.get("checkpoint_sha256")
            != provenance["checkpoint"].get("sha256")
            or manifest.get("evaluation_sha256")
            != provenance["evaluation"].get("sha256")
            or manifest.get("evaluation_checkpoint_sha256")
            != provenance["checkpoint"].get("sha256")
            or any(
                manifest.get(name) != provenance.get(name)
                for name in _DIRECT_PROVENANCE_FIELDS
            )
        ):
            raise ValueError("quality evidence manifest disagrees with provenance")
        if (
            provenance.get("stage") != "qat"
            or not isinstance(provenance.get("task"), str)
            or not provenance["task"]
        ):
            raise ValueError("quality evidence must describe a QAT task")
        for field in (
            "data_fingerprint",
            "split_id",
            "chain_id",
            "config_fingerprint",
        ):
            _require_sha256(provenance.get(field), field)
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        if not isinstance(checkpoint, Mapping):
            raise ValueError("quality checkpoint must contain a mapping")
        if any(
            checkpoint.get(name) != provenance.get(name)
            for name in _DIRECT_PROVENANCE_FIELDS
        ):
            raise ValueError("quality checkpoint disagrees with provenance")
        cfg = checkpoint.get("cfg")
        if (
            not isinstance(cfg, dict)
            or config_fingerprint(cfg) != provenance.get("config_fingerprint")
        ):
            raise ValueError("quality checkpoint config fingerprint is inconsistent")
        derived_contract = quality_deployment_contract(cfg)
        index = len(values)
        if derived_contract["source_config_sha256"] != source_config_sha256s[index]:
            raise ValueError("quality source config SHA disagrees with its checkpoint")
        validate_quality_contracts((row_contract, derived_contract))
        model = cfg.get("model", {})
        derived_shape = {
            name: int(model.get(name, -1))
            for name in (
                "hidden_dim",
                "sensor_embed_dim",
                "msg_embed_dim",
                "message_dim",
                "state_depth",
            )
        }
        if derived_shape != row.get("shape"):
            raise ValueError("quality checkpoint shape disagrees with its Pareto row")
        try:
            seed = int(record["seed"])
            value = float(evaluation["val"]["auprc"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("quality evaluation is missing validation AUPRC") from error
        if (
            manifest.get("seed") != seed
            or checkpoint.get("seed", cfg.get("seed")) != seed
            or float(record["qat_val_auprc"]) != value
        ):
            raise ValueError("quality axis record disagrees with its evaluation")
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("quality validation AUPRC must be finite and within [0, 1]")
        val = evaluation["val"]
        current_comparison = {
            "task": provenance.get("task"),
            "data_fingerprint": provenance.get("data_fingerprint"),
            "split_id": provenance.get("split_id"),
            "evaluation_protocol": val.get("evaluation_protocol"),
            "selection_policy": val.get("selection_policy"),
            "recurrent_state_protocol": val.get("recurrent_state_protocol"),
            "steps": val.get("steps"),
        }
        if (
            current_comparison["evaluation_protocol"]
            != EVALUATION_PROTOCOL
            or manifest.get("evaluation_protocol") != EVALUATION_PROTOCOL
            or current_comparison["selection_policy"] not in _SELECTION_POLICIES
            or current_comparison["recurrent_state_protocol"]
            != _RECURRENT_STATE_PROTOCOL
            or not isinstance(current_comparison["steps"], int)
            or isinstance(current_comparison["steps"], bool)
            or current_comparison["steps"] <= 0
        ):
            raise ValueError("quality evaluation comparison contract is incomplete")
        if comparison_contract is None:
            comparison_contract = current_comparison
        elif current_comparison != comparison_contract:
            raise ValueError("quality runs use incomparable validation contracts")
        seeds.append(seed)
        values.append(value)
        checkpoint_sha256s.append(provenance["checkpoint"]["sha256"])

    if len(set(seeds)) != len(seeds):
        raise ValueError("quality evidence contains duplicate seeds")
    if row.get("run_count") != len(records) or row.get("seeds") != seeds:
        raise ValueError("quality evidence run identity disagrees with its summary")
    mean = statistics.fmean(values)
    if float(row["mean_qat_val_auprc"]) != mean:
        raise ValueError("Pareto quality scalar disagrees with validation evidence")
    return {
        "mean_qat_val_auprc": mean,
        "comparison_contract": comparison_contract,
        "checkpoint_sha256s": checkpoint_sha256s,
    }


__all__ = ["quality_axis_evidence", "validate_quality_axis"]
