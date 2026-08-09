"""File-bound validation-quality evidence for deployable Pareto selection."""

from __future__ import annotations

import json
import statistics
from typing import Iterable, Mapping

from autorole.utils.provenance import verify_file_evidence


_DIRECT_PROVENANCE_FIELDS = (
    "stage",
    "task",
    "data_fingerprint",
    "split_id",
    "chain_id",
    "config_fingerprint",
)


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
) -> float:
    """Reload validation files and re-derive the quality value used for dominance."""

    records = row.get("quality_axis_evidence")
    if records is None:
        if require_file_evidence:
            raise ValueError("deployable Pareto requires file-bound quality evidence")
        return float(row["mean_qat_val_auprc"])
    if not isinstance(records, list) or not records:
        raise ValueError("quality axis evidence must be a non-empty list")

    values: list[float] = []
    seeds: list[int] = []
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
        try:
            seed = int(record["seed"])
            value = float(evaluation["val"]["auprc"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("quality evaluation is missing validation AUPRC") from error
        if manifest.get("seed") != seed or float(record["qat_val_auprc"]) != value:
            raise ValueError("quality axis record disagrees with its evaluation")
        if checkpoint_path.stat().st_size <= 0:
            raise ValueError("quality checkpoint evidence is empty")
        seeds.append(seed)
        values.append(value)

    if row.get("run_count") != len(records) or row.get("seeds") != seeds:
        raise ValueError("quality evidence run identity disagrees with its summary")
    mean = statistics.fmean(values)
    if float(row["mean_qat_val_auprc"]) != mean:
        raise ValueError("Pareto quality scalar disagrees with validation evidence")
    return mean


__all__ = ["quality_axis_evidence", "validate_quality_axis"]
