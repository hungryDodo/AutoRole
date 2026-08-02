"""Contract validation and compact aggregation for reconstruction ablations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import ceil, isclose, isfinite
from statistics import fmean, pstdev

from autorole.models.quant import validate_task_output_scale_log2


def reconstruction_optimization_contract(checkpoint: Mapping) -> dict:
    """Extract the persisted fields needed for a matched float/PTQ/QAT control."""

    cfg = checkpoint.get("cfg")
    history = checkpoint.get("history")
    source_indices = checkpoint.get("view_source_indices")
    provenance = checkpoint.get("task_provenance")
    weights = checkpoint.get("task_weights")
    if (
        not isinstance(cfg, Mapping)
        or not isinstance(history, list)
        or not history
        or not isinstance(source_indices, list)
        or len(source_indices) <= 1
        or not isinstance(provenance, Mapping)
        or not isinstance(weights, Mapping)
    ):
        raise ValueError("checkpoint lacks a persisted reconstruction training contract")
    learning_rate = float(cfg.get("training", {}).get("learning_rate"))
    if not isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError("checkpoint learning rate is invalid")
    return {
        "schema": "autorole.reconstruction-optimization-contract.v1",
        "epochs": len(history),
        "steps_per_epoch": len(source_indices),
        "learning_rate": learning_rate,
        "task_output_scale_log2": validate_task_output_scale_log2(
            cfg.get("model", {})
            .get("quantization", {})
            .get("task_output_scale_log2", 0)
        ),
        "task_weights": {name: float(weights[name]) for name in sorted(weights)},
        "task_construction": {
            name: provenance.get(name)
            for name in (
                "mask_ratio",
                "mask_mode",
                "block_length",
                "forecast_horizon",
                "mask_channels",
                "topology",
            )
        },
    }


def _summary(values: Sequence[float]) -> dict[str, float]:
    selected = [float(value) for value in values]
    return {
        "mean": fmean(selected),
        "std": pstdev(selected),
        "min": min(selected),
        "max": max(selected),
    }


def summarize_reconstruction_ablation(
    reports: Sequence[tuple[str, str, Mapping]],
) -> dict:
    """Validate paired validation reports and aggregate independent training seeds."""

    if not reports:
        raise ValueError("at least one reconstruction report is required")
    rows = []
    fingerprints = set()
    checkpoint_hashes = set()
    seeds = set()
    contract = None
    for path, report_sha256, report in reports:
        evaluation = report.get("evaluation")
        if not isinstance(evaluation, Mapping):
            raise ValueError("reconstruction report is missing evaluation")
        if (
            report.get("split") != "val"
            or report.get("held_out_test_consulted") is not False
            or evaluation.get("schema")
            != "autorole.masked-reconstruction-evaluation.v1"
            or evaluation.get("held_out_test_consulted") is not False
        ):
            raise ValueError("reconstruction report is not validation-only")
        if (
            report.get("deployable_reconstruction_head") is not True
            or evaluation.get("reconstruction_decoder") != "model.task_head"
        ):
            raise ValueError("reconstruction report does not use the deployable task head")
        fingerprint = str(report.get("processed_fingerprint"))
        checkpoint_sha = str(report.get("checkpoint_sha256"))
        seed = int(report.get("checkpoint_seed"))
        if (
            len(report_sha256) != 64
            or len(fingerprint) != 64
            or len(checkpoint_sha) != 64
        ):
            raise ValueError("reconstruction report has invalid artifact hashes")
        if checkpoint_sha in checkpoint_hashes or seed in seeds:
            raise ValueError("reconstruction report seeds/checkpoints must be unique")
        fingerprints.add(fingerprint)
        checkpoint_hashes.add(checkpoint_sha)
        seeds.add(seed)
        current_contract = {
            key: evaluation.get(key)
            for key in (
                "split",
                "steps",
                "seed",
                "mask_ratio",
                "mask_mode",
                "block_length",
                "mask_channels",
                "topology_provenance",
                "topology_sha256",
                "quantization_contract",
                "task_output_scale_log2",
                "task_output_storage_scale",
            )
        }
        if contract is None:
            contract = current_contract
        elif current_contract != contract:
            raise ValueError("reconstruction reports use different evaluation contracts")
        full_rmse = float(evaluation["full_messages"]["metrics"]["rmse"])
        local_rmse = float(evaluation["local_only"]["metrics"]["rmse"])
        reduction = float(evaluation["message_vs_local_rmse_reduction"])
        if (
            not all(isfinite(value) for value in (full_rmse, local_rmse, reduction))
            or min(full_rmse, local_rmse) < 0.0
            or reduction > 1.0
        ):
            raise ValueError("reconstruction report metrics are invalid")
        derived_reduction = (
            (local_rmse - full_rmse) / local_rmse if local_rmse > 0.0 else 0.0
        )
        if not isclose(reduction, derived_reduction, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError("reconstruction report reduction disagrees with its RMSE")
        rows.append(
            {
                "path": path,
                "report_sha256": report_sha256,
                "checkpoint": str(report.get("checkpoint")),
                "checkpoint_sha256": checkpoint_sha,
                "seed": seed,
                "full_messages_rmse": full_rmse,
                "local_only_rmse": local_rmse,
                "message_vs_local_rmse_reduction": reduction,
                "message_path_improves": full_rmse < local_rmse,
            }
        )
    if len(fingerprints) != 1:
        raise ValueError("reconstruction reports use different processed artifacts")
    improved = sum(row["message_path_improves"] for row in rows)
    required = ceil(2 * len(rows) / 3)
    reductions = [row["message_vs_local_rmse_reduction"] for row in rows]
    replicated = improved >= required and fmean(reductions) > 0.0
    return {
        "schema": "autorole.reconstruction-ablation-summary.v1",
        "processed_fingerprint": fingerprints.pop(),
        "evaluation_contract": contract,
        "runs": sorted(rows, key=lambda row: row["seed"]),
        "aggregate": {
            "run_count": len(rows),
            "improved_runs": improved,
            "required_improved_runs": required,
            "full_messages_rmse": _summary(
                [row["full_messages_rmse"] for row in rows]
            ),
            "local_only_rmse": _summary(
                [row["local_only_rmse"] for row in rows]
            ),
            "message_vs_local_rmse_reduction": _summary(reductions),
        },
        "decision": {
            "replicated_message_value": replicated,
            "criterion": "positive_mean_and_at_least_two_thirds_of_seeds_improve",
            "action": (
                "allow_quantization_and_ctde_reconnect"
                if replicated
                else "stop_and_redesign_deployable_reconstruction"
            ),
            "not_topology_fidelity_or_global_optimum_evidence": True,
        },
    }


def summarize_reconstruction_quantization(
    grouped_reports: Mapping[str, Sequence[tuple[str, str, Mapping]]],
) -> dict:
    """Validate paired float/PTQ/QAT reports and quantify recovered RMSE loss."""

    expected = {"float", "ptq", "qat"}
    if set(grouped_reports) != expected:
        raise ValueError("quantization summary requires float, ptq, and qat groups")
    summaries = {
        name: summarize_reconstruction_ablation(grouped_reports[name])
        for name in sorted(expected)
    }
    if len({value["processed_fingerprint"] for value in summaries.values()}) != 1:
        raise ValueError("quantization groups use different processed artifacts")
    if len(
        {
            repr(value["evaluation_contract"])
            for value in summaries.values()
        }
    ) != 1:
        raise ValueError("quantization groups use different evaluation contracts")
    reports_by_group = {
        name: {int(report["checkpoint_seed"]): report for _, _, report in reports}
        for name, reports in grouped_reports.items()
    }
    seed_sets = {tuple(sorted(rows)) for rows in reports_by_group.values()}
    if len(seed_sets) != 1:
        raise ValueError("quantization groups use different training seeds")
    seeds = next(iter(seed_sets))
    paired_rows = []
    matched_optimization_contract = None
    for seed in seeds:
        float_report = reports_by_group["float"][seed]
        ptq_report = reports_by_group["ptq"][seed]
        qat_report = reports_by_group["qat"][seed]
        transform = ptq_report.get("quantization_transform")
        float_parent = float_report.get("initialization_parent")
        ptq_parent = ptq_report.get("initialization_parent")
        qat_parent = qat_report.get("initialization_parent")
        optimization_contracts = [
            report.get("optimization_contract")
            for report in (float_report, ptq_report, qat_report)
        ]
        if (
            float_report.get("checkpoint_quantization_mode") != "float"
            or float_report.get("checkpoint_stage")
            != "neighbor_recovery_finetune"
            or ptq_report.get("checkpoint_quantization_mode") != "qat_q7"
            or ptq_report.get("checkpoint_stage") != "multitask_ptq"
            or ptq_report.get("ptq_q7_parent") is not True
            or not isinstance(transform, Mapping)
            or transform.get("weights_updated") is not False
            or transform.get("source_checkpoint_immutable") is not True
            or transform.get("source_stage") != "neighbor_recovery_finetune"
            or transform.get("source_quantization_mode") != "float"
            or transform.get("evaluation_quantization_mode") != "qat_q7"
            or qat_report.get("checkpoint_quantization_mode") != "qat_q7"
            or qat_report.get("checkpoint_stage") != "multitask_qat"
        ):
            raise ValueError("quantization report stages or modes are incompatible")
        if (
            not all(isinstance(value, Mapping) for value in optimization_contracts)
            or any(value != optimization_contracts[0] for value in optimization_contracts[1:])
        ):
            raise ValueError("quantization branches use different optimization budgets")
        current_optimization_contract = dict(optimization_contracts[0])
        if matched_optimization_contract is None:
            matched_optimization_contract = current_optimization_contract
        elif current_optimization_contract != matched_optimization_contract:
            raise ValueError("quantization seeds use different optimization budgets")
        if ptq_report.get("checkpoint_sha256") != float_report.get("checkpoint_sha256"):
            raise ValueError("PTQ report does not reuse the paired float weights")
        if not all(isinstance(parent, Mapping) for parent in (float_parent, ptq_parent, qat_parent)):
            raise ValueError("quantization reports are missing initialization lineage")
        parent_hashes = {
            str(parent.get("checkpoint_sha256"))
            for parent in (float_parent, ptq_parent, qat_parent)
        }
        if len(parent_hashes) != 1 or len(next(iter(parent_hashes))) != 64:
            raise ValueError("quantization branches do not share one float parent")
        task_weights = {
            repr(report.get("task_weights"))
            for report in (float_report, ptq_report, qat_report)
        }
        if len(task_weights) != 1:
            raise ValueError("quantization branches use different task weights")
        rmse = {
            name: float(report["evaluation"]["full_messages"]["metrics"]["rmse"])
            for name, report in (
                ("float", float_report),
                ("ptq", ptq_report),
                ("qat", qat_report),
            )
        }
        paired_rows.append(
            {
                "seed": int(seed),
                "initial_parent_sha256": parent_hashes.pop(),
                "float_checkpoint_sha256": str(float_report["checkpoint_sha256"]),
                "qat_checkpoint_sha256": str(qat_report["checkpoint_sha256"]),
                "full_messages_rmse": rmse,
                "qat_improves_over_ptq": rmse["qat"] < rmse["ptq"],
                "qat_matches_or_beats_float": rmse["qat"] <= rmse["float"],
            }
        )
    means = {
        name: summaries[name]["aggregate"]["full_messages_rmse"]["mean"]
        for name in expected
    }
    ptq_gap = means["ptq"] - means["float"]
    qat_gap = means["qat"] - means["float"]
    recovery = (
        (means["ptq"] - means["qat"]) / ptq_gap if ptq_gap > 0.0 else None
    )
    recovered_runs = sum(row["qat_improves_over_ptq"] for row in paired_rows)
    return {
        "schema": "autorole.reconstruction-quantization-summary.v1",
        "processed_fingerprint": summaries["float"]["processed_fingerprint"],
        "evaluation_contract": summaries["float"]["evaluation_contract"],
        "optimization_contract": matched_optimization_contract,
        "groups": {
            name: summaries[name]["aggregate"] for name in ("float", "ptq", "qat")
        },
        "paired_runs": paired_rows,
        "quantization": {
            "mean_ptq_rmse_gap_from_float": float(ptq_gap),
            "mean_qat_rmse_gap_from_float": float(qat_gap),
            "mean_qat_relative_rmse_gap_from_float": (
                float(qat_gap / means["float"]) if means["float"] > 0.0 else None
            ),
            "mean_ptq_loss_recovered_by_qat": (
                None if recovery is None else float(recovery)
            ),
            "qat_improves_over_ptq_runs": int(recovered_runs),
            "run_count": len(paired_rows),
        },
        "decision": {
            "qat_recovery_replicated": recovered_runs == len(paired_rows),
            "qat_is_lossless_at_mean": qat_gap <= 0.0,
            "action": (
                "allow_integer_export_with_remaining_gap_reported"
                if recovered_runs == len(paired_rows)
                else "stop_and_redesign_qat"
            ),
            "not_board_or_topology_fidelity_evidence": True,
        },
    }


__all__ = [
    "reconstruction_optimization_contract",
    "summarize_reconstruction_ablation",
    "summarize_reconstruction_quantization",
]
