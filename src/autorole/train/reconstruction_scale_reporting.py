"""Strict comparison of fixed-Q7 and task-scaled-Q7 reconstruction endpoints."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isclose
from statistics import fmean

from autorole.models.quant import validate_task_output_scale_log2
from autorole.train.reconstruction_reporting import (
    summarize_reconstruction_ablation,
    summarize_reconstruction_quantization,
)


def _reports_by_seed(
    reports: Sequence[tuple[str, str, Mapping]],
) -> dict[int, Mapping]:
    return {int(report["checkpoint_seed"]): report for _, _, report in reports}


def _without_task_scale(contract: Mapping) -> dict:
    output = dict(contract)
    output.pop("task_output_scale_log2", None)
    return output


def _task_scale_log2(contract: Mapping) -> int:
    """Treat omitted pre-v3 fields as the defined Q7 scale-zero default."""

    return validate_task_output_scale_log2(
        contract.get("task_output_scale_log2", 0)
    )


def _without_evaluation_task_scale(contract: Mapping) -> dict:
    output = dict(contract)
    for name in (
        "quantization_contract",
        "task_output_scale_log2",
        "task_output_storage_scale",
    ):
        output.pop(name, None)
    return output


def _validate_report_task_scale(
    report: Mapping, *, expected_log2: int, expected_contract: str
) -> None:
    evaluation = report.get("evaluation")
    if not isinstance(evaluation, Mapping):
        raise ValueError("task-scale report lacks evaluation scale evidence")
    scale_log2 = validate_task_output_scale_log2(
        evaluation.get("task_output_scale_log2")
    )
    expected_storage = float(1 << expected_log2) / 128.0
    storage = evaluation.get("task_output_storage_scale")
    if (
        scale_log2 != expected_log2
        or report.get("checkpoint_quantization_contract") != expected_contract
        or evaluation.get("quantization_contract") != expected_contract
        or isinstance(storage, bool)
        or not isinstance(storage, (int, float))
        or not isclose(
            float(storage), expected_storage, rel_tol=0.0, abs_tol=1e-15
        )
    ):
        raise ValueError("task-scale report evaluation/storage contract is inconsistent")


def _sha256_field(report: Mapping, name: str) -> str:
    value = report.get(name)
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value.lower())
    ):
        raise ValueError(f"task-scale report has invalid {name}")
    return value.lower()


def summarize_reconstruction_task_scale(
    grouped_reports: Mapping[str, Sequence[tuple[str, str, Mapping]]],
) -> dict:
    """Validate and aggregate float/PTQ/QAT-v2/task-scale-v3 report groups."""

    expected = {"float", "ptq", "qat", "task_scale"}
    if set(grouped_reports) != expected:
        raise ValueError(
            "task-scale summary requires float, ptq, qat, and task_scale groups"
        )
    for _, _, report in grouped_reports["qat"]:
        _validate_report_task_scale(
            report,
            expected_log2=0,
            expected_contract="continuous_q7_v2",
        )
    for _, _, report in grouped_reports["task_scale"]:
        _validate_report_task_scale(
            report,
            expected_log2=1,
            expected_contract="continuous_q7_task_scale_v3",
        )
    base = summarize_reconstruction_quantization(
        {name: grouped_reports[name] for name in ("float", "ptq", "qat")}
    )
    candidate = summarize_reconstruction_ablation(grouped_reports["task_scale"])
    if candidate["processed_fingerprint"] != base["processed_fingerprint"] or (
        _without_evaluation_task_scale(candidate["evaluation_contract"])
        != _without_evaluation_task_scale(base["evaluation_contract"])
    ):
        raise ValueError("task-scale candidate uses a different evaluation artifact")
    baseline_reports = _reports_by_seed(grouped_reports["qat"])
    candidate_reports = _reports_by_seed(grouped_reports["task_scale"])
    if set(baseline_reports) != set(candidate_reports):
        raise ValueError("task-scale candidate uses different training seeds")

    paired = []
    for seed in sorted(baseline_reports):
        baseline = baseline_reports[seed]
        scaled = candidate_reports[seed]
        baseline_contract = baseline.get("optimization_contract")
        scaled_contract = scaled.get("optimization_contract")
        initialization = scaled.get("task_output_scale_initialization")
        baseline_parent = baseline.get("initialization_parent")
        scaled_parent = scaled.get("initialization_parent")
        comparison_hash = _sha256_field(
            baseline, "task_scale_comparison_deployment_sha256"
        )
        if comparison_hash != _sha256_field(
            scaled, "task_scale_comparison_deployment_sha256"
        ):
            raise ValueError("task-scale branches change deployed semantics beyond scale")
        baseline_deployment_hash = _sha256_field(
            baseline, "checkpoint_deployment_config_sha256"
        )
        scaled_deployment_hash = _sha256_field(
            scaled, "checkpoint_deployment_config_sha256"
        )
        if baseline_deployment_hash == scaled_deployment_hash:
            raise ValueError("task-scale deployment identity did not change")
        if (
            baseline.get("checkpoint_stage") != "multitask_qat"
            or scaled.get("checkpoint_stage") != "multitask_qat"
            or baseline.get("checkpoint_quantization_mode") != "qat_q7"
            or scaled.get("checkpoint_quantization_mode") != "qat_q7"
            or not isinstance(baseline_contract, Mapping)
            or not isinstance(scaled_contract, Mapping)
            or _task_scale_log2(baseline_contract) != 0
            or _task_scale_log2(scaled_contract) != 1
            or _without_task_scale(baseline_contract)
            != _without_task_scale(scaled_contract)
        ):
            raise ValueError("task-scale branches use incompatible contracts")
        if (
            not isinstance(initialization, Mapping)
            or initialization.get("schema")
            != "autorole.task-output-scale-initialization.v1"
            or initialization.get("source_scale_log2") != 0
            or initialization.get("target_scale_log2") != 1
            or initialization.get("task_head_divisor") != 2.0
            or initialization.get("preserves_prequantization_semantic_output")
            is not True
        ):
            raise ValueError("task-scale candidate lacks valid initialization evidence")
        if not all(
            isinstance(value, Mapping) for value in (baseline_parent, scaled_parent)
        ) or baseline_parent.get("checkpoint_sha256") != scaled_parent.get(
            "checkpoint_sha256"
        ):
            raise ValueError("task-scale branches do not share the same float parent")
        if baseline.get("task_weights") != scaled.get("task_weights"):
            raise ValueError("task-scale branches use different task weights")
        baseline_rmse = float(
            baseline["evaluation"]["full_messages"]["metrics"]["rmse"]
        )
        scaled_rmse = float(
            scaled["evaluation"]["full_messages"]["metrics"]["rmse"]
        )
        paired.append(
            {
                "seed": seed,
                "parent_checkpoint_sha256": str(
                    baseline_parent["checkpoint_sha256"]
                ),
                "baseline_checkpoint_sha256": str(baseline["checkpoint_sha256"]),
                "task_scale_checkpoint_sha256": str(scaled["checkpoint_sha256"]),
                "task_scale_comparison_deployment_sha256": comparison_hash,
                "baseline_deployment_config_sha256": baseline_deployment_hash,
                "task_scale_deployment_config_sha256": scaled_deployment_hash,
                "baseline_full_messages_rmse": baseline_rmse,
                "task_scale_full_messages_rmse": scaled_rmse,
                "relative_rmse_reduction": (
                    (baseline_rmse - scaled_rmse) / baseline_rmse
                    if baseline_rmse > 0.0
                    else 0.0
                ),
                "task_scale_improves": scaled_rmse < baseline_rmse,
            }
        )

    means = {
        name: base["groups"][name]["full_messages_rmse"]["mean"]
        for name in ("float", "ptq", "qat")
    }
    means["task_scale"] = candidate["aggregate"]["full_messages_rmse"]["mean"]
    ptq_gap = means["ptq"] - means["float"]
    qat_gap = means["qat"] - means["float"]
    task_scale_gap = means["task_scale"] - means["float"]
    wins = sum(row["task_scale_improves"] for row in paired)
    mean_reduction = fmean(row["relative_rmse_reduction"] for row in paired)
    retained = wins == len(paired) and mean_reduction > 0.0
    baseline_optimization_contract = dict(base["optimization_contract"])
    baseline_optimization_contract.setdefault("task_output_scale_log2", 0)
    return {
        "schema": "autorole.reconstruction-task-scale-summary.v1",
        "processed_fingerprint": base["processed_fingerprint"],
        "evaluation_contract": base["evaluation_contract"],
        "task_scale_evaluation_contract": candidate["evaluation_contract"],
        "baseline_optimization_contract": baseline_optimization_contract,
        "task_scale_optimization_contract": grouped_reports["task_scale"][0][2][
            "optimization_contract"
        ],
        "groups": {**base["groups"], "task_scale": candidate["aggregate"]},
        "paired_runs": paired,
        "task_scale": {
            "run_count": len(paired),
            "improved_runs": wins,
            "mean_relative_rmse_reduction_from_qat": mean_reduction,
            "mean_rmse_gap_from_float": task_scale_gap,
            "mean_relative_rmse_gap_from_float": (
                task_scale_gap / means["float"] if means["float"] > 0.0 else None
            ),
            "ptq_loss_recovered": (
                (means["ptq"] - means["task_scale"]) / ptq_gap
                if ptq_gap > 0.0
                else None
            ),
            "remaining_qat_gap_recovered": (
                (means["qat"] - means["task_scale"]) / qat_gap
                if qat_gap > 0.0
                else None
            ),
        },
        "decision": {
            "replicated_improvement": retained,
            "action": (
                "retain_task_scale_v3_for_export_validation"
                if retained
                else "reject_task_scale_v3"
            ),
            "not_lossless": task_scale_gap > 0.0,
            "not_board_or_global_optimum_evidence": True,
        },
    }


__all__ = ["summarize_reconstruction_task_scale"]
