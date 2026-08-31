"""One bounded train-only public A-optimal acquisition screen."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from autorole.experiment.persistent_signed_a_optimal_contract import (
    COMPLETE_CONTROL_ORDER,
    PublicAOptimalKernelContract,
    require_loaded_a_optimal_contract,
)
from autorole.experiment.persistent_signed_a_optimal_evaluation import (
    AOptimalArmResult,
    AOptimalTraceBundle,
    evaluate_a_optimal_trace,
    issue_control_rows,
)
from autorole.experiment.persistent_signed_a_optimal_execution import (
    execute_a_optimal_trace,
)
from autorole.experiment.persistent_signed_a_optimal_gate import (
    evaluate_a_optimal_gate,
)
from autorole.experiment.persistent_signed_kernel_filter_contract import (
    CONTROL_ORDER,
)
from autorole.experiment.persistent_signed_kernel_filter_evaluation import (
    KernelTraceBundle,
    evaluate_kernel_trace_bundle,
    select_static_reporters,
)
from autorole.experiment.persistent_signed_kernel_filter_decoder import (
    build_kernel_geometry,
)
from autorole.experiment.persistent_signed_kernel_filter_runtime import (
    build_public_kernel_world,
)
from autorole.experiment.persistent_signed_a_optimal_schedule import (
    build_a_optimal_schedule,
)
from autorole.experiment.persistent_signed_kernel_filter_execution import (
    execute_kernel_trace,
)


ROOT = Path(__file__).resolve().parents[3]


def verify_periodic_lineage(contract: PublicAOptimalKernelContract) -> None:
    require_loaded_a_optimal_contract(contract)
    source = ROOT / contract.source_result_path
    try:
        resolved = source.resolve(strict=True)
        resolved.relative_to(ROOT.resolve())
    except (OSError, ValueError) as error:
        raise ValueError("periodic lineage must remain inside the repository") from error
    if source.is_symlink() or not resolved.is_file():
        raise ValueError("periodic lineage must be one regular no-follow file")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(source, flags)
    try:
        payload = b""
        while True:
            chunk = os.read(descriptor, 1 << 20)
            if not chunk:
                break
            payload += chunk
    finally:
        os.close(descriptor)
    if hashlib.sha256(payload).hexdigest() != contract.source_result_sha256:
        raise ValueError("periodic lineage SHA-256 differs from the frozen contract")
    try:
        document = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON token {token}")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("periodic lineage is not strict UTF-8 JSON") from error
    if not isinstance(document, dict):
        raise ValueError("periodic lineage must be a JSON object")
    result = document.get("result")
    gate = result.get("gate") if isinstance(result, dict) else None
    if not isinstance(gate, dict) or gate.get("decision") != (
        "STOP_NO_PERIODIC_KERNEL_PARETO_HEADROOM"
    ):
        raise ValueError("periodic lineage terminal decision differs")


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _fit_static(
    contract: PublicAOptimalKernelContract,
) -> tuple[tuple[KernelTraceBundle, ...], tuple[int, ...], tuple[int, ...]]:
    bundles = []
    for reporters in contract.direct_screen.static_candidate_reporters:
        for case in contract.fit_cases:
            trace = execute_kernel_trace(
                contract,
                case,
                mode="fit_grid_static_reporters_same_cut",
                static_reporters=reporters,
            )
            bundles.append(
                evaluate_kernel_trace_bundle(
                    contract,
                    trace,
                    expected_trace_arm="fit_grid_static_reporters_same_cut",
                    candidates=contract.candidates,
                )
            )
    values = tuple(bundles)
    sample_rows = tuple(bundle.control for bundle in values)
    sample_selected = select_static_reporters(contract, sample_rows)
    expected = tuple(
        (reporters, case.case_id)
        for reporters in contract.direct_screen.static_candidate_reporters
        for case in contract.fit_cases
    )
    if tuple(
        (bundle.control.static_reporters, bundle.case_id) for bundle in values
    ) != expected or any(len(bundle.candidates) != 1 for bundle in values):
        raise ValueError("static kernel fit differs from the exact five-by-two roster")
    for case in contract.fit_cases:
        paired = tuple(bundle for bundle in values if bundle.case_id == case.case_id)
        if len(
            {
                (
                    bundle.candidates[0].environment_sha256,
                    bundle.candidates[0].episode_spec_sha256,
                    bundle.candidates[0].tree_sha256,
                )
                for bundle in paired
            }
        ) != 1:
            raise ValueError("static kernel fit rows are not environment-paired")
    kernel_means = []
    for reporters in contract.direct_screen.static_candidate_reporters:
        chosen = tuple(
            bundle.candidates[0]
            for bundle in values
            if bundle.control.static_reporters == reporters
        )
        kernel_means.append(
            sum(row.task.squared_error_sum for row in chosen)
            / sum(row.task.denominator for row in chosen)
        )
    kernel_selected = contract.direct_screen.static_candidate_reporters[
        min(
            range(len(kernel_means)),
            key=lambda index: (kernel_means[index], index),
        )
    ]
    return values, sample_selected, kernel_selected


def _complete_controls(
    contract: PublicAOptimalKernelContract,
    selected_static_sample: tuple[int, ...],
    selected_static_kernel: tuple[int, ...],
) -> tuple[AOptimalArmResult, ...]:
    by_key: dict[tuple[str, str], AOptimalArmResult] = {}
    for trace_arm in CONTROL_ORDER:
        for case in contract.screen_cases:
            if trace_arm == "fit_grid_static_reporters_same_cut":
                selections = (
                    (selected_static_sample, 0),
                    (selected_static_kernel, 1),
                )
                cached: dict[tuple[int, ...], tuple[AOptimalArmResult, ...]] = {}
                for reporters, row_index in selections:
                    if reporters not in cached:
                        trace = execute_kernel_trace(
                            contract,
                            case,
                            mode=trace_arm,
                            static_reporters=reporters,
                        )
                        bundle = evaluate_kernel_trace_bundle(
                            contract,
                            trace,
                            expected_trace_arm=trace_arm,
                            candidates=contract.candidates,
                        )
                        cached[reporters] = issue_control_rows(contract, bundle)
                    row = cached[reporters][row_index]
                    key = (row.arm, row.case_id)
                    if key in by_key:
                        raise RuntimeError("duplicate complete-control row")
                    by_key[key] = row
                continue
            trace = execute_kernel_trace(
                contract,
                case,
                mode=trace_arm,  # type: ignore[arg-type]
                static_reporters=None,
            )
            bundle = evaluate_kernel_trace_bundle(
                contract,
                trace,
                expected_trace_arm=trace_arm,
                candidates=contract.candidates,
            )
            for row in issue_control_rows(contract, bundle):
                key = (row.arm, row.case_id)
                if key in by_key:
                    raise RuntimeError("duplicate complete-control row")
                by_key[key] = row
    return tuple(
        by_key[(arm, case.case_id)]
        for arm in COMPLETE_CONTROL_ORDER
        for case in contract.screen_cases
    )


def _candidate_bundles(
    contract: PublicAOptimalKernelContract,
) -> tuple[tuple[AOptimalTraceBundle, ...], tuple[dict[str, object], ...]]:
    bundles = []
    schedules = []
    for case in contract.screen_cases:
        trace = execute_a_optimal_trace(contract, case)
        bundles.append(evaluate_a_optimal_trace(contract, trace))
        schedules.append(
            {"case_id": case.case_id, **trace.schedule.manifest()}
        )
    return tuple(bundles), tuple(schedules)


def run_a_optimal_screen(
    contract: PublicAOptimalKernelContract,
) -> dict[str, object]:
    """Execute only the frozen two-fit and six train-only screen cases."""

    require_loaded_a_optimal_contract(contract)
    contract.require_screen_authority()
    verify_periodic_lineage(contract)
    if contract.admission_cases or contract.execution.admission_actual_authorized:
        raise RuntimeError("A-optimal screen refuses any downstream roster")
    static_bundles, selected_static_sample, selected_static_kernel = _fit_static(
        contract
    )
    controls = _complete_controls(
        contract, selected_static_sample, selected_static_kernel
    )
    bundles, schedules = _candidate_bundles(contract)
    gate = evaluate_a_optimal_gate(
        contract,
        bundles,
        controls,
        selected_static_sample_hold_reporters=selected_static_sample,
        selected_static_kernel_reporters=selected_static_kernel,
    )
    result = {
        "schema": "autorole.persistent-signed-public-a-optimal-kernel-result.v1",
        "scope": "train_only_two_fit_plus_six_screen_cases",
        "contract": contract.manifest(),
        "fit": {
            "case_ids": [row.case_id for row in contract.fit_cases],
            "predeclared_static_reporter_sets": [
                list(row) for row in contract.direct_screen.static_candidate_reporters
            ],
            "selected_static_sample_hold_reporters": list(selected_static_sample),
            "selected_static_kernel_reporters": list(selected_static_kernel),
            "static_fit_bundles": [
                {
                    "reporters": list(bundle.control.static_reporters or ()),
                    "case_id": bundle.case_id,
                    "sample_hold": bundle.control.to_dict(),
                    "kernel": bundle.candidates[0].to_dict(),
                }
                for bundle in static_bundles
            ],
        },
        "screen": {
            "case_ids": [row.case_id for row in contract.screen_cases],
            "complete_control_order": list(COMPLETE_CONTROL_ORDER),
            "controls": [row.to_dict() for row in controls],
            "public_schedules": list(schedules),
            "candidate_bundles": [
                {
                    "sample_hold": bundle.sample_hold.to_dict(),
                    "candidate": bundle.candidate.to_dict(),
                }
                for bundle in bundles
            ],
        },
        "gate": gate.to_dict(),
        "paid_dynamic_assignment_used": False,
        "learner_used": False,
        "fresh_evaluation_used": False,
        "q7_used": False,
        "hardware_used": False,
    }
    json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return result


def dry_run_a_optimal_readiness(
    contract: PublicAOptimalKernelContract,
) -> dict[str, object]:
    """Build only public topology/kernel/schedule rows for all frozen cases."""

    require_loaded_a_optimal_contract(contract)
    rows = []
    for roster, cases in (("fit", contract.fit_cases), ("screen", contract.screen_cases)):
        for case in cases:
            world, graph, tree, actual = build_public_kernel_world(contract, case)
            expected = "fit" if roster == "fit" else "tune"
            if actual != expected:
                raise RuntimeError("public A-optimal roster differs")
            geometry = build_kernel_geometry(contract, contract.candidates[0], world)
            schedule = build_a_optimal_schedule(geometry, contract.schedule_spec)
            rows.append(
                {
                    "roster": roster,
                    "case_id": case.case_id,
                    "coordinate_sha256": world.coordinate_sha256,
                    "graph_sha256": graph.graph_sha256,
                    "tree_sha256": tree.tree_sha256,
                    "maximum_tree_depth": tree.maximum_observed_depth,
                    "kernel_decoder_sha256": geometry.decoder_sha256,
                    "schedule_sha256": schedule.schedule_sha256,
                    "reporter_sets": [list(row) for row in schedule.reporter_sets],
                    "task_fault_link_resource_transport_materialized": False,
                }
            )
    result = {
        "schema": "autorole.persistent-signed-public-a-optimal-readiness.v1",
        "scientific_run": False,
        "writes_output": False,
        "contract": contract.manifest(),
        "cases": rows,
        "paid_dynamic_assignment": False,
        "learner": False,
        "fresh_evaluation": False,
        "q7": False,
        "hardware": False,
    }
    json.dumps(result, sort_keys=True, allow_nan=False)
    return result


__all__ = [
    "dry_run_a_optimal_readiness",
    "run_a_optimal_screen",
    "verify_periodic_lineage",
]
