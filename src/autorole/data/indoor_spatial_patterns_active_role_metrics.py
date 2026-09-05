"""Work and task summaries for Indoor active-role traces."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from autorole.data.indoor_spatial_patterns_active_roles import (
        ActiveRoleSpec,
        ActiveRoleTrace,
    )


def summarize_active_role(
    trace: "ActiveRoleTrace",
    spec: "ActiveRoleSpec",
    squared: np.ndarray,
    block_sse: np.ndarray,
    *,
    reported_sse: float,
    reported_n: int,
    unreported_sse: float,
    unreported_n: int,
) -> dict[str, object]:
    steady = trace.actions[1:]
    active = trace.active[1:]
    steps = len(steady)
    epochs = int(np.any(trace.sync_mask, axis=1).sum())
    reports = int(steady.sum())
    sync_payload = epochs * (spec.role_bitmap_bytes + spec.active_count)
    bitmap_payload = epochs * spec.role_bitmap_bytes
    local_voi = trace.report_policy.startswith("local_voi")
    timer = "timer" in trace.report_policy
    return {
        "role_policy": trace.role_policy,
        "report_policy": trace.report_policy,
        "trace_sha256": trace.trace_sha256,
        "steps": steps,
        "node_count": spec.node_count,
        "full_sse": float(squared.sum()),
        "full_n": int(squared.size),
        "full_mse": float(squared.mean()),
        "reported_sse": reported_sse,
        "reported_n": reported_n,
        "unreported_sse": unreported_sse,
        "unreported_n": unreported_n,
        "unreported_mse": unreported_sse / unreported_n,
        "steady_reports": reports,
        "report_rate_all_nodes": reports / steady.size,
        "active_sensing_node_bins": int(active.sum()),
        "padded_factorial_sensing_node_bins": int(active.sum()),
        "minimum_required_sensing_node_bins": int(active.sum()) if local_voi else reports,
        "active_fraction": float(active.mean()),
        "report_payload_bytes": reports * spec.report_payload_bytes,
        "report_frame_bytes": reports
        * (spec.report_payload_bytes + spec.frame_overhead_bytes),
        "role_epochs": epochs,
        "role_replacements": trace.role_replacements,
        "role_replacements_per_epoch": trace.role_replacements / max(epochs - 1, 1),
        "role_bitmap_payload_bytes": bitmap_payload,
        "role_bitmap_frame_bytes": bitmap_payload + epochs * spec.frame_overhead_bytes,
        "q7_state_sync_payload_bytes": epochs * spec.active_count,
        "candidate_role_sync_payload_bytes": sync_payload,
        "candidate_role_sync_frame_bytes": sync_payload + epochs * spec.frame_overhead_bytes,
        "minimum_required_role_sync_frame_bytes": (
            sync_payload + epochs * spec.frame_overhead_bytes
            if local_voi
            else bitmap_payload + epochs * spec.frame_overhead_bytes
        ),
        "q7_saturations": trace.q7_saturations,
        "q7_sync_values": int(trace.sync_mask.sum()),
        "q7_saturation_rate": trace.q7_saturations / max(int(trace.sync_mask.sum()), 1),
        "ideal_priority_contention_node_slots": int(active.sum())
        if trace.report_policy == "local_voi"
        else 0,
        "priority_evaluations": int(active.sum()) if local_voi else 0,
        "priority_timer_elapsed_minislots": trace.priority_timer_elapsed_minislots,
        "priority_timer_listening_node_minislots": (
            trace.priority_timer_listening_node_minislots
        ),
        "priority_bucket_ties": trace.priority_bucket_ties,
        "priority_saturations": trace.priority_saturations,
        "priority_grant_frames": reports if timer else 0,
        "priority_grant_frame_bytes": reports * (1 + spec.frame_overhead_bytes)
        if timer
        else 0,
        "priority_grant_receptions": trace.priority_grant_receptions,
        "priority_grant_rx_frame_bytes": trace.priority_grant_receptions
        * (1 + spec.frame_overhead_bytes),
        "causal_schedule_frame_bytes": steps
        * (spec.role_bitmap_bytes + spec.frame_overhead_bytes)
        if trace.report_policy == "covariance_greedy"
        else 0,
        "causal_schedule_rx_frame_bytes": steps
        * spec.active_count
        * (spec.role_bitmap_bytes + spec.frame_overhead_bytes)
        if trace.report_policy == "covariance_greedy"
        else 0,
        "scheduled_report_node_slots": reports,
        "node_report_rate_min": float(steady.sum(axis=0).min() / len(steady)),
        "node_report_rate_max": float(steady.sum(axis=0).max() / len(steady)),
        "node_active_rate_min": float(active.sum(axis=0).min() / len(active)),
        "node_active_rate_max": float(active.sum(axis=0).max() / len(active)),
        "blocks": [
            {"sse": float(row[0]), "n": int(row[1])}
            for row in block_sse
            if row[1] > 0
        ],
        "claim_boundary": (
            "reliable_collision_free_priority_contention_task_ceiling; "
            "no_radio_latency_energy_or_deployment_claim"
        ),
    }


__all__ = ["summarize_active_role"]
