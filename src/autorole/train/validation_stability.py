"""Paired validation stability summaries with schedule-matched local baselines."""

from __future__ import annotations

import hashlib
import json
from statistics import fmean, pstdev
from typing import Mapping, Sequence

import numpy as np

from autorole.data.types import SensorGraphData
from autorole.metrics import binary_metrics
from autorole.train.replay_evaluation import REPLAY_EVALUATION_PROTOCOL


def _manifest_hash(manifest: Mapping) -> str:
    canonical = {
        key: manifest[key]
        for key in (
            "split",
            "sampling_policy",
            "selection_seed",
            "topology_kind",
            "topology_seed",
            "topology_spec",
            "fault_model",
            "episodes",
        )
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _summary(values: Sequence[float]) -> dict[str, float]:
    numbers = [float(value) for value in values]
    return {"mean": fmean(numbers), "std": pstdev(numbers)}


def _signal_channel(data: SensorGraphData) -> int:
    injection = data.metadata.get("event_injection")
    if not isinstance(injection, dict) or "channel" not in injection:
        raise ValueError("validation stability requires event-channel provenance")
    channel = int(injection["channel"])
    if channel < 0:
        channel += int(data.x.shape[-1])
    if channel < 0 or channel >= data.x.shape[-1]:
        raise ValueError("event-channel provenance is out of range")
    return channel


def summarize_validation_stability(
    data: SensorGraphData,
    reports: Sequence[tuple[str, Mapping]],
    *,
    processed_fingerprint: str,
) -> dict:
    """Validate paired schedules and compare policies with a local-current score."""

    if data.split is None or "event" not in data.labels:
        raise ValueError("validation stability requires splits and event labels")
    if not reports:
        raise ValueError("at least one validation report is required")
    allowed = set(int(value) for value in data.split.val)
    channel = _signal_channel(data)
    rows = []
    schedules: dict[int, dict] = {}
    for path, report in reports:
        evaluation = report.get("evaluation", {})
        manifest = report.get("schedule_manifest", {})
        if report.get("split") != "val":
            raise ValueError("stability summaries accept validation reports only")
        if report.get("processed_fingerprint") != processed_fingerprint:
            raise ValueError("validation report uses different processed data")
        if (
            report.get("replay_evaluation_protocol") != REPLAY_EVALUATION_PROTOCOL
            or evaluation.get("replay_evaluation_protocol")
            != REPLAY_EVALUATION_PROTOCOL
        ):
            raise ValueError("validation report uses a stale evaluation protocol")
        if manifest.get("split") != "val" or manifest.get("sha256") != _manifest_hash(manifest):
            raise ValueError("validation schedule manifest hash is invalid")
        episodes = manifest.get("episodes")
        if not isinstance(episodes, list) or not episodes:
            raise ValueError("validation schedule has no episodes")
        indices = np.asarray(
            [index for episode in episodes for index in episode.get("source_indices", ())],
            dtype=np.int64,
        )
        if not indices.size or any(int(index) not in allowed for index in indices):
            raise ValueError("validation schedule contains non-validation indices")
        evaluation_seed = int(report["evaluation_seed"])
        local_auprc = float(
            binary_metrics(
                data.x[indices, :, channel], data.labels["event"][indices]
            )["auprc"]
        )
        schedule = schedules.setdefault(
            evaluation_seed,
            {
                "evaluation_seed": evaluation_seed,
                "schedule_sha256": manifest["sha256"],
                "local_absolute_auprc": local_auprc,
                "report_count": 0,
            },
        )
        if (
            schedule["schedule_sha256"] != manifest["sha256"]
            or schedule["local_absolute_auprc"] != local_auprc
        ):
            raise ValueError("paired policies resolved different validation schedules")
        schedule["report_count"] += 1
        system_auprc = float(evaluation["system_auprc"])
        rows.append(
            {
                "path": str(path),
                "policy_method": str(report["policy_method"]),
                "policy_seed": int(report["policy_seed"]),
                "evaluation_seed": evaluation_seed,
                "schedule_sha256": manifest["sha256"],
                "system_auprc": system_auprc,
                "selective_auprc": float(evaluation["selective_auprc"]),
                "coverage_adjusted_auprc": float(
                    evaluation["coverage_adjusted_auprc"]
                ),
                "task_active_rate": float(evaluation["task_active_rate"]),
                "realized_energy_uj": float(evaluation["mean_realized_energy_uj"]),
                "attempted_hops": float(evaluation["mean_attempted_hops"]),
                "local_absolute_auprc": local_auprc,
                "system_minus_local_auprc": system_auprc - local_auprc,
            }
        )
    grouped: dict[tuple[str, int], list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["policy_method"], row["policy_seed"]), []).append(row)
    aggregates = []
    for (method, seed), selected in sorted(grouped.items()):
        aggregates.append(
            {
                "policy_method": method,
                "policy_seed": seed,
                "evaluation_blocks": len(selected),
                **{
                    key: _summary([row[key] for row in selected])
                    for key in (
                        "system_auprc",
                        "selective_auprc",
                        "coverage_adjusted_auprc",
                        "task_active_rate",
                        "realized_energy_uj",
                        "attempted_hops",
                        "system_minus_local_auprc",
                    )
                },
            }
        )
    schedule_rows = sorted(schedules.values(), key=lambda row: row["evaluation_seed"])
    return {
        "schema": "autorole.validation-stability.v1",
        "processed_fingerprint": processed_fingerprint,
        "split": "val",
        "held_out_test_consulted": False,
        "replay_evaluation_protocol": REPLAY_EVALUATION_PROTOCOL,
        "event_channel": channel,
        "event_channel_name": str(data.channel_names[channel]),
        "local_absolute_auprc": _summary(
            [row["local_absolute_auprc"] for row in schedule_rows]
        ),
        "paired_schedules": schedule_rows,
        "policy_aggregates": aggregates,
        "reports": rows,
    }


__all__ = ["summarize_validation_stability"]
