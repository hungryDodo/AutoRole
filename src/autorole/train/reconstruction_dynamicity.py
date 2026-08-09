"""Rate-matched controls for continuous reconstruction gate dynamicity."""

from __future__ import annotations

import hashlib
import json
from typing import Callable, Dict

import numpy as np
import torch

from autorole.data.types import SensorGraphData
from autorole.train.reconstruction_ctde import (
    ReconstructionCTDEConfig,
    _cost_model,
    _environment,
)
from autorole.train.reconstruction_policy import ReconstructionRolePolicy
from autorole.train.replay_evaluation import environment_actions, observations_to_tensors


CONTROL_NAMES = ("full_dynamic", "train_rate_constant", "node_permuted")


def apply_dynamicity_control(
    name: str,
    gates: torch.Tensor,
    *,
    constants: np.ndarray | None,
) -> torch.Tensor:
    """Apply one predeclared control without changing model content or hidden state."""

    if name == "full_dynamic":
        return gates
    if name == "node_permuted":
        if gates.shape[-2] < 2:
            raise ValueError("node-permuted control requires at least two nodes")
        return torch.roll(gates, shifts=1, dims=-2)
    if name == "train_rate_constant":
        if constants is None:
            raise ValueError("train-rate constant control requires calibrated constants")
        values = torch.as_tensor(constants, dtype=gates.dtype, device=gates.device)
        if values.shape != (gates.shape[-1],):
            raise ValueError("train-rate constants must match the gate dimension")
        if not torch.isfinite(values).all() or torch.any(values < 0) or torch.any(values > 1):
            raise ValueError("train-rate constants must be finite and in [0, 1]")
        return values.reshape(*([1] * (gates.ndim - 1)), -1).expand_as(gates)
    raise ValueError(f"unknown dynamicity control: {name}")


def _metrics(
    predictions: list[float],
    targets: list[float],
    active: list[np.ndarray],
    requested: list[np.ndarray],
    energy: list[float],
    payload: list[int],
    hops: list[int],
) -> dict:
    residual = np.asarray(predictions, dtype=np.float64) - np.asarray(targets, dtype=np.float64)
    if not residual.size or not np.isfinite(residual).all():
        raise RuntimeError("dynamicity evaluation produced invalid targets")
    return {
        "samples": int(residual.size),
        "rmse": float(np.sqrt(np.mean(np.square(residual)))),
        "mae": float(np.mean(np.abs(residual))),
        "normalized_realized_energy": float(np.mean(energy)),
        "realized_action_rates": np.stack(active).mean(axis=0).tolist(),
        "requested_gate_means": np.stack(requested).mean(axis=0).tolist(),
        "mean_payload_elements": float(np.mean(payload)),
        "mean_attempted_hops": float(np.mean(hops)),
    }


@torch.no_grad()
def evaluate_dynamicity_control(
    policy: ReconstructionRolePolicy,
    data: SensorGraphData,
    cfg: Dict,
    algorithm: ReconstructionCTDEConfig,
    *,
    split: str,
    seed: int,
    episodes: int,
    control: str,
    device: torch.device,
    constants: np.ndarray | None = None,
    expected_mailbox_slots: int | None = None,
) -> dict:
    """Evaluate one deterministic control on paired train or validation windows."""

    if split not in {"train", "val"}:
        raise ValueError("dynamicity evaluation may use only train or val")
    if episodes <= 0:
        raise ValueError("dynamicity evaluation episodes must be positive")
    if control not in CONTROL_NAMES:
        raise ValueError(f"unsupported dynamicity control: {control}")
    cost_model = _cost_model(cfg, algorithm)
    aggregate = ([], [], [], [], [], [], [])
    episode_metrics: list[dict] = []
    schedule: list[dict] = []
    for episode in range(episodes):
        # Hidden state and environment state are episode-local, so the cell's conditional
        # head schedule/cache must also start from the same boundary on every paired episode.
        policy.reset()
        env = _environment(
            data,
            cfg,
            algorithm,
            split=split,
            episode_steps=algorithm.horizon,
            cost_model=cost_model,
        )
        episode_seed = int(seed) + episode
        observations, reset_info = env.reset(seed=episode_seed)
        first = reset_info[env.possible_agents[0]]
        mailbox_slots = int(first["mailbox_slots"])
        if expected_mailbox_slots is not None and mailbox_slots != expected_mailbox_slots:
            raise ValueError("runtime mailbox slots differ from the dynamicity contract")
        schedule.append(
            {
                "seed": episode_seed,
                "source_start": int(first["source_start"]),
                "source_stop": int(first["source_stop"]),
                "mask_seed": int(first["mask_seed"]),
                "mailbox_slots": mailbox_slots,
            }
        )
        hidden = torch.zeros(
            1, len(env.possible_agents), int(cfg["model"]["hidden_dim"]), device=device
        )
        rows = ([], [], [], [], [], [], [])
        while observations:
            batch = observations_to_tensors([observations], env.possible_agents, cfg, device)
            output = policy.step(
                batch.sensor,
                batch.sensor_mask,
                hidden,
                batch.mailbox_message,
                batch.mailbox_metadata,
            )
            hidden = output.hidden
            gates = apply_dynamicity_control(control, output.gate_mean, constants=constants)
            actions = environment_actions(output, env.possible_agents, gates)
            observations, _, _, truncations, infos = env.step(actions)
            for agent in env.possible_agents:
                info = infos[agent]
                if info["task_score_active"]:
                    rows[0].append(float(info["task_output"]))
                    rows[1].append(float(info["target"]))
                rows[2].append(np.asarray(info["role_active"], dtype=np.float32))
                rows[3].append(np.asarray(info["role_gates"], dtype=np.float32))
                rows[4].append(cost_model.utilization(info))
                rows[5].append(int(info["payload_elements"]))
                rows[6].append(int(info["attempted_hops"]))
            if all(truncations.values()):
                break
        metric = _metrics(*rows)
        metric["episode"] = episode
        episode_metrics.append(metric)
        for combined, values in zip(aggregate, rows):
            combined.extend(values)
    report = _metrics(*aggregate)
    report.update(
        {
            "split": split,
            "held_out_test_consulted": False,
            "control": control,
            "graph_max_neighbors": int(cfg["graph"]["max_neighbors"]),
            "hardware_mailbox_slots": int(
                cfg.get("hardware", {}).get(
                    "max_mailbox_neighbors", cfg["graph"]["max_neighbors"]
                )
            ),
            "constants": None if constants is None else np.asarray(constants).tolist(),
            "episode_metrics": episode_metrics,
            "source_windows": schedule,
            "schedule_sha256": hashlib.sha256(
                json.dumps(schedule, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
        }
    )
    return report


def _pareto(full: dict, warm: dict, tolerance: float) -> bool:
    weak = (
        full["rmse"] <= warm["rmse"] + tolerance
        and full["normalized_realized_energy"]
        <= warm["normalized_realized_energy"] + tolerance
    )
    strict = (
        full["rmse"] < warm["rmse"] - tolerance
        or full["normalized_realized_energy"]
        < warm["normalized_realized_energy"] - tolerance
    )
    return bool(weak and strict)


def deployment_pareto_preflight(reports: dict, *, strict_tolerance: float) -> dict:
    if set(reports) != {"warm_initial", "full_dynamic"}:
        raise ValueError("deployment Pareto preflight requires warm and full-dynamic reports")
    schedules = {row.get("schedule_sha256") for row in reports.values()}
    if len(schedules) != 1 or None in schedules:
        raise ValueError("deployment Pareto schedules differ")
    if any(
        row.get("split") != "val" or row.get("held_out_test_consulted") is not False
        for row in reports.values()
    ):
        raise ValueError("deployment Pareto preflight escaped validation-only evaluation")
    passed = _pareto(reports["full_dynamic"], reports["warm_initial"], strict_tolerance)
    return {
        "passed": passed,
        "disposition": "run_rate_matched_controls" if passed else "stop_selected_actor_not_deployment_pareto",
    }


def decide_dynamicity(
    reports: dict,
    *,
    energy_relative_tolerance: float,
    rmse_relative_improvement_min: float,
    paired_wins_min: int,
    required_paired_episodes: int,
    strict_tolerance: float,
) -> dict:
    required = {"warm_initial", "full_dynamic", "train_rate_constant", "node_permuted"}
    if set(reports) != required:
        raise ValueError("dynamicity decision requires all four reports")
    if any(row.get("split") != "val" or row.get("held_out_test_consulted") is not False for row in reports.values()):
        raise ValueError("dynamicity decision escaped validation-only evaluation")
    if len({row.get("schedule_sha256") for row in reports.values()}) != 1:
        raise ValueError("dynamicity decision schedules differ")
    if required_paired_episodes <= 0 or paired_wins_min > required_paired_episodes:
        raise ValueError("invalid paired-episode acceptance contract")
    if any(len(row.get("episode_metrics", [])) != required_paired_episodes for row in reports.values()):
        raise ValueError("dynamicity reports differ from the required paired-episode count")
    preflight = deployment_pareto_preflight(
        {name: reports[name] for name in ("warm_initial", "full_dynamic")},
        strict_tolerance=strict_tolerance,
    )
    full = reports["full_dynamic"]
    controls = ("train_rate_constant", "node_permuted")
    energy_relative_delta = {
        name: abs(reports[name]["normalized_realized_energy"] - full["normalized_realized_energy"])
        / max(abs(full["normalized_realized_energy"]), 1e-12)
        for name in controls
    }
    paired_wins = {
        name: sum(
            left["rmse"] < right["rmse"] - strict_tolerance
            for left, right in zip(full["episode_metrics"], reports[name]["episode_metrics"])
        )
        for name in controls
    }
    rmse_relative_gain = {
        name: (reports[name]["rmse"] - full["rmse"])
        / max(abs(reports[name]["rmse"]), 1e-12)
        for name in controls
    }
    resource_match = all(value <= energy_relative_tolerance for value in energy_relative_delta.values())
    rmse_pass = all(value >= rmse_relative_improvement_min for value in rmse_relative_gain.values())
    wins_pass = all(value >= paired_wins_min for value in paired_wins.values())
    if not preflight["passed"]:
        disposition = preflight["disposition"]
    elif not resource_match:
        disposition = "invalid_resource_match"
    elif not rmse_pass or not wins_pass:
        constant_match = (
            rmse_relative_gain["train_rate_constant"] < rmse_relative_improvement_min
            or paired_wins["train_rate_constant"] < paired_wins_min
        )
        permutation_match = (
            rmse_relative_gain["node_permuted"] < rmse_relative_improvement_min
            or paired_wins["node_permuted"] < paired_wins_min
        )
        disposition = (
            "reject_dynamicity_static_duty_calibration"
            if constant_match
            else "reject_node_state_role_allocation"
            if permutation_match
            else "reject_dynamic_role_mechanism"
        )
    else:
        disposition = "admit_dynamic_role_mechanism_for_seed_expansion"
    return {
        "passed": bool(preflight["passed"] and resource_match and rmse_pass and wins_pass),
        "disposition": disposition,
        "deployment_pareto_pass": bool(preflight["passed"]),
        "resource_match_pass": bool(resource_match),
        "rmse_improvement_pass": bool(rmse_pass),
        "paired_wins_pass": bool(wins_pass),
        "energy_relative_delta": energy_relative_delta,
        "rmse_relative_gain": rmse_relative_gain,
        "paired_wins": paired_wins,
    }


__all__ = [
    "CONTROL_NAMES",
    "apply_dynamicity_control",
    "decide_dynamicity",
    "deployment_pareto_preflight",
    "evaluate_dynamicity_control",
]
