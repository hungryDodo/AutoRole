#!/usr/bin/env python3
"""Compare periodic and event-triggered role holds on paired replay windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.types import load_sensor_graph
from autorole.sim.data_replay import SAMPLING_POLICY
from autorole.sim.replay_faults import SignalHoldoutSpec
from autorole.sim.role_transition import RoleUpdateConfig
from autorole.train.checkpoints import processed_fingerprint, sha256_file, split_fingerprint
from autorole.train.replay_evaluation import (
    REPLAY_EVALUATION_PROTOCOL,
    RealizedResourceCost,
    evaluate_replay_policy,
)
from autorole.train.replay_manifest import build_replay_schedule_manifest
from autorole.train.replay_policy import ReplayRolePolicy
from autorole.train.replay_topology import ReplayTopologySpec
from autorole.train.role_update_sweep import (
    evaluate_role_update_sweep,
    role_update_candidates,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate held continuous roles without retraining the gate policy."
    )
    parser.add_argument("--processed", required=True)
    parser.add_argument("--source-checkpoint", required=True)
    parser.add_argument("--policy-checkpoint", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--selection-seed", type=int)
    parser.add_argument("--topology", choices=["line", "star", "ring", "mesh", "random_connected"])
    parser.add_argument("--topology-seed", type=int)
    parser.add_argument("--periods", type=int, nargs="+", default=[2, 4, 8, 16])
    parser.add_argument("--event-thresholds", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0])
    parser.add_argument("--min-hold", type=int, default=1)
    parser.add_argument("--max-hold", type=int, default=16)
    parser.add_argument("--hysteresis-ratio", type=float, default=0.5)
    parser.add_argument("--update-penalty", type=float, default=0.002)
    parser.add_argument("--switch-penalty", type=float, default=0.001)
    parser.add_argument("--no-source-ablation", action="store_true")
    parser.add_argument("--no-value-ablation", action="store_true")
    parser.add_argument(
        "--locked-policy",
        action="store_true",
        help="evaluate only the saved role-update policy; required for test",
    )
    parser.add_argument(
        "--selection-report",
        help="validation report that selected a locked test policy",
    )
    parser.add_argument(
        "--select-calibration-threshold",
        action="store_true",
        help="select and record an F1 threshold on locked validation only",
    )
    parser.add_argument(
        "--calibration-report",
        help="locked validation report supplying the frozen test threshold",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default="runs/fire_rl/_exploratory/role_update_sweep.json")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _selection_evidence(
    path: str | Path,
    saved: dict,
    data_id: str,
    signal_holdout: SignalHoldoutSpec | None = None,
) -> dict:
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("processed_fingerprint") != data_id:
        raise ValueError("selection report and policy use different processed data")
    if payload.get("replay_evaluation_protocol") != REPLAY_EVALUATION_PROTOCOL:
        raise ValueError("selection report uses a stale replay evaluation protocol")
    if payload.get("checkpoint_sha256") != saved.get("source_checkpoint_sha256"):
        raise ValueError("selection report and policy use different source checkpoints")
    expected_holdout = None if signal_holdout is None else signal_holdout.as_dict()
    if payload.get("signal_holdout") != expected_holdout:
        raise ValueError("selection report and policy use different signal holdouts")
    selection_split = payload.get("training_budget", {}).get("evaluation_split")
    if selection_split != "val":
        raise ValueError("locked test policy must come from a validation selection report")
    matches = [
        run
        for run in payload.get("runs", [])
        if run.get("method") == saved.get("method")
        and int(run.get("seed", -1)) == int(saved.get("seed", -2))
        and float(run.get("resource_coefficient", -1))
        == float(saved.get("resource_coefficient", -2))
    ]
    if len(matches) != 1:
        raise ValueError("locked policy is not unique in the validation selection report")
    return {
        "path": str(source),
        "sha256": sha256_file(source),
        "evaluation_split": selection_split,
        "matched_validation_auprc": matches[0].get("final_evaluation", {}).get(
            "held_auprc" if signal_holdout is not None else "auprc"
        ),
    }


def _calibration_evidence(
    path: str | Path,
    *,
    data_id: str,
    policy_sha256: str,
    selection_sha256: str,
) -> tuple[dict, float]:
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    threshold = payload.get("evaluation", {}).get("validation_selected_threshold")
    if (
        payload.get("locked_policy") is not True
        or payload.get("split") != "val"
        or payload.get("processed_fingerprint") != data_id
        or payload.get("policy_checkpoint_sha256") != policy_sha256
        or payload.get("selection_report", {}).get("sha256") != selection_sha256
        or not isinstance(threshold, (int, float))
    ):
        raise ValueError("calibration report does not match the locked validation policy")
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("calibration report threshold must be in [0, 1]")
    return {
        "path": str(source),
        "sha256": sha256_file(source),
        "validation_selected_threshold": float(threshold),
        "prediction_target_sha256": payload["evaluation"].get(
            "prediction_target_sha256"
        ),
    }, float(threshold)


def _load(args):
    device_name = (
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    device = torch.device(device_name)
    processed = Path(args.processed)
    source_path = Path(args.source_checkpoint)
    policy_path = Path(args.policy_checkpoint)
    data = load_sensor_graph(processed)
    if data.split is None:
        raise ValueError("processed data has no train/val/test split")
    data_id = processed_fingerprint(processed)
    source = torch.load(source_path, map_location=device, weights_only=False)
    saved = torch.load(policy_path, map_location=device, weights_only=False)
    if source.get("stage") != "student":
        raise ValueError("source checkpoint must be a float student checkpoint")
    if source.get("data_fingerprint") != data_id or saved.get("data_fingerprint") != data_id:
        raise ValueError("data and checkpoint fingerprints differ")
    if source.get("split_id") != split_fingerprint(data.split.train):
        raise ValueError("source checkpoint train split differs from processed data")
    if saved.get("source_checkpoint_sha256") != sha256_file(source_path):
        raise ValueError("policy was not trained from the supplied source checkpoint")
    if saved.get("kind") != "exploratory_gate_only_replay_policy":
        raise ValueError("unsupported policy checkpoint kind")
    if saved.get("replay_evaluation_protocol") != REPLAY_EVALUATION_PROTOCOL:
        raise ValueError("policy checkpoint uses a stale replay evaluation protocol")
    algorithm = saved.get("algorithm")
    cfg = source.get("cfg")
    if not isinstance(algorithm, dict) or not isinstance(cfg, dict):
        raise ValueError("checkpoint is missing algorithm or model configuration")
    policy = ReplayRolePolicy(
        cfg,
        role_mode=algorithm["role_mode"],
        latent_dim=int(algorithm["role_latent_dim"]),
        concentration=float(algorithm["beta_concentration"]),
        state_dict=source["model"],
    ).to(device)
    policy.load_state_dict(saved["model"], strict=True)
    return data, source, saved, cfg, algorithm, policy, device, data_id


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    try:
        if args.split == "test" and not args.locked_policy:
            raise ValueError("test split requires --locked-policy; schedule sweeps select on val")
        if args.locked_policy and not args.selection_report:
            raise ValueError("locked policy evaluation requires --selection-report")
        if args.select_calibration_threshold and (
            not args.locked_policy or args.split != "val"
        ):
            raise ValueError("threshold selection requires a locked validation policy")
        if args.split == "test" and not args.calibration_report:
            raise ValueError("locked test evaluation requires --calibration-report")
        if args.calibration_report and args.split != "test":
            raise ValueError("calibration report applies only to locked test evaluation")
        data, source, saved, cfg, algorithm, policy, device, data_id = _load(args)
        episodes = args.episodes or int(algorithm["evaluation_episodes"])
        horizon = args.horizon or int(algorithm["horizon"])
        seed = args.seed if args.seed is not None else int(saved["seed"]) + 500_000
        selection_seed = (
            args.selection_seed
            if args.selection_seed is not None
            else int(algorithm["selection_seed"])
        )
        topology = args.topology or str(algorithm["topology_kind"])
        topology_seed = (
            args.topology_seed
            if args.topology_seed is not None
            else int(algorithm["topology_seed"])
        )
        topology_spec = ReplayTopologySpec(
            mode=str(algorithm.get("topology_regime", "static")),
            static_family=topology,
            topology_seed=topology_seed,
            train_families=tuple(
                algorithm.get("topology_train_families", ("ring", "random_connected"))
            ),
            held_out_families=tuple(
                algorithm.get("topology_held_out_families", ("line",))
            ),
            virtual_probability=float(
                algorithm.get("topology_virtual_probability", 0.5)
            ),
            extra_edge_probability=float(
                algorithm.get("topology_extra_edge_probability", 0.25)
            ),
        )
        topology_spec.validate()
        sampling_policy = str(algorithm.get("sampling_policy", SAMPLING_POLICY))
        signal_holdout = None
        holdout_fraction = float(algorithm.get("signal_holdout_fraction", 0.0))
        if holdout_fraction:
            signal_holdout = SignalHoldoutSpec(
                channel=int(algorithm.get("signal_holdout_channel", 0)),
                fraction=holdout_fraction,
                seed=int(algorithm.get("signal_holdout_seed", 0)),
            )
            signal_holdout.validate(channels=data.x.shape[2], nodes=data.x.shape[1])
        selection_evidence = (
            _selection_evidence(
                args.selection_report, saved, data_id, signal_holdout
            )
            if args.locked_policy
            else None
        )
        calibration_evidence = None
        calibration_threshold = None
        if args.calibration_report:
            assert selection_evidence is not None
            calibration_evidence, calibration_threshold = _calibration_evidence(
                args.calibration_report,
                data_id=data_id,
                policy_sha256=sha256_file(args.policy_checkpoint),
                selection_sha256=selection_evidence["sha256"],
            )
        candidates = role_update_candidates(
            args.periods,
            args.event_thresholds,
            min_hold=args.min_hold,
            max_hold=args.max_hold,
            hysteresis_ratio=args.hysteresis_ratio,
            update_penalty=args.update_penalty,
            switch_penalty=args.switch_penalty,
            include_source_ablation=not args.no_source_ablation,
            include_value_ablation=not args.no_value_ablation,
        )
        plan = {
            "claim_scope": (
                "locked_policy_evaluation_no_test_selection"
                if args.locked_policy
                else "checkpoint_only_schedule_ablation_not_trained_trigger_or_energy"
            ),
            "paper_eligible": False,
            "processed": str(args.processed),
            "processed_fingerprint": data_id,
            "source_checkpoint": str(args.source_checkpoint),
            "source_checkpoint_sha256": sha256_file(args.source_checkpoint),
            "policy_checkpoint": str(args.policy_checkpoint),
            "policy_checkpoint_sha256": sha256_file(args.policy_checkpoint),
            "policy_method": saved["method"],
            "policy_seed": int(saved["seed"]),
            "device": str(device),
            "split": args.split,
            "episodes": episodes,
            "horizon": horizon,
            "evaluation_seed": seed,
            "selection_seed": selection_seed,
            "topology": topology,
            "topology_seed": topology_seed,
            "topology_spec": topology_spec.as_dict(),
            "sampling_policy": sampling_policy,
            "signal_holdout": (
                None if signal_holdout is None else signal_holdout.as_dict()
            ),
            "resource_coefficient": float(saved["resource_coefficient"]),
            "locked_policy": bool(args.locked_policy),
            "selection_report": selection_evidence,
            "calibration_report": calibration_evidence,
            "transition_penalty_units": "assumed_normalized_reward_proxy_not_measured_energy",
            "replay_evaluation_protocol": REPLAY_EVALUATION_PROTOCOL,
            "candidates": (
                {"locked": dict(algorithm.get("role_update", {}))}
                if args.locked_policy
                else {name: config.__dict__ for name, config in candidates.items()}
            ),
        }
        if args.dry_run:
            print(json.dumps({**plan, "dry_run": True}, indent=2, sort_keys=True))
            return
        cost_model = RealizedResourceCost(
            float(saved["resource_coefficient"]),
            int(cfg["model"]["message_dim"]),
            algorithm["resource_weights"],
        )
        if args.locked_policy:
            role_update = RoleUpdateConfig(**dict(algorithm.get("role_update", {})))
            role_update.validate()
            schedule_manifest = build_replay_schedule_manifest(
                data,
                cfg,
                split=args.split,
                seeds=[seed + episode for episode in range(episodes)],
                horizon=horizon,
                selection_seed=selection_seed,
                topology_kind=topology,
                topology_seed=topology_seed,
                resource_coefficient=cost_model.coefficient,
                resource_weights=cost_model.weights,
                sampling_policy=sampling_policy,
                topology_spec=topology_spec,
                signal_holdout=signal_holdout,
            )
            evaluation = evaluate_replay_policy(
                policy,
                data,
                cfg,
                split=args.split,
                episodes=episodes,
                horizon=horizon,
                seed=seed,
                selection_seed=selection_seed,
                topology_kind=topology,
                topology_seed=topology_seed,
                cost_model=cost_model,
                sampling_policy=sampling_policy,
                device=device,
                role_update_config=role_update,
                topology_spec=topology_spec,
                signal_holdout=signal_holdout,
                calibration_threshold=calibration_threshold,
                select_calibration_threshold=args.select_calibration_threshold,
            )
            result = {
                "schedule_manifest": schedule_manifest,
                "evaluation": evaluation,
            }
        else:
            result = evaluate_role_update_sweep(
                policy,
                data,
                cfg,
                candidates,
                split=args.split,
                episodes=episodes,
                horizon=horizon,
                seed=seed,
                selection_seed=selection_seed,
                topology_kind=topology,
                topology_seed=topology_seed,
                cost_model=cost_model,
                device=device,
                sampling_policy=sampling_policy,
                topology_spec=topology_spec,
                signal_holdout=signal_holdout,
            )
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    output = {**plan, "dry_run": False, **result}
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "wrote": str(destination),
                "candidates": 1 if args.locked_policy else len(candidates),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
