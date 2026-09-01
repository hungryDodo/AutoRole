#!/usr/bin/env python3
"""Replay the immutable OPPORTUNITY pair-interaction scientific core."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import tempfile
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[2]
TASK = ROOT / "configs/tasks/opportunity_pair_interaction_replay.yaml"
ARM_NAMES = {
    "local",
    "train_static",
    "round_robin",
    "learned",
    "identity_only",
    "clock_only",
    "target_aware_oracle",
}
RUN_NAMES = ("ADL1", "ADL2", "ADL3", "ADL4", "ADL5", "Drill")


def _repository_state() -> tuple[str, tuple[str, ...]]:
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    status = tuple(
        subprocess.check_output(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=ROOT,
            text=True,
        ).splitlines()
    )
    return head, status


LAUNCH_STATE = _repository_state()

import yaml  # noqa: E402  # capture Git state before non-stdlib imports


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def load_config(path: Path = TASK) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    value = yaml.safe_load(raw)
    if not isinstance(value, dict):
        raise ValueError("OPPORTUNITY pair replay config must be a mapping")
    if set(value) != {
        "schema", "schema_version", "task_id", "source", "historical_core",
        "method", "gate", "information_boundary", "decision",
    }:
        raise ValueError("OPPORTUNITY pair replay config keys changed")
    if (
        value["schema"] != "autorole.p1r_opportunity_pair_interaction_replay"
        or value["schema_version"] != 1
        or value["task_id"]
        != "opportunity_pair_interaction_historical_core_replay_diagnostic_v1"
    ):
        raise ValueError("OPPORTUNITY pair replay identity changed")
    source = value["source"]
    if source != {
        "dataset": "uci_opportunity_upper_body_imu",
        "archive_sha256": "3df913b5e5a987d309596350385087737784c9d4b811389536eb3a9bcaf6f1d0",
        "archive_size_bytes": 306636009,
        "allowed_subjects": [1, 2],
        "forbidden_subjects": [3, 4],
        "label": "ML_Both_Arms",
    }:
        raise ValueError("OPPORTUNITY pair replay source boundary changed")
    core = value["historical_core"]
    if core != {
        "commit": "2f7fe6c5fd57dd9f52201271a63acc921f9ca286",
        "config_path": "configs/experiments/opportunity_pair_interaction_gate_v3.yaml",
        "input_trace_sha256": "171ae18c7a93133adb23761e6f215daf687f6f54ffd591a54fa9f51f30ca2908",
    }:
        raise ValueError("OPPORTUNITY pair replay historical core changed")
    method = value["method"]
    if method != {
        "outer_folds": list(RUN_NAMES),
        "history_steps": 32,
        "current_summary_steps": 64,
        "stride_steps": 64,
        "selected_reporters": 2,
        "embedding_dim": 2,
        "fit_seed": 83,
        "epochs": 8,
        "batch_size": 4096,
        "ridge": 0.001,
        "schedule_shift_seed": 73,
        "schedule_shift_replicates": 256,
    }:
        raise ValueError("OPPORTUNITY pair replay method changed")
    gate = value["gate"]
    if gate != {
        "reference_arm": "train_static",
        "minimum_relative_gain": 0.03,
        "minimum_run_wins": 9,
        "total_runs": 12,
        "minimum_fold_wins": 5,
        "total_folds": 6,
        "minimum_oracle_headroom_recovery": 0.20,
        "maximum_shift_retained_positive_gain": 0.30,
    }:
        raise ValueError("OPPORTUNITY pair replay gate changed")
    if value["decision"] != {
        "pass": "OPEN_OPPORTUNITY_COMPRESSED_PAIR_SUCCESSOR",
        "fail": "CLOSE_OPPORTUNITY_PAIR_INTERACTION_ROUTE",
        "scope": "exploratory_historical_core_replay_not_confirmatory",
    }:
        raise ValueError("OPPORTUNITY pair replay decision changed")
    return value, raw


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


def _expected_checks(
    metrics: Mapping[str, object], counts: Mapping[str, object], gate: Mapping[str, object]
) -> dict[str, bool]:
    return {
        "learned_relative_gain": _finite_float(
            metrics["learned_relative_gain"], "learned gain"
        ) >= float(gate["minimum_relative_gain"]),
        "run_wins": int(counts["run_wins"]) >= int(gate["minimum_run_wins"]),
        "fold_wins": int(counts["fold_wins"]) >= int(gate["minimum_fold_wins"]),
        "oracle_headroom_recovery_fraction": _finite_float(
            metrics["oracle_headroom_recovery_fraction"], "headroom recovery"
        ) >= float(gate["minimum_oracle_headroom_recovery"]),
        "schedule_shift_retained_positive_gain": _finite_float(
            metrics["schedule_shift_retained_positive_gain"], "shift retention"
        ) <= float(gate["maximum_shift_retained_positive_gain"]),
    }


def validate_core_result(core: Mapping[str, Any], config: Mapping[str, Any]) -> str:
    if (
        core.get("schema")
        != "autorole.opportunity-pair-interaction-result.unbound.v3"
        or core.get("evidence_scope")
        != "in_memory_s1_s2_nested_oof_pair_interaction_unbound_v3"
    ):
        raise ValueError("OPPORTUNITY pair core result identity changed")
    metrics_by_arm = core.get("metrics_by_arm")
    metrics = core.get("metrics")
    counts = core.get("counts")
    if not all(isinstance(row, Mapping) for row in (metrics_by_arm, metrics, counts)):
        raise ValueError("OPPORTUNITY pair core metrics are missing")
    if set(metrics_by_arm) != ARM_NAMES:
        raise ValueError("OPPORTUNITY pair core arms changed")
    arm_values = {
        name: _finite_float(value, f"arm {name}")
        for name, value in metrics_by_arm.items()
    }
    if core.get("reference_arm") != config["gate"]["reference_arm"]:
        raise ValueError("OPPORTUNITY pair reference arm changed")
    reference = arm_values["train_static"]
    if reference <= 0:
        raise ValueError("OPPORTUNITY pair reference loss must be positive")
    learned_gain = (reference - arm_values["learned"]) / reference
    oracle_gain = (reference - arm_values["target_aware_oracle"]) / reference
    recovery = learned_gain / oracle_gain
    for name, expected in (
        ("learned_relative_gain", learned_gain),
        ("oracle_relative_gain", oracle_gain),
        ("oracle_headroom_recovery_fraction", recovery),
    ):
        if not math.isclose(
            _finite_float(metrics.get(name), name), expected, rel_tol=0, abs_tol=1e-12
        ):
            raise ValueError(f"OPPORTUNITY pair {name} is inconsistent")
    run_metrics = core.get("run_metrics")
    fold_metrics = core.get("fold_metrics")
    expected_runs = {f"S{subject}-{run}" for subject in (1, 2) for run in RUN_NAMES}
    if not isinstance(run_metrics, Mapping) or set(run_metrics) != expected_runs:
        raise ValueError("OPPORTUNITY pair run roster changed")
    if not isinstance(fold_metrics, Mapping) or tuple(fold_metrics) != RUN_NAMES:
        raise ValueError("OPPORTUNITY pair fold roster changed")
    run_wins = sum(
        _finite_float(row["learned"], "run learned")
        < _finite_float(row["train_static"], "run static")
        for row in run_metrics.values()
    )
    fold_wins = sum(
        _finite_float(row["learned"], "fold learned")
        < _finite_float(row["train_static"], "fold static")
        for row in fold_metrics.values()
    )
    exact_counts = {
        "subject_runs": 12,
        "outer_folds": 6,
        "correlated_subject_run_target_groups": 60,
        "schedule_shift_replicates": 256,
        "run_wins": run_wins,
        "fold_wins": fold_wins,
    }
    if any(int(counts.get(name, -1)) != expected for name, expected in exact_counts.items()):
        raise ValueError("OPPORTUNITY pair coverage counts are inconsistent")
    expected_checks = _expected_checks(metrics, counts, config["gate"])
    expected_checks["all"] = all(expected_checks.values())
    if core.get("checks") != expected_checks:
        raise ValueError("OPPORTUNITY pair gate checks are inconsistent")
    passed = expected_checks["all"]
    if core.get("unbound_outcome") != ("PASS" if passed else "FAIL"):
        raise ValueError("OPPORTUNITY pair outcome is inconsistent")
    flags = core.get("scientific_flags")
    if not isinstance(flags, Mapping) or (
        flags.get("input_declared_s1_s2_subjects_only") is not True
        or flags.get("target_aware_oracle_deployable") is not False
        or flags.get("core_performed_file_io") is not False
    ):
        raise ValueError("OPPORTUNITY pair information boundary changed")
    hashes = core.get("hashes")
    if not isinstance(hashes, Mapping) or hashes.get(
        "input_trace_sha256"
    ) != config["historical_core"]["input_trace_sha256"]:
        raise ValueError("OPPORTUNITY pair input trace changed")
    return config["decision"]["pass" if passed else "fail"]


def _extract_commit(commit: str, destination: Path) -> None:
    process = subprocess.Popen(
        ["git", "archive", "--format=tar", commit],
        cwd=ROOT,
        stdout=subprocess.PIPE,
    )
    assert process.stdout is not None
    try:
        with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
            for member in archive:
                path = PurePosixPath(member.name)
                if path.is_absolute() or ".." in path.parts or member.issym() or member.islnk():
                    raise ValueError("historical core archive contains an unsafe path")
                archive.extract(member, destination, filter="data")
    finally:
        process.stdout.close()
    if process.wait() != 0:
        raise RuntimeError("failed to materialize historical scientific core")


def _execute_core(config: Mapping[str, Any], data_root: Path) -> dict[str, Any]:
    commit = str(config["historical_core"]["commit"])
    subprocess.run(
        ["git", "cat-file", "-e", f"{commit}^{{commit}}"],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    with tempfile.TemporaryDirectory(prefix="autorole-opp-pair-", dir="/var/tmp") as raw:
        destination = Path(raw)
        _extract_commit(commit, destination)
        sys.path.insert(0, str(destination / "src"))
        sys.dont_write_bytecode = True
        try:
            from autorole.data.opportunity import load_opportunity_gate_data
            from autorole.train.opportunity_information_run import _train_runs
            from autorole.train.opportunity_pair_interaction_gate import (
                run_opportunity_pair_interaction_gate,
            )

            data = load_opportunity_gate_data(data_root, phase="train_design")
            runs = _train_runs(data)
            return _plain(run_opportunity_pair_interaction_gate(runs))
        finally:
            sys.path.pop(0)


def _exclusive_json(path: Path, value: Mapping[str, Any]) -> None:
    payload = (
        json.dumps(_plain(value), indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def run(config_path: Path, data_root: Path, output_json: Path) -> dict[str, Any]:
    if LAUNCH_STATE[1]:
        raise RuntimeError(f"OPPORTUNITY pair replay requires a clean tree: {LAUNCH_STATE[1]}")
    config, config_bytes = load_config(config_path)
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before OPPORTUNITY pair replay")
    historical_config = subprocess.check_output(
        [
            "git", "show",
            f"{config['historical_core']['commit']}:{config['historical_core']['config_path']}",
        ],
        cwd=ROOT,
    )
    core = _execute_core(config, data_root)
    decision = validate_core_result(core, config)
    if _repository_state() != LAUNCH_STATE or config_path.read_bytes() != config_bytes:
        raise RuntimeError("repository or config changed during OPPORTUNITY pair replay")
    tree = subprocess.check_output(
        ["git", "rev-parse", f"{config['historical_core']['commit']}^{{tree}}"],
        cwd=ROOT,
        text=True,
    ).strip()
    result = {
        "schema": "autorole.p1r_opportunity_pair_interaction_replay_result",
        "schema_version": 1,
        "decision": decision,
        "scope": config["decision"]["scope"],
        "config": config,
        "config_file_sha256": _sha256_bytes(config_bytes),
        "launch_git_head": LAUNCH_STATE[0],
        "launch_git_status_short": list(LAUNCH_STATE[1]),
        "repository_state_verified_before_and_after": True,
        "historical_core": {
            "commit": config["historical_core"]["commit"],
            "tree": tree,
            "config_file_sha256": _sha256_bytes(historical_config),
            "retired_lifecycle_used": False,
            "historical_attempt_interpretation": "terminal_infrastructure_failure_no_scientific_result",
        },
        "core_result_sha256": _sha256_bytes(
            json.dumps(core, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ),
        "core_result": core,
        "execution": {
            "command": list(sys.argv),
            "numerical_threads": 1,
            "training_subjects": [1, 2],
            "validation_subjects_opened": [],
            "test_subjects_opened": [],
            "sweep": False,
            "hardware": False,
        },
    }
    _exclusive_json(output_json, result)
    return {
        "decision": decision,
        "output": str(output_json),
        "learned_relative_gain": core["metrics"]["learned_relative_gain"],
        "run_wins": core["counts"]["run_wins"],
        "fold_wins": core["counts"]["fold_wins"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=TASK)
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "datasets")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config, _ = load_config(args.config)
    if args.dry_run:
        print(json.dumps({
            "ready": True,
            "task_id": config["task_id"],
            "historical_core_commit": config["historical_core"]["commit"],
            "allowed_subjects": config["source"]["allowed_subjects"],
            "forbidden_subjects": config["source"]["forbidden_subjects"],
            "writes_output": False,
            "sweep": False,
            "hardware": False,
        }, sort_keys=True))
        return 0
    if args.output_json is None:
        parser.error("--output-json is required without --dry-run")
    if args.output_json.exists() or args.output_json.is_symlink():
        parser.error("output JSON already exists")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(name) != "1":
            parser.error(f"{name}=1 is required for actual replay")
    print(json.dumps(run(args.config, args.data_root, args.output_json), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
