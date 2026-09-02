#!/usr/bin/env python3
"""Run the frozen FoG-STAR fit-selected persistent reporter pilot."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/tasks/fogstar_persistent_router_pilot.yaml"
OUTPUT_ROOT = ROOT / "outputs/p1r_fogstar"


def _repository_state() -> tuple[str, tuple[str, ...]]:
    return (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        tuple(subprocess.check_output(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=ROOT, text=True,
        ).splitlines()),
    )


LAUNCH_STATE = _repository_state()
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402
from autorole.data.fog_star import (  # noqa: E402
    EXPECTED_ROWS, FIT_SUBJECTS, SOURCE_SHA256, TEST_SUBJECTS, TUNE_SUBJECTS,
    fog_star_root, load_fog_star_development,
)
from autorole.data.paths import resolve_data_root  # noqa: E402
from autorole.train.fogstar_event_features import (  # noqa: E402
    FEATURE_STATISTICS, ROUTER_DOWNSAMPLE, ROUTER_STATISTICS, build_fog_star_windows,
)
from autorole.train.fogstar_persistent_router import run_fogstar_persistent_router  # noqa: E402


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _committed_bytes(path: Path) -> bytes:
    resolved = path.resolve()
    raw = resolved.read_bytes()
    committed = subprocess.check_output(
        ["git", "show", f"{LAUNCH_STATE[0]}:{resolved.relative_to(ROOT).as_posix()}"], cwd=ROOT,
    )
    if raw != committed:
        raise RuntimeError("FoG-STAR persistent config differs from the launch commit")
    return raw


def validate_config(value: Mapping[str, Any]) -> dict[str, Any]:
    config = dict(value)
    names = (
        "parent", "source", "split", "window", "features", "models",
        "cadence_selection", "arms", "work", "gate", "boundaries",
    )
    if config.get("schema") != "autorole.fogstar-fit-selected-persistent-router-pilot.v4" or not all(
        isinstance(config.get(name), Mapping) for name in names
    ):
        raise ValueError("FoG-STAR persistent schema or sections changed")
    parent, source, split = config["parent"], config["source"], config["split"]
    if (
        parent.get("result") != "outputs/p1r_fogstar/fogstar_paid_router_pilot_v3.json"
        or parent.get("sha256") != "b2e7036a95b79a6126780b57fdb5ba77ad21b557fc0d21cbd2845918f84124d8"
        or parent.get("expected_decision") != "GO_PERSISTENT_ROUTING_STATE_PILOT"
        or parent.get("expected_direct_arm") != "paid_local_bid_router"
        or source.get("sensor_sha256") != SOURCE_SHA256
        or source.get("expected_rows") != EXPECTED_ROWS
        or source.get("sampling_rate_hz") != 60
        or tuple(source.get("nodes", ())) != ("ankleL", "ankleR", "back", "wrist")
        or tuple(split.get("fit_subjects", ())) != FIT_SUBJECTS
        or tuple(split.get("tune_subjects", ())) != TUNE_SUBJECTS
        or tuple(split.get("test_subjects", ())) != TEST_SUBJECTS
        or split.get("test_outcomes_opened") is not False
    ):
        raise ValueError("FoG-STAR persistent parent, source or split changed")
    window, features = config["window"], config["features"]
    if (
        (window.get("history_samples"), window.get("stride_samples"), window.get("target_samples"))
        != (120, 30, 30)
        or window.get("decision_cut") != "end_of_history_before_optional_bid_and_rich_compute"
        or tuple(window.get("reset_unit", ()))
        != ("subjectID", "sessionID", "taskID", "timestamp_gap")
        or window.get("no_cross_reset_windows") is not True
        or tuple(features.get("rich_per_channel", ())) != FEATURE_STATISTICS
        or tuple(features.get("router_per_channel", ())) != ROUTER_STATISTICS
        or int(features.get("router_downsample_every_n", 0)) != ROUTER_DOWNSAMPLE
        or float(features.get("node_available_minimum_history_complete", -1)) != 0.5
        or float(features.get("node_available_minimum_target_complete", -1)) != 0.8
    ):
        raise ValueError("FoG-STAR persistent window or features changed")
    models = config["models"]
    rich, risk = models.get("rich", {}), models.get("risk", {})
    if (
        rich.get("family") != "shared_ridge_logistic_newton"
        or float(rich.get("ridge", 0)) != 1.0
        or int(rich.get("maximum_iterations", 0)) != 40
        or float(rich.get("convergence_tolerance", 0)) != 1e-8
        or tuple(float(value) for value in rich.get("probability_clip", ()))
        != (1e-6, 0.999999)
        or tuple(float(value) for value in rich.get("threshold_grid", ()))
        != (0.05, 0.95, 0.01)
        or risk.get("family") != "shared_ridge_fit_subject_loso_rich_loss"
        or float(risk.get("ridge", 0)) != 1.0
        or int(risk.get("bid_levels", 0)) != 255
        or risk.get("placement_input") != "one_hot_bias_only_no_feature_interactions"
    ):
        raise ValueError("FoG-STAR persistent model recipe changed")
    cadence, arms, work, gate = (
        config["cadence_selection"], config["arms"], config["work"], config["gate"]
    )
    if (
        tuple(cadence.get("candidates_windows", ())) != (1, 2, 4, 8)
        or cadence.get("fit_predictions") != "outer_loso_risk_model_over_fit_subjects"
        or cadence.get("risk_targets") != "inner_loso_rich_loss_within_each_outer_fold"
        or cadence.get("nested_rich_solver")
        != "deterministic_backtracking_newton_same_objective"
        or int(cadence.get("nested_rich_maximum_iterations", 0)) != 80
        or float(cadence.get("nested_rich_convergence_tolerance", 0)) != 1e-8
        or float(cadence.get("maximum_relative_fit_brier_increase_vs_cadence_1", -1)) != 0.02
        or cadence.get("selection") != "largest_qualifying_cadence_then_lowest_brier"
        or cadence.get("state") != "selected_reporter_identity_only"
        or arms.get("direct") != "bid_every_window_no_held_slow_cadence"
        or arms.get("persistent") != "fit_selected_cadence_and_held_reporter_identity"
        or arms.get("reset_state")
        != "same_update_bids_but_fit_selected_static_reporter_between_updates"
        or arms.get("no_metric_or_work_stitching") is not True
        or work.get("all_node_sensing_identical") is not True
        or work.get("bid_bytes_per_node_per_update") != 1
        or work.get("rich_nodes_per_window") != 1
        or work.get("costs_are_analytic_operation_and_payload_proxies") is not True
    ):
        raise ValueError("FoG-STAR persistent cadence, arms or work changed")
    exact_gate = {
        "minimum_direct_gain_retained_fraction": 0.9,
        "minimum_subject_wins_vs_static": 4,
        "minimum_bid_work_reduction": 0.5,
        "minimum_action_change_reduction": 0.25,
        "minimum_state_ablation_relative_brier_gain": 0.05,
        "minimum_state_ablation_subject_wins": 4,
        "maximum_onset_delay_increase_vs_direct_seconds": 0.5,
        "maximum_false_alarm_rate_increase_vs_direct": 0.1,
    }
    if (
        any(float(gate.get(name, -1)) != value for name, value in exact_gate.items())
        or gate.get("require_parent_direct_exact_reproduction") is not True
        or gate.get("require_test_outcomes_unopened") is not True
    ):
        raise ValueError("FoG-STAR persistent scientific gate changed")
    boundaries = config["boundaries"]
    if (
        any(boundaries.get(name) is not False for name in (
            "test_or_confirmatory_used", "sensing_savings_claim", "measured_energy_or_latency",
            "clinical_claim", "spatial_deployment_claim", "persistent_role_claim",
            "simulator_or_hardware_used",
        ))
        or config.get("output_json")
        != "outputs/p1r_fogstar/fogstar_persistent_router_pilot_v4.json"
    ):
        raise ValueError("FoG-STAR persistent boundary or output changed")
    return config


def load_config(path: Path, *, require_committed: bool) -> tuple[dict[str, Any], bytes]:
    raw = _committed_bytes(path) if require_committed else path.read_bytes()
    parsed = yaml.safe_load(raw)
    if not isinstance(parsed, Mapping):
        raise ValueError("FoG-STAR persistent config must be a mapping")
    return validate_config(parsed), raw


def _load_parent(config: Mapping[str, Any]) -> dict[str, Any]:
    path = (ROOT / config["parent"]["result"]).resolve()
    if path.parent != OUTPUT_ROOT.resolve() or path.is_symlink():
        raise ValueError("FoG-STAR persistent parent path changed")
    raw = path.read_bytes()
    if _sha256(raw) != config["parent"]["sha256"]:
        raise ValueError("FoG-STAR persistent parent identity changed")
    return json.loads(raw, parse_constant=lambda value: (_ for _ in ()).throw(
        ValueError(f"nonfinite parent value: {value}")
    ))


def _safe_output(path: Path) -> Path:
    resolved = path.resolve(strict=False)
    if resolved.parent != OUTPUT_ROOT.resolve() or path.exists() or path.is_symlink():
        raise FileExistsError(f"unsafe or existing output: {path}")
    return resolved


def _exclusive_json(path: Path, value: Mapping[str, Any]) -> None:
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def run(config_path: Path, data_root: Path) -> dict[str, Any]:
    if LAUNCH_STATE[1]:
        raise RuntimeError(f"FoG-STAR persistent pilot requires a clean tree: {LAUNCH_STATE[1]}")
    config, config_raw = load_config(config_path, require_committed=True)
    output = _safe_output(ROOT / config["output_json"])
    parent = _load_parent(config)
    if _repository_state() != LAUNCH_STATE or config_path.read_bytes() != config_raw:
        raise RuntimeError("repository or config changed before persistent compute")
    data = load_fog_star_development(fog_star_root(data_root) / config["source"]["sensor_file"])
    features = config["features"]
    windows = build_fog_star_windows(
        data, history_samples=120, stride_samples=30, target_samples=30,
        minimum_history_complete=features["node_available_minimum_history_complete"],
        minimum_target_complete=features["node_available_minimum_target_complete"],
    )
    result = run_fogstar_persistent_router(windows, config, parent)
    if _repository_state() != LAUNCH_STATE or config_path.read_bytes() != config_raw:
        raise RuntimeError("repository or config changed during persistent compute")
    retained = {
        **result, "config": config, "config_file_sha256": _sha256(config_raw),
        "provenance": {
            "git_commit": LAUNCH_STATE[0], "git_status_short": list(LAUNCH_STATE[1]),
            "command": sys.argv, "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "repository_and_config_verified_before_and_after": True,
            "source_sha256": SOURCE_SHA256, "parent_result_sha256": config["parent"]["sha256"],
            "test_outcomes_opened": False, "numerical_threads": 1,
        },
    }
    _exclusive_json(output, retained)
    return retained


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--actual", action="store_true")
    args = parser.parse_args(argv)
    try:
        config, _ = load_config(args.config.resolve(), require_committed=False)
        if not args.actual:
            print(json.dumps({
                "ready": True, "scientific_run": False, "writes_output": False,
                "cadence_candidates": config["cadence_selection"]["candidates_windows"],
                "test_outcomes_opened": False, "simulator_or_hardware_used": False,
            }, sort_keys=True))
            return 0
        retained = run(args.config.resolve(), resolve_data_root(args.data_root))
        print(json.dumps({
            "decision": retained["decision"], "gate": retained["gate"],
            "output_json": config["output_json"],
        }, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
