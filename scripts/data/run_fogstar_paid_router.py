#!/usr/bin/env python3
"""Run the frozen FoG-STAR paid local-bid routing pilot."""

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
DEFAULT_CONFIG = ROOT / "configs/tasks/fogstar_paid_router_pilot.yaml"
OUTPUT_ROOT = ROOT / "outputs/p1r_fogstar"


def _repository_state() -> tuple[str, tuple[str, ...]]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = tuple(subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"], cwd=ROOT, text=True,
    ).splitlines())
    return head, status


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
from autorole.train.fogstar_paid_router import run_fogstar_paid_router  # noqa: E402


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _committed_bytes(path: Path) -> bytes:
    resolved = path.resolve()
    relative = resolved.relative_to(ROOT)
    raw = resolved.read_bytes()
    committed = subprocess.check_output(
        ["git", "show", f"{LAUNCH_STATE[0]}:{relative.as_posix()}"], cwd=ROOT,
    )
    if raw != committed:
        raise RuntimeError("FoG-STAR router config differs from the launch commit")
    return raw


def validate_config(value: Mapping[str, Any]) -> dict[str, Any]:
    config = dict(value)
    required = (
        "source", "split", "window", "rich_features", "router_features", "rich_model",
        "risk_model", "global_direct_diagnostic", "protocol", "controls", "gate", "boundaries",
    )
    if config.get("schema") != "autorole.fogstar-paid-local-bid-router-pilot.v3" or not all(
        isinstance(config.get(name), Mapping) for name in required
    ):
        raise ValueError("FoG-STAR paid-router schema or sections changed")
    source, split, window = config["source"], config["split"], config["window"]
    if (
        source.get("sensor_sha256") != SOURCE_SHA256
        or source.get("expected_rows") != EXPECTED_ROWS
        or source.get("sampling_rate_hz") != 60
        or tuple(source.get("nodes", ())) != ("ankleL", "ankleR", "back", "wrist")
        or tuple(split.get("fit_subjects", ())) != FIT_SUBJECTS
        or tuple(split.get("tune_subjects", ())) != TUNE_SUBJECTS
        or tuple(split.get("test_subjects", ())) != TEST_SUBJECTS
        or split.get("test_outcomes_opened") is not False
    ):
        raise ValueError("FoG-STAR paid-router source or split changed")
    if (
        (window.get("history_samples"), window.get("stride_samples"), window.get("target_samples"))
        != (120, 30, 30)
        or window.get("decision_cut") != "end_of_history_before_bid_and_rich_compute"
        or window.get("target_interval") != "trailing_30_samples_ending_at_decision_cut"
        or window.get("no_cross_reset_windows") is not True
    ):
        raise ValueError("FoG-STAR paid-router causal window changed")
    rich, router = config["rich_features"], config["router_features"]
    availability = rich.get("node_available_if", {})
    if (
        tuple(rich.get("per_channel", ())) != FEATURE_STATISTICS
        or rich.get("fft_window") != "hann"
        or rich.get("missing_fill") != "within_window_observed_mean_or_zero"
        or float(availability.get("minimum_history_complete_row_fraction", -1)) != 0.5
        or float(availability.get("minimum_target_complete_row_fraction", -1)) != 0.8
        or tuple(router.get("per_channel", ())) != ROUTER_STATISTICS
        or int(router.get("downsample_every_n_samples_from_oldest", 0)) != ROUTER_DOWNSAMPLE
        or int(router.get("low_rate_samples_per_window", 0)) != 15
        or router.get("information") != "own_current_causal_buffer_only"
        or router.get("labels_or_peer_features_visible_before_bid") is not False
    ):
        raise ValueError("FoG-STAR paid-router feature recipe changed")
    rich_model, risk = config["rich_model"], config["risk_model"]
    if (
        rich_model.get("family") != "ridge_logistic_newton"
        or rich_model.get("shared_weights_across_nodes") is not True
        or rich_model.get("deployed_artifact_count") != 1
        or float(rich_model.get("ridge", 0)) != 1.0
        or int(rich_model.get("maximum_iterations", 0)) != 40
        or float(rich_model.get("convergence_tolerance", 0)) != 1e-8
        or tuple(float(item) for item in rich_model.get("probability_clip", ()))
        != (1e-6, 0.999999)
        or tuple(float(item) for item in rich_model.get("threshold_grid", ()))
        != (0.05, 0.95, 0.01)
        or risk.get("family") != "shared_ridge_squared_rich_loss"
        or risk.get("target") != "fit_subject_loso_shared_rich_prediction_squared_error"
        or risk.get("input") != "own_low_rate_features_plus_public_placement_bias"
        or float(risk.get("ridge", 0)) != 1.0
        or int(risk.get("bid_levels", 0)) != 255
        or risk.get("fitted_artifact_count") != 1
    ):
        raise ValueError("FoG-STAR paid-router model recipe changed")
    global_direct = config["global_direct_diagnostic"]
    protocol, controls, gate = config["protocol"], config["controls"], config["gate"]
    if (
        global_direct.get("family") != "multioutput_ridge_squared_rich_loss"
        or global_direct.get("input")
        != "concatenated_four_node_low_rate_features_and_availability"
        or float(global_direct.get("ridge", 0)) != 1.0
        or global_direct.get("admission_eligible") is not False
        or protocol.get("all_nodes_sense_identically") is not True
        or (protocol.get("history_samples"), protocol.get("low_rate_samples"),
            protocol.get("local_bid_bytes"), protocol.get("rich_nodes_per_window"),
            protocol.get("rich_report_bytes")) != (120, 15, 1, 1, 2)
        or controls.get("matched_work_padding") is not True
        or tuple(controls.get("whole_arms", ()))
        != ("each_fixed_node", "round_robin", "fit_ranked_availability_fallback")
        or controls.get("outcome_oracle_admission_eligible") is not False
        or float(gate.get("minimum_relative_brier_gain", -1)) != 0.1
        or int(gate.get("minimum_subject_wins", -1)) != 4
        or float(gate.get("maximum_macro_error_increase", -1)) != 0.02
        or float(gate.get("maximum_onset_delay_increase_seconds", -1)) != 0.5
        or float(gate.get("maximum_false_alarm_rate_increase", -1)) != 0.1
        or gate.get("require_exact_work_match_to_whole_reference") is not True
        or gate.get("require_test_outcomes_unopened") is not True
    ):
        raise ValueError("FoG-STAR paid-router protocol or gate changed")
    boundaries = config["boundaries"]
    if (
        any(boundaries.get(name) is not False for name in (
            "test_or_confirmatory_used", "clinical_claim", "role_claim", "sensing_savings_claim",
            "spatial_deployment_claim", "ble_energy_claim", "hardware_used",
        ))
        or config.get("output_json") != "outputs/p1r_fogstar/fogstar_paid_router_pilot_v3.json"
    ):
        raise ValueError("FoG-STAR paid-router boundary or output changed")
    return config


def load_config(path: Path, *, require_committed: bool) -> tuple[dict[str, Any], bytes]:
    raw = _committed_bytes(path) if require_committed else path.read_bytes()
    parsed = yaml.safe_load(raw)
    if not isinstance(parsed, Mapping):
        raise ValueError("FoG-STAR paid-router config must be a mapping")
    return validate_config(parsed), raw


def _safe_output(path: Path) -> Path:
    resolved = path.resolve(strict=False)
    if resolved.parent != OUTPUT_ROOT.resolve():
        raise ValueError(f"output must be a direct child of {OUTPUT_ROOT}")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"output already exists: {path}")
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
        raise RuntimeError(f"FoG-STAR router requires a clean launch tree: {LAUNCH_STATE[1]}")
    config, config_raw = load_config(config_path, require_committed=True)
    output = _safe_output(ROOT / config["output_json"])
    if _repository_state() != LAUNCH_STATE or config_path.read_bytes() != config_raw:
        raise RuntimeError("repository or config changed before FoG-STAR router compute")
    data = load_fog_star_development(fog_star_root(data_root) / config["source"]["sensor_file"])
    availability = config["rich_features"]["node_available_if"]
    windows = build_fog_star_windows(
        data, history_samples=config["window"]["history_samples"],
        stride_samples=config["window"]["stride_samples"],
        target_samples=config["window"]["target_samples"],
        minimum_history_complete=availability["minimum_history_complete_row_fraction"],
        minimum_target_complete=availability["minimum_target_complete_row_fraction"],
    )
    result = run_fogstar_paid_router(windows, config)
    if _repository_state() != LAUNCH_STATE or config_path.read_bytes() != config_raw:
        raise RuntimeError("repository or config changed during FoG-STAR router compute")
    retained = {
        **result, "config": config, "config_file_sha256": _sha256(config_raw),
        "provenance": {
            "git_commit": LAUNCH_STATE[0], "git_status_short": list(LAUNCH_STATE[1]),
            "command": sys.argv, "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "repository_and_config_verified_before_and_after": True,
            "source_sha256": SOURCE_SHA256, "test_outcomes_opened": False,
            "numerical_threads": 1,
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
                "fit_subjects": config["split"]["fit_subjects"],
                "tune_subjects": config["split"]["tune_subjects"],
                "test_outcomes_opened": False, "all_node_sensing_identical": True,
                "hardware_used": False,
            }, sort_keys=True))
            return 0
        retained = run(args.config.resolve(), resolve_data_root(args.data_root))
        print(json.dumps({
            "decision": retained["decision"], "gate": retained["gate"],
            "global_direct_diagnostic": retained["global_direct_diagnostic"],
            "output_json": config["output_json"],
        }, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
