#!/usr/bin/env python3
"""Run the bounded FoG-STAR fixed-node versus action-oracle screen."""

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
DEFAULT_CONFIG = ROOT / "configs/tasks/fogstar_event_opportunity_pilot.yaml"
OUTPUT_ROOT = ROOT / "outputs/p1r_fogstar"


def _repository_state() -> tuple[str, tuple[str, ...]]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = tuple(subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=ROOT, text=True,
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
    FEATURE_STATISTICS, build_fog_star_windows,
)
from autorole.train.fogstar_event_opportunity import run_fogstar_opportunity  # noqa: E402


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
        raise RuntimeError("FoG-STAR pilot config differs from the launch commit")
    return raw


def validate_config(value: Mapping[str, Any]) -> dict[str, Any]:
    config = dict(value)
    if config.get("schema") != "autorole.fogstar-shared-weight-opportunity-pilot.v2":
        raise ValueError("FoG-STAR opportunity schema changed")
    source = config.get("source")
    split = config.get("split")
    window = config.get("window")
    features = config.get("feature_recipe")
    model = config.get("model")
    pilot = config.get("pilot")
    gate = config.get("gate")
    if not all(isinstance(section, Mapping) for section in (
        source, split, window, features, model, pilot, gate,
    )):
        raise ValueError("FoG-STAR opportunity config sections are incomplete")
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
        raise ValueError("FoG-STAR source or split identity changed")
    if (
        (window.get("history_samples"), window.get("stride_samples"),
         window.get("target_interval"))
        != (120, 30, "trailing_30_samples_ending_at_decision_cut")
        or window.get("decision_cut") != "end_of_history"
        or window.get("no_cross_reset_windows") is not True
    ):
        raise ValueError("FoG-STAR causal window changed")
    availability = features.get("node_available_if", {})
    if (
        tuple(features.get("per_channel", ())) != FEATURE_STATISTICS
        or features.get("fft_window") != "hann"
        or features.get("missing_fill") != "within_window_observed_mean_or_zero"
        or features.get("fit_standardization") != "per_node_fit_rows_only"
        or float(availability.get("minimum_history_complete_row_fraction", -1)) != 0.5
        or float(availability.get("minimum_target_complete_row_fraction", -1)) != 0.8
    ):
        raise ValueError("FoG-STAR feature or availability recipe changed")
    if (
        model.get("family") != "ridge_logistic_newton"
        or model.get("shared_weights_across_nodes") is not True
        or model.get("placement_input") != "one_hot_bias_only_no_feature_interactions"
        or model.get("model_artifact_count") != 1
        or float(model.get("ridge", 0)) != 1.0
        or int(model.get("maximum_iterations", 0)) != 40
        or float(model.get("convergence_tolerance", 0)) != 1e-8
        or tuple(float(item) for item in model.get("probability_clip", ()))
        != (1e-6, 0.999999)
        or tuple(float(item) for item in model.get("threshold_grid", ()))
        != (0.05, 0.95, 0.01)
        or model.get("fit_weighting") != "equal_total_weight_per_fit_subject"
        or model.get("threshold_objective") != "fit_subject_balanced_balanced_error"
    ):
        raise ValueError("FoG-STAR fixed model recipe changed")
    if (
        pilot.get("high_rate_nodes_per_window") != 1
        or pilot.get("model_family") != "one_pooled_shared_weight_ridge_logistic"
        or pilot.get("opportunity_oracle")
        != "lowest_current_window_loss_among_currently_available_nodes"
        or pilot.get("oracle_admission_eligible") is not False
        or pilot.get("strongest_reference")
        != "strongest_whole_of_fit_selected_fixed_availability_fallback_and_post_outcome_best_fixed"
        or pilot.get("post_outcome_best_fixed_admission_eligible") is not False
        or float(gate.get("minimum_oracle_relative_brier_gain", -1)) != 0.1
        or int(gate.get("minimum_tune_subject_wins", -1)) != 4
        or gate.get("require_test_outcomes_unopened") is not True
        or gate.get("require_identical_model_and_window_recipe") is not True
        or gate.get("require_exact_one_high_rate_node_per_scored_window") is not True
    ):
        raise ValueError("FoG-STAR arms or scientific gate changed")
    output = config.get("output_json")
    if output != "outputs/p1r_fogstar/fogstar_shared_weight_opportunity_pilot_v2.json":
        raise ValueError("FoG-STAR retained output changed")
    return config


def load_config(path: Path, *, require_committed: bool) -> tuple[dict[str, Any], bytes]:
    raw = _committed_bytes(path) if require_committed else path.read_bytes()
    parsed = yaml.safe_load(raw)
    if not isinstance(parsed, Mapping):
        raise ValueError("FoG-STAR opportunity config must be a mapping")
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
        raise RuntimeError(f"FoG-STAR pilot requires a clean launch tree: {LAUNCH_STATE[1]}")
    config, config_raw = load_config(config_path, require_committed=True)
    output = _safe_output(ROOT / config["output_json"])
    if _repository_state() != LAUNCH_STATE or config_path.read_bytes() != config_raw:
        raise RuntimeError("repository or config changed before FoG-STAR compute")
    source_path = fog_star_root(data_root) / config["source"]["sensor_file"]
    data = load_fog_star_development(source_path)
    availability = config["feature_recipe"]["node_available_if"]
    windows = build_fog_star_windows(
        data, history_samples=config["window"]["history_samples"],
        stride_samples=config["window"]["stride_samples"], target_samples=30,
        minimum_history_complete=availability["minimum_history_complete_row_fraction"],
        minimum_target_complete=availability["minimum_target_complete_row_fraction"],
    )
    result = run_fogstar_opportunity(windows, config)
    if _repository_state() != LAUNCH_STATE or config_path.read_bytes() != config_raw:
        raise RuntimeError("repository or config changed during FoG-STAR compute")
    retained = {
        **result,
        "config": config,
        "config_file_sha256": _sha256(config_raw),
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
                "test_outcomes_opened": False, "oracle_admission_eligible": False,
                "post_outcome_best_fixed_admission_eligible": False,
                "hardware_used": False,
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
