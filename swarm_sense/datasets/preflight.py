"""Real dataset preflight check CLI.

Validates a local dataset path before running preprocess.
Checks: path exists, layout recognizable, files present, can read samples.

Usage:
    python -m swarm_sense.datasets.preflight --dataset uci_har --input /path/to/data
    python -m swarm_sense.datasets.preflight --dataset uci_har --input /path/to/data --out /tmp/report.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .registry import get_dataset_config, list_datasets


def _check_uci_har(root: Path) -> Dict[str, Any]:
    """Check UCI HAR directory layout.

    Expected layout:
        train/
            Inertial Signals/
                body_acc_x_train.txt, body_acc_y_train.txt, body_acc_z_train.txt
                body_gyro_x_train.txt, body_gyro_y_train.txt, body_gyro_z_train.txt
                total_acc_x_train.txt, total_acc_y_train.txt, total_acc_z_train.txt
            y_train.txt
            subject_id_train.txt
        test/
            (same structure, test variant)
    """
    issues: List[str] = []
    warnings: List[str] = []
    checks: Dict[str, bool] = {}

    # Try standard layout
    train_sig = root / "train" / "Inertial Signals"
    test_sig = root / "test" / "Inertial Signals"

    # If not found, try nested "UCI HAR Dataset" layout
    if not (train_sig.exists() and test_sig.exists()):
        for sub in root.glob("*"):
            if sub.is_dir() and sub.name.lower() in (
                "uci har dataset", "uci_har_dataset", "ucihar",
            ):
                train_sig_candidate = sub / "train" / "Inertial Signals"
                test_sig_candidate = sub / "test" / "Inertial Signals"
                if train_sig_candidate.exists() and test_sig_candidate.exists():
                    root = sub
                    train_sig = train_sig_candidate
                    test_sig = test_sig_candidate
                    warnings.append(f"Auto-detected nested layout: {sub.name}/")
                    break

    checks["train_signals_dir"] = train_sig.exists()
    checks["test_signals_dir"] = test_sig.exists()

    if not (checks["train_signals_dir"] or checks["test_signals_dir"]):
        issues.append(
            "UCI HAR train/test Inertial Signals directories not found. "
            "Expected: train/Inertial Signals/ and test/Inertial Signals/."
        )
        return {
            "ok": False,
            "issues": issues,
            "warnings": warnings,
            "checks": checks,
            "layout": "unknown",
        }

    # Check required signal files
    components = ["x", "y", "z"]
    required_signals = []
    for sensor in ["total_acc", "body_acc", "body_gyro"]:
        for comp in components:
            required_signals.append(f"{sensor}_{comp}_*.txt")

    found_train_files = list(train_sig.glob("*.txt")) if train_sig.exists() else []
    found_test_files = list(test_sig.glob("*.txt")) if test_sig.exists() else []

    checks["train_signal_files"] = len(found_train_files) >= 9
    checks["test_signal_files"] = len(found_test_files) >= 9

    # Check label files
    train_label = root / "train" / "y_train.txt"
    test_label = root / "test" / "y_test.txt"
    train_subj_candidates = [root / "train" / "subject_id_train.txt", root / "train" / "subject_train.txt"]
    test_subj_candidates = [root / "test" / "subject_id_test.txt", root / "test" / "subject_test.txt"]

    train_subj = next((p for p in train_subj_candidates if p.exists()), train_subj_candidates[0])
    test_subj = next((p for p in test_subj_candidates if p.exists()), test_subj_candidates[0])

    checks["train_y"] = train_label.exists()
    checks["test_y"] = test_label.exists()
    checks["train_subject"] = train_subj.exists()
    checks["test_subject"] = test_subj.exists()

    missing = []
    if not checks["train_y"]:
        missing.append("train/y_train.txt")
    if not checks["test_y"]:
        missing.append("test/y_test.txt")
    if not checks["train_subject"]:
        missing.append(f"train/subject_id_train.txt or train/subject_train.txt")
    if not checks["test_subject"]:
        missing.append(f"test/subject_id_test.txt or test/subject_test.txt")
    if missing:
        issues.append(f"Missing required files: {', '.join(missing)}")

    # Try to read a few windows
    sample_windows = 0
    sample_subjects = set()
    sample_labels = set()
    try:
        if train_sig.exists():
            import numpy as np
            for sig_file in list(train_sig.glob("body_acc_x_*.txt"))[:1]:
                data = np.loadtxt(sig_file)
                sample_windows = data.shape[0] if data.ndim == 1 else data.shape[0]
                break
            if train_label.exists():
                labels = np.loadtxt(train_label)
                sample_labels = set(int(l) for l in labels[:min(10, len(labels))])
            if train_subj.exists():
                subjects = np.loadtxt(train_subj)
                sample_subjects = set(int(s) for s in subjects[:min(10, len(subjects))])
    except Exception as e:
        warnings.append(f"Could not read sample data: {e}")

    layout = "uci_har_nested" if warnings and "Auto-detected" in warnings[0] else "uci_har_standard"

    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "checks": checks,
        "layout": layout,
        "sample": {
            "windows_in_first_file": int(sample_windows) if sample_windows else None,
            "label_range": [int(min(sample_labels)), int(max(sample_labels))] if sample_labels else None,
            "subject_count": len(sample_subjects),
        },
        "suggested_preprocess": (
            f"python -m swarm_sense.datasets.preprocess --dataset uci_har "
            f"--input {str(root)} --out /tmp/uci_har_preprocessed"
        ),
    }


def _check_wisdm(root: Path) -> Dict[str, Any]:
    """Check WISDM directory.

    Expected: a single .txt or .csv file with lines:
        user_id,activity,timestamp,x_accel,y_accel,z_accel
    """
    issues: List[str] = []
    warnings: List[str] = []
    checks: Dict[str, bool] = {}

    candidates = list(root.glob("*.txt")) + list(root.glob("*.csv"))
    checks["has_data_file"] = len(candidates) > 0

    if not candidates:
        issues.append(
            "No .txt or .csv file found in directory. "
            "Expected a WISDM data file (e.g., wisdm.txt or wisdm_ar_v1.1_raw.txt)."
        )
        return {
            "ok": False,
            "issues": issues,
            "warnings": warnings,
            "checks": checks,
            "layout": "unknown",
        }

    data_path = candidates[0]
    checks["data_file"] = data_path.name

    # Try to read first few lines
    sample_lines = 0
    sample_activities: set = set()
    sample_users: set = set()
    try:
        import numpy as np
        with data_path.open("r", encoding="utf-8") as f:
            lines_read = 0
            for line in f:
                if lines_read >= 100:
                    break
                line = line.strip()
                if not line or line.startswith("#") or line.startswith("user_id"):
                    continue
                line = line.rstrip(";").strip()
                parts = line.split(",")
                if len(parts) >= 3:
                    sample_lines += 1
                    if len(parts) >= 6:
                        sample_activities.add(parts[1].strip().lower())
                        try:
                            sample_users.add(int(parts[0]))
                        except ValueError:
                            pass
                lines_read += 1
    except Exception as e:
        warnings.append(f"Could not read data file: {e}")

    checks["readable"] = sample_lines > 0

    if sample_lines == 0:
        issues.append("Could not read any valid data lines from the WISDM file.")

    # Check activities against known labels
    from .parsers.wisdm import _WISDM_ACTIVITY_MAP
    unknown_activities = sample_activities - set(_WISDM_ACTIVITY_MAP.keys())
    if unknown_activities:
        warnings.append(
            f"Unknown activity names found: {unknown_activities}. "
            f"Known: {sorted(set(_WISDM_ACTIVITY_MAP.keys()))}"
        )

    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "checks": checks,
        "layout": "wisdm_single_file",
        "sample": {
            "lines_read": sample_lines,
            "activities_found": sorted(sample_activities),
            "user_count": len(sample_users),
        },
        "suggested_preprocess": (
            f"python -m swarm_sense.datasets.preprocess --dataset wisdm "
            f"--input {str(root)} --out /tmp/wisdm_preprocessed"
        ),
    }


def _check_pamap2(root: Path) -> Dict[str, Any]:
    """Check PAMAP2 directory layout.

    Expected layout:
        Protocol/subject101.dat ... subject104.dat
        Optional/subject105.dat ... subject109.dat
    Or flat directory with subject*.dat files.
    """
    issues: List[str] = []
    warnings: List[str] = []
    checks: Dict[str, bool] = {}

    # Find .dat files
    dat_files: List[Path] = []
    for pattern in ["**/*.dat", "*.dat"]:
        dat_files.extend(root.glob(pattern))
    dat_files = sorted(dat_files)

    checks["has_dat_files"] = len(dat_files) > 0

    if not dat_files:
        issues.append(
            "No .dat files found. "
            "Expected PAMAP2 subject files (e.g., subject101.dat) "
            "under Protocol/ and Optional/ directories."
        )
        return {
            "ok": False,
            "issues": issues,
            "warnings": warnings,
            "checks": checks,
            "layout": "unknown",
        }

    # Check for Protocol/Optional directories
    protocol_dir = root / "Protocol"
    optional_dir = root / "Optional"
    checks["protocol_dir"] = protocol_dir.exists()
    checks["optional_dir"] = optional_dir.exists()

    # Count subject files
    subject_ids = []
    for p in dat_files:
        fname = p.name
        try:
            sid = int(fname.replace("subject", "").replace(".dat", ""))
            subject_ids.append(sid)
        except ValueError:
            pass

    checks["subject_count"] = len(subject_ids)
    checks["subject_ids"] = sorted(subject_ids)[:20]  # first 20 for display

    # Try to read a sample file
    sample_rows = 0
    sample_activities: set = set()
    sample_cols = 0
    try:
        import numpy as np
        sample_file = dat_files[0]
        data = np.loadtxt(sample_file)
        sample_rows = data.shape[0] if data.ndim == 2 else 0
        sample_cols = data.shape[1] if data.ndim == 2 else 0
        if data.ndim == 2 and data.shape[1] >= 2:
            # Get unique activity IDs
            unique_acts = np.unique(data[:, 1])
            sample_activities = {int(a) for a in unique_acts}
    except Exception as e:
        warnings.append(f"Could not read sample .dat file: {e}")

    checks["readable"] = sample_rows > 0
    checks["columns"] = sample_cols

    if sample_cols > 0 and sample_cols != 54:
        warnings.append(f"Sample file has {sample_cols} columns, expected 54 for PAMAP2.")

    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "checks": checks,
        "layout": "pamap2",
        "sample": {
            "dat_file_count": len(dat_files),
            "subject_count": len(subject_ids),
            "rows_in_first_file": int(sample_rows),
            "activities_found": sorted(sample_activities),
        },
        "suggested_preprocess": (
            f"python -m swarm_sense.datasets.preprocess --dataset pamap2 "
            f"--input {str(root)} --out /tmp/pamap2_preprocessed"
        ),
    }


def _check_mhealth(root: Path) -> Dict[str, Any]:
    """Check MHEALTH directory layout.

    Expected: CSV or LOG files with MHEALTH 30-column format.
    Columns: activity_label, chest(11), wrist(9), ankle(9).
    """
    issues: List[str] = []
    warnings: List[str] = []
    checks: Dict[str, bool] = {}

    # Find CSV or LOG files
    mhealth_files: List[Path] = []
    for pattern in ["**/*.csv", "**/*.log", "*.csv", "*.log"]:
        mhealth_files.extend(root.glob(pattern))
    mhealth_files = sorted(mhealth_files)

    checks["has_mhealth_files"] = len(mhealth_files) > 0

    if not mhealth_files:
        issues.append(
            "No .csv or .log files found. "
            "Expected MHEALTH subject files (e.g., mHealth_subject1.log). "
            f"MHEALTH files should be directly under {root}."
        )
        return {
            "ok": False,
            "issues": issues,
            "warnings": warnings,
            "checks": checks,
            "layout": "unknown",
        }

    # Count subject files
    subject_ids = []
    for p in mhealth_files:
        fname = p.name
        for part in fname.replace("mHealth_", "").replace("mhealth_", "").split("_"):
            if part.isdigit():
                subject_ids.append(int(part))
                break

    checks["file_count"] = len(mhealth_files)
    checks["subject_count"] = len(subject_ids)
    checks["subject_ids"] = sorted(subject_ids)[:20]

    # Try to read a sample file
    sample_rows = 0
    sample_activities: set = set()
    sample_cols = 0
    try:
        import numpy as np
        sample_file = mhealth_files[0]
        # Try comma delimiter first
        try:
            data = np.loadtxt(sample_file, delimiter=",")
        except ValueError:
            data = np.loadtxt(sample_file)
        sample_rows = data.shape[0] if data.ndim == 2 else 0
        sample_cols = data.shape[1] if data.ndim == 2 else 0
        if data.ndim == 2 and data.shape[1] >= 1:
            unique_acts = np.unique(data[:, 0])
            sample_activities = {int(a) for a in unique_acts}
    except Exception as e:
        warnings.append(f"Could not read sample file: {e}")

    checks["readable"] = sample_rows > 0
    checks["columns"] = sample_cols

    if sample_cols > 0 and sample_cols != 30:
        warnings.append(f"Sample file has {sample_cols} columns, expected 30 for MHEALTH.")

    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "checks": checks,
        "layout": "mhealth",
        "sample": {
            "file_count": len(mhealth_files),
            "subject_count": len(subject_ids),
            "rows_in_first_file": int(sample_rows),
            "activities_found": sorted(sample_activities),
        },
        "suggested_preprocess": (
            f"python -m swarm_sense.datasets.preprocess --dataset mhealth "
            f"--input {str(root)} --out /tmp/mhealth_preprocessed"
        ),
    }


def run_preflight(
    dataset_id: str,
    input_path: Path,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run preflight checks on a dataset path."""
    cfg = get_dataset_config(dataset_id)

    if not input_path.exists():
        return {
            "ok": False,
            "issues": [f"Path does not exist: {input_path}"],
            "warnings": [],
            "checks": {},
            "layout": "none",
            "dataset_id": dataset_id,
            "input_path": str(input_path),
        }

    is_dir = input_path.is_dir()
    is_file = input_path.is_file()

    result: Dict[str, Any] = {
        "ok": False,
        "issues": [],
        "warnings": [],
        "checks": {
            "path_exists": True,
            "is_directory": is_dir,
            "is_file": is_file,
        },
        "dataset_id": dataset_id,
        "input_path": str(input_path),
        "label_map": cfg.label_map,
        "modalities": cfg.modalities,
        "sample_rate_hz": cfg.sample_rate_hz,
    }

    if dataset_id == "uci_har":
        inner = _check_uci_har(input_path)
        result.update(inner)
    elif dataset_id == "wisdm":
        inner = _check_wisdm(input_path)
        result.update(inner)
    elif dataset_id == "pamap2":
        inner = _check_pamap2(input_path)
        result.update(inner)
    elif dataset_id == "synthetic":
        result["ok"] = True
        result["layout"] = "synthetic"
        result["suggested_preprocess"] = (
            f"python -m swarm_sense.datasets.preprocess --dataset synthetic --out /tmp/synthetic"
        )
    else:
        result["issues"].append(
            f"Preflight not implemented for dataset '{dataset_id}'. "
            f"Available: {', '.join(list_datasets())}"
        )

    if out_path:
        with out_path.open("w") as f:
            json.dump(result, f, indent=2)

    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SwarmSense dataset preflight checker for real local paths.",
    )
    parser.add_argument(
        "--dataset", required=True,
        choices=list_datasets(),
        help="Dataset ID (uci_har, wisdm, synthetic)",
    )
    parser.add_argument(
        "--input", type=Path, required=True,
        help="Path to dataset root directory",
    )
    parser.add_argument(
        "--out", type=Path, default=None,
        help="Optional output path for JSON report",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = run_preflight(
        dataset_id=args.dataset,
        input_path=args.input,
        out_path=args.out,
    )

    # Print human-readable summary
    print(f"Preflight: {args.dataset} @ {args.input}")
    print(f"  OK: {result['ok']}")
    if result.get("layout"):
        print(f"  Layout: {result['layout']}")
    if result.get("sample"):
        sample = result["sample"]
        for k, v in sample.items():
            if v is not None:
                print(f"  Sample: {k}={v}")

    if result["issues"]:
        print(f"  ISSUES ({len(result['issues'])}):")
        for issue in result["issues"]:
            print(f"    - {issue}")
    if result["warnings"]:
        print(f"  WARNINGS ({len(result['warnings'])}):")
        for w in result["warnings"]:
            print(f"    - {w}")

    print(f"\nSuggested preprocess command:")
    print(f"  {result.get('suggested_preprocess', 'N/A')}")

    if args.out:
        print(f"\nJSON report written to: {args.out}")

    # Exit code
    sys.exit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
