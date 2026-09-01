#!/usr/bin/env python3
"""Run one bounded nested-OOF OPPORTUNITY recurrent acquisition pilot."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/tasks/opportunity_recurrent_acquisition_conditioned_loss.yaml"
OUTPUT_ROOT = ROOT / "outputs/p1r_opportunity"
CORE_PATH = ROOT / "src/autorole/train/opportunity_recurrent_acquisition.py"


def _repository_state() -> tuple[str, tuple[str, ...]]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = tuple(subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=ROOT, text=True,
    ).splitlines())
    return head, status


LAUNCH_STATE = _repository_state()

import yaml  # noqa: E402


def _load_current_core():
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    spec = importlib.util.spec_from_file_location("_autorole_recurrent_acquisition", CORE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load recurrent acquisition core")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


core = _load_current_core()


def _sha256(value: bytes) -> str:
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


def load_config(path: Path = DEFAULT_CONFIG) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    value = yaml.safe_load(raw)
    if not isinstance(value, Mapping):
        raise ValueError("recurrent acquisition config must be a mapping")
    return core.validate_recurrent_config(value), raw


def _extract_commit(commit: str, destination: Path) -> None:
    process = subprocess.Popen(
        ["git", "archive", "--format=tar", commit], cwd=ROOT, stdout=subprocess.PIPE
    )
    assert process.stdout is not None
    try:
        with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
            for member in archive:
                path = PurePosixPath(member.name)
                if path.is_absolute() or ".." in path.parts or member.issym() or member.islnk():
                    raise ValueError("historical recurrent core archive contains an unsafe path")
                archive.extract(member, destination, filter="data")
    finally:
        process.stdout.close()
    if process.wait() != 0:
        raise RuntimeError("failed to materialize historical recurrent decoder")


@contextmanager
def _historical_package_paths(destination: Path):
    """Expose historical-only submodules after the current package was imported."""
    import autorole
    import autorole.train

    package = str(destination / "src/autorole")
    train = str(destination / "src/autorole/train")
    package_path = autorole.__path__
    train_path = autorole.train.__path__
    autorole.__path__ = [package, *package_path]
    autorole.train.__path__ = [train, *train_path]
    try:
        yield
    finally:
        autorole.train.__path__ = train_path
        autorole.__path__ = package_path


def _indexed_controls(config: Mapping[str, Any]) -> tuple[dict[str, object], dict[str, str]]:
    rows, hashes = {}, {}
    for name, path_key, sha_key in (
        ("pair", "pair_replay_path", "pair_replay_sha256"),
        ("sequential", "sequential_path", "sequential_sha256"),
    ):
        path = ROOT / str(config["indexed_controls"][path_key])
        raw = path.read_bytes()
        if _sha256(raw) != config["indexed_controls"][sha_key]:
            raise ValueError(f"indexed {name} control bytes changed")
        rows[name] = json.loads(raw)
        hashes[name] = _sha256(raw)
    pair = rows["pair"]
    sequential = rows["sequential"]
    assert isinstance(pair, dict) and isinstance(sequential, dict)
    pair_core = pair.get("core_result")
    sequential_core = sequential.get("result")
    if not isinstance(pair_core, dict) or not isinstance(sequential_core, dict):
        raise ValueError("indexed OPPORTUNITY control result is incomplete")
    expected = config["historical_core"]["input_trace_sha256"]
    if (
        pair_core.get("hashes", {}).get("input_trace_sha256") != expected
        or sequential_core.get("hashes", {}).get("input_trace_sha256") != expected
    ):
        raise ValueError("indexed OPPORTUNITY controls use another input trace")
    schedules = pair_core.get("schedule_pair_indices_by_arm", {}).get("clock_only")
    if not isinstance(schedules, dict):
        raise ValueError("indexed bilinear clock schedule is missing")
    return schedules, hashes


def _execute(config: Mapping[str, Any], data_root: Path, indexed: Mapping[str, object]):
    commit = str(config["historical_core"]["commit"])
    with tempfile.TemporaryDirectory(prefix="autorole-opp-recurrent-", dir="/var/tmp") as raw:
        destination = Path(raw)
        _extract_commit(commit, destination)
        sys.path.insert(0, str(destination / "src"))
        sys.dont_write_bytecode = True
        try:
            with _historical_package_paths(destination):
                from autorole.data.opportunity import load_opportunity_gate_data
                from autorole.train.opportunity_information_model import (
                    ML_BOTH_ARMS_CLASS_CODES,
                    reporter_pairs,
                    summarize_segment,
                    weighted_one_hot_mse,
                    window_starts_for_run,
                )
                from autorole.train.opportunity_information_run import _train_runs
                from autorole.train.opportunity_selector_model import teacher_six_pair_row_losses
                import autorole.train.opportunity_selector_gate as base

                data = load_opportunity_gate_data(data_root, phase="train_design")
                records = _train_runs(data)
                api = SimpleNamespace(
                    canonical_records=base._canonical_records,
                    class_codes=ML_BOTH_ARMS_CLASS_CODES,
                    decoder_rows=base._DecoderRows,
                    fit_decoder=base._fit_decoder,
                    input_sha=base._input_sha,
                    model_sha=base._model_sha,
                    prediction_cube=base._prediction_cube,
                    reporter_pairs=reporter_pairs,
                    summarize_segment=summarize_segment,
                    teacher_six_pair_row_losses=teacher_six_pair_row_losses,
                    train_outer_bidders=base._train_outer_bidders,
                    weighted_one_hot_mse=weighted_one_hot_mse,
                    window_starts_for_run=window_starts_for_run,
                )
                return _plain(core.run_recurrent_acquisition(records, config, indexed, api))
        finally:
            sys.path.pop(0)


def _safe_output(path: Path) -> Path:
    resolved = path.resolve(strict=False)
    if resolved.parent != OUTPUT_ROOT.resolve():
        raise ValueError(f"output must be a direct child of {OUTPUT_ROOT}")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"output already exists: {path}")
    return resolved


def _exclusive_json(path: Path, value: Mapping[str, Any]) -> None:
    payload = (json.dumps(_plain(value), indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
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


def run(config_path: Path, data_root: Path, output_path: Path) -> dict[str, Any]:
    if LAUNCH_STATE[1]:
        raise RuntimeError(f"recurrent acquisition requires a clean launch tree: {LAUNCH_STATE[1]}")
    output = _safe_output(output_path)
    config, config_raw = load_config(config_path)
    historical = subprocess.check_output(
        ["git", "show", f"{config['historical_core']['commit']}:{config['historical_core']['decoder_config_path']}"],
        cwd=ROOT,
    )
    if _sha256(historical) != config["historical_core"]["decoder_config_sha256"]:
        raise ValueError("historical recurrent decoder config changed")
    indexed, indexed_hashes = _indexed_controls(config)
    if _repository_state() != LAUNCH_STATE or config_path.read_bytes() != config_raw:
        raise RuntimeError("repository or config changed before recurrent compute")
    result = _execute(config, data_root, indexed)
    if result["hashes"]["input_trace_sha256"] != config["historical_core"]["input_trace_sha256"]:
        raise ValueError("recurrent acquisition input trace changed")
    if _repository_state() != LAUNCH_STATE or config_path.read_bytes() != config_raw:
        raise RuntimeError("repository or config changed during recurrent compute")
    retained = {
        "schema": "autorole.opportunity_recurrent_acquisition_retained.v1",
        "decision": result["decision"],
        "config": config,
        "config_file_sha256": _sha256(config_raw),
        "provenance": {
            "git_commit": LAUNCH_STATE[0],
            "git_status_short": list(LAUNCH_STATE[1]),
            "repository_and_config_verified_before_and_after": True,
            "command": list(sys.argv),
            "numerical_threads": 1,
            "historical_core_commit": config["historical_core"]["commit"],
            "indexed_control_sha256": indexed_hashes,
        },
        "scientific_boundary": {
            "opened_subjects": [1, 2], "forbidden_subjects_opened": [],
            "sweep": False, "second_round_network_latency_admitted": False,
            "hardware": False,
        },
        "result": result,
    }
    _exclusive_json(output, retained)
    return {
        "decision": result["decision"], "output": str(output),
        **result["metrics"], **result["counts"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "datasets")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config, _ = load_config(args.config)
    if args.dry_run:
        print(json.dumps({
            "ready": True, "task_id": config["task_id"],
            "allowed_subjects": config["source"]["allowed_subjects"],
            "forbidden_subjects": config["source"]["forbidden_subjects"],
            "hidden_size": config["method"]["hidden_size"],
            "seeds": config["method"]["initialization_seeds"],
            "writes_output": False, "sweep": False, "s3_s4_opened": False,
            "network_latency_admitted": False, "hardware": False,
        }, sort_keys=True))
        return 0
    if args.output_json is None:
        parser.error("--output-json is required without --dry-run")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(name) != "1":
            parser.error(f"{name}=1 is required for the bounded recurrent pilot")
    print(json.dumps(run(args.config, args.data_root, args.output_json), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
