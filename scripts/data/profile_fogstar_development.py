#!/usr/bin/env python3
"""Profile the frozen FoG-STAR fit/tune split without decoding test outcomes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/tasks/fogstar_event_opportunity_pilot.yaml"
PROFILE_OUTPUT = ROOT / "outputs/p1r_fogstar/fogstar_development_profile_v1.json"


def _repository_state() -> tuple[str, tuple[str, ...]]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = tuple(subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=ROOT, text=True,
    ).splitlines())
    return head, status


LAUNCH_STATE = _repository_state()

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from autorole.data.fog_star import (  # noqa: E402
    FIT_SUBJECTS,
    SOURCE_SHA256,
    TEST_SUBJECTS,
    TUNE_SUBJECTS,
    fog_star_root,
    load_fog_star_development,
    profile_fog_star_development,
)
from autorole.data.paths import resolve_data_root  # noqa: E402


def _config_bytes(path: Path) -> bytes:
    resolved = path.resolve()
    relative = resolved.relative_to(ROOT)
    payload = resolved.read_bytes()
    committed = subprocess.check_output(
        ["git", "show", f"HEAD:{relative.as_posix()}"], cwd=ROOT,
    )
    if payload != committed:
        raise RuntimeError("FoG-STAR profile config differs from the launch commit")
    return payload


def load_config(path: Path, *, require_committed: bool = True) -> tuple[dict[str, object], bytes]:
    payload = _config_bytes(path) if require_committed else path.read_bytes()
    config = yaml.safe_load(payload)
    if config.get("schema") not in {
        "autorole.fogstar-event-opportunity-pilot.v1",
        "autorole.fogstar-shared-weight-opportunity-pilot.v2",
    }:
        raise ValueError("FoG-STAR opportunity config schema mismatch")
    source = config.get("source", {})
    split = config.get("split", {})
    if source.get("sensor_sha256") != SOURCE_SHA256:
        raise ValueError("FoG-STAR source identity changed")
    if tuple(split.get("fit_subjects", ())) != FIT_SUBJECTS:
        raise ValueError("FoG-STAR fit split changed")
    if tuple(split.get("tune_subjects", ())) != TUNE_SUBJECTS:
        raise ValueError("FoG-STAR tune split changed")
    if tuple(split.get("test_subjects", ())) != TEST_SUBJECTS:
        raise ValueError("FoG-STAR test split changed")
    if split.get("test_outcomes_opened") is not False:
        raise ValueError("FoG-STAR test boundary changed")
    return config, payload


def run(config_path: Path, data_root: Path) -> dict[str, object]:
    if LAUNCH_STATE[1]:
        raise RuntimeError("FoG-STAR profile requires a clean launch tree")
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before FoG-STAR profile")
    config, config_bytes = load_config(config_path)
    source_path = fog_star_root(data_root) / str(config["source"]["sensor_file"])
    data = load_fog_star_development(source_path)
    profile = profile_fog_star_development(data)
    if _repository_state() != LAUNCH_STATE or config_path.read_bytes() != config_bytes:
        raise RuntimeError("repository or config changed during FoG-STAR profile")
    return {
        "schema": "autorole.fogstar-development-profile-retained.v1",
        "profile": profile,
        "provenance": {
            "git_commit": LAUNCH_STATE[0],
            "git_clean": True,
            "config_path": str(config_path.resolve().relative_to(ROOT)),
            "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "source_sha256": SOURCE_SHA256,
            "test_outcomes_opened": False,
            "training_used": False,
            "hardware_used": False,
        },
    }


def _exclusive_json(path: Path, payload: dict[str, object]) -> None:
    resolved = path.resolve()
    resolved.relative_to(ROOT)
    if not resolved.as_posix().startswith((ROOT / "outputs").resolve().as_posix() + "/"):
        raise ValueError("FoG-STAR profile output must stay under outputs/")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(resolved, flags, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as sink:
        json.dump(payload, sink, sort_keys=True, separators=(",", ":"), allow_nan=False)
        sink.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root")
    parser.add_argument("--actual", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.actual == args.dry_run:
        parser.error("choose exactly one of --actual or --dry-run")
    config, _ = load_config(args.config.resolve(), require_committed=args.actual)
    if args.dry_run:
        print(json.dumps({
            "ready": True,
            "fit_subjects": config["split"]["fit_subjects"],
            "tune_subjects": config["split"]["tune_subjects"],
            "test_outcomes_opened": False,
            "opens_source": False,
            "writes_output": False,
            "training_used": False,
            "hardware_used": False,
        }, sort_keys=True))
        return 0
    result = run(args.config.resolve(), resolve_data_root(args.data_root))
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before FoG-STAR profile publication")
    _exclusive_json(PROFILE_OUTPUT, result)
    print(json.dumps({
        "output": str(PROFILE_OUTPUT.relative_to(ROOT)),
        "profile": result["profile"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
