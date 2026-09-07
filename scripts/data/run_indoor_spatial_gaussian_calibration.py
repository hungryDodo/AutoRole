#!/usr/bin/env python3
"""Execute the fixed development-only native-geometry covariance diagnostic."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/tasks/indoor_spatial_gaussian_calibration.yaml"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actual", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    import yaml

    config_bytes = CONFIG.read_bytes()
    config = yaml.safe_load(config_bytes)
    boundary = ROOT / config["source_boundary"]
    if hashlib.sha256(boundary.read_bytes()).hexdigest() != config["source_boundary_sha256"]:
        raise ValueError("source boundary differs from recorded development design")
    if (config["fit_campaign"] != "Sample00" or config["consumed_replication"] != "Sample01"
            or config["held_opened"] is not False):
        raise ValueError("this runner only accepts the consumed LAB1 diagnostic")
    if not args.actual:
        print(json.dumps({"ready": True, "opens_source": False, "writes_output": False,
                          "channels": config["channels"], "held_opened": False}))
        return 0
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(name) != "1":
            raise ValueError(f"set {name}=1 for the recorded CPU budget")
    output = ROOT / config["output_json"]
    if (not output.resolve().is_relative_to(ROOT / "outputs") or output.is_symlink()
            or output.exists()):
        raise ValueError("output must be a new file in the local outputs store")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    started = time.perf_counter()
    from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
    from autorole.data.indoor_spatial_gaussian_calibration import run_channel

    train = load_development_campaign("Sample00")
    replication = load_development_campaign("Sample01")
    for campaign in (train, replication):
        import numpy as np
        if not np.all(np.diff(campaign.local_timestamp_us) == 10_000_000):
            raise ValueError("ordinal bins require the recorded exact source cadence")
    channels = {name: run_channel(getattr(train, name), getattr(replication, name), train.positions_m, config)
                for name in config["channels"]}
    result = {"schema": config["schema"], "id": config["id"], "config": config,
              "created_at": datetime.now(timezone.utc).isoformat(), "channels": channels,
              "elapsed_seconds": time.perf_counter() - started,
              "provenance": {"commit": head, "git_status_at_launch": status,
                             "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
                             "command": sys.argv, "source_boundary_verified": True,
                             "raw_data_verified_by_loader": True}}
    if CONFIG.read_bytes() != config_bytes:
        raise RuntimeError("configuration changed during execution")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(output), "elapsed_seconds": result["elapsed_seconds"],
                      "decision": {name: row["status"] for name, row in channels.items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
