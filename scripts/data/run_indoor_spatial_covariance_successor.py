#!/usr/bin/env python3
"""Execute the post-audit matched heterogeneous covariance matrix."""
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
CONFIG = ROOT / "configs/tasks/indoor_spatial_covariance_successor.yaml"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actual", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    import yaml
    config_bytes = CONFIG.read_bytes()
    config = yaml.safe_load(config_bytes)
    if config["campaigns"] != ["Sample00", "Sample01"] or config["held_opened"] is not False:
        raise ValueError("only consumed LAB1 data are allowed")
    if not args.actual:
        print(json.dumps({"ready": True, "opens_source": False, "writes_output": False, "held_opened": False,
                          "mechanisms": config["design"]["mechanisms"]}))
        return 0
    if any(os.environ.get(name) != "1" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")):
        raise ValueError("recorded CPU budget requires single numerical threads")
    output = ROOT / config["output_json"]
    if output.exists() or output.is_symlink() or not output.resolve().is_relative_to(ROOT / "outputs"):
        raise ValueError("output must be new and within outputs")
    for key in ("parent_result", "source_audit"):
        payload = (ROOT / config[key]).read_bytes()
        if hashlib.sha256(payload).hexdigest() != config[f"{key}_sha256"]:
            raise ValueError(f"{key} identity changed")
    parent = json.loads((ROOT / config["parent_result"]).read_bytes())
    parent_config_bytes = (ROOT / config["parent_config"]).read_bytes()
    if hashlib.sha256(parent_config_bytes).hexdigest() != parent["provenance"]["config_sha256"]:
        raise ValueError("parent configuration changed")
    parent_config = yaml.safe_load(parent_config_bytes)
    if hashlib.sha256((ROOT / parent_config["source_boundary"]).read_bytes()).hexdigest() != parent_config["source_boundary_sha256"]:
        raise ValueError("source boundary changed")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    started = time.perf_counter()
    import numpy as np
    from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
    from autorole.data.indoor_spatial_covariance_successor import run_successor_channel
    train = load_development_campaign("Sample00")
    replication = load_development_campaign("Sample01")
    for campaign in (train, replication):
        if not np.all(np.diff(campaign.local_timestamp_us) == 10_000_000):
            raise ValueError("ordinal binning requires recorded10-second cadence")
    channels = {name: run_successor_channel(getattr(train, name), getattr(replication, name), train.positions_m,
                                            parent["channels"][name], parent_config, config)
                for name in config["channels"]}
    result = {"schema": config["schema"], "id": config["id"], "config": config,
              "created_at": datetime.now(timezone.utc).isoformat(), "channels": channels,
              "elapsed_seconds": time.perf_counter() - started,
              "provenance": {"commit": head, "git_status_at_launch": status, "numpy_version": np.__version__,
                             "config_sha256": hashlib.sha256(config_bytes).hexdigest(), "command": sys.argv}}
    if CONFIG.read_bytes() != config_bytes:
        raise RuntimeError("configuration changed during computation")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(output), "elapsed_seconds": result["elapsed_seconds"],
                      "decision": {name: row["status"] for name, row in channels.items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
