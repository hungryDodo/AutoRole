#!/usr/bin/env python3
"""Run matched multichannel conditioning with whole physical nodes withheld."""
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
CONFIG = ROOT / "configs/tasks/indoor_spatial_multichannel.yaml"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actual", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    import yaml
    config_bytes = CONFIG.read_bytes()
    config = yaml.safe_load(config_bytes)
    if (config["campaigns"] != ["Sample00", "Sample01"] or config["held_opened"] is not False
            or config["channels"] != ["temperature_c", "humidity_percent"]):
        raise ValueError("only the paired consumed LAB1 channels are supported")
    if not args.actual:
        print(json.dumps({"ready": True, "opens_source": False, "writes_output": False,
                          "held_opened": False, "physical_nodes": 13, "channels_per_node": 2}))
        return 0
    if any(os.environ.get(name) != "1" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")):
        raise ValueError("recorded CPU budget requires single numerical threads")
    output = ROOT / config["output_json"]
    if output.exists() or output.is_symlink() or not output.resolve().is_relative_to(ROOT / "outputs"):
        raise ValueError("output must be new and within outputs")
    parent_bytes = (ROOT / config["parent_result"]).read_bytes()
    if hashlib.sha256(parent_bytes).hexdigest() != config["parent_result_sha256"]:
        raise ValueError("retained empirical result changed")
    parent = json.loads(parent_bytes)
    parent_config = (ROOT / config["parent_config"]).read_bytes()
    if hashlib.sha256(parent_config).hexdigest() != parent["provenance"]["config_sha256"]:
        raise ValueError("parent configuration changed")
    if hashlib.sha256((ROOT / config["source_boundary"]).read_bytes()).hexdigest() != config["source_boundary_sha256"]:
        raise ValueError("source boundary changed")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    started = time.perf_counter()
    import numpy as np
    from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
    from autorole.data.indoor_spatial_multichannel import run_multichannel
    train = load_development_campaign("Sample00")
    replication = load_development_campaign("Sample01")
    for campaign in (train, replication):
        if not np.all(np.diff(campaign.local_timestamp_us) == 10_000_000):
            raise ValueError("ordinal binning requires recorded10-second cadence")
    result = run_multichannel({name: getattr(train, name) for name in config["channels"]},
                              {name: getattr(replication, name) for name in config["channels"]}, parent, config)
    payload = {"schema": config["schema"], "id": config["id"], "config": config, "result": result,
               "created_at": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.perf_counter() - started,
               "provenance": {"commit": head, "git_status_at_launch": status, "numpy_version": np.__version__,
                              "config_sha256": hashlib.sha256(config_bytes).hexdigest(), "command": sys.argv}}
    if CONFIG.read_bytes() != config_bytes:
        raise RuntimeError("configuration changed during computation")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(output), "elapsed_seconds": payload["elapsed_seconds"],
                      "decision": result["status"], "per_node_calibrated": result["per_node_calibrated"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
