#!/usr/bin/env python3
"""Reproduce the retained spatial diagnostic and audit consumed native nodes."""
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
CONFIG = ROOT / "configs/tasks/indoor_spatial_node_audit.yaml"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actual", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    import yaml
    config_bytes = CONFIG.read_bytes()
    config = yaml.safe_load(config_bytes)
    if config["campaigns"] != ["Sample00", "Sample01"] or config["held_opened"] is not False:
        raise ValueError("only consumed LAB1 campaigns are allowed")
    if not args.actual:
        print(json.dumps({"ready": True, "opens_source": False, "writes_output": False, "held_opened": False}))
        return 0
    if any(os.environ.get(name) != "1" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")):
        raise ValueError("recorded CPU budget requires single numerical threads")
    output = ROOT / config["output_json"]
    if output.exists() or output.is_symlink() or not output.resolve().is_relative_to(ROOT / "outputs"):
        raise ValueError("output must be new and within outputs")
    parent_bytes = (ROOT / config["parent_result"]).read_bytes()
    if hashlib.sha256(parent_bytes).hexdigest() != config["parent_result_sha256"]:
        raise ValueError("parent artifact changed")
    parent = json.loads(parent_bytes)
    parent_config_bytes = (ROOT / config["parent_config"]).read_bytes()
    if hashlib.sha256(parent_config_bytes).hexdigest() != parent["provenance"]["config_sha256"]:
        raise ValueError("parent configuration changed")
    parent_config = yaml.safe_load(parent_config_bytes)
    boundary_bytes = (ROOT / parent_config["source_boundary"]).read_bytes()
    if hashlib.sha256(boundary_bytes).hexdigest() != parent_config["source_boundary_sha256"]:
        raise ValueError("source boundary changed")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    started = time.perf_counter()
    import numpy as np
    from autorole.data.indoor_spatial_node_audit import audit_field
    from autorole.data.indoor_spatial_gaussian_calibration import run_channel
    from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
    from autorole.data.indoor_spatial_patterns_reporting import bin_field

    campaigns = {name: load_development_campaign(name) for name in config["campaigns"]}
    for campaign in campaigns.values():
        if not np.all(np.diff(campaign.local_timestamp_us) == 10_000_000):
            raise ValueError("native cadence is not the assumed 10 seconds")
    reproduced = {name: run_channel(getattr(campaigns["Sample00"], name), getattr(campaigns["Sample01"], name),
                                    campaigns["Sample00"].positions_m, parent_config)
                  for name in config["channels"]}
    if reproduced != parent["channels"]:
        raise ValueError("parent deterministic channel reproduction differs")
    results = {}
    for name, campaign in campaigns.items():
        results[name] = {}
        for channel in config["channels"]:
            native = getattr(campaign, channel)
            coarse = bin_field(native, config["coarse_rows_per_bin"])
            results[name][channel] = {
                "native": audit_field(native, period_seconds=10, block_steps=config["native_block_steps"], lags=config["native_lags"]),
                "five_minute": audit_field(coarse, period_seconds=300, block_steps=config["coarse_block_steps"], lags=config["coarse_lags"]),
                "coarse_tail_dropped": len(native) % config["coarse_rows_per_bin"],
            }
    result = {"schema": config["schema"], "id": config["id"], "config": config,
              "created_at": datetime.now(timezone.utc).isoformat(), "campaigns": results,
              "parent_reproduced_exactly": True, "independent_reproduction": False,
              "elapsed_seconds": time.perf_counter() - started,
              "provenance": {"commit": head, "git_status_at_launch": status,
                             "config_sha256": hashlib.sha256(config_bytes).hexdigest(), "command": sys.argv}}
    if CONFIG.read_bytes() != config_bytes:
        raise RuntimeError("configuration changed during audit")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(output), "elapsed_seconds": result["elapsed_seconds"], "parent_reproduced_exactly": True}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
