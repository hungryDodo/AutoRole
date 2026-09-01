#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.indoor_fire import load_indoor_fire_dataset
from autorole.data.industrial_fire import load_industrial_fire_dataset
from autorole.data.intel import load_intel_dataset
from autorole.data.kaist_vibration import load_kaist_vibration_dataset
from autorole.data.lwsndr import load_lwsndr_dataset
from autorole.data.metropt3 import load_metropt3_dataset
from autorole.data.opportunity import (
    ARCHIVE_SHA256 as OPPORTUNITY_ARCHIVE_SHA256,
    ARCHIVE_SIZE_BYTES as OPPORTUNITY_ARCHIVE_SIZE_BYTES,
    NORMALIZATION_METHOD as OPPORTUNITY_NORMALIZATION_METHOD,
    NORMALIZATION_PERCENTILE as OPPORTUNITY_NORMALIZATION_PERCENTILE,
    NORMALIZATION_Q7_TARGET as OPPORTUNITY_NORMALIZATION_Q7_TARGET,
    load_opportunity_dataset,
)
from autorole.data.uci_hydraulic import load_uci_hydraulic_dataset
from autorole.data.types import save_sensor_graph
from autorole.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        required=True,
        choices=[
            "intel",
            "lwsndr",
            "indoor_fire",
            "industrial_fire",
            "uci_hydraulic",
            "kaist_vibration",
            "metropt3",
            "opportunity",
        ],
    )
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-nodes", type=int, default=None)
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help="Optional complete-cycle limit for uci_hydraulic.",
    )
    parser.add_argument("--split-fold", type=int, choices=[0, 1, 2], default=None)
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config else {}
    if args.split_fold is not None:
        cfg.setdefault("data", {})["split_fold"] = args.split_fold
    if args.dataset == "intel":
        graph_cfg = cfg.get("graph", {})
        data = load_intel_dataset(args.data_root, args.max_rows, args.max_steps, args.max_nodes, graph_cfg)
    elif args.dataset == "lwsndr":
        subset = cfg.get("data", {}).get("subset", "multihop")
        data = load_lwsndr_dataset(args.data_root, subset=subset)
    elif args.dataset == "indoor_fire":
        data_cfg = cfg.get("data", {})
        data = load_indoor_fire_dataset(
            args.data_root,
            args.max_rows,
            args.max_steps,
            args.max_nodes,
            data_cfg.get("channels"),
            data_cfg.get("exclude_progress_labels"),
            data_cfg.get("preprocessing_profile", "continuous_raw"),
            data_cfg.get("source_sha256"),
            data_cfg.get("source_size_bytes"),
            data_cfg.get("split_protocol", "binary_stratified_debug"),
            data_cfg.get("split_fold", 0),
            data_cfg.get("normalization_method", "standard_zscore"),
            data_cfg.get("normalization_percentile", 99.9),
            data_cfg.get("normalization_q7_target", 0.95),
        )
    elif args.dataset == "industrial_fire":
        data_cfg = cfg.get("data", {})
        data = load_industrial_fire_dataset(
            args.data_root,
            args.max_rows,
            args.max_steps,
            args.max_nodes,
            data_cfg.get("channels"),
            data_cfg.get("exclude_progress_labels"),
            data_cfg.get("preprocessing_profile", "continuous_raw"),
            data_cfg.get("source_sha256"),
            data_cfg.get("source_size_bytes"),
            data_cfg.get("split_protocol", "binary_stratified_debug"),
            data_cfg.get("split_fold", 0),
            data_cfg.get("normalization_method", "standard_zscore"),
            data_cfg.get("normalization_percentile", 99.9),
            data_cfg.get("normalization_q7_target", 0.95),
        )
    elif args.dataset == "uci_hydraulic":
        data_cfg = cfg.get("data", {})
        data = load_uci_hydraulic_dataset(
            args.data_root,
            max_cycles=args.max_cycles,
            steps_per_cycle=int(data_cfg.get("steps_per_cycle", 60)),
            expected_archive_sha256=data_cfg.get("source_archive_sha256"),
        )
    elif args.dataset == "kaist_vibration":
        data_cfg = cfg.get("data", {})
        data = load_kaist_vibration_dataset(
            args.data_root,
            window_samples=int(data_cfg.get("window_samples", 2560)),
            max_windows_per_file=int(data_cfg.get("max_windows_per_file", 600)),
            expected_archive_sha256=data_cfg.get("source_archive_sha256"),
        )
    elif args.dataset == "metropt3":
        data_cfg = cfg.get("data", {})
        data = load_metropt3_dataset(
            args.data_root,
            max_rows=args.max_rows,
            expected_archive_sha256=data_cfg.get("source_archive_sha256"),
            normalization_profile=data_cfg.get("normalization_profile"),
        )
    else:
        data_cfg = cfg.get("data", {})
        data = load_opportunity_dataset(
            args.data_root,
            max_rows_per_file=args.max_rows,
            expected_archive_sha256=data_cfg.get(
                "source_archive_sha256", OPPORTUNITY_ARCHIVE_SHA256
            ),
            expected_archive_size_bytes=int(
                data_cfg.get(
                    "source_archive_size_bytes", OPPORTUNITY_ARCHIVE_SIZE_BYTES
                )
            ),
            normalization_method=data_cfg.get(
                "normalization_method", OPPORTUNITY_NORMALIZATION_METHOD
            ),
            normalization_percentile=float(
                data_cfg.get(
                    "normalization_percentile", OPPORTUNITY_NORMALIZATION_PERCENTILE
                )
            ),
            normalization_q7_target=float(
                data_cfg.get(
                    "normalization_q7_target", OPPORTUNITY_NORMALIZATION_Q7_TARGET
                )
            ),
        )
    save_sensor_graph(data, args.out)
    print(f"wrote {args.out}: x={data.x.shape} labels={list(data.labels)} edges={0 if data.edge_index is None else data.edge_index.shape[1]}")


if __name__ == "__main__":
    main()
