#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import numpy as np

from autorole.data.indoor_fire import discover_indoor_fire_files
from autorole.data.industrial_fire import discover_industrial_fire_files
from autorole.data.intel import intel_root, parse_connectivity, parse_coordinates, parse_readings
from autorole.data.lwsndr import discover_lwsndr_files, load_multihop, load_singlehop
from autorole.data.paths import resolve_data_root
from autorole.data.uci_hydraulic import discover_hydraulic_files


def _file_info(path: Path) -> dict:
    return {"path": str(path), "size": path.stat().st_size, "suffix": path.suffix}


def inspect_intel(root: Path) -> dict:
    out = {"role": "main dataset", "root": str(root), "files": []}
    if not root.exists():
        out["warning"] = "missing"
        return out
    out["files"] = [_file_info(p) for p in sorted(root.glob("*")) if p.is_file()]
    readings = parse_readings(root / "data.txt", max_rows=20000)
    out["columns"] = list(readings.columns)
    out["sample_rows"] = int(len(readings))
    out["node_ids_sample"] = sorted(map(int, readings["moteid"].dropna().unique().tolist()))[:20]
    out["time_range_sample"] = [str(readings["timestamp"].min()), str(readings["timestamp"].max())]
    out["sensor_channels"] = ["temperature", "humidity", "light", "voltage"]
    if (root / "mote_locs.txt").exists():
        coords = parse_coordinates(root / "mote_locs.txt")
        out["coordinates"] = {"rows": int(len(coords)), "columns": list(coords.columns)}
    if (root / "connectivity.txt").exists():
        conn = parse_connectivity(root / "connectivity.txt")
        out["connectivity"] = {"rows": int(len(conn)), "columns": list(conn.columns)}
    return out


def inspect_lwsndr(data_root: Path) -> dict:
    files = discover_lwsndr_files(data_root)
    out = {
        "role": "labelled event/anomaly dataset",
        "files": {k: [_file_info(p) for p in v] for k, v in files.items()},
    }
    for subset, loader in [("multihop", load_multihop), ("singlehop", load_singlehop)]:
        df = loader(data_root)
        out[subset] = {
            "rows": int(len(df)),
            "columns": list(df.columns),
            "node_ids": sorted(map(int, df["node_id"].unique().tolist())) if len(df) else [],
            "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().to_dict().items()} if len(df) else {},
        }
    return out


def inspect_fire_series(data_root: Path, *, industrial: bool = False) -> dict:
    files = (
        discover_industrial_fire_files(data_root)
        if industrial
        else discover_indoor_fire_files(data_root)
    )
    role = "cross-domain external validation" if industrial else "event detection dataset"
    out = {"role": role, "files": [_file_info(p) for p in files]}
    for path in files:
        try:
            df = pd.read_csv(path, nrows=5000)
            out[path.name] = {
                "columns": list(df.columns),
                "sample_rows": int(len(df)),
                "label_columns": [c for c in df.columns if "label" in c.lower()],
                "numeric_channels": [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])],
            }
        except Exception as exc:
            out[path.name] = {"warning": str(exc)}
    return out


def inspect_uci_hydraulic(data_root: Path) -> dict:
    out = {
        "role": "multimodal condition monitoring; pressure subset is native homogeneous nodes"
    }
    try:
        files = discover_hydraulic_files(data_root)
    except FileNotFoundError:
        return {**out, "warning": "missing", "files": []}
    profile = np.loadtxt(files["profile"], dtype=np.int64)
    out.update(
        {
            "root": str(files["profile"].parent),
            "files": [_file_info(path) for path in files.values()],
            "cycles": int(profile.shape[0]),
            "pressure_nodes": [f"PS{index}" for index in range(1, 7)],
            "event_definition": "profile pump_leakage > 0",
            "physical_topology": "absent",
        }
    )
    return out


def write_report(inventory: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    inventory_text = json.dumps(inventory, indent=2, sort_keys=True)
    (out_dir / "dataset_inventory.json").write_text(inventory_text, encoding="utf-8")
    lines = ["# Dataset Report", ""]
    for name, info in inventory.items():
        lines.extend([f"## {name}", "", f"- role: {info.get('role', '-')}", f"- root: {info.get('root', '-')}", ""])
        if "warning" in info:
            lines.append(f"- warning: {info['warning']}")
        files = info.get("files", [])
        if isinstance(files, dict):
            for subset, subset_files in files.items():
                lines.append(f"- {subset} files: {len(subset_files)}")
                for f in subset_files[:8]:
                    lines.append(f"  - `{f['path']}`")
        else:
            lines.append(f"- files: {len(files)}")
            for f in files[:8]:
                lines.append(f"  - `{f['path']}`")
        for key in ["columns", "sensor_channels", "node_ids_sample", "time_range_sample", "coordinates", "connectivity", "multihop", "singlehop"]:
            if key in info:
                lines.append(f"- {key}: `{info[key]}`")
        for key, value in info.items():
            if key.endswith(".csv"):
                lines.append(f"- {key}: columns={value.get('columns', [])}, labels={value.get('label_columns', [])}")
        lines.append("")
    report_text = "\n".join(lines)
    (out_dir / "dataset_report.md").write_text(report_text, encoding="utf-8")
    if out_dir.suffix == "":
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        (out_dir.with_suffix(".md")).write_text(report_text, encoding="utf-8")
        (out_dir.parent / "dataset_inventory.json").write_text(inventory_text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--out", default="runs/dataset_report")
    args = parser.parse_args()
    data_root = resolve_data_root(args.data_root)
    inventory = {
        "intel": inspect_intel(intel_root(data_root)),
        "lwsndr": inspect_lwsndr(data_root),
        "indoor_fire": inspect_fire_series(data_root),
        "industrial_fire": inspect_fire_series(data_root, industrial=True),
        "uci_hydraulic": inspect_uci_hydraulic(data_root),
    }
    write_report(inventory, Path(args.out))
    print(json.dumps({k: v.get("role") for k, v in inventory.items()}, indent=2))
    print(f"wrote {Path(args.out) / 'dataset_report.md'}")


if __name__ == "__main__":
    main()
