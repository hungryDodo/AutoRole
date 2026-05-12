#!/usr/bin/env python3
"""
Analyze all PPK2 raw CSV files under a root directory.
Generates summary CSVs and a findings report.
"""

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Metadata inference from folder names
# ---------------------------------------------------------------------------

def infer_metadata(folder_name: str) -> dict:
    """Infer experiment metadata from a measurement folder name."""
    name = folder_name.lower()

    # Role
    if "sender" in name:
        role = "sender"
    elif "receiver" in name:
        role = "receiver"
    else:
        role = "none"

    # Protocol / mode
    if "idle_led_off" in name or "idle-led-off" in name:
        protocol = "IDLE_LED_OFF"
    elif "idle_led_white" in name or "idle-led-white" in name:
        protocol = "IDLE_LED_WHITE"
    elif "model_loop" in name or "model-loop" in name:
        protocol = "MODEL_LOOP"
    elif "cw-gossip" in name or "cw_gossip" in name:
        protocol = "CW_GOSSIP"
    elif "esp-now" in name or "espnow" in name:
        protocol = "ESPNOW"
    else:
        protocol = "UNKNOWN"

    # Payload bytes
    payload_bytes = None
    m = re.search(r"(\d+)\s*[bB]", folder_name)
    if m:
        payload_bytes = int(m.group(1))

    # Interval ms
    interval_ms = None
    m = re.search(r"@(\d+)\s*ms", folder_name)
    if m:
        interval_ms = int(m.group(1))
    else:
        # Match "@500s" or "@1000s" where the number is the ms value
        m = re.search(r"@(\d+)\s*s[^a-z]", folder_name)
        if m:
            interval_ms = int(m.group(1))

    # Derive mode label
    if protocol == "ESPNOW" and role == "sender":
        mode = "ESPNOW_TX_PERIODIC"
    elif protocol == "ESPNOW" and role == "receiver":
        mode = "ESPNOW_RX_IDLE"
    elif protocol == "CW_GOSSIP" and role == "sender":
        mode = "CW_GOSSIP_TX"
    elif protocol == "CW_GOSSIP" and role == "receiver":
        mode = "CW_GOSSIP_RX"
    elif protocol == "IDLE_LED_OFF":
        mode = "IDLE_LED_OFF"
    elif protocol == "IDLE_LED_WHITE":
        mode = "IDLE_LED_WHITE"
    elif protocol == "MODEL_LOOP":
        mode = "MODEL_LOOP"
    else:
        mode = protocol

    return {
        "measurement_label": folder_name,
        "protocol": protocol,
        "mode": mode,
        "role": role,
        "payload_bytes": payload_bytes,
        "interval_ms": interval_ms,
    }


# ---------------------------------------------------------------------------
# CSV parsing
# ---------------------------------------------------------------------------

def parse_ppk2_csv(csv_path: str, warmup_s: float = 10.0, record_s: float = 60.0,
                   voltage_v: float = 3.3) -> dict:
    """Parse a PPK2 raw CSV and compute statistics."""
    result = {
        "csv_path": csv_path,
        "parse_status": "OK",
        "sample_count": 0,
        "duration_s": 0.0,
        "mean_current_mA": np.nan,
        "median_current_mA": np.nan,
        "max_current_mA": np.nan,
        "p95_current_mA": np.nan,
        "p99_current_mA": np.nan,
        "min_current_mA": np.nan,
        "std_current_mA": np.nan,
        "mean_power_mW": np.nan,
        "max_power_mW": np.nan,
        "window_source": "",
        "voltage_v": voltage_v,
    }

    try:
        # Read first few lines to detect format
        with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
            header_line = f.readline().strip()

        # Detect delimiter
        if "\t" in header_line:
            sep = "\t"
        elif ";" in header_line:
            sep = ";"
        else:
            sep = ","

        # Detect columns
        cols = [c.strip() for c in header_line.split(sep)]
        time_col = None
        current_col = None

        for c in cols:
            cl = c.lower()
            if "time" in cl or "timestamp" in cl:
                time_col = c
            if "current" in cl or "uA" in cl or "mA" in cl or "a" == cl:
                current_col = c

        # Determine current unit
        current_unit = "uA"  # default
        if current_col:
            cl = current_col.lower()
            if "ua" in cl:
                current_unit = "uA"
            elif "ma" in cl:
                current_unit = "mA"
            elif cl.endswith("(a)") or cl == "a" or cl == "current(a)":
                current_unit = "A"

        # Read CSV in chunks (files can be ~120MB)
        chunks = pd.read_csv(csv_path, sep=sep, chunksize=500_000,
                             on_bad_lines="skip", encoding="utf-8",
                             encoding_errors="replace")

        all_current = []
        all_time = []

        for chunk in chunks:
            if current_col and current_col in chunk.columns:
                all_current.append(chunk[current_col].dropna().values)
            elif len(chunk.columns) >= 2:
                # Assume second column is current
                all_current.append(chunk.iloc[:, 1].dropna().values)

            if time_col and time_col in chunk.columns:
                all_time.append(chunk[time_col].dropna().values)

        if not all_current:
            result["parse_status"] = "PARSE_FAILED"
            return result

        current_raw = np.concatenate(all_current)
        # Convert to float, skip non-numeric
        current_raw = pd.to_numeric(pd.Series(current_raw), errors="coerce").dropna().values

        if len(current_raw) == 0:
            result["parse_status"] = "PARSE_FAILED"
            return result

        # Convert to mA
        if current_unit == "uA":
            current_mA = current_raw / 1000.0
        elif current_unit == "mA":
            current_mA = current_raw
        elif current_unit == "A":
            current_mA = current_raw * 1000.0
        else:
            current_mA = current_raw / 1000.0

        # Time-based windowing
        if all_time:
            time_raw = np.concatenate(all_time)
            time_raw = pd.to_numeric(pd.Series(time_raw), errors="coerce").dropna().values

            if len(time_raw) > 0:
                # Time is in ms from the header
                t_start = time_raw[0] + warmup_s * 1000
                t_end = t_start + record_s * 1000

                mask = (time_raw >= t_start) & (time_raw <= t_end)
                if mask.sum() > 0:
                    current_mA = current_mA[mask[:len(current_mA)]]
                    result["window_source"] = f"warmup={warmup_s}s_record={record_s}s"
                else:
                    result["window_source"] = "full_csv_no_valid_window"
            else:
                result["window_source"] = "full_csv_no_time_data"
        else:
            result["window_source"] = "full_csv_no_time_column"

        # Trim to matching length if arrays differ
        min_len = min(len(current_mA), len(all_current[0]) if all_time else len(current_mA))
        if all_time and len(time_raw) > 0:
            min_len = min(len(current_mA), int(mask.sum()))

        if len(current_mA) == 0:
            result["parse_status"] = "PARSE_FAILED"
            return result

        # Compute statistics
        result["sample_count"] = len(current_mA)
        if all_time and len(time_raw) > 0 and mask.sum() > 1:
            result["duration_s"] = float((time_raw[mask[:len(time_raw)]][-1] - time_raw[mask[:len(time_raw)]][0]) / 1000.0)
        else:
            result["duration_s"] = len(current_mA) / 10000.0  # assume 10kHz

        result["mean_current_mA"] = float(np.mean(current_mA))
        result["median_current_mA"] = float(np.median(current_mA))
        result["max_current_mA"] = float(np.max(current_mA))
        result["p95_current_mA"] = float(np.percentile(current_mA, 95))
        result["p99_current_mA"] = float(np.percentile(current_mA, 99))
        result["min_current_mA"] = float(np.min(current_mA))
        result["std_current_mA"] = float(np.std(current_mA))
        result["mean_power_mW"] = voltage_v * result["mean_current_mA"]
        result["max_power_mW"] = voltage_v * result["max_current_mA"]

    except Exception as e:
        result["parse_status"] = f"PARSE_FAILED: {e}"

    return result


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def discover_measurements(raw_root: str) -> list:
    """Discover measurement folders and their runs."""
    measurements = []
    root = Path(raw_root)

    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue

        meta = infer_metadata(folder.name)
        runs = []

        for run_dir in sorted(folder.iterdir()):
            if not run_dir.is_dir() or not run_dir.name.startswith("run"):
                continue

            csv_files = list(run_dir.glob("*.csv"))
            png_files = list(run_dir.glob("*.png"))
            ppk2_files = list(run_dir.glob("*.ppk2"))

            runs.append({
                "run_dir": str(run_dir),
                "run_name": run_dir.name,
                "csv_path": str(csv_files[0]) if csv_files else None,
                "png_path": str(png_files[0]) if png_files else None,
                "ppk2_path": str(ppk2_files[0]) if ppk2_files else None,
                "csv_count": len(csv_files),
            })

        measurements.append({
            **meta,
            "folder_path": str(folder),
            "runs": runs,
        })

    return measurements


def build_inventory(measurements: list) -> pd.DataFrame:
    """Build measurement inventory DataFrame."""
    rows = []
    for m in measurements:
        for r in m["runs"]:
            rows.append({
                "measurement_label": m["measurement_label"],
                "protocol": m["protocol"],
                "mode": m["mode"],
                "role": m["role"],
                "payload_bytes": m["payload_bytes"],
                "interval_ms": m["interval_ms"],
                "run_name": r["run_name"],
                "csv_path": r["csv_path"],
                "png_path": r["png_path"],
                "ppk2_path": r["ppk2_path"],
                "csv_count": r["csv_count"],
            })
    return pd.DataFrame(rows)


def analyze_all(measurements: list, voltage_v: float, warmup_s: float,
                record_s: float) -> tuple:
    """Analyze all runs and return run_summary, parse_report DataFrames."""
    run_rows = []
    parse_rows = []

    for m in measurements:
        for r in m["runs"]:
            csv_path = r["csv_path"]
            if not csv_path:
                parse_rows.append({
                    "measurement_label": m["measurement_label"],
                    "run_name": r["run_name"],
                    "csv_path": "(none)",
                    "parse_status": "NO_CSV",
                })
                continue

            stats = parse_ppk2_csv(csv_path, warmup_s, record_s, voltage_v)
            parse_rows.append({
                "measurement_label": m["measurement_label"],
                "run_name": r["run_name"],
                "csv_path": csv_path,
                "parse_status": stats["parse_status"],
            })

            run_rows.append({
                "measurement_label": m["measurement_label"],
                "protocol": m["protocol"],
                "mode": m["mode"],
                "role": m["role"],
                "payload_bytes": m["payload_bytes"],
                "interval_ms": m["interval_ms"],
                "run_name": r["run_name"],
                "voltage_v": voltage_v,
                **{k: stats[k] for k in [
                    "sample_count", "duration_s", "mean_current_mA",
                    "median_current_mA", "max_current_mA", "p95_current_mA",
                    "p99_current_mA", "min_current_mA", "std_current_mA",
                    "mean_power_mW", "max_power_mW", "window_source",
                ]},
            })

    return pd.DataFrame(run_rows), pd.DataFrame(parse_rows)


def build_mode_summary(run_df: pd.DataFrame) -> pd.DataFrame:
    """Group runs by mode and compute mean statistics."""
    group_cols = ["measurement_label", "protocol", "mode", "role",
                  "payload_bytes", "interval_ms"]

    numeric_cols = ["mean_current_mA", "median_current_mA", "max_current_mA",
                    "p95_current_mA", "p99_current_mA", "min_current_mA",
                    "std_current_mA", "mean_power_mW", "max_power_mW"]

    rows = []
    for keys, grp in run_df.groupby(group_cols, dropna=False):
        if isinstance(keys, tuple):
            key_dict = dict(zip(group_cols, keys))
        else:
            key_dict = {group_cols[0]: keys}

        row = dict(key_dict)
        row["run_count"] = len(grp)
        for col in numeric_cols:
            if col in grp.columns:
                vals = grp[col].dropna()
                if len(vals) > 0:
                    row[f"{col}_mean"] = float(vals.mean())
                    row[f"{col}_std"] = float(vals.std()) if len(vals) > 1 else 0.0
                    row[f"{col}_min"] = float(vals.min())
                    row[f"{col}_max"] = float(vals.max())
        rows.append(row)

    return pd.DataFrame(rows)


def build_comparison_summary(mode_df: pd.DataFrame) -> pd.DataFrame:
    """Build comparison deltas against IDLE_LED_OFF baseline."""
    comparisons = []

    # Get baseline
    baseline_rows = mode_df[mode_df["mode"] == "IDLE_LED_OFF"]
    if baseline_rows.empty:
        return pd.DataFrame()

    baseline = baseline_rows.iloc[0]

    def delta_row(label, target_row):
        if target_row is None or baseline is None:
            return None
        mean_cur_delta = target_row.get("mean_current_mA_mean", np.nan) - baseline.get("mean_current_mA_mean", np.nan)
        mean_pwr_delta = target_row.get("mean_power_mW_mean", np.nan) - baseline.get("mean_power_mW_mean", np.nan)
        peak_cur_delta = target_row.get("max_current_mA_mean", np.nan) - baseline.get("max_current_mA_mean", np.nan)
        base_mean = baseline.get("mean_current_mA_mean", np.nan)
        pct = (mean_cur_delta / base_mean * 100) if base_mean and not np.isnan(base_mean) and base_mean != 0 else np.nan

        return {
            "comparison": label,
            "target_mode": target_row.get("mode", ""),
            "baseline_mode": "IDLE_LED_OFF",
            "target_mean_current_mA": target_row.get("mean_current_mA_mean", np.nan),
            "baseline_mean_current_mA": base_mean,
            "mean_current_delta_mA": mean_cur_delta,
            "mean_power_delta_mW": mean_pwr_delta,
            "peak_current_delta_mA": peak_cur_delta,
            "percent_change_mean_current": pct,
        }

    # LED delta
    led_white = mode_df[mode_df["mode"] == "IDLE_LED_WHITE"]
    if not led_white.empty:
        r = delta_row("IDLE_LED_WHITE - IDLE_LED_OFF", led_white.iloc[0])
        if r:
            comparisons.append(r)

    # Model loop delta
    model = mode_df[mode_df["mode"] == "MODEL_LOOP"]
    if not model.empty:
        r = delta_row("MODEL_LOOP - IDLE_LED_OFF", model.iloc[0])
        if r:
            comparisons.append(r)

    # ESPNOW variants
    for _, row in mode_df.iterrows():
        if row["mode"] == "ESPNOW_TX_PERIODIC":
            pb = row.get("payload_bytes", None)
            im = row.get("interval_ms", None)
            if pb is None or np.isnan(pb):
                label = "ESPNOW_TX (baseline) - IDLE_LED_OFF"
            else:
                label = f"ESPNOW_TX {int(pb)}B@{int(im)}ms - IDLE_LED_OFF"
            r = delta_row(label, row)
            if r:
                comparisons.append(r)
        elif row["mode"] == "ESPNOW_RX_IDLE":
            pb = row.get("payload_bytes", None)
            if pb is None or np.isnan(pb):
                label = "ESPNOW_RX (baseline) - IDLE_LED_OFF"
            else:
                label = f"ESPNOW_RX {int(pb)}B - IDLE_LED_OFF"
            r = delta_row(label, row)
            if r:
                comparisons.append(r)

    # CW-Gossip vs matching ESPNOW baseline
    for _, row in mode_df.iterrows():
        if row["mode"] == "CW_GOSSIP_TX":
            # Find matching ESPNOW TX if available
            esp_tx = mode_df[(mode_df["mode"] == "ESPNOW_TX_PERIODIC") &
                             (mode_df["role"] == "sender")]
            if not esp_tx.empty:
                esp = esp_tx.iloc[0]
                mean_delta = row.get("mean_current_mA_mean", np.nan) - esp.get("mean_current_mA_mean", np.nan)
                pct = (mean_delta / esp.get("mean_current_mA_mean", 1) * 100) if esp.get("mean_current_mA_mean", 0) != 0 else np.nan
                comparisons.append({
                    "comparison": "CW_GOSSIP_TX - ESPNOW_TX",
                    "target_mode": "CW_GOSSIP_TX",
                    "baseline_mode": "ESPNOW_TX_PERIODIC",
                    "target_mean_current_mA": row.get("mean_current_mA_mean", np.nan),
                    "baseline_mean_current_mA": esp.get("mean_current_mA_mean", np.nan),
                    "mean_current_delta_mA": mean_delta,
                    "mean_power_delta_mW": mean_delta * 3.3 if not np.isnan(mean_delta) else np.nan,
                    "peak_current_delta_mA": row.get("max_current_mA_mean", np.nan) - esp.get("max_current_mA_mean", np.nan),
                    "percent_change_mean_current": pct,
                })

        elif row["mode"] == "CW_GOSSIP_RX":
            esp_rx = mode_df[(mode_df["mode"] == "ESPNOW_RX_IDLE") &
                             (mode_df["role"] == "receiver")]
            if not esp_rx.empty:
                esp = esp_rx.iloc[0]
                mean_delta = row.get("mean_current_mA_mean", np.nan) - esp.get("mean_current_mA_mean", np.nan)
                pct = (mean_delta / esp.get("mean_current_mA_mean", 1) * 100) if esp.get("mean_current_mA_mean", 0) != 0 else np.nan
                comparisons.append({
                    "comparison": "CW_GOSSIP_RX - ESPNOW_RX",
                    "target_mode": "CW_GOSSIP_RX",
                    "baseline_mode": "ESPNOW_RX_IDLE",
                    "target_mean_current_mA": row.get("mean_current_mA_mean", np.nan),
                    "baseline_mean_current_mA": esp.get("mean_current_mA_mean", np.nan),
                    "mean_current_delta_mA": mean_delta,
                    "mean_power_delta_mW": mean_delta * 3.3 if not np.isnan(mean_delta) else np.nan,
                    "peak_current_delta_mA": row.get("max_current_mA_mean", np.nan) - esp.get("max_current_mA_mean", np.nan),
                    "percent_change_mean_current": pct,
                })

    return pd.DataFrame(comparisons)


def build_sweep_summary(mode_df: pd.DataFrame, voltage_v: float) -> pd.DataFrame:
    """Build payload/interval sweep comparison table.

    Uses the base ESPNOW TX/RX (4_1/4_2) as the 16B@1000ms reference
    when no explicit 16B@1000ms data exists.
    """
    sweep_rows = []

    tx_rows = mode_df[mode_df["mode"] == "ESPNOW_TX_PERIODIC"].copy()
    rx_rows = mode_df[mode_df["mode"] == "ESPNOW_RX_IDLE"].copy()

    # Baseline: base ESP-NOW TX/RX without explicit payload (4_1/4_2)
    # These are treated as the ~16B@1000ms reference
    tx_baseline = tx_rows[tx_rows["payload_bytes"].isna()]
    rx_baseline = rx_rows[rx_rows["payload_bytes"].isna()]

    def get_row(df, **filters):
        mask = pd.Series(True, index=df.index)
        for k, v in filters.items():
            mask &= (df[k] == v)
        matches = df[mask]
        return matches.iloc[0] if not matches.empty else None

    def sweep_delta(label, base_row, target_row, base_label, target_label):
        if base_row is None or target_row is None:
            return None
        if base_row.name == target_row.name:
            return None  # same row

        mean_delta = target_row.get("mean_current_mA_mean", np.nan) - base_row.get("mean_current_mA_mean", np.nan)
        pwr_delta = target_row.get("mean_power_mW_mean", np.nan) - base_row.get("mean_power_mW_mean", np.nan)
        peak_delta = target_row.get("max_current_mA_mean", np.nan) - base_row.get("max_current_mA_mean", np.nan)
        base_mean = base_row.get("mean_current_mA_mean", np.nan)
        pct = (mean_delta / base_mean * 100) if base_mean and not np.isnan(base_mean) and base_mean != 0 else np.nan

        # Energy per cycle: mean_power_mW * interval_ms / 1000
        base_interval = base_row.get("interval_ms", np.nan)
        target_interval = target_row.get("interval_ms", np.nan)
        base_interval = 1000.0 if (base_interval is None or np.isnan(base_interval)) else base_interval
        target_interval = 1000.0 if (target_interval is None or np.isnan(target_interval)) else target_interval
        base_energy = base_row.get("mean_power_mW_mean", 0) * (base_interval / 1000.0)
        target_energy = target_row.get("mean_power_mW_mean", 0) * (target_interval / 1000.0)
        energy_delta = target_energy - base_energy if not (np.isnan(base_energy) or np.isnan(target_energy)) else np.nan

        # Energy per bit
        base_payload = base_row.get("payload_bytes", 0)
        target_payload = target_row.get("payload_bytes", 0)
        base_payload = 16 if (base_payload is None or np.isnan(base_payload) or base_payload == 0) else base_payload
        target_payload = 16 if (target_payload is None or np.isnan(target_payload) or target_payload == 0) else target_payload
        base_ebit = (base_energy * 1000) / (base_payload * 8) if base_payload and base_energy and not np.isnan(base_energy) else np.nan
        target_ebit = (target_energy * 1000) / (target_payload * 8) if target_payload and target_energy and not np.isnan(target_energy) else np.nan

        return {
            "comparison": label,
            "base_config": base_label,
            "target_config": target_label,
            "base_mean_current_mA": base_mean,
            "target_mean_current_mA": target_row.get("mean_current_mA_mean", np.nan),
            "mean_current_delta_mA": mean_delta,
            "mean_power_delta_mW": pwr_delta,
            "peak_current_delta_mA": peak_delta,
            "percent_change_mean_current": pct,
            "approximate_delta_energy_per_cycle_mJ": energy_delta,
            "base_energy_per_bit_uJ": base_ebit,
            "target_energy_per_bit_uJ": target_ebit,
        }

    def make_comparisons(mode_label, base, target_rows):
        for _, target in target_rows.iterrows():
            # Don't compare baseline to itself
            if base is not None and target.name != base.name:
                payload = target.get("payload_bytes", "?")
                if payload is None or np.isnan(payload):
                    continue
                interval = target.get("interval_ms", "?")
                if interval is None or np.isnan(interval):
                    interval = 1000
                payload_int = int(payload)
                interval_int = int(interval)
                label = f"{mode_label} {payload_int}B@{interval_int}ms vs baseline"
                r = sweep_delta(label, base, target,
                                f"baseline (~16B@1000ms)",
                                f"{payload_int}B@{interval_int}ms")
                if r:
                    sweep_rows.append(r)

    # TX sweeps
    if not tx_baseline.empty:
        baseline = tx_baseline.iloc[0]
        tx_var = tx_rows[tx_rows["payload_bytes"].notna()]
        make_comparisons("TX", baseline, tx_var)

    # RX sweeps
    if not rx_baseline.empty:
        baseline = rx_baseline.iloc[0]
        rx_var = rx_rows[rx_rows["payload_bytes"].notna()]
        make_comparisons("RX", baseline, rx_var)

    return pd.DataFrame(sweep_rows)


def build_findings_md(measurements: list, mode_df: pd.DataFrame,
                      comparison_df: pd.DataFrame, sweep_df: pd.DataFrame,
                      parse_df: pd.DataFrame, run_df: pd.DataFrame) -> str:
    """Generate power_findings.md content."""
    lines = []
    lines.append("# PPK2 Power Findings\n")
    lines.append(f"Generated from {len(measurements)} measurement folders.\n")

    # Inventory
    total_runs = sum(len(m["runs"]) for m in measurements)
    parsed = len(parse_df[parse_df["parse_status"] == "OK"])
    failed = len(parse_df[parse_df["parse_status"] != "OK"])
    lines.append("## Dataset Inventory\n")
    lines.append(f"- Measurement folders: {len(measurements)}")
    lines.append(f"- Total runs discovered: {total_runs}")
    lines.append(f"- Runs parsed successfully: {parsed}")
    lines.append(f"- Parse failures: {failed}")
    lines.append("")

    # Active-mode baseline table
    lines.append("## Active-Mode Baseline Table\n")
    lines.append("| Mode | Role | Mean (mA) | Median (mA) | P95 (mA) | Max (mA) | Mean Power (mW) |")
    lines.append("|------|------|-----------|-------------|----------|----------|-----------------|")
    for _, row in mode_df.iterrows():
        lines.append(
            f"| {row.get('mode', '')} | {row.get('role', '')} "
            f"| {row.get('mean_current_mA_mean', np.nan):.2f} "
            f"| {row.get('median_current_mA_mean', np.nan):.2f} "
            f"| {row.get('p95_current_mA_mean', np.nan):.2f} "
            f"| {row.get('max_current_mA_mean', np.nan):.2f} "
            f"| {row.get('mean_power_mW_mean', np.nan):.2f} |"
        )
    lines.append("")

    # Payload/interval sweep table
    if not sweep_df.empty:
        lines.append("## Payload/Interval Sweep Table\n")
        lines.append("| Comparison | Base Mean (mA) | Target Mean (mA) | Delta (mA) | % Change |")
        lines.append("|------------|----------------|------------------|------------|----------|")
        for _, row in sweep_df.iterrows():
            lines.append(
                f"| {row.get('comparison', '')} "
                f"| {row.get('base_mean_current_mA', np.nan):.2f} "
                f"| {row.get('target_mean_current_mA', np.nan):.2f} "
                f"| {row.get('mean_current_delta_mA', np.nan):.2f} "
                f"| {row.get('percent_change_mean_current', np.nan):.1f}% |"
            )
        lines.append("")

    # Key findings
    lines.append("## Key Findings\n")

    # LED delta
    if not comparison_df.empty and "comparison" in comparison_df.columns:
        led_rows = comparison_df[comparison_df["comparison"].str.contains("LED", na=False)]
        if not led_rows.empty:
            r = led_rows.iloc[0]
            lines.append(f"- **LED delta**: {r.get('mean_current_delta_mA', np.nan):.2f} mA "
                         f"({r.get('percent_change_mean_current', np.nan):.1f}%) "
                         f"IDLE_LED_WHITE vs IDLE_LED_OFF")

        # Model loop delta
        model_rows = comparison_df[comparison_df["comparison"].str.contains("MODEL", na=False)]
        if not model_rows.empty:
            r = model_rows.iloc[0]
            lines.append(f"- **Model loop delta**: {r.get('mean_current_delta_mA', np.nan):.2f} mA "
                         f"({r.get('percent_change_mean_current', np.nan):.1f}%) "
                         f"MODEL_LOOP vs IDLE_LED_OFF")

    # ESP-NOW TX/RX baseline
    esp_tx_rows = mode_df[mode_df["mode"] == "ESPNOW_TX_PERIODIC"]
    esp_rx_rows = mode_df[mode_df["mode"] == "ESPNOW_RX_IDLE"]
    if not esp_tx_rows.empty:
        for _, r in esp_tx_rows.iterrows():
            pb = r.get("payload_bytes", None)
            im = r.get("interval_ms", None)
            if pb is None or np.isnan(pb):
                cfg = "baseline"
            else:
                cfg = f"{int(pb)}B@{int(im)}ms"
            lines.append(f"- **ESP-NOW TX** {cfg}: "
                        f"mean={r.get('mean_current_mA_mean', np.nan):.2f} mA, "
                        f"max={r.get('max_current_mA_mean', np.nan):.2f} mA")
    if not esp_rx_rows.empty:
        for _, r in esp_rx_rows.iterrows():
            pb = r.get("payload_bytes", None)
            if pb is None or np.isnan(pb):
                cfg = "baseline"
            else:
                cfg = f"{int(pb)}B"
            lines.append(f"- **ESP-NOW RX** {cfg}: "
                        f"mean={r.get('mean_current_mA_mean', np.nan):.2f} mA, "
                        f"max={r.get('max_current_mA_mean', np.nan):.2f} mA")

    # CW-Gossip overhead
    if not comparison_df.empty and "comparison" in comparison_df.columns:
        cw_tx = comparison_df[comparison_df["comparison"].str.contains("CW_GOSSIP_TX", na=False)]
        cw_rx = comparison_df[comparison_df["comparison"].str.contains("CW_GOSSIP_RX", na=False)]
        if not cw_tx.empty:
            r = cw_tx.iloc[0]
            lines.append(f"- **CW-Gossip TX overhead**: {r.get('mean_current_delta_mA', np.nan):.2f} mA "
                         f"({r.get('percent_change_mean_current', np.nan):.1f}%) vs raw ESP-NOW TX")
        if not cw_rx.empty:
            r = cw_rx.iloc[0]
            lines.append(f"- **CW-Gossip RX overhead**: {r.get('mean_current_delta_mA', np.nan):.2f} mA "
                         f"({r.get('percent_change_mean_current', np.nan):.1f}%) vs raw ESP-NOW RX")
    else:
        cw_tx = mode_df[mode_df["mode"] == "CW_GOSSIP_TX"]
        cw_rx = mode_df[mode_df["mode"] == "CW_GOSSIP_RX"]
        if not cw_tx.empty:
            lines.append(f"- **CW-Gossip TX**: mean={cw_tx.iloc[0].get('mean_current_mA_mean', np.nan):.2f} mA")
        if not cw_rx.empty:
            lines.append(f"- **CW-Gossip RX**: mean={cw_rx.iloc[0].get('mean_current_mA_mean', np.nan):.2f} mA")

    # Payload scaling
    if not sweep_df.empty:
        lines.append("")
        lines.append("- **Payload scaling observations**:")
        for _, row in sweep_df.iterrows():
            if "64B" in str(row.get("comparison", "")) or "128B" in str(row.get("comparison", "")):
                lines.append(f"  - {row.get('comparison', '')}: "
                            f"delta={row.get('mean_current_delta_mA', np.nan):.2f} mA, "
                            f"{row.get('percent_change_mean_current', np.nan):.1f}%")

    # Interval scaling
    if not sweep_df.empty:
        lines.append("- **Interval scaling observations**:")
        for _, row in sweep_df.iterrows():
            if "500ms" in str(row.get("comparison", "")):
                lines.append(f"  - {row.get('comparison', '')}: "
                            f"delta={row.get('mean_current_delta_mA', np.nan):.2f} mA, "
                            f"{row.get('percent_change_mean_current', np.nan):.1f}%")

    # TX peak current
    if not esp_tx_rows.empty:
        max_peak = esp_tx_rows["max_current_mA_mean"].max()
        lines.append(f"- **TX peak current observation**: max observed = {max_peak:.2f} mA")

    lines.append("")
    lines.append("## Claim Boundary\n")
    lines.append("- No sleep-mode claim.")
    lines.append("- No BLE/UDP/TCP claim.")
    lines.append("- No energy-saving claim.")
    lines.append("- Current evidence is 2-node ESP32-S3 active-mode PPK2 evidence.")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Analyze PPK2 directory")
    parser.add_argument("--raw-root", required=True, help="Root directory with measurement folders")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--voltage", type=float, default=3.3, help="Supply voltage (V)")
    parser.add_argument("--warmup-s", type=float, default=10.0, help="Warmup seconds to discard")
    parser.add_argument("--record-s", type=float, default=60.0, help="Recording window seconds")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Discovering measurements under {args.raw_root}...")
    measurements = discover_measurements(args.raw_root)
    print(f"Found {len(measurements)} measurement folders")

    total_runs = sum(len(m["runs"]) for m in measurements)
    print(f"Found {total_runs} total runs")

    # Build inventory
    inventory = build_inventory(measurements)
    inventory.to_csv(out_dir / "measurement_inventory.csv", index=False)
    print(f"Wrote measurement_inventory.csv ({len(inventory)} rows)")

    # Analyze all runs
    print("Analyzing CSV files...")
    run_df, parse_df = analyze_all(measurements, args.voltage, args.warmup_s, args.record_s)

    run_df.to_csv(out_dir / "run_summary.csv", index=False)
    print(f"Wrote run_summary.csv ({len(run_df)} rows)")

    parse_df.to_csv(out_dir / "parse_report.csv", index=False)
    print(f"Wrote parse_report.csv ({len(parse_df)} rows)")

    parsed_ok = len(parse_df[parse_df["parse_status"] == "OK"])
    parsed_fail = len(parse_df[parse_df["parse_status"] != "OK"])
    print(f"Parse results: {parsed_ok} OK, {parsed_fail} failed")

    # Mode summary
    mode_df = build_mode_summary(run_df)
    mode_df.to_csv(out_dir / "mode_summary.csv", index=False)
    print(f"Wrote mode_summary.csv ({len(mode_df)} rows)")

    # Comparison summary
    comparison_df = build_comparison_summary(mode_df)
    comparison_df.to_csv(out_dir / "comparison_summary.csv", index=False)
    print(f"Wrote comparison_summary.csv ({len(comparison_df)} rows)")

    # Sweep summary
    sweep_df = build_sweep_summary(mode_df, args.voltage)
    sweep_df.to_csv(out_dir / "sweep_summary.csv", index=False)
    print(f"Wrote sweep_summary.csv ({len(sweep_df)} rows)")

    # Findings report
    findings = build_findings_md(measurements, mode_df, comparison_df, sweep_df,
                                 parse_df, run_df)
    with open(out_dir / "power_findings.md", "w", encoding="utf-8") as f:
        f.write(findings)
    print("Wrote power_findings.md")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
