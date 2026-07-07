#!/usr/bin/env python3
"""Analyze PPK2 power measurements from index CSV and optional raw CSVs.

Reads a measurement index, optionally parses raw PPK2 CSV files,
and generates run/mode/comparison summaries plus a findings report.
"""

import argparse
import csv
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def parse_current_value(val: str) -> float:
    """Parse a current value that may be in mA or A, return mA."""
    if val is None or str(val).strip() == "":
        return float("nan")
    s = str(val).strip()
    # Match patterns like "0.52 A", "150 mA", "150", "74.99"
    m = re.match(r"^([0-9.]+)\s*(A|mA|ua|uA)?$", s, re.IGNORECASE)
    if not m:
        return float("nan")
    num = float(m.group(1))
    unit = (m.group(2) or "").lower()
    if unit == "a":
        return num * 1000.0
    elif unit == "ua":
        return num / 1000.0
    # Default: mA (no unit or explicit mA)
    return num


def parse_raw_ppk2_csv(csv_path: str, warmup_s: float, record_s: float):
    """Parse a raw PPK2 CSV. Returns dict with stats or None on failure.

    Format: Timestamp(ms),Current(uA)
    """
    try:
        path = Path(csv_path)
        if not path.exists():
            return None, f"file_not_found: {csv_path}"

        # Read in chunks to handle large files
        chunks = pd.read_csv(
            path,
            sep=",",
            engine="c",
            dtype={"Timestamp(ms)": float, "Current(uA)": float},
            on_bad_lines="skip",
            chunksize=500_000,
        )

        all_ts = []
        all_cur = []
        for chunk in chunks:
            cols = list(chunk.columns)
            # Find current column
            cur_col = None
            ts_col = None
            for c in cols:
                cl = c.strip().lower()
                if "current" in cl or "cur" in cl:
                    cur_col = c
                if "time" in cl or "ts" in cl or "timestamp" in cl:
                    ts_col = c
            if cur_col is None:
                # Try second column
                if len(cols) >= 2:
                    cur_col = cols[1]
                else:
                    return None, f"no_current_column: {cols}"
            if ts_col is None:
                if len(cols) >= 1:
                    ts_col = cols[0]

            ts_data = chunk[ts_col].dropna().values if ts_col else np.array([])
            cur_data = chunk[cur_col].dropna().values

            # Convert uA to mA
            cur_data = cur_data / 1000.0

            all_ts.append(ts_data)
            all_cur.append(cur_data)

        if not all_cur:
            return None, "empty_file"

        ts_arr = np.concatenate(all_ts) if all_ts and len(all_ts[0]) > 0 else np.array([])
        cur_arr = np.concatenate(all_cur)

        if len(cur_arr) == 0:
            return None, "no_data"

        # Apply warmup/record windowing if time column available
        if len(ts_arr) == len(cur_arr) and len(ts_arr) > 0:
            # Timestamp is in ms
            t_start = ts_arr[0]
            warmup_end = t_start + warmup_s * 1000.0
            record_end = warmup_end + record_s * 1000.0

            mask = (ts_arr >= warmup_end) & (ts_arr < record_end)
            if mask.sum() > 0:
                cur_arr = cur_arr[mask]
            else:
                # Fallback: skip first N samples proportional to warmup
                total_t = ts_arr[-1] - ts_arr[0]
                if total_t > 0:
                    warmup_frac = warmup_s * 1000.0 / total_t
                    skip_idx = int(len(cur_arr) * warmup_frac)
                    record_end_frac = (warmup_s + record_s) * 1000.0 / total_t
                    end_idx = min(int(len(cur_arr) * record_end_frac), len(cur_arr))
                    cur_arr = cur_arr[skip_idx:end_idx]

        if len(cur_arr) == 0:
            return None, "no_data_after_windowing"

        return {
            "mean_current_mA": float(np.mean(cur_arr)),
            "peak_current_mA": float(np.max(cur_arr)),
            "min_current_mA": float(np.min(cur_arr)),
            "std_current_mA": float(np.std(cur_arr)),
            "sample_count": len(cur_arr),
        }, None

    except Exception as e:
        return None, str(e)


def infer_role(mode: str) -> str:
    m = mode.upper()
    if "_TX" in m or "SENDER" in m:
        return "sender"
    if "_RX" in m or "RECEIVER" in m:
        return "receiver"
    return "none"


def infer_payload(notes: str):
    """Return (payload_bytes, interval_ms) from notes or (None, None)."""
    if not notes or str(notes).strip() == "":
        return None, None
    s = str(notes).strip()
    # Match "16B @ 1s", "13B @ 1s", "16B @ 500ms"
    m = re.search(r"(\d+)\s*B\s*@\s*([\d.]+)\s*(s|ms)", s, re.IGNORECASE)
    if m:
        payload = int(m.group(1))
        interval_val = float(m.group(2))
        unit = m.group(3).lower()
        interval_ms = interval_val * 1000 if unit == "s" else interval_val
        return payload, int(interval_ms)
    return None, None


def main():
    parser = argparse.ArgumentParser(description="Analyze PPK2 power measurements")
    parser.add_argument("--index", required=True, help="Path to ppk2_measurement_index.csv")
    parser.add_argument("--out", required=True, help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    index_path = Path(args.index)
    if not index_path.exists():
        print(f"ERROR: Index file not found: {index_path}", file=sys.stderr)
        sys.exit(1)

    # Read index with auto-delimiter detection
    with open(index_path, "r") as f:
        sample = f.read(4096)
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t;|")
        sep = dialect.delimiter
    except csv.Error:
        sep = ","

    df_index = pd.read_csv(index_path, sep=sep)
    df_index.columns = [c.strip() for c in df_index.columns]

    # Normalize current columns
    df_index["mean_current_mA"] = df_index["mean_current"].apply(parse_current_value)
    df_index["max_current_mA"] = df_index["max_current"].apply(parse_current_value)
    df_index["voltage_v"] = pd.to_numeric(df_index["voltage_v"], errors="coerce")

    # Parse raw CSVs
    raw_results = []
    parse_report_rows = []

    for _, row in df_index.iterrows():
        mode = str(row["mode"]).strip()
        run = int(row["run"])
        warmup_s = float(row["warmup_s"]) if pd.notna(row["warmup_s"]) else 10.0
        record_s = float(row["record_s"]) if pd.notna(row["record_s"]) else 60.0
        csv_path = str(row.get("ppk2_csv_path", "")).strip()
        notes = str(row.get("notes", "")).strip()

        stats, error = parse_raw_ppk2_csv(csv_path, warmup_s, record_s)

        if stats is not None:
            raw_results.append({
                "mode": mode, "run": run,
                "mean_current_mA": stats["mean_current_mA"],
                "peak_current_mA": stats["peak_current_mA"],
                "min_current_mA": stats["min_current_mA"],
                "std_current_mA": stats["std_current_mA"],
                "sample_count": stats["sample_count"],
                "source": "raw_csv",
                "error": "",
            })
            parse_report_rows.append({
                "mode": mode, "run": run, "ppk2_csv_path": csv_path,
                "status": "ok", "sample_count": stats["sample_count"],
                "mean_current_mA": round(stats["mean_current_mA"], 2),
                "error": "",
            })
        else:
            # Fallback to index values
            raw_results.append({
                "mode": mode, "run": run,
                "mean_current_mA": float(row["mean_current_mA"]),
                "peak_current_mA": float(row["max_current_mA"]),
                "min_current_mA": float("nan"),
                "std_current_mA": float("nan"),
                "sample_count": 0,
                "source": "index_fallback",
                "error": str(error),
            })
            parse_report_rows.append({
                "mode": mode, "run": run, "ppk2_csv_path": csv_path,
                "status": "fallback", "sample_count": 0,
                "mean_current_mA": round(float(row["mean_current_mA"]), 2),
                "error": str(error),
            })

    # --- raw_csv_parse_report.csv ---
    df_parse = pd.DataFrame(parse_report_rows)
    df_parse.to_csv(out_dir / "raw_csv_parse_report.csv", index=False)

    # --- Build run summary ---
    run_rows = []
    for i, (_, idx_row) in enumerate(df_index.iterrows()):
        raw = raw_results[i]
        mode = str(idx_row["mode"]).strip()
        notes = str(idx_row.get("notes", "")).strip()
        payload_bytes, interval_ms = infer_payload(notes)

        run_rows.append({
            "mode": mode,
            "run": int(idx_row["run"]),
            "role": infer_role(mode),
            "payload_bytes": payload_bytes if payload_bytes else "",
            "interval_ms": interval_ms if interval_ms else "",
            "voltage_v": float(idx_row["voltage_v"]),
            "mean_current_mA": round(raw["mean_current_mA"], 4),
            "peak_current_mA": round(raw["peak_current_mA"], 4),
            "min_current_mA": round(raw["min_current_mA"], 4) if not np.isnan(raw["min_current_mA"]) else "",
            "std_current_mA": round(raw["std_current_mA"], 4) if not np.isnan(raw["std_current_mA"]) else "",
            "avg_power_mW": round(float(idx_row["voltage_v"]) * raw["mean_current_mA"], 4),
            "peak_power_mW": round(float(idx_row["voltage_v"]) * raw["peak_current_mA"], 4),
            "source": raw["source"],
            "raw_csv_path": str(idx_row.get("ppk2_csv_path", "")).strip(),
            "screenshot_path": str(idx_row.get("screenshot_path", "")).strip(),
        })

    df_run = pd.DataFrame(run_rows)
    df_run.to_csv(out_dir / "run_summary.csv", index=False)

    # --- Mode summary ---
    mode_groups = df_run.groupby("mode")
    mode_rows = []
    for mode, grp in mode_groups:
        mean_vals = pd.to_numeric(grp["mean_current_mA"], errors="coerce")
        peak_vals = pd.to_numeric(grp["peak_current_mA"], errors="coerce")
        avg_pwr = pd.to_numeric(grp["avg_power_mW"], errors="coerce")
        peak_pwr = pd.to_numeric(grp["peak_power_mW"], errors="coerce")

        mode_rows.append({
            "mode": mode,
            "runs": len(grp),
            "mean_current_mA_mean": round(float(mean_vals.mean()), 4),
            "mean_current_mA_std": round(float(mean_vals.std()), 4),
            "peak_current_mA_mean": round(float(peak_vals.mean()), 4),
            "peak_current_mA_max": round(float(peak_vals.max()), 4),
            "avg_power_mW_mean": round(float(avg_pwr.mean()), 4),
            "avg_power_mW_std": round(float(avg_pwr.std()), 4),
            "peak_power_mW_mean": round(float(peak_pwr.mean()), 4),
            "peak_power_mW_max": round(float(peak_pwr.max()), 4),
        })

    df_mode = pd.DataFrame(mode_rows).sort_values("mode")
    df_mode.to_csv(out_dir / "mode_summary.csv", index=False)

    # --- Comparison summary ---
    # Build idle baseline
    idle_row = df_mode[df_mode["mode"] == "IDLE_LED_OFF"]
    if len(idle_row) == 0:
        print("WARNING: No IDLE_LED_OFF baseline found", file=sys.stderr)
        idle_mean_cur = 0.0
        idle_mean_pwr = 0.0
    else:
        idle_mean_cur = float(idle_row["mean_current_mA_mean"].iloc[0])
        idle_mean_pwr = float(idle_row["avg_power_mW_mean"].iloc[0])

    comparison_pairs = [
        ("IDLE_LED_WHITE", "IDLE_LED_OFF"),
        ("MODEL_LOOP", "IDLE_LED_OFF"),
        ("ESPNOW_TX_PERIODIC", "IDLE_LED_OFF"),
        ("ESPNOW_RX_PERIODIC", "IDLE_LED_OFF"),
        ("CW_GOSSIP_TX_PERIODIC", "ESPNOW_TX_PERIODIC"),
        ("CW_GOSSIP_RX_PERIODIC", "ESPNOW_RX_PERIODIC"),
    ]

    comp_rows = []
    for mode_a, mode_b in comparison_pairs:
        row_a = df_mode[df_mode["mode"] == mode_a]
        row_b = df_mode[df_mode["mode"] == mode_b]
        if len(row_a) == 0 or len(row_b) == 0:
            comp_rows.append({
                "mode": mode_a, "baseline": mode_b,
                "mean_current_mA_a": "", "mean_current_mA_b": "",
                "delta_current_vs_idle_mA": "", "delta_power_vs_idle_mW": "",
                "relative_current_vs_idle_pct": "",
                "approx_delta_energy_per_cycle_mJ": "",
                "approx_delta_energy_per_bit_uJ": "",
                "note": "missing_mode",
            })
            continue

        a_cur = float(row_a["mean_current_mA_mean"].iloc[0])
        b_cur = float(row_b["mean_current_mA_mean"].iloc[0])
        a_pwr = float(row_a["avg_power_mW_mean"].iloc[0])
        b_pwr = float(row_b["avg_power_mW_mean"].iloc[0])
        v = 3.3  # voltage

        delta_cur = a_cur - idle_mean_cur
        delta_pwr = a_pwr - idle_mean_pwr
        rel_cur = (delta_cur / idle_mean_cur * 100) if idle_mean_cur > 0 else 0

        # Get payload/interval for communication modes
        mode_runs = df_run[df_run["mode"] == mode_a]
        payload_bytes = None
        interval_ms = None
        if len(mode_runs) > 0:
            pb = mode_runs["payload_bytes"].iloc[0]
            im = mode_runs["interval_ms"].iloc[0]
            if pb != "" and pb is not None:
                payload_bytes = int(pb)
            if im != "" and im is not None:
                interval_ms = int(im)

        energy_cycle = ""
        energy_bit = ""
        # Use delta between this mode and its specific baseline for cycle energy
        pair_delta_pwr = a_pwr - b_pwr
        if interval_ms and payload_bytes:
            energy_cycle = round(pair_delta_pwr * interval_ms / 1000.0, 4)
            bits = payload_bytes * 8
            if bits > 0:
                energy_bit = round(energy_cycle * 1000.0 / bits, 4)

        comp_rows.append({
            "mode": mode_a,
            "baseline": mode_b,
            "mean_current_mA_a": round(a_cur, 4),
            "mean_current_mA_b": round(b_cur, 4),
            "delta_current_vs_idle_mA": round(delta_cur, 4),
            "delta_power_vs_idle_mW": round(delta_pwr, 4),
            "relative_current_vs_idle_pct": round(rel_cur, 2),
            "approx_delta_energy_per_cycle_mJ": energy_cycle,
            "approx_delta_energy_per_bit_uJ": energy_bit,
            "note": "",
        })

    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(out_dir / "comparison_summary.csv", index=False)

    # --- power_findings.md ---
    raw_parsed_count = sum(1 for r in raw_results if r["source"] == "raw_csv")
    fallback_count = sum(1 for r in raw_results if r["source"] == "index_fallback")
    total_runs = len(raw_results)

    if raw_parsed_count == total_runs:
        csv_status = "YES"
    elif raw_parsed_count > 0:
        csv_status = "PARTIAL"
    else:
        csv_status = "NO"

    def get_mode_delta(mode_name, baseline_name):
        """Get delta current and power for a mode vs baseline."""
        row_a = df_mode[df_mode["mode"] == mode_name]
        row_b = df_mode[df_mode["mode"] == baseline_name]
        if len(row_a) == 0 or len(row_b) == 0:
            return None, None
        dc = float(row_a["mean_current_mA_mean"].iloc[0]) - float(row_b["mean_current_mA_mean"].iloc[0])
        dp = float(row_a["avg_power_mW_mean"].iloc[0]) - float(row_b["avg_power_mW_mean"].iloc[0])
        return round(dc, 2), round(dp, 2)

    led_dc, led_dp = get_mode_delta("IDLE_LED_WHITE", "IDLE_LED_OFF")
    model_dc, model_dp = get_mode_delta("MODEL_LOOP", "IDLE_LED_OFF")
    etx_dc, etx_dp = get_mode_delta("ESPNOW_TX_PERIODIC", "IDLE_LED_OFF")
    erx_dc, erx_dp = get_mode_delta("ESPNOW_RX_PERIODIC", "IDLE_LED_OFF")
    cgtx_dc, cgtx_dp = get_mode_delta("CW_GOSSIP_TX_PERIODIC", "ESPNOW_TX_PERIODIC")
    cgrx_dc, cgrx_dp = get_mode_delta("CW_GOSSIP_RX_PERIODIC", "ESPNOW_RX_PERIODIC")

    # Find TX peak
    tx_modes = df_run[df_run["role"] == "sender"]
    tx_peak = float(tx_modes["peak_current_mA"].max()) if len(tx_modes) > 0 else 0

    def fmt_delta(dc, dp):
        if dc is None:
            return "N/A"
        sign_c = "+" if dc >= 0 else ""
        sign_p = "+" if dp >= 0 else ""
        return f"{sign_c}{dc} mA / {sign_p}{dp} mW"

    md = f"""# PPK2 Power Analysis — Active-Mode Measurements

## Input

- Index: `{index_path}`
- Raw CSV parsed: {csv_status} ({raw_parsed_count}/{total_runs} runs)
- Fallback rows: {fallback_count}
- Voltage: 3.3 V (all runs)

## Run Summary

{df_run[["mode","run","mean_current_mA","peak_current_mA","avg_power_mW","source"]].to_markdown(index=False)}

## Mode Summary

{df_mode.to_markdown(index=False)}

## Comparisons (vs IDLE_LED_OFF baseline unless noted)

{df_comp[["mode","baseline","delta_current_vs_idle_mA","delta_power_vs_idle_mW","relative_current_vs_idle_pct"]].to_markdown(index=False)}

## Key Findings

- **LED white** adds {fmt_delta(led_dc, led_dp)} over idle.
- **Model loop** adds {fmt_delta(model_dc, model_dp)} over idle.
- **ESP-NOW TX** adds {fmt_delta(etx_dc, etx_dp)} over idle.
- **ESP-NOW RX** adds {fmt_delta(erx_dc, erx_dp)} over idle.
- **CW-Gossip TX** overhead vs raw ESP-NOW TX: {fmt_delta(cgtx_dc, cgtx_dp)}.
- **CW-Gossip RX** overhead vs raw ESP-NOW RX: {fmt_delta(cgrx_dc, cgrx_dp)}.
- **TX peak current** is the highest transient at ~{round(tx_peak, 1)} mA.

## Claim Boundary

- Do not claim energy saving.
- Current data covers active-mode 2-node measurements only.
- Sleep modes, BLE, UDP, TCP are not measured.
"""

    (out_dir / "power_findings.md").write_text(md)

    print(f"Analysis complete. Outputs in {out_dir}")
    print(f"  Raw CSV parsed: {csv_status} ({raw_parsed_count}/{total_runs})")
    print(f"  Fallback rows: {fallback_count}")
    print(f"  Modes: {len(df_mode)}")
    print(f"  Comparisons: {len(df_comp)}")


if __name__ == "__main__":
    main()
