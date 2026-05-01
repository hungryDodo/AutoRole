#!/usr/bin/env python3
"""Parse SwarmSense receiver/sender profiling CSV logs into a summary JSON.

Usage:
    python parse_profile_log.py <receiver_log> [--sender-log <sender_log>] [--out <output.json>]

Accepts both raw CSV lines and ESP-IDF log-prefixed lines (e.g.
``I (12345) swarmsense: CSV_RECV,...``).
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path


_KNOWN_PREFIXES = ["CSV_", "BOOT_METRICS", "TASK_METRICS", "TIMING_METRICS"]


def strip_prefix(line: str) -> str:
    """Strip ESP-IDF log prefix so that known metric lines
    (CSV_*, BOOT_METRICS, TASK_METRICS, TIMING_METRICS) are returned
    without the leading timestamp/tag noise."""
    for prefix in _KNOWN_PREFIXES:
        idx = line.find(prefix)
        if idx >= 0:
            return line[idx:]
    return line


def parse_csv_recv_fields(line: str):
    """Return a dict of parsed fields from a CSV_RECV line, or None."""
    line = strip_prefix(line.strip())
    if not line.startswith("CSV_RECV"):
        return None
    parts = line.split(",")
    # CSV_RECV,seq,node_id,label,confidence_q,margin_q,tx_timestamp_ms,
    #           rx_timestamp_ms,delta_ms,inter_arrival_ms,payload_len,
    #           decode_status,selected_node
    if len(parts) < 13:
        return None
    try:
        return {
            "seq": int(parts[1]),
            "node_id": int(parts[2]),
            "label": parts[3],
            "confidence_q": int(parts[4]),
            "margin_q": int(parts[5]),
            "tx_timestamp_ms": int(parts[6]),
            "rx_timestamp_ms": int(parts[7]),
            "delta_ms": int(parts[8]),
            "inter_arrival_ms": float(parts[9]),
            "payload_len": int(parts[10]),
            "decode_status": parts[11].strip(),
            "selected_node": int(parts[12]),
        }
    except (ValueError, IndexError):
        return None


def parse_receiver_stats(line: str):
    """Return a dict of CSV_RECEIVER_STATS fields, or None.

    Supports both old format (8 fields) and new format (9 fields with
    router_total + router_new_seq).
    """
    line = strip_prefix(line.strip())
    if not line.startswith("CSV_RECEIVER_STATS"):
        return None
    parts = line.split(",")
    try:
        if len(parts) >= 10:
            # New format: CSV_RECEIVER_STATS,total_recv,decode_ok,decode_fail,
            #   seq_gap_count,router_total,router_new_seq,bytes_recv,last_seq,uptime_ms
            return {
                "total_recv": int(parts[1]),
                "decode_ok": int(parts[2]),
                "decode_fail": int(parts[3]),
                "seq_gap_count": int(parts[4]),
                "router_total": int(parts[5]),
                "router_new_seq": int(parts[6]),
                "bytes_recv": int(parts[7]),
                "last_seq": int(parts[8]),
                "uptime_ms": int(parts[9]),
            }
        elif len(parts) >= 9:
            # Old format: CSV_RECEIVER_STATS,total_recv,decode_ok,decode_fail,
            #   seq_gap_count,router_count,bytes_recv,last_seq,uptime_ms
            return {
                "total_recv": int(parts[1]),
                "decode_ok": int(parts[2]),
                "decode_fail": int(parts[3]),
                "seq_gap_count": int(parts[4]),
                "router_total": int(parts[5]),
                "router_new_seq": int(parts[5]),  # same as total for old format
                "bytes_recv": int(parts[6]),
                "last_seq": int(parts[7]),
                "uptime_ms": int(parts[8]),
            }
        else:
            return None
    except (ValueError, IndexError):
        return None


def parse_sender_stats(line: str):
    """Return a dict of CSV_SENDER_STATS fields, or None."""
    line = strip_prefix(line.strip())
    if not line.startswith("CSV_SENDER_STATS"):
        return None
    parts = line.split(",")
    if len(parts) < 7:
        return None
    try:
        return {
            "total_sent": int(parts[1]),
            "send_ok": int(parts[2]),
            "send_fail": int(parts[3]),
            "bytes_sent": int(parts[4]),
            "last_seq": int(parts[5]),
            "uptime_ms": int(parts[6]),
        }
    except (ValueError, IndexError):
        return None


def parse_boot_metrics(line: str):
    """BOOT_METRICS,free_heap,min_free_heap,role,node_id"""
    line = strip_prefix(line.strip())
    if not line.startswith("BOOT_METRICS"):
        return None
    parts = line.split(",")
    if len(parts) < 5:
        return None
    try:
        return {
            "free_heap": int(parts[1]),
            "min_free_heap": int(parts[2]),
            "role": parts[3],
            "node_id": int(parts[4]),
        }
    except (ValueError, IndexError):
        return None


def parse_task_metrics(line: str):
    """TASK_METRICS,task_name,stack_hwm"""
    line = strip_prefix(line.strip())
    if not line.startswith("TASK_METRICS"):
        return None
    parts = line.split(",")
    if len(parts) < 3:
        return None
    try:
        return {"task_name": parts[1], "stack_hwm": int(parts[2])}
    except (ValueError, IndexError):
        return None


def parse_timing_metrics(line: str):
    """TIMING_METRICS,encode_us,decode_us,router_us,send_call_us,total_us"""
    line = strip_prefix(line.strip())
    if not line.startswith("TIMING_METRICS"):
        return None
    parts = line.split(",")
    if len(parts) < 5:
        return None
    try:
        return {
            "encode_us": int(parts[1]),
            "decode_us": int(parts[2]),
            "router_us": int(parts[3]),
            "send_call_us": int(parts[4]),
        }
    except (ValueError, IndexError):
        return None


def _stats(values):
    """Compute mean, std, min, max for a list of numbers."""
    if not values:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    n = len(values)
    mean = sum(values) / n
    if n > 1:
        variance = sum((v - mean) ** 2 for v in values) / (n - 1)
        std = math.sqrt(variance)
    else:
        std = 0.0
    return {
        "mean": round(mean, 3),
        "std": round(std, 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
    }


def analyse(recv_path: str, sender_path: str | None = None) -> dict:
    """Parse a receiver log (and optional sender log) and return summary dict."""

    rows = []
    receiver_stats = None
    boot_metrics = None
    task_metrics_list = []
    timing_list = []

    with open(recv_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            row = parse_csv_recv_fields(line)
            if row is not None:
                rows.append(row)
                continue
            rs = parse_receiver_stats(line)
            if rs is not None:
                receiver_stats = rs
                continue
            bm = parse_boot_metrics(line)
            if bm is not None:
                boot_metrics = bm
                continue
            tm = parse_task_metrics(line)
            if tm is not None:
                task_metrics_list.append(tm)
                continue
            tmm = parse_timing_metrics(line)
            if tmm is not None:
                timing_list.append(tmm)

    sender_stats = None
    if sender_path:
        with open(sender_path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                ss = parse_sender_stats(line)
                if ss is not None:
                    sender_stats = ss

    # --- derive metrics -------------------------------------------------------
    total_recv = len(rows)
    decode_ok = sum(1 for r in rows if r["decode_status"] == "ok")
    decode_fail = total_recv - decode_ok

    # Track first/last seq_id from CSV_RECV rows
    first_seq_seen = rows[0]["seq"] if rows else None
    last_seq_seen = rows[-1]["seq"] if rows else None

    # seq gaps: count missing sequence numbers between consecutive rows
    seq_gaps = 0
    if len(rows) >= 2:
        for i in range(1, len(rows)):
            diff = rows[i]["seq"] - rows[i - 1]["seq"]
            if diff > 1:
                seq_gaps += diff - 1

    # Improved packet loss: use expected range if we have first/last seq
    if first_seq_seen is not None and last_seq_seen is not None:
        # Handle 16-bit wrap: if last >= first, simple; otherwise wrap occurred
        if last_seq_seen >= first_seq_seen:
            expected_packets = last_seq_seen - first_seq_seen + 1
        else:
            # Wrap around 65535 -> 0
            expected_packets = (65536 - first_seq_seen) + last_seq_seen + 1
        if expected_packets > 0:
            packet_loss_estimate = 1.0 - (total_recv / expected_packets)
        else:
            packet_loss_estimate = 0.0
    else:
        expected_packets = 0
        packet_loss_estimate = (
            seq_gaps / (seq_gaps + total_recv) if (seq_gaps + total_recv) > 0 else 0.0
        )

    # Clamp to [0, 1] — can go negative if we received more than expected
    # (e.g. boards running before capture started)
    packet_loss_estimate = max(0.0, min(1.0, packet_loss_estimate))

    inter_arrivals = [r["inter_arrival_ms"] for r in rows if r["inter_arrival_ms"] > 0]
    deltas = [r["delta_ms"] for r in rows]

    if total_recv >= 2:
        duration_ms = float(rows[-1]["rx_timestamp_ms"] - rows[0]["rx_timestamp_ms"])
    else:
        duration_ms = 0.0

    packets_per_second = (
        total_recv / (duration_ms / 1000.0) if duration_ms > 0 else 0.0
    )

    # router_decisions: use receiver_stats if available, else count selected_node changes
    if receiver_stats is not None:
        router_decisions_total = receiver_stats["router_total"]
        router_decisions_new_seq = receiver_stats["router_new_seq"]
    else:
        router_decisions_total = 0
        router_decisions_new_seq = 0
        if len(rows) >= 2:
            for i in range(1, len(rows)):
                if rows[i]["selected_node"] != rows[i - 1]["selected_node"]:
                    router_decisions_total += 1
                    router_decisions_new_seq += 1

    # startup_grace_note: explain if total_recv != expected_packets
    startup_grace_note = ""
    if expected_packets > 0 and total_recv != expected_packets:
        if total_recv > expected_packets:
            startup_grace_note = (
                f"total_recv ({total_recv}) > expected_packets ({expected_packets}); "
                "boards likely started before log capture began"
            )
        else:
            startup_grace_note = (
                f"total_recv ({total_recv}) < expected_packets ({expected_packets}); "
                "some packets were lost or not captured"
            )
    elif expected_packets > 0:
        startup_grace_note = "total_recv matches expected_packets"

    result = {
        "total_recv": total_recv,
        "decode_ok": decode_ok,
        "decode_fail": decode_fail,
        "seq_gaps": seq_gaps,
        "packet_loss_estimate": round(packet_loss_estimate, 4),
        "router_decisions": router_decisions_total,  # backward compat alias
        "router_decisions_total": router_decisions_total,
        "router_decisions_new_seq": router_decisions_new_seq,
        "first_seq_seen": first_seq_seen,
        "last_seq_seen": last_seq_seen,
        "expected_packets": expected_packets,
        "startup_grace_note": startup_grace_note,
        "inter_arrival_ms": _stats(inter_arrivals),
        "delta_ms": _stats(deltas),
        "duration_ms": round(duration_ms, 1),
        "packets_per_second": round(packets_per_second, 2),
    }

    if receiver_stats is not None:
        result["receiver_stats_raw"] = receiver_stats
    if sender_stats is not None:
        result["sender_stats_raw"] = sender_stats

    # --- multi-rate profiling metrics (Phase 3.9) --------------------------------
    if boot_metrics is not None:
        result["boot_metrics"] = boot_metrics
    if task_metrics_list:
        result["task_metrics"] = task_metrics_list
    if timing_list:
        result["timing_summary"] = {
            "encode_us": _stats(
                [t["encode_us"] for t in timing_list if t["encode_us"] > 0]
            ),
            "decode_us": _stats(
                [t["decode_us"] for t in timing_list if t["decode_us"] > 0]
            ),
            "router_us": _stats(
                [t["router_us"] for t in timing_list if t["router_us"] > 0]
            ),
            "send_call_us": _stats(
                [t["send_call_us"] for t in timing_list if t["send_call_us"] > 0]
            ),
        }

    return result


def export_summary_csv(results: list[dict], out_path: str):
    """Write aggregated profiling results to a CSV file.

    Each dict in *results* is the return value of ``analyse()``, optionally
    enriched with ``interval_ms`` and ``payload_bytes`` keys by the caller.

    CSV columns
    -----------
    interval_ms,payload_bytes,duration_s,received,decode_ok,decode_fail,
    seq_gaps,loss_estimate,inter_arrival_mean_ms,inter_arrival_std_ms,
    router_new_seq,mean_encode_us,mean_decode_us,mean_router_us,
    mean_send_call_us,free_heap_min
    """
    fieldnames = [
        "interval_ms",
        "payload_bytes",
        "duration_s",
        "received",
        "decode_ok",
        "decode_fail",
        "seq_gaps",
        "loss_estimate",
        "inter_arrival_mean_ms",
        "inter_arrival_std_ms",
        "router_new_seq",
        "mean_encode_us",
        "mean_decode_us",
        "mean_router_us",
        "mean_send_call_us",
        "free_heap_min",
    ]

    def _r(result: dict, key: str, default=""):
        """Safely extract a value from the result dict."""
        return result.get(key, default)

    def _ts(result: dict, key: str):
        """Extract a timing summary mean value."""
        ts = result.get("timing_summary")
        if ts is None:
            return ""
        stat = ts.get(key)
        if stat is None:
            return ""
        return stat.get("mean", "")

    def _bm(result: dict, key: str):
        """Extract a boot_metrics value."""
        bm = result.get("boot_metrics")
        if bm is None:
            return ""
        return bm.get(key, "")

    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()

        for r in results:
            duration_ms = _r(r, "duration_ms", 0)
            try:
                duration_s = round(float(duration_ms) / 1000.0, 3)
            except (ValueError, TypeError):
                duration_s = ""

            row = {
                "interval_ms": _r(r, "interval_ms", ""),
                "payload_bytes": _r(r, "payload_bytes", ""),
                "duration_s": duration_s,
                "received": _r(r, "total_recv", ""),
                "decode_ok": _r(r, "decode_ok", ""),
                "decode_fail": _r(r, "decode_fail", ""),
                "seq_gaps": _r(r, "seq_gaps", ""),
                "loss_estimate": _r(r, "packet_loss_estimate", ""),
                "inter_arrival_mean_ms": _r(r.get("inter_arrival_ms", {}), "mean", ""),
                "inter_arrival_std_ms": _r(r.get("inter_arrival_ms", {}), "std", ""),
                "router_new_seq": _r(r, "router_decisions_new_seq", ""),
                "mean_encode_us": _ts(r, "encode_us"),
                "mean_decode_us": _ts(r, "decode_us"),
                "mean_router_us": _ts(r, "router_us"),
                "mean_send_call_us": _ts(r, "send_call_us"),
                "free_heap_min": _bm(r, "min_free_heap"),
            }
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(
        description="Parse SwarmSense profiling CSV logs into summary JSON."
    )
    parser.add_argument("receiver_log", help="Path to the receiver log file")
    parser.add_argument(
        "--sender-log", dest="sender_log", default=None, help="Optional sender log file"
    )
    parser.add_argument(
        "--out", dest="out", default=None, help="Output JSON path (default: stdout)"
    )
    args = parser.parse_args()

    result = analyse(args.receiver_log, args.sender_log)

    json_str = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).write_text(json_str + "\n", encoding="utf-8")
    else:
        print(json_str)


if __name__ == "__main__":
    main()
