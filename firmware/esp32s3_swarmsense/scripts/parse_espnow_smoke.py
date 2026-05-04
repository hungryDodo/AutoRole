#!/usr/bin/env python3
"""Parse sender/receiver monitor logs into ESP-NOW smoke metrics CSV."""
import argparse, re, csv, sys
from pathlib import Path

def parse_log(path):
    if not Path(path).exists():
        return {}
    text = Path(path).read_text(errors="ignore")
    return {
        "exists": True,
        "size_bytes": len(text),
        "send_events": len(re.findall(r'SEND\b|CSV_SEND|ESP.NOW.*send', text, re.I)),
        "recv_events": len(re.findall(r'RECV\b|CSV_RECV|ESP.NOW.*recv', text, re.I)),
        "pass_seen": "PASS" in text or "ESPNOW_OK" in text,
        "crc_ok": 0 if "CRC" not in text else len(re.findall(r'CRC_OK|CRC.*OK', text, re.I)),
        "decode_ok": len(re.findall(r'decode.*ok|decode.*PASS', text, re.I)),
        "router_seen": len(re.findall(r'ROUTER|selected_node', text, re.I)),
        "errors": len(re.findall(r'ERROR|FAIL|WARN|timeout', text, re.I)),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sender-log", required=True)
    ap.add_argument("--receiver-log", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    s = parse_log(args.sender_log)
    r = parse_log(args.receiver_log)

    combined = {
        "sender_log_exists": s.get("exists", False),
        "receiver_log_exists": r.get("exists", False),
        "sender_bytes": s.get("size_bytes", 0),
        "receiver_bytes": r.get("size_bytes", 0),
        "sender_send_events": s.get("send_events", 0),
        "receiver_recv_events": r.get("recv_events", 0),
        "pass_seen": s.get("pass_seen", False) or r.get("pass_seen", False),
        "receiver_router_events": r.get("router_seen", 0),
        "receiver_decode_ok": r.get("decode_ok", 0),
        "total_errors": s.get("errors", 0) + r.get("errors", 0),
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in combined.items():
            w.writerow([k, v])

    print(f"Parsed: {combined}")
    print(f"Output: {args.out}")

if __name__ == "__main__":
    main()
