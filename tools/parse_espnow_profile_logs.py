#!/usr/bin/env python3
import argparse, csv, re
from pathlib import Path

def parse_file(p):
    text = Path(p).read_text(errors="ignore") if Path(p).exists() else ""
    return {
        "log_path": str(p),
        "n_lines": len(text.splitlines()),
        "send_count": len(re.findall(r"SEND|ESP_NOW_SEND|LED_EVENT_SEND", text, re.I)),
        "recv_count": len(re.findall(r"RECV|ESP_NOW_RECV|LED_EVENT_RECV", text, re.I)),
        "router_count": len(re.findall(r"ROUTE|router", text, re.I)),
        "error_count": len(re.findall(r"ERROR|FAIL|CRC_FAIL|DECODE_FAIL", text, re.I)),
        "invoke_us": ",".join(re.findall(r"invoke_us[=: ]+([0-9]+)", text)),
        "free_heap": ",".join(re.findall(r"free_heap(?:_before|_after)?[=: ]+([0-9]+)", text)),
    }

ap = argparse.ArgumentParser()
ap.add_argument("--glob", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

files = list(Path(".").glob(args.glob))
rows = [parse_file(p) for p in files]
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w", newline="") as f:
    fieldnames = ["log_path", "n_lines", "send_count", "recv_count", "router_count", "error_count", "invoke_us", "free_heap"]
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader(); w.writerows(rows)
print("parsed", len(rows))
