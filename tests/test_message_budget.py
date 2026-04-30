"""Tests for message budget calculations."""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import csv

def test_message_budget_csv_exists():
    """message_budget.csv should exist."""
    p = ROOT / "swarm_sense" / "export" / "router" / "message_budget.csv"
    assert p.exists(), f"Expected {p} to exist"

def test_message_budget_csv_content():
    """CSV should have correct columns and values."""
    p = ROOT / "swarm_sense" / "export" / "router" / "message_budget.csv"
    rows = list(csv.DictReader(open(p)))
    schemes = {r["scheme"] for r in rows}
    assert "no_comm" in schemes
    assert "margin_router_metadata" in schemes
    assert "full_logits" in schemes

def test_margin_router_metadata_savings():
    """margin_router_metadata should have ~78.8% savings vs full_logits."""
    p = ROOT / "swarm_sense" / "export" / "router" / "message_budget.csv"
    rows = {r["scheme"]: r for r in csv.DictReader(open(p))}

    margin_row = rows["margin_router_metadata"]
    full_row = rows["full_logits"]

    savings = float(margin_row["saving_vs_full_logits_pct"].rstrip("%"))
    assert 75 <= savings <= 82, f"Expected ~78.8% savings, got {savings}%"

def test_bytes_per_node_calculation():
    """Verify bytes_per_node for margin_router_metadata = 12."""
    p = ROOT / "swarm_sense" / "export" / "router" / "message_budget.csv"
    rows = {r["scheme"]: r for r in csv.DictReader(open(p))}

    margin_row = rows["margin_router_metadata"]
    bpn = int(margin_row["bytes_per_node"])
    assert bpn == 12, f"Expected 12 bytes/node, got {bpn}"