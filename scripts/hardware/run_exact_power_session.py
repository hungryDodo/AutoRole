#!/usr/bin/env python3
"""Plan or execute one hash-bound exact-model PPK2 service capture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from autorole.hardware.exact_power_session import (
    execute_session,
    load_exact_power_session,
    session_commands,
)
from autorole.hardware.inventory import discover_boards
from autorole.hardware.ppk2 import discover_ppk2


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BOARDS = ROOT / "configs/hardware/nrf52840_nodes.yaml"
DEFAULT_OPENOCD = Path.home() / ".cache/autorole/openocd/xpack-openocd-0.12.0-7"


def _live_binding(args: argparse.Namespace, session) -> tuple[str, dict[str, object]]:
    inventory = discover_boards(args.boards, args.by_id, args.block_by_id)
    matches = [
        board
        for board in inventory.connected
        if board.node_id == session.node_id and board.probe_serial == session.probe_serial
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"node {session.node_id}/probe {session.probe_serial} is not uniquely connected"
        )
    ppk_matches = [
        record
        for record in discover_ppk2(args.by_id)
        if record.serial_number == session.ppk2_serial
    ]
    if len(ppk_matches) != 1:
        raise RuntimeError(f"PPK2 {session.ppk2_serial} is not uniquely connected")
    ppk = ppk_matches[0]
    if not ppk.primary_read_write:
        raise PermissionError(f"PPK2 port is not readable/writable: {ppk.primary_port}")
    return ppk.primary_port, {
        "connected_node_count": len(inventory.connected),
        "node_id": matches[0].node_id,
        "probe_serial": matches[0].probe_serial,
        "ppk2_serial": ppk.serial_number,
        "ppk2_port": ppk.primary_port,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contract",
        type=Path,
        required=True,
        help="Explicit operator-reviewed session file; no historical contract is active by default.",
    )
    parser.add_argument("--boards", type=Path, default=DEFAULT_BOARDS)
    parser.add_argument("--by-id", type=Path, default=Path("/dev/serial/by-id"))
    parser.add_argument("--block-by-id", type=Path, default=Path("/dev/disk/by-id"))
    parser.add_argument("--openocd-root", type=Path, default=DEFAULT_OPENOCD)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--confirm-fixed-wiring", action="store_true")
    args = parser.parse_args()
    try:
        session = load_exact_power_session(args.contract)
        ppk_port, live = _live_binding(args, session)
        commands = session_commands(
            session,
            ppk_port=ppk_port,
            openocd_root=args.openocd_root,
        )
        plan = {
            "schema": "autorole.exact-power-session-plan",
            "schema_version": 1,
            "dry_run": not args.execute,
            "session": session.as_dict(),
            "live_binding": live,
            "commands": commands,
            "shutdown_guarantee": "PPK2 output-off before and after every execution path",
        }
        if not args.execute:
            print(json.dumps(plan, indent=2, sort_keys=True))
            return 0
        if not args.confirm_fixed_wiring:
            raise RuntimeError("execution requires --confirm-fixed-wiring")
        result = execute_session(session, commands, ppk_port=ppk_port)
        print(json.dumps({**plan, "dry_run": False, "result": result}, indent=2, sort_keys=True))
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
