from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import re
import subprocess

import yaml


_PORT_RE = re.compile(r"usb-SEGGER_J-Link_([0-9]+)-if00$")
_MSD_RE = re.compile(r"usb-SEGGER_MSD_Volume_([0-9]+)-0:0$")


@dataclass(frozen=True)
class BoardRecord:
    node_id: int
    probe_serial: str
    serial_port: str
    auxiliary_port: str | None
    serial_read_write: bool
    mass_storage_mount: str | None
    mass_storage_writable: bool


@dataclass(frozen=True)
class HardwareInventory:
    expected_count: int
    connected: tuple[BoardRecord, ...]
    missing_configured_serials: tuple[str, ...]
    unconfigured_serials: tuple[str, ...]

    @property
    def complete(self) -> bool:
        return (
            len(self.connected) == self.expected_count
            and not self.missing_configured_serials
            and not self.unconfigured_serials
        )

    def as_dict(self) -> dict:
        return {
            "expected_count": self.expected_count,
            "connected_count": len(self.connected),
            "complete": self.complete,
            "connected": [asdict(board) for board in self.connected],
            "missing_configured_serials": list(self.missing_configured_serials),
            "unconfigured_serials": list(self.unconfigured_serials),
        }


def _ports(by_id: Path) -> dict[str, tuple[Path, Path | None]]:
    ports: dict[str, tuple[Path, Path | None]] = {}
    if not by_id.exists():
        return ports
    for link in sorted(by_id.iterdir()):
        match = _PORT_RE.match(link.name)
        if not match:
            continue
        serial = match.group(1)
        auxiliary_link = by_id / link.name.replace("-if00", "-if02")
        ports[serial] = (
            link.resolve(),
            auxiliary_link.resolve() if auxiliary_link.exists() else None,
        )
    return ports


def _mass_storage_mounts(by_id: Path) -> dict[str, Path]:
    mounts: dict[str, Path] = {}
    if not by_id.exists():
        return mounts
    for link in sorted(by_id.iterdir()):
        match = _MSD_RE.match(link.name)
        if not match:
            continue
        result = subprocess.run(
            ["/usr/bin/findmnt", "-rn", "-S", str(link.resolve()), "-o", "TARGET"],
            check=False,
            capture_output=True,
            text=True,
        )
        targets = [Path(line) for line in result.stdout.splitlines() if line]
        if result.returncode == 0 and targets:
            mounts[match.group(1)] = targets[0]
    return mounts


def discover_boards(
    manifest_path: str | Path,
    by_id: str | Path = "/dev/serial/by-id",
    block_by_id: str | Path = "/dev/disk/by-id",
) -> HardwareInventory:
    manifest = yaml.safe_load(Path(manifest_path).read_text(encoding="utf-8")) or {}
    expected_count = int(manifest.get("expected_count", 0))
    configured = {
        str(entry["probe_serial"]): int(entry["node_id"])
        for entry in manifest.get("nodes", [])
    }
    ports = _ports(Path(by_id))
    mass_storage = _mass_storage_mounts(Path(block_by_id))
    connected = []
    for serial, node_id in sorted(configured.items(), key=lambda item: item[1]):
        if serial not in ports:
            continue
        primary, auxiliary = ports[serial]
        mount = mass_storage.get(serial)
        connected.append(
            BoardRecord(
                node_id=node_id,
                probe_serial=serial,
                serial_port=str(primary),
                auxiliary_port=str(auxiliary) if auxiliary is not None else None,
                serial_read_write=os.access(primary, os.R_OK | os.W_OK),
                mass_storage_mount=str(mount) if mount is not None else None,
                mass_storage_writable=mount is not None and os.access(mount, os.W_OK),
            )
        )
    return HardwareInventory(
        expected_count=expected_count,
        connected=tuple(connected),
        missing_configured_serials=tuple(sorted(set(configured) - set(ports))),
        unconfigured_serials=tuple(sorted(set(ports) - set(configured))),
    )


__all__ = ["BoardRecord", "HardwareInventory", "discover_boards"]
