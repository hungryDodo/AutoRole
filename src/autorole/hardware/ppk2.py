"""Conservative host-side discovery and metadata access for Nordic PPK2."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import re
import time
from typing import Callable, Protocol

import serial


GET_METADATA = b"\x19"
MAX_METADATA_BYTES = 64 * 1024
_PORT_RE = re.compile(
    r"usb-Nordic_Semiconductor_PPK2_(?P<serial>.+)-if(?P<interface>01|03)(?:-port\d+)?$"
)


class _SerialPort(Protocol):
    in_waiting: int

    def read(self, size: int = 1) -> bytes: ...

    def write(self, data: bytes) -> int: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class PPK2Record:
    serial_number: str
    primary_port: str
    auxiliary_port: str | None
    primary_read_write: bool

    def as_dict(self) -> dict:
        return asdict(self)


def discover_ppk2(by_id: str | Path = "/dev/serial/by-id") -> tuple[PPK2Record, ...]:
    """Discover PPK2 VCOM endpoints using stable Linux by-id symlinks."""
    directory = Path(by_id)
    if not directory.exists():
        return ()

    endpoints: dict[str, dict[str, Path]] = {}
    for link in sorted(directory.iterdir()):
        match = _PORT_RE.fullmatch(link.name)
        if match is None:
            continue
        interface = "primary" if match.group("interface") == "01" else "auxiliary"
        endpoints.setdefault(match.group("serial"), {})[interface] = link.resolve()

    records = []
    for serial_number, ports in sorted(endpoints.items()):
        primary = ports.get("primary")
        if primary is None:
            continue
        auxiliary = ports.get("auxiliary")
        records.append(
            PPK2Record(
                serial_number=serial_number,
                primary_port=str(primary),
                auxiliary_port=str(auxiliary) if auxiliary is not None else None,
                primary_read_write=os.access(primary, os.R_OK | os.W_OK),
            )
        )
    return tuple(records)


def parse_metadata(payload: bytes | str) -> dict[str, str]:
    """Parse the PPK2 newline-delimited metadata response without changing values."""
    text = payload.decode("utf-8", errors="replace") if isinstance(payload, bytes) else payload
    fields: dict[str, str] = {}
    ended = False
    for raw_line in text.replace("\r", "").splitlines():
        line = raw_line.strip()
        if line == "END":
            ended = True
            break
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        if key.strip():
            fields[key.strip()] = value.strip()
    if not ended:
        raise ValueError("PPK2 metadata response did not contain END")
    if not fields:
        raise ValueError("PPK2 metadata response contained no fields")
    return fields


def read_metadata(
    port: str | Path,
    timeout_s: float = 1.5,
    serial_factory: Callable[..., _SerialPort] = serial.Serial,
) -> dict[str, str]:
    """Issue only the observed read-only metadata opcode and return its fields.

    Nordic does not publish this as a stable public automation API. The bounded request is
    intentionally isolated here so an incompatible PPK2 firmware fails without enabling DUT
    power or starting a measurement.
    """
    if timeout_s <= 0:
        raise ValueError("timeout_s must be positive")
    connection = serial_factory(str(port), baudrate=9600, timeout=min(timeout_s, 0.1))
    response = bytearray()
    deadline = time.monotonic() + timeout_s
    try:
        connection.write(GET_METADATA)
        while time.monotonic() < deadline:
            waiting = max(1, int(connection.in_waiting))
            chunk = connection.read(waiting)
            if chunk:
                response.extend(chunk)
                if len(response) > MAX_METADATA_BYTES:
                    raise ValueError("PPK2 metadata response exceeded safety bound")
                if b"\nEND" in response or response.rstrip().endswith(b"END"):
                    return parse_metadata(bytes(response))
        raise TimeoutError(f"PPK2 metadata timed out after {timeout_s:.2f}s")
    finally:
        connection.close()


__all__ = [
    "GET_METADATA",
    "PPK2Record",
    "discover_ppk2",
    "parse_metadata",
    "read_metadata",
]
