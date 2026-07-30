from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from elftools.elf.elffile import ELFFile


@dataclass(frozen=True)
class StackUsage:
    function: str
    bytes: int
    qualifier: str
    source: str


def parse_stack_usage_line(line: str) -> StackUsage | None:
    fields = line.rstrip().split("\t")
    if len(fields) != 3:
        return None
    location_and_function, byte_text, qualifier = fields
    try:
        byte_count = int(byte_text)
    except ValueError:
        return None
    match = re.match(r"^(.*:\d+:\d+):(.*)$", location_and_function)
    if match is None:
        return None
    return StackUsage(function=match.group(2), bytes=byte_count, qualifier=qualifier, source=match.group(1))


def read_stack_usage(build_dir: Path) -> list[StackUsage]:
    rows: list[StackUsage] = []
    for path in sorted(build_dir.rglob("*.su")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = parse_stack_usage_line(line)
            if row is not None:
                rows.append(row)
    return sorted(rows, key=lambda row: (-row.bytes, row.function))


def _symbol_rows(elf: ELFFile) -> list[dict[str, Any]]:
    symbol_table = elf.get_section_by_name(".symtab")
    if symbol_table is None:
        return []
    rows = []
    for symbol in symbol_table.iter_symbols():
        size = int(symbol["st_size"])
        if size <= 0:
            continue
        rows.append(
            {
                "name": symbol.name,
                "address": int(symbol["st_value"]),
                "bytes": size,
                "type": symbol["st_info"]["type"],
            }
        )
    return rows


def _absolute_symbol(elf: ELFFile, name: str) -> int | None:
    symbol_table = elf.get_section_by_name(".symtab")
    if symbol_table is None:
        return None
    matches = symbol_table.get_symbol_by_name(name)
    return int(matches[0]["st_value"]) if matches else None


def analyze_firmware(
    build_dir: Path,
    *,
    flash_capacity: int = 1024 * 1024,
    ram_capacity: int = 256 * 1024,
) -> dict[str, Any]:
    build_dir = build_dir.resolve()
    elf_path = build_dir / "zephyr" / "zephyr.elf"
    if not elf_path.is_file():
        raise FileNotFoundError(f"missing Zephyr ELF: {elf_path}")

    with elf_path.open("rb") as stream:
        elf = ELFFile(stream)
        flash_used = _absolute_symbol(elf, "_flash_used")
        ram_used = _absolute_symbol(elf, "_image_ram_size")
        if flash_used is None or ram_used is None:
            raise ValueError("Zephyr linker usage symbols are missing")

        sections = []
        for section in elf.iter_sections():
            flags = int(section["sh_flags"])
            if not (flags & 0x2) or int(section["sh_size"]) == 0:
                continue
            sections.append(
                {
                    "name": section.name,
                    "address": int(section["sh_addr"]),
                    "bytes": int(section["sh_size"]),
                    "writable": bool(flags & 0x1),
                    "nobits": section["sh_type"] == "SHT_NOBITS",
                }
            )

        symbols = _symbol_rows(elf)

    stack_usage = read_stack_usage(build_dir)
    ram_symbols = sorted(
        (row for row in symbols if 0x20000000 <= row["address"] < 0x30000000),
        key=lambda row: (-row["bytes"], row["name"]),
    )
    parameter_symbols = [
        row
        for row in symbols
        if "autorole_" in row["name"] and ("_weight" in row["name"] or "_bias" in row["name"])
    ]
    return {
        "elf": str(elf_path),
        "flash": {
            "used_bytes": flash_used,
            "capacity_bytes": flash_capacity,
            "percent": round(100.0 * flash_used / flash_capacity, 3),
        },
        "ram": {
            "static_used_bytes": ram_used,
            "capacity_bytes": ram_capacity,
            "percent": round(100.0 * ram_used / ram_capacity, 3),
        },
        "exported_parameters": {
            "bytes": sum(row["bytes"] for row in parameter_symbols),
            "symbols": len(parameter_symbols),
        },
        "allocated_sections": sorted(sections, key=lambda row: row["address"]),
        "largest_ram_symbols": ram_symbols[:20],
        "static_stack_frames": [row.__dict__ for row in stack_usage[:20]],
        "notes": [
            "static_used_bytes includes Zephyr, thread reservations, queues, mailboxes, tensors, and padding",
            "static_stack_frames are per-function compiler estimates, not whole-call-chain or runtime high-water values",
            "AR1 MEM telemetry is the acceptance evidence for runtime thread stack high-water",
        ],
    }
