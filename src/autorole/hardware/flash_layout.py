"""Strict Flash layout manifests and Zephyr build layout evidence."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Mapping

import yaml

from autorole.utils.provenance import file_evidence


LAYOUT_SCHEMA = "autorole.flash-layout.v1"
SINGLE_PROFILE = "single_image_no_ota"
OTA_PROFILE = "dual_slot_ota"


@dataclass(frozen=True)
class Region:
    offset: int
    size_bytes: int

    @property
    def end(self) -> int:
        return self.offset + self.size_bytes

    def as_dict(self) -> dict[str, int]:
        return {
            "offset": self.offset,
            "end_exclusive": self.end,
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True)
class FlashLayout:
    layout_id: str
    board_target: str
    physical_flash: Region
    single_application: Region
    bootloader: Region | None = None
    primary: Region | None = None
    secondary: Region | None = None
    storage: Region | None = None
    metadata_reserved_bytes_per_slot: int | None = None
    image_header_bytes: int | None = None

    @property
    def has_dual_slot(self) -> bool:
        return all(
            region is not None
            for region in (self.bootloader, self.primary, self.secondary, self.storage)
        ) and self.metadata_reserved_bytes_per_slot is not None


class _UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep: bool = False):
        self.flatten_mapping(node)
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in result:
                raise ValueError(f"duplicate YAML key: {key!r}")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def _strict_json(path: Path) -> dict[str, Any]:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key!r}")
            result[key] = value
        return result

    raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    if not isinstance(raw, dict):
        raise ValueError("layout manifest must contain one JSON object")
    return raw


def _keys(record: Mapping[str, Any], required: set[str], context: str) -> None:
    missing = required.difference(record)
    unknown = set(record).difference(required)
    if missing:
        raise ValueError(f"{context} is missing fields: {sorted(missing)}")
    if unknown:
        raise ValueError(f"{context} has unknown fields: {sorted(unknown)}")


def integer(value: Any, field: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    if value < 0 or (positive and value == 0):
        qualifier = "positive" if positive else "non-negative"
        raise ValueError(f"{field} must be {qualifier}")
    return value


def _region(value: Any, field: str) -> Region:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object")
    _keys(value, {"offset", "size_bytes"}, field)
    return Region(
        integer(value["offset"], f"{field}.offset"),
        integer(value["size_bytes"], f"{field}.size_bytes", positive=True),
    )


def validate_layout(layout: FlashLayout) -> None:
    physical = layout.physical_flash
    regions = [("single_application", layout.single_application)]
    for name in ("bootloader", "primary", "secondary", "storage"):
        region = getattr(layout, name)
        if region is not None:
            regions.append((name, region))
    for name, region in regions:
        if region.offset < physical.offset or region.end > physical.end:
            raise ValueError(f"{name} falls outside physical Flash")
    dual = [(name, region) for name, region in regions if name != "single_application"]
    for index, (left_name, left) in enumerate(dual):
        for right_name, right in dual[index + 1 :]:
            if max(left.offset, right.offset) < min(left.end, right.end):
                raise ValueError(f"{left_name} overlaps {right_name}")
    if any(region is not None for region in (layout.bootloader, layout.primary, layout.secondary)):
        if not layout.has_dual_slot:
            raise ValueError("dual-slot layout evidence is incomplete")
        assert layout.primary is not None and layout.secondary is not None
        assert layout.metadata_reserved_bytes_per_slot is not None
        if layout.primary.size_bytes != layout.secondary.size_bytes:
            raise ValueError("primary and secondary slots must have equal sizes")
        if not 0 < layout.metadata_reserved_bytes_per_slot < layout.primary.size_bytes:
            raise ValueError("metadata reserve must be smaller than a slot")
        usable = layout.primary.size_bytes - layout.metadata_reserved_bytes_per_slot
        if layout.image_header_bytes is None or not 0 <= layout.image_header_bytes < usable:
            raise ValueError("image header size is invalid")


def load_layout_manifest(path: str | Path) -> tuple[FlashLayout, dict[str, Any]]:
    source = Path(path).resolve()
    raw = _strict_json(source)
    _keys(
        raw,
        {
            "schema",
            "layout_id",
            "board_target",
            "physical_flash",
            SINGLE_PROFILE,
            OTA_PROFILE,
        },
        "layout manifest",
    )
    if raw["schema"] != LAYOUT_SCHEMA:
        raise ValueError(f"unsupported layout schema: {raw['schema']!r}")
    single = raw[SINGLE_PROFILE]
    dual = raw[OTA_PROFILE]
    if not isinstance(single, Mapping) or not isinstance(dual, Mapping):
        raise ValueError("layout profiles must be objects")
    _keys(single, {"application"}, SINGLE_PROFILE)
    _keys(
        dual,
        {
            "bootloader",
            "primary",
            "secondary",
            "storage",
            "metadata_reserved_bytes_per_slot",
            "image_header_bytes",
        },
        OTA_PROFILE,
    )
    layout = FlashLayout(
        layout_id=str(raw["layout_id"]),
        board_target=str(raw["board_target"]),
        physical_flash=_region(raw["physical_flash"], "physical_flash"),
        single_application=_region(single["application"], f"{SINGLE_PROFILE}.application"),
        bootloader=_region(dual["bootloader"], f"{OTA_PROFILE}.bootloader"),
        primary=_region(dual["primary"], f"{OTA_PROFILE}.primary"),
        secondary=_region(dual["secondary"], f"{OTA_PROFILE}.secondary"),
        storage=_region(dual["storage"], f"{OTA_PROFILE}.storage"),
        metadata_reserved_bytes_per_slot=integer(
            dual["metadata_reserved_bytes_per_slot"],
            f"{OTA_PROFILE}.metadata_reserved_bytes_per_slot",
            positive=True,
        ),
        image_header_bytes=integer(
            dual["image_header_bytes"], f"{OTA_PROFILE}.image_header_bytes"
        ),
    )
    if not layout.layout_id or not layout.board_target:
        raise ValueError("layout_id and board_target must be non-empty")
    validate_layout(layout)
    return layout, file_evidence(source, purpose="flash_layout_manifest")


def dotconfig(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"missing Zephyr configuration: {path}")
    values: dict[str, Any] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# CONFIG_") and line.endswith(" is not set"):
            values[line[2:-11]] = False
            continue
        key, separator, raw = line.partition("=")
        if not separator or not key.startswith("CONFIG_"):
            continue
        if raw == "y":
            values[key] = True
        elif raw == "n":
            values[key] = False
        elif raw.startswith('"') and raw.endswith('"'):
            values[key] = raw[1:-1]
        else:
            try:
                values[key] = int(raw, 0)
            except ValueError:
                values[key] = raw
    return values


def _partitions(dts_path: Path) -> dict[str, Region]:
    text = dts_path.read_text(encoding="utf-8")
    rows: dict[str, Region] = {}
    pattern = re.compile(r"(?ms)^\s*(\w+):\s+partition@[^\s{]+\s*\{(.*?)^\s*\};")
    for match in pattern.finditer(text):
        reg = re.search(
            r"reg\s*=\s*<\s*(0x[0-9a-fA-F]+|\d+)\s+"
            r"(0x[0-9a-fA-F]+|\d+)\s*>;",
            match.group(2),
        )
        if reg is not None:
            rows[match.group(1)] = Region(int(reg.group(1), 0), int(reg.group(2), 0))
    return rows


def sysbuild_domains(build_dir: Path) -> tuple[Path, Path, Path | None]:
    root = build_dir.resolve()
    domains_path = root / "domains.yaml"
    if not domains_path.is_file() and (root.parent / "domains.yaml").is_file():
        domains_path = root.parent / "domains.yaml"
        root = root.parent
    if not domains_path.is_file():
        return root, build_dir.resolve(), None
    raw = yaml.load(domains_path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    if not isinstance(raw, Mapping) or not isinstance(raw.get("domains"), list):
        raise ValueError("invalid sysbuild domains.yaml")
    domain_paths: dict[str, Path] = {}
    for index, row in enumerate(raw["domains"]):
        if not isinstance(row, Mapping) or set(row) != {"name", "build_dir"}:
            raise ValueError(
                f"sysbuild domain row {index} must contain exactly name and build_dir"
            )
        name = row["name"]
        build_path = row["build_dir"]
        if not isinstance(name, str) or not name:
            raise ValueError(f"sysbuild domain row {index} has an invalid name")
        if not isinstance(build_path, str) or not build_path:
            raise ValueError(f"sysbuild domain {name!r} has an invalid build_dir")
        if name in domain_paths:
            raise ValueError(f"duplicate sysbuild domain: {name}")
        domain_paths[name] = Path(build_path).resolve()
    default = str(raw.get("default", ""))
    if default not in domain_paths:
        raise ValueError("sysbuild default domain is missing")
    return root, domain_paths[default], domain_paths.get("mcuboot")


def inspect_zephyr_layout(build_dir: str | Path) -> tuple[FlashLayout, dict[str, Any]]:
    root, app, _ = sysbuild_domains(Path(build_dir))
    config_path = app / "zephyr/.config"
    dts_path = app / "zephyr/zephyr.dts"
    config = dotconfig(config_path)
    physical = Region(
        integer(config.get("CONFIG_FLASH_BASE_ADDRESS"), "CONFIG_FLASH_BASE_ADDRESS"),
        integer(config.get("CONFIG_FLASH_SIZE"), "CONFIG_FLASH_SIZE", positive=True) * 1024,
    )
    partitions = _partitions(dts_path)
    is_ota = config.get("CONFIG_BOOTLOADER_MCUBOOT") is True
    required = ("boot_partition", "slot0_partition", "slot1_partition", "storage_partition")
    if is_ota and any(name not in partitions for name in required):
        raise ValueError("MCUboot build is missing fixed partition evidence")
    layout = FlashLayout(
        layout_id=f"zephyr-build:{root}",
        board_target=str(config.get("CONFIG_BOARD_TARGET", "")),
        physical_flash=physical,
        single_application=physical,
        bootloader=partitions.get("boot_partition") if is_ota else None,
        primary=partitions.get("slot0_partition") if is_ota else None,
        secondary=partitions.get("slot1_partition") if is_ota else None,
        storage=partitions.get("storage_partition") if is_ota else None,
        metadata_reserved_bytes_per_slot=(
            integer(
                config.get("CONFIG_MCUBOOT_UPDATE_FOOTER_SIZE"),
                "CONFIG_MCUBOOT_UPDATE_FOOTER_SIZE",
                positive=True,
            )
            if is_ota
            else None
        ),
        image_header_bytes=(
            integer(config.get("CONFIG_ROM_START_OFFSET"), "CONFIG_ROM_START_OFFSET")
            if is_ota
            else None
        ),
    )
    validate_layout(layout)
    if is_ota:
        assert layout.primary is not None
        actual = (
            integer(config.get("CONFIG_FLASH_LOAD_OFFSET"), "CONFIG_FLASH_LOAD_OFFSET"),
            integer(config.get("CONFIG_FLASH_LOAD_SIZE"), "CONFIG_FLASH_LOAD_SIZE"),
            integer(config.get("CONFIG_ROM_END_OFFSET"), "CONFIG_ROM_END_OFFSET"),
        )
        expected = (
            layout.primary.offset,
            layout.primary.size_bytes,
            layout.metadata_reserved_bytes_per_slot,
        )
        if actual != expected:
            raise ValueError("linker/Kconfig values disagree with the primary slot")
    evidence = {
        "build_root": str(root),
        "application_build_dir": str(app),
        "config": file_evidence(config_path, purpose="zephyr_dotconfig"),
        "devicetree": file_evidence(dts_path, purpose="generated_zephyr_dts"),
        "linker_command": file_evidence(
            app / "zephyr/linker.cmd", purpose="resolved_linker_memory_regions"
        ),
    }
    if (root / "domains.yaml").is_file():
        evidence["sysbuild_domains"] = file_evidence(
            root / "domains.yaml", purpose="sysbuild_domain_map"
        )
    return layout, evidence


def merge_layout_evidence(actual: FlashLayout, declared: FlashLayout) -> FlashLayout:
    if actual.board_target != declared.board_target:
        raise ValueError("build board target disagrees with layout manifest")
    if actual.physical_flash != declared.physical_flash:
        raise ValueError("build physical Flash disagrees with layout manifest")
    if actual.has_dual_slot:
        for field in (
            "bootloader",
            "primary",
            "secondary",
            "storage",
            "metadata_reserved_bytes_per_slot",
            "image_header_bytes",
        ):
            if getattr(actual, field) != getattr(declared, field):
                raise ValueError(f"build {field} disagrees with layout manifest")
    return declared


__all__ = [
    "FlashLayout",
    "LAYOUT_SCHEMA",
    "OTA_PROFILE",
    "Region",
    "SINGLE_PROFILE",
    "dotconfig",
    "inspect_zephyr_layout",
    "integer",
    "load_layout_manifest",
    "merge_layout_evidence",
    "sysbuild_domains",
]
