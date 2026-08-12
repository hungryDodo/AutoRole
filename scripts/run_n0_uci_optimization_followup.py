#!/usr/bin/env python3
"""Dry-run the disabled N0 UCI optimization/capacity follow-up."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Sequence

from autorole.train.n0_uci_optimization_followup import (
    OUTPUT_NAME,
    build_dry_plan,
    canonical_bytes,
    source_manifest,
)
from autorole.train.n0_uci_optimization_authority import (
    execute_authorized_followup,
    load_authorized_config,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "runs/n0/_exploratory"


def _prepare_output(target: Path) -> tuple[int, str]:
    lexical_target = Path(os.path.abspath(os.fspath(target)))
    lexical_root = Path(os.path.abspath(os.fspath(OUTPUT_ROOT)))
    if lexical_target != lexical_root / OUTPUT_NAME:
        raise ValueError(f"--out must be exactly runs/n0/_exploratory/{OUTPUT_NAME}")
    flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(ROOT, flags)
    try:
        for component in ("runs", "n0", "_exploratory"):
            try:
                os.mkdir(component, 0o700, dir_fd=descriptor)
            except FileExistsError:
                pass
            following = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor); descriptor = following
        try:
            os.stat(OUTPUT_NAME, dir_fd=descriptor, follow_symlinks=False)
        except FileNotFoundError:
            return descriptor, OUTPUT_NAME
        raise FileExistsError("N0 UCI optimization follow-up result already exists")
    except BaseException:
        os.close(descriptor); raise


def _revalidate_output(parent_fd: int, name: str) -> None:
    flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(ROOT, flags)
    try:
        for component in ("runs", "n0", "_exploratory"):
            following = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor); descriptor = following
        held, current = os.fstat(parent_fd), os.fstat(descriptor)
        if (held.st_dev, held.st_ino) != (current.st_dev, current.st_ino):
            raise ValueError("canonical follow-up output parent changed during execution")
        try:
            os.stat(name, dir_fd=descriptor, follow_symlinks=False)
        except FileNotFoundError:
            return
        raise FileExistsError("N0 UCI optimization follow-up result already exists")
    finally:
        os.close(descriptor)


def _write(parent_fd: int, name: str, text: str) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(name, flags, 0o600, dir_fd=parent_fd)
    try:
        payload = memoryview(text.encode("utf-8"))
        while payload:
            count = os.write(descriptor, payload)
            if count <= 0:
                raise OSError("short follow-up result write")
            payload = payload[count:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    os.fsync(parent_fd)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--execute", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.dry_run:
        if args.out is not None:
            parser.error("dry-run is data-free and write-free")
        result = build_dry_plan()
    else:
        load_authorized_config()
        if args.out is None:
            parser.error("authorized execution requires the exact create-once --out")
        parent_fd, name = _prepare_output(args.out)
        try:
            result = execute_authorized_followup()
            text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
            if canonical_bytes(result["source_closure"]) != canonical_bytes(source_manifest()):
                raise RuntimeError("follow-up source closure changed before publication")
            _revalidate_output(parent_fd, name); _write(parent_fd, name, text)
        finally:
            os.close(parent_fd)
        print(text, end=""); return 0
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
