#!/usr/bin/env python3
"""Dry-run or execute the bounded N0 UCI train/validation proxy screen."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from autorole.train.n0_uci_proxy_contract import build_dry_plan
from autorole.train.n0_uci_proxy_runner import run_screen
from autorole.train.n0_uci_proxy_validation import validate_result


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "runs" / "n0" / "_exploratory"
OUTPUT_NAME = "n0_uci_proxy_quality_screen_v1.json"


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
            os.close(descriptor)
            descriptor = following
        try:
            os.stat(OUTPUT_NAME, dir_fd=descriptor, follow_symlinks=False)
        except FileNotFoundError:
            return descriptor, OUTPUT_NAME
        raise FileExistsError("N0 UCI proxy result already exists")
    except BaseException:
        os.close(descriptor)
        raise


def _write(parent_fd: int, name: str, text: str) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(name, flags, 0o600, dir_fd=parent_fd)
    try:
        payload = memoryview(text.encode("utf-8"))
        while payload:
            count = os.write(descriptor, payload)
            if count <= 0:
                raise OSError("short N0 UCI proxy write")
            payload = payload[count:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    os.fsync(parent_fd)


def _revalidate_output(parent_fd: int, name: str) -> None:
    """Rebind the held parent to its canonical path immediately before create."""

    flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(ROOT, flags)
    try:
        for component in ("runs", "n0", "_exploratory"):
            following = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = following
        held, canonical = os.fstat(parent_fd), os.fstat(descriptor)
        if (held.st_dev, held.st_ino) != (canonical.st_dev, canonical.st_ino):
            raise ValueError("canonical N0 proxy output parent changed during training")
        try:
            os.stat(name, dir_fd=descriptor, follow_symlinks=False)
        except FileNotFoundError:
            return
        raise FileExistsError("N0 UCI proxy result already exists")
    finally:
        os.close(descriptor)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.dry_run and args.out is not None:
        parser.error("dry-run is data-free and write-free")
    if not args.dry_run and args.out is None:
        parser.error("execution requires the exact create-once --out")
    output = None
    try:
        if args.out is not None:
            output = _prepare_output(args.out)
        result = build_dry_plan() if args.dry_run else validate_result(run_screen())
        text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if output is not None:
            _revalidate_output(*output)
            _write(*output, text)
    except (FileExistsError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    finally:
        if output is not None:
            os.close(output[0])
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
