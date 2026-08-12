#!/usr/bin/env python3
"""Run or render the bounded N0 host resource screen."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from autorole.models.n0_resource_screen import build_dry_plan, run_screen


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "runs" / "n0" / "_exploratory"


def _prepare_output(target: Path) -> tuple[int, str]:
    lexical_target = Path(os.path.abspath(os.fspath(target)))
    lexical_root = Path(os.path.abspath(os.fspath(OUTPUT_ROOT)))
    if lexical_target.parent != lexical_root or lexical_target.suffix != ".json":
        raise ValueError("--out must be one JSON file directly under runs/n0/_exploratory")
    if lexical_target.name in {"", ".", ".."}:
        raise ValueError("--out filename is invalid")
    flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    current = os.open(ROOT, flags)
    try:
        for component in ("runs", "n0", "_exploratory"):
            try:
                os.mkdir(component, 0o700, dir_fd=current)
            except FileExistsError:
                pass
            following = os.open(component, flags, dir_fd=current)
            os.close(current); current = following
        try:
            os.stat(lexical_target.name, dir_fd=current, follow_symlinks=False)
        except FileNotFoundError:
            return current, lexical_target.name
        raise FileExistsError("resource-screen output already exists")
    except BaseException:
        os.close(current)
        raise


def _write_output(parent_fd: int, name: str, text: str) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(name, flags, 0o600, dir_fd=parent_fd)
    try:
        view = memoryview(text.encode("utf-8"))
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("short resource-screen output write")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    os.fsync(parent_fd)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.dry_run and args.out is not None:
        parser.error("dry-run is write-free and does not accept --out")
    if not args.dry_run and args.out is None:
        parser.error("execution requires a create-once --out under runs/n0/_exploratory")
    output_handle = None
    try:
        if args.out is not None:
            output_handle = _prepare_output(args.out)
        payload = build_dry_plan() if args.dry_run else run_screen()
        text = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
        if output_handle is not None:
            _write_output(*output_handle, text)
    except (FileExistsError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    finally:
        if output_handle is not None:
            os.close(output_handle[0])
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
