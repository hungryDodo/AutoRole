#!/usr/bin/env python3
"""Fail closed when an experiment ID or config path is already indexed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from validate_experiment_index import validate_index


ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "EXPERIMENT_INDEX.jsonl"


def _canonical_contract(path: Path, requested_id: str) -> tuple[Path, str]:
    if path.is_absolute():
        candidate = path
    else:
        candidate = ROOT / path
    try:
        resolved = candidate.resolve(strict=True)
        relative = resolved.relative_to(ROOT.resolve()).as_posix()
    except (OSError, ValueError) as error:
        raise RuntimeError("experiment contract must be a repository file") from error
    if candidate.is_symlink() or not resolved.is_file():
        raise RuntimeError("experiment contract must be one regular no-follow file")
    try:
        document = json.loads(
            resolved.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicates,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON token {token}")
            ),
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("experiment contract is not strict UTF-8 JSON") from error
    if not isinstance(document, dict):
        raise RuntimeError("experiment contract must be a JSON object")
    declared = document.get("contract_id", document.get("experiment_id"))
    if declared != requested_id:
        raise RuntimeError(
            f"experiment contract ID mismatch: requested {requested_id}; "
            f"document declares {declared}"
        )
    return resolved, relative


def _reject_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_consumed_namespace(contract_id: str, contract_path: Path) -> None:
    if not contract_id:
        raise RuntimeError("experiment contract ID cannot be empty")
    _resolved, relative = _canonical_contract(contract_path, contract_id)
    validate_index(INDEX)
    with INDEX.open("r", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if (
                row.get("id") == contract_id
                or row.get("contract_id") == contract_id
                or row.get("config") == relative
            ):
                raise RuntimeError(
                    "experiment namespace is terminal and consumed: "
                    f"{contract_id}; indexed row={row.get('id')} "
                    f"status={row.get('status')}"
                )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check the unified index before a non-dry experiment run."
    )
    parser.add_argument("--contract-id", required=True)
    parser.add_argument("--contract-path", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        reject_consumed_namespace(args.contract_id, args.contract_path)
    except (RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(f"namespace_open={args.contract_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
