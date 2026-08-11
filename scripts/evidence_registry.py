#!/usr/bin/env python3
"""Validate or append one immutable entry to the compact evidence registry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.experiment.evidence_registry import (
    DEFAULT_REGISTRY,
    DEFAULT_SCHEMA,
    EvidenceRegistryError,
    add_record_once,
    audit_local_artifacts,
    load_record,
    load_registry,
    local_audit_passed,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate", help="validate schema and registry")
    validate.add_argument("--check-local", action="store_true")
    validate.add_argument("--workspace-root", type=Path, default=ROOT)

    add = subparsers.add_parser("add", help="append one new evidence ID exactly once")
    add.add_argument("--record", type=Path, required=True)
    add.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()
    try:
        if args.command == "validate":
            registry = load_registry(args.registry, schema_path=args.schema)
            report = {
                "schema": registry["schema"],
                "registry_id": registry["registry_id"],
                "record_count": len(registry["records"]),
                "registry_valid": True,
            }
            exit_code = 0
            if args.check_local:
                audit = audit_local_artifacts(registry, workspace_root=args.workspace_root)
                report["local_audit"] = audit
                report["local_audit_passed"] = local_audit_passed(audit)
                exit_code = 0 if report["local_audit_passed"] else 1
            print(json.dumps(report, indent=2, sort_keys=True))
            raise SystemExit(exit_code)

        if not args.dry_run and (
            args.registry.absolute() != DEFAULT_REGISTRY
            or args.schema.absolute() != DEFAULT_SCHEMA
        ):
            raise EvidenceRegistryError(
                "non-dry add may update only the canonical tracked registry and schema"
            )
        record = load_record(args.record)
        updated = add_record_once(
            args.registry,
            record,
            schema_path=args.schema,
            dry_run=args.dry_run,
            workspace_root=None if args.dry_run else ROOT,
        )
        print(
            json.dumps(
                {
                    "dry_run": args.dry_run,
                    "record_count": len(updated["records"]),
                    "record_id": record.get("id"),
                    "registry": str(args.registry),
                    "registry_valid": True,
                },
                indent=2,
                sort_keys=True,
            )
        )
    except EvidenceRegistryError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
