"""Prepared single recovery transfer; requires a NEW explicit owner reply."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.data.acquire_gas_full_archive import acquire
from scripts.data.audit_sensorscope_metadata import establish_resources, resource_gate


def validate_recovery_authorization(authorization, prior, partial_path):
    if (authorization.get("source") != "explicit_owner_reply"
            or authorization.get("scope") != "uci251_one_recovery_8GiB_7200s_after_terminal_timeout"
            or not authorization.get("quoted_reply")
            or authorization.get("additional_attempts_authorized") != 1
            or authorization.get("maximum_cumulative_body_bytes") != 9 << 30):
        raise ValueError("a new explicit recovery authorization is required")
    if (prior.get("complete") is not False or prior.get("attempts") != 1
            or prior.get("retained_bytes") != 319815680
            or prior.get("sha256") != "7c32604b2a8b3a995bbe039b3ec5aba051a3aa9c7380d4a50c93211d0d2f8fd9"):
        raise ValueError("prior terminal transfer identity does not match")
    if Path(partial_path).stat().st_size != prior["retained_bytes"]:
        raise ValueError("original partial artifact was not preserved")
    with Path(partial_path).open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != prior["sha256"]:
            raise ValueError("original partial artifact hash changed")
    # Includes at most one unfinished socket read from the first timeout.
    if prior["retained_bytes"] + (1 << 20) + (8 << 30) > 9 << 30:
        raise ValueError("cumulative authorized body cap would be exceeded")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--prior-result", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    # Reserving this evidence path is also the one-attempt launcher guard.
    with args.result.open("x") as evidence:
        json.dump({"status": "preflight_no_additional_request_yet"}, evidence)
        evidence.flush()
        os.fsync(evidence.fileno())
        try:
            authorization = json.loads(args.authorization.read_text())
            prior = json.loads(args.prior_result.read_text())
            validate_recovery_authorization(authorization, prior, prior["archive_path"])
            if args.destination.resolve() == Path(prior["archive_path"]).resolve():
                raise ValueError("recovery must not overwrite the original partial")
            establish_resources()
            gate = resource_gate()
            result = acquire(args.destination, authorization, socket_timeout_seconds=120)
            result.update(resource_prelaunch=gate, prior_terminal_result=str(args.prior_result),
                          prior_retained_bytes=prior["retained_bytes"],
                          cumulative_application_body_bytes=prior["received_bytes"] + result["received_bytes"],
                          prior_elapsed_seconds=prior["elapsed_seconds"],
                          cumulative_transfer_elapsed_seconds=prior["elapsed_seconds"] + result["elapsed_seconds"],
                          cumulative_full_attempts=2, additional_retry_allowed=False)
        except Exception as error:
            result = {"complete": False, "failure": type(error).__name__ + ": " + str(error),
                      "additional_retry_allowed": False}
        evidence.seek(0)
        json.dump(result, evidence, indent=2, sort_keys=True)
        evidence.write("\n")
        evidence.truncate()
        evidence.flush()
        os.fsync(evidence.fileno())
    raise SystemExit(0 if result["complete"] else 1)


if __name__ == "__main__":
    main()
