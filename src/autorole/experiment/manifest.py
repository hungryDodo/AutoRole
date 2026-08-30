from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import json


SMOKE_PATH_MARKERS = ("smoke", "_smoke")


def is_smoke_path(path: str | Path) -> bool:
    parts = [part.lower() for part in Path(path).parts[-2:]]
    for part in parts:
        if part == "_smoke" or part.startswith("smoke") or part.endswith("_smoke"):
            return True
    return False


def require_smoke_path(path: str | Path) -> None:
    if not is_smoke_path(path):
        raise ValueError(
            f"smoke run output must include one of {SMOKE_PATH_MARKERS}; "
            f"got {path!s}. Use runs/_smoke/... for disposable checks."
        )


def write_run_manifest(out_dir: str | Path, manifest: Dict[str, Any]) -> Path:
    if manifest.get("paper_eligible") is True:
        raise ValueError(
            "legacy run manifests cannot self-declare paper eligibility; "
            "register a separately frozen and validated evidence authority"
        )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        **manifest,
    }
    path = out_dir / "run_manifest.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path
