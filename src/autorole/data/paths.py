from __future__ import annotations

import os
from pathlib import Path


DEFAULT_DATA_ROOT = Path("/data/shared/datasets")
USER_DATA_ROOT = Path.home() / "projects/datasets"
LEGACY_DATA_ROOT = Path("/home/appuser/projects/datasets")


def resolve_data_root(path: str | Path | None = None) -> Path:
    candidates = []
    if path:
        candidates.append(Path(path))
    env = os.environ.get("AUTOROLE_DATA_ROOT")
    if env:
        candidates.append(Path(env))
    candidates.extend([DEFAULT_DATA_ROOT, USER_DATA_ROOT, LEGACY_DATA_ROOT])
    for candidate in candidates:
        if candidate.exists():
            if path and Path(path) != candidate and not Path(path).exists():
                print(f"warning: data root {path} does not exist; using {candidate}")
            return candidate
    return Path(path) if path else DEFAULT_DATA_ROOT


def dataset_dir(data_root: str | Path | None, *names: str) -> Path:
    root = resolve_data_root(data_root)
    lower_map = {p.name.lower(): p for p in root.iterdir()} if root.exists() else {}
    for name in names:
        direct = root / name
        if direct.exists():
            return direct
        hit = lower_map.get(name.lower())
        if hit is not None:
            return hit
    return root / names[0]
