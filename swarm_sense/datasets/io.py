from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np

from .contract import validate_output_schema


def write_windowed_npz(out_dir: Path, dataset_id: str, data: Dict[str, np.ndarray], metadata: Dict[str, object]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    validate_output_schema(data)

    npz_path = out_dir / f"{dataset_id}_windowed.npz"
    np.savez_compressed(npz_path, **data)

    with (out_dir / f"{dataset_id}_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)

    return npz_path
