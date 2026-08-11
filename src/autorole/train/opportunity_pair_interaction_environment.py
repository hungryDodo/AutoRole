"""Deterministic numeric-runtime evidence for the OPPORTUNITY v3 lifecycle."""

from __future__ import annotations

import base64
from importlib.metadata import distribution
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Mapping

import numpy as np

from autorole.train.opportunity_pair_interaction_publication import canonical_sha256
from autorole.utils.provenance import file_evidence


FROZEN_TRAIN_SOURCE_SHA256_BY_GROUP = {
    "S1-ADL1": "2b247432acbe4d3970f052c1e3e7ff8d2fc98ba5c49f95e2a0d63a32c553aab8",
    "S1-ADL2": "cb7951936acb4637e27b3c8c95480341354a93ba90a5cce232526279d2f127ba",
    "S1-ADL3": "118378e10af6bf042a65f7d14234993b9e1229ef12b4dc75afff1a79760f7132",
    "S1-ADL4": "283cf48e4114b4fb05a7def13c29b5497a0e02947ca5855d831fc68b72eec1c8",
    "S1-ADL5": "8519f3a4c09ee10c67215aef53520152355ddadf0d70b5b708998478b0c53a1c",
    "S1-Drill": "26b5e4d9f40243cc64471592bf86a5a282b0bde864b1efcdd5699d5a7f00bf42",
    "S2-ADL1": "38d76a30b49b6fff3dcc77cec676a19de5c252ed14c10b7400b4666997fa7f1f",
    "S2-ADL2": "b30f15e8a1927cd19427e2b1028bc787df06810466fd548523fc6a11e2d01aed",
    "S2-ADL3": "64eca28aa6cefc38e6362510f95d2a770d3a4e6c8b2326fd6608d7c10707240e",
    "S2-ADL4": "25cd0d6eb7e0fd9a9786d213ffdac131f06a5279e24d78ff50b1621a3fa205d1",
    "S2-ADL5": "2300842180e2640aa9512d602c0a7ba6ee1a4ef1999889b34bceb110dc5c5c0d",
    "S2-Drill": "98e7ed170e860457198fd1346f4b284d7ae5983e5de78d3924273ec47fa8e78f",
}

_NUMPY_PROBE = r"""
import json
import sys
import numpy as np
matrix = np.asarray([[2.0, 0.0], [0.0, 3.0]], dtype=np.float64)
np.einsum('ij,jk->ik', matrix, matrix)
np.linalg.eigh(matrix)
np.linalg.solve(matrix, np.ones(2))
np.random.default_rng(0).permutation(8)
np.percentile(matrix, 95.0, method='linear')
origins = {}
for name, module in sys.modules.items():
    spec = getattr(module, '__spec__', None)
    origin = getattr(spec, 'origin', None)
    if (name == 'numpy' or name.startswith('numpy.')) and origin not in (None, 'built-in', 'frozen'):
        origins[name] = origin
print(json.dumps(origins, sort_keys=True))
"""
NUMPY_PROBE_SHA256 = canonical_sha256(_NUMPY_PROBE)


def _record_index(package) -> dict[Path, object]:
    return {
        Path(package.locate_file(item)).resolve(): item
        for item in package.files or ()
        if item.hash is not None and item.hash.mode == "sha256"
    }


def _record_bound_file(path: Path, records: Mapping[Path, object]) -> dict:
    resolved = path.resolve()
    item = records.get(resolved)
    if item is None or item.hash is None or item.size is None:
        raise ValueError(f"NumPy RECORD omits runtime file {resolved}")
    evidence = file_evidence(resolved, purpose="numpy_runtime_file")
    encoded = str(item.hash.value)
    record_sha = base64.urlsafe_b64decode(
        encoded + "=" * (-len(encoded) % 4)
    ).hex()
    if record_sha != evidence["sha256"] or item.size != evidence["size_bytes"]:
        raise ValueError(f"NumPy runtime file differs from RECORD: {resolved}")
    return {
        "file": evidence,
        "record_path": str(item),
        "record_sha256": record_sha,
        "record_size_bytes": item.size,
    }


def _numpy_modules(records: Mapping[Path, object]) -> dict[str, dict]:
    completed = subprocess.run(
        [sys.executable, "-I", "-c", _NUMPY_PROBE],
        check=True,
        capture_output=True,
        text=True,
    )
    origins = json.loads(completed.stdout)
    if not isinstance(origins, dict) or not origins:
        raise ValueError("NumPy runtime closure probe returned no modules")
    return {
        name: _record_bound_file(Path(origin), records)
        for name, origin in sorted(origins.items())
    }


def _linked_blas(modules: Mapping[str, dict], records: Mapping[Path, object]) -> list[dict]:
    libraries: dict[Path, set[str]] = {}
    for name, row in modules.items():
        if name not in {"numpy._core._multiarray_umath", "numpy.linalg._umath_linalg"}:
            continue
        module_path = Path(row["file"]["path"])
        if module_path.suffix == ".py":
            continue
        try:
            output = subprocess.run(
                ["ldd", str(module_path)],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        except (FileNotFoundError, subprocess.CalledProcessError) as error:
            raise ValueError("NumPy BLAS/LAPACK link closure is unavailable") from error
        for line in output.splitlines():
            target = line.partition("=>")[2].strip().partition(" ")[0]
            candidate = Path(target).resolve() if target.startswith("/") else None
            if candidate and candidate.is_file() and any(
                token in candidate.name.lower() for token in ("blas", "lapack")
            ):
                libraries.setdefault(candidate, set()).add(name)
    if not libraries:
        raise ValueError("NumPy runtime closure found no BLAS/LAPACK library")
    return [
        {
            **_record_bound_file(path, records),
            "discovered_from": sorted(origins),
        }
        for path, origins in sorted(libraries.items(), key=lambda item: str(item[0]))
    ]


def numeric_runtime_evidence() -> dict[str, object]:
    """Bind Python, NumPy RECORD, exercised modules and linked numeric libraries."""

    package = distribution("numpy")
    record_path = next(
        (
            Path(package.locate_file(item))
            for item in package.files or ()
            if item.name == "RECORD" and ".dist-info" in str(item)
        ),
        None,
    )
    if record_path is None or not record_path.is_file():
        raise ValueError("NumPy distribution RECORD is unavailable")
    records = _record_index(package)
    modules = _numpy_modules(records)
    required = {
        "numpy",
        "numpy._core._multiarray_umath",
        "numpy.linalg._umath_linalg",
        "numpy.random._generator",
    }
    if not required <= set(modules):
        raise ValueError("NumPy runtime probe omitted required compiled modules")
    numpy_config = np.show_config(mode="dicts")
    payload: dict[str, object] = {
        "schema": "autorole.numeric-runtime.v1",
        "python": {
            "implementation": platform.python_implementation(),
            "version": platform.python_version(),
            "machine": platform.machine(),
            "byteorder": sys.byteorder,
            "executable": file_evidence(sys.executable, purpose="python_executable"),
        },
        "numpy": {
            "version": str(np.__version__),
            "distribution_version": str(package.version),
            "record": file_evidence(record_path, purpose="numpy_distribution_record"),
            "probe_sha256": NUMPY_PROBE_SHA256,
            "module_names": sorted(modules),
            "modules": modules,
            "linked_blas_lapack": _linked_blas(modules, records),
            "config": numpy_config,
            "config_sha256": canonical_sha256(numpy_config),
        },
        "float_dtype": np.dtype("<f8").str,
    }
    if payload["numpy"]["version"] != payload["numpy"]["distribution_version"]:
        raise ValueError("NumPy import and distribution versions disagree")
    payload["sha256"] = canonical_sha256(payload)
    return payload


def _valid_record_bound_file(value: object) -> bool:
    if not isinstance(value, Mapping):
        return False
    file = value.get("file")
    return (
        isinstance(file, Mapping)
        and isinstance(file.get("path"), str)
        and type(file.get("size_bytes")) is int
        and file.get("size_bytes", -1) >= 0
        and isinstance(file.get("sha256"), str)
        and len(file["sha256"]) == 64
        and all(character in "0123456789abcdef" for character in file["sha256"])
        and value.get("record_sha256") == file.get("sha256")
        and value.get("record_size_bytes") == file.get("size_bytes")
        and isinstance(value.get("record_path"), str)
    )


def validate_numeric_runtime_evidence(value: object) -> None:
    """Reject self-consistent-looking plans with an incomplete numeric closure."""

    if not isinstance(value, Mapping) or set(value) != {
        "schema", "python", "numpy", "float_dtype", "sha256"
    }:
        raise ValueError("pair-interaction numeric runtime schema is invalid")
    payload = {key: row for key, row in value.items() if key != "sha256"}
    if (
        value.get("schema") != "autorole.numeric-runtime.v1"
        or value.get("float_dtype") != "<f8"
        or value.get("sha256") != canonical_sha256(payload)
    ):
        raise ValueError("pair-interaction numeric runtime hash is invalid")
    python = value.get("python")
    numpy = value.get("numpy")
    if not isinstance(python, Mapping) or not isinstance(numpy, Mapping):
        raise ValueError("pair-interaction numeric runtime is incomplete")
    modules = numpy.get("modules")
    linked = numpy.get("linked_blas_lapack")
    executable = python.get("executable")
    record = numpy.get("record")
    required = {
        "numpy", "numpy._core._multiarray_umath",
        "numpy.linalg._umath_linalg", "numpy.random._generator",
    }
    if (
        set(python) != {"implementation", "version", "machine", "byteorder", "executable"}
        or not isinstance(executable, Mapping)
        or not isinstance(executable.get("path"), str)
        or type(executable.get("size_bytes")) is not int
        or not isinstance(executable.get("sha256"), str)
        or not isinstance(record, Mapping)
        or not isinstance(record.get("path"), str)
        or type(record.get("size_bytes")) is not int
        or not isinstance(record.get("sha256"), str)
        or numpy.get("version") != numpy.get("distribution_version")
        or numpy.get("probe_sha256") != NUMPY_PROBE_SHA256
        or not isinstance(modules, Mapping)
        or numpy.get("module_names") != sorted(modules)
        or not required <= set(modules)
        or not isinstance(linked, list)
        or not linked
        or numpy.get("config_sha256") != canonical_sha256(numpy.get("config"))
        or not all(_valid_record_bound_file(row) for row in modules.values())
        or not all(
            _valid_record_bound_file(row)
            and isinstance(row.get("discovered_from"), list)
            and bool(row["discovered_from"])
            and set(row["discovered_from"]) <= set(modules)
            for row in linked
        )
    ):
        raise ValueError("pair-interaction NumPy runtime closure is incomplete")


__all__ = [
    "FROZEN_TRAIN_SOURCE_SHA256_BY_GROUP",
    "NUMPY_PROBE_SHA256",
    "numeric_runtime_evidence",
    "validate_numeric_runtime_evidence",
]
