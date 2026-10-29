"""Narrow, defensive reader for the author-format METR-LA HDF5 export.

It deliberately qualifies structure before decoding the (potentially large) value
matrix.  It is not a general HDF5 or pandas-store reader.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


class QualificationError(ValueError):
    """The file cannot be safely used as the pinned processed-trace input."""


_REQUIRED = ("axis0", "axis1", "block0_items", "block0_values")
_FILTER_IDS = {1, 2, 3}  # deflate, shuffle, fletcher32


def _h5py():
    try:
        import h5py
    except ImportError as error:  # optional dependency until this reader is used
        raise QualificationError("h5py is required for PeMS HDF qualification") from error
    return h5py


def _json_scalar(value: Any) -> Any:
    """Expose only JSON-safe scalar attribute evidence; never deserialize objects."""
    if isinstance(value, bytes):
        return repr(value)
    if isinstance(value, np.generic):
        return _json_scalar(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        raise QualificationError("attribute float is not JSON-safe")
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise QualificationError("attribute is not a safe scalar")


def _attrs(obj: Any) -> dict[str, Any]:
    result = {}
    for key in obj.attrs:
        descriptor = obj.attrs.get_id(key)
        # Describe unsupported metadata without retrieving an object, reference,
        # NULL value or array. None of these attributes is needed to decode the
        # whitelisted numeric axes or values dataset.
        if descriptor.shape != () or descriptor.dtype.kind in {"O", "V"}:
            result[str(key)] = {"dtype": descriptor.dtype.str,
                                "shape": None if descriptor.shape is None else list(descriptor.shape),
                                "materialized": False}
        else:
            result[str(key)] = _json_scalar(obj.attrs[key])
    return result


def _canonical_id(value: Any) -> str:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return str(int(value))
    if isinstance(value, (bytes, np.bytes_)):
        try:
            return bytes(value).decode("ascii").rstrip("\0")
        except UnicodeDecodeError as error:
            raise QualificationError("station IDs must be fixed ASCII") from error
    if isinstance(value, str):
        try:
            value.encode("ascii")
        except UnicodeEncodeError as error:
            raise QualificationError("station IDs must be fixed ASCII") from error
        return value.rstrip("\0")
    raise QualificationError("station IDs must be integer or fixed ASCII")


def _station_ids(dataset: Any) -> list[str]:
    dtype = dataset.dtype
    if dtype.kind not in {"i", "u", "S", "U"} or dtype.kind == "O" or dataset.ndim != 1:
        raise QualificationError("station axis must be one-dimensional integer or fixed ASCII")
    if dtype.kind == "S" and dtype.itemsize == 0:
        raise QualificationError("station axis must use fixed ASCII")
    return [_canonical_id(value) for value in dataset[...]]


def _dataset_layout(dataset: Any) -> dict[str, Any]:
    plist = dataset.id.get_create_plist()
    if dataset.is_virtual or plist.get_external_count():
        raise QualificationError("virtual or external dataset storage is forbidden")
    filters = []
    for index in range(plist.get_nfilters()):
        filter_id, flags, values, name = plist.get_filter(index)
        if filter_id not in _FILTER_IDS:
            raise QualificationError("non-builtin HDF5 filter is forbidden")
        filters.append({"id": int(filter_id), "flags": int(flags), "values": [int(x) for x in values], "name": str(name)})
    if dataset.compression not in (None, "gzip"):
        raise QualificationError("only builtin deflate compression is allowed")
    return {
        "dtype": dataset.dtype.str,
        "shape": [int(x) for x in dataset.shape],
        "chunks": None if dataset.chunks is None else [int(x) for x in dataset.chunks],
        "filters": filters,
        "attrs": _attrs(dataset),
    }


def _hard_dataset(group: Any, name: str, h5py: Any) -> Any:
    link = group.get(name, getlink=True)
    if not isinstance(link, h5py.HardLink):
        raise QualificationError(f"{name} must be a hard link")
    item = group[name]
    if not isinstance(item, h5py.Dataset):
        raise QualificationError(f"{name} must be a dataset")
    return item


def _expected_ids(expected_station_ids: Any) -> list[str]:
    expected = [_canonical_id(value) for value in expected_station_ids]
    if not expected or len(expected) != len(set(expected)):
        raise QualificationError("expected station IDs must be nonempty and unique")
    if len(expected) > 4096:
        raise QualificationError("station count exceeds metadata budget")
    return expected


def inspect_metadata(path: str | Path, expected_station_ids: Any) -> dict[str, Any]:
    """Read only format metadata and coordinate axes, never ``block0_values`` data."""
    h5py = _h5py()
    expected = _expected_ids(expected_station_ids)
    with h5py.File(path, "r") as handle:
        root_keys = list(handle.keys())
        if root_keys != ["df"] or not isinstance(handle.get("df", getlink=True), h5py.HardLink):
            raise QualificationError(f"root must contain exactly hard-linked df group; keys={root_keys!r}")
        group = handle["df"]
        if not isinstance(group, h5py.Group) or set(group.keys()) != set(_REQUIRED):
            raise QualificationError("df must contain exactly the four required datasets")
        datasets = {name: _hard_dataset(group, name, h5py) for name in _REQUIRED}
        layouts = {name: _dataset_layout(dataset) for name, dataset in datasets.items()}
        values = datasets["block0_values"]
        if values.dtype.kind != "f" or values.ndim != 2:
            raise QualificationError("block0_values must be a two-dimensional floating dataset")
        rows, stations = values.shape
        if rows > 2_000_000 or stations > 4096:
            raise QualificationError("values shape exceeds qualification budget")
        axis0 = _station_ids(datasets["axis0"])
        items = _station_ids(datasets["block0_items"])
        if axis0 != items:
            raise QualificationError("block0_items must exactly equal axis0")
        if len(axis0) != stations or len(axis0) != len(expected) or set(axis0) != set(expected):
            raise QualificationError("station IDs are not a bijection with the expected roster")
        axis1 = datasets["axis1"]
        if axis1.dtype.kind != "i" or axis1.dtype.itemsize != 8 or axis1.ndim != 1 or axis1.shape[0] != rows:
            raise QualificationError("axis1 must be a one-dimensional int64 global index")
        raw_index = axis1[...]
        increments = np.diff(raw_index)
        permutation = [axis0.index(identifier) for identifier in expected]
        return {
            "format": "pems_author_hdf_v1",
            "path": str(path),
            "root_keys": root_keys,
            "group_attrs": _attrs(group),
            "datasets": layouts,
            "rows": int(rows),
            "stations": int(stations),
            "station_ids_hdf_order": axis0,
            "expected_to_hdf_permutation": permutation,
            "index": {
                "dtype": axis1.dtype.str,
                "first_raw_int": None if not rows else int(raw_index[0]),
                "last_raw_int": None if not rows else int(raw_index[-1]),
                "duplicate_count": int(np.count_nonzero(increments == 0)),
                "nonpositive_increment_count": int(np.count_nonzero(increments <= 0)),
                "increments_not_300000000000_count": int(np.count_nonzero(increments != 300_000_000_000)),
                "timezone": "undeclared",
            },
        }


def guard_decode_footprint(shape: tuple[int, int] | list[int], chunks: tuple[int, int] | list[int] | None, start: int = 0, stop: int = 288) -> tuple[int, int]:
    """Prove the requested prefix cannot decompress rows outside it."""
    rows = int(shape[0])
    if not (0 <= start <= stop <= rows):
        raise QualificationError("requested rows are outside the values shape")
    if chunks is None:
        return start, stop
    if start != 0 or not chunks or int(chunks[0]) <= 0:
        raise QualificationError("chunked prefix must start at row zero")
    decoded_stop = min(rows, ((stop + int(chunks[0]) - 1) // int(chunks[0])) * int(chunks[0]))
    if decoded_stop > stop:
        raise QualificationError("chunk layout would decode rows outside the protected prefix")
    return 0, decoded_stop


def _counts(values: np.ndarray, station_ids: list[str]) -> dict[str, Any]:
    finite = np.isfinite(values)
    positive_inf = np.isposinf(values)
    negative_inf = np.isneginf(values)
    zero = finite & (values == 0)
    finite_nonzero = finite & ~zero
    def summary(column: np.ndarray, finite_column: np.ndarray, pos: np.ndarray, neg: np.ndarray, zeros: np.ndarray, fnz: np.ndarray) -> dict[str, int]:
        return {"total": int(column.size), "nan": int(np.count_nonzero(np.isnan(column))), "posinf": int(np.count_nonzero(pos)), "neginf": int(np.count_nonzero(neg)), "finite": int(np.count_nonzero(finite_column)), "zero": int(np.count_nonzero(zeros)), "finite_nonzero": int(np.count_nonzero(fnz)), "finite_negative": int(np.count_nonzero(finite_column & (column < 0)))}
    return {
        "global": summary(values, finite, positive_inf, negative_inf, zero, finite_nonzero),
        "per_station": {identifier: summary(values[:, i], finite[:, i], positive_inf[:, i], negative_inf[:, i], zero[:, i], finite_nonzero[:, i]) for i, identifier in enumerate(station_ids)},
        "mask_definition": "finite_nonzero; benchmark eligibility only (caller verifies zero sentinel)",
    }


def qualify_prefix(path: str | Path, expected_station_ids: Any, rows: int = 288) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Qualify and read a protected numeric prefix in original HDF column order."""
    metadata = inspect_metadata(path, expected_station_ids)
    h5py = _h5py()
    with h5py.File(path, "r") as handle:
        values_ds = handle["df/block0_values"]
        start, stop = guard_decode_footprint(values_ds.shape, values_ds.chunks, 0, rows)
        values = values_ds[start:stop, :]
        index = handle["df/axis1"][start:stop]
    station_ids = np.asarray(metadata["station_ids_hdf_order"])
    metadata["prefix_rows"] = int(stop - start)
    metadata["missingness"] = _counts(values, metadata["station_ids_hdf_order"])
    metadata["source_units"] = "unspecified"
    return metadata, values, index, station_ids
