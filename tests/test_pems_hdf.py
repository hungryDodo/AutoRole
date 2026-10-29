"""Tiny synthetic fixtures for the defensive PeMS HDF reader."""
from __future__ import annotations

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from autorole.data import pems_hdf


def _write(path, *, ids=(b"2", b"1"), chunks=None, values=None):
    values = np.asarray([[0.0, np.nan], [np.inf, -1.0], [2.0, -np.inf]], dtype=np.float32) if values is None else values
    with h5py.File(path, "w") as file:
        group = file.create_group("df")
        group.create_dataset("axis0", data=np.asarray(ids, dtype="S8"))
        group.create_dataset("block0_items", data=np.asarray(ids, dtype="S8"))
        group.create_dataset("axis1", data=np.asarray([0, 300_000_000_000, 600_000_000_000], dtype=np.int64))
        group.create_dataset("block0_values", data=values, chunks=chunks)


def test_prefix_retains_hdf_column_order_and_reports_permutation_and_missingness(tmp_path):
    path = tmp_path / "tiny.h5"; _write(path)
    report, values, index, ids = pems_hdf.qualify_prefix(path, ["1", "2"], rows=3)
    assert ids.tolist() == ["2", "1"] and values.shape == (3, 2)
    assert index.tolist() == [0, 300_000_000_000, 600_000_000_000]
    assert report["expected_to_hdf_permutation"] == [1, 0]
    assert report["missingness"]["global"] == {"total": 6, "nan": 1, "posinf": 1, "neginf": 1, "finite": 3, "zero": 1, "finite_nonzero": 2, "finite_negative": 1}
    assert report["missingness"]["per_station"]["2"]["finite_nonzero"] == 1


def test_chunk_that_extends_beyond_prefix_is_rejected_before_value_read(tmp_path):
    path = tmp_path / "chunked.h5"; _write(path, chunks=(2, 2))
    with pytest.raises(pems_hdf.QualificationError, match="outside"):
        pems_hdf.qualify_prefix(path, ["1", "2"], rows=1)


@pytest.mark.parametrize("link_kind", ["soft", "external"])
def test_nonhard_links_are_rejected(tmp_path, link_kind):
    path = tmp_path / "links.h5"; _write(path)
    with h5py.File(path, "a") as file:
        del file["df/axis0"]
        file["df/axis0"] = h5py.SoftLink("/df/block0_items") if link_kind == "soft" else h5py.ExternalLink("other.h5", "/axis0")
    with pytest.raises(pems_hdf.QualificationError, match="hard link"):
        pems_hdf.inspect_metadata(path, ["1", "2"])


def test_object_values_are_rejected_without_decoding(tmp_path):
    path = tmp_path / "object.h5"; _write(path)
    with h5py.File(path, "a") as file:
        del file["df/block0_values"]
        file["df"].create_dataset(
            "block0_values", data=np.asarray([["x", "y"]], dtype=object), dtype=h5py.string_dtype("ascii")
        )
    with pytest.raises(pems_hdf.QualificationError, match="floating"):
        pems_hdf.inspect_metadata(path, ["1", "2"])


def test_coordinate_datasets_are_not_part_of_the_contract(tmp_path):
    path = tmp_path / "extra.h5"; _write(path)
    with h5py.File(path, "a") as file:
        file["df"].create_dataset("coordinates", data=np.zeros((2, 2)))
    with pytest.raises(pems_hdf.QualificationError, match="exactly"):
        pems_hdf.inspect_metadata(path, ["1", "2"])


def test_unsupported_metadata_attributes_are_described_without_object_materialization(tmp_path):
    path = tmp_path / "attributes.h5"; _write(path)
    with h5py.File(path, "a") as file:
        file["df"].attrs["empty"] = h5py.Empty("S1")
        file["df"].attrs["array"] = np.asarray([1, 2], dtype=np.int32)
        file["df"].attrs["reference"] = file["df/block0_values"].ref
    report = pems_hdf.inspect_metadata(path, ["1", "2"])
    attrs = report["group_attrs"]
    assert attrs["empty"]["shape"] is None
    assert attrs["array"]["shape"] == [2]
    assert all(attrs[key]["materialized"] is False for key in ("empty", "array", "reference"))
