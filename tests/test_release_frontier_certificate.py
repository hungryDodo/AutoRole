from __future__ import annotations

import base64
import ctypes
import hashlib
import inspect
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

import numpy as np
import pytest

from autorole.hardware.release_frontier_certificate import (
    EXPECTED_CANDIDATE_COUNT,
    EXPECTED_FIT_COUNT,
    EXPECTED_STACK_BYTES,
    EXPECTED_UNIQUE_DENSE_DIMENSION_COUNT,
    EXPECTED_UNIQUE_SHAPE_COUNT,
    KernelVariant,
    FIRMWARE_SOURCE_SHA256,
    certify_release_frontier,
    dense_q7_reference_int32,
    expected_numeric_cases,
    kernel_matrix,
    validate_frontier_reports,
    validate_numeric_matrix,
    _validate_static_ram,
    _validate_build_source_snapshot,
)
import autorole.hardware.release_frontier_host as host


ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = ROOT / "tests/fixtures/release_frontier_v2"
HISTORICAL_SOURCE_ARCHIVE = REPORT_ROOT / "source_snapshot.tar.gz.b64"
HISTORICAL_SOURCE_ARCHIVE_SHA256 = (
    "33ddff648cb2465f90aa6bcb1f9228683ddd6593f5c11145ed0794904db47dfc"
)


@pytest.fixture(scope="session")
def historical_source_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    encoded = b"".join(HISTORICAL_SOURCE_ARCHIVE.read_bytes().split())
    archive = base64.b64decode(encoded, validate=True)
    assert hashlib.sha256(archive).hexdigest() == HISTORICAL_SOURCE_ARCHIVE_SHA256
    destination = tmp_path_factory.mktemp("release-frontier-v2-source")
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as source:
        members = source.getmembers()
        assert sum(member.isfile() for member in members) == 57
        assert all(
            not Path(member.name).is_absolute()
            and ".." not in Path(member.name).parts
            and (member.isfile() or member.isdir())
            for member in members
        )
        source.extractall(destination, members=members, filter="data")
    return destination

CMSIS_SUPPORT = r"""
#pragma once
#include <stdint.h>

static inline int32_t pack_s16(int16_t low, int16_t high) {
  return (int32_t)((uint16_t)low | ((uint32_t)(uint16_t)high << 16));
}

static inline void read_and_pad(const int8_t* source, int32_t* first,
                                int32_t* second) {
  *first = pack_s16((int16_t)source[0], (int16_t)source[1]);
  *second = pack_s16((int16_t)source[2], (int16_t)source[3]);
}

static inline int32_t SMLAD(int32_t left, int32_t right, int32_t sum) {
  return sum + (int16_t)(left & 0xffff) * (int16_t)(right & 0xffff) +
         (int16_t)((uint32_t)left >> 16) * (int16_t)((uint32_t)right >> 16);
}

static inline int arm_nn_mat_mult_nt_t_s8_s32(
    const int8_t* lhs, const int8_t* rhs, int32_t* dst, int32_t lhs_rows,
    int32_t rhs_rows, int32_t rhs_cols, int32_t lhs_offset,
    int32_t dst_idx_offset) {
  for (int32_t row = 0; row < lhs_rows; ++row) {
    for (int32_t column = 0; column < rhs_cols; ++column) {
      int32_t accumulator = 0;
      for (int32_t index = 0; index < rhs_rows; ++index) {
        accumulator +=
            ((int32_t)lhs[row * rhs_rows + index] + lhs_offset) *
            (int32_t)rhs[column * rhs_rows + index];
      }
      dst[row * rhs_cols * dst_idx_offset + column * dst_idx_offset] +=
          accumulator;
    }
  }
  return 0;
}
"""

WRAPPER = r"""
#include <stdint.h>
#include "dense_q7.h"
extern "C" void certificate_dense(
    const int8_t* input, int rows, int input_dim, const int8_t* weight,
    const int8_t* bias, int output_dim, int8_t* output, int relu) {
  autorole_dense_q7_rows(input, rows, input_dim, weight, bias, output_dim,
                         output, relu != 0);
}
extern "C" int certificate_scratch() { return autorole_kernel_scratch_bytes(); }
"""


def _compile_kernel(
    tmp_path: Path,
    variant: KernelVariant,
    source_root: Path,
) -> ctypes.CDLL:
    compiler = shutil.which("g++")
    assert compiler is not None, "release certificate requires g++; skipping is forbidden"
    build = tmp_path / variant.key
    build.mkdir()
    (build / "arm_nnsupportfunctions.h").write_text(CMSIS_SUPPORT, encoding="utf-8")
    wrapper = build / "wrapper.cpp"
    wrapper.write_text(WRAPPER, encoding="utf-8")
    library = build / "libdense.so"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-shared",
            "-fPIC",
            f"-I{build}",
            f"-I{source_root / 'firmware/nrf52840/include'}",
            f"-DAUTOROLE_USE_CMSIS_NN={int(variant.kernel == 'cmsis')}",
            f"-DAUTOROLE_USE_DIRECT_DSP={int(variant.kernel == 'direct')}",
            f"-DAUTOROLE_CMSIS_OUTPUT_TILE={variant.tile}",
            f"-DAUTOROLE_CMSIS_MESSAGE_BATCH={variant.batch}",
            str(wrapper),
            str(source_root / "firmware/nrf52840/src/dense_q7.cpp"),
            "-o",
            str(library),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    loaded = ctypes.CDLL(str(library))
    pointer = ctypes.POINTER(ctypes.c_int8)
    loaded.certificate_dense.argtypes = [
        pointer, ctypes.c_int, ctypes.c_int, pointer, pointer,
        ctypes.c_int, pointer, ctypes.c_int,
    ]
    loaded.certificate_dense.restype = None
    loaded.certificate_scratch.restype = ctypes.c_int
    assert loaded.certificate_scratch() == variant.scratch_bytes
    return loaded


def _case_arrays(case) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    rows, input_dim, output_dim = case.rows, case.dimension.input_dim, case.dimension.output_dim
    if case.pattern == "boundary":
        source = np.asarray([-128, 127, -1, 1, 0, 64, -64], dtype=np.int8)
        inputs = np.resize(source, rows * input_dim).reshape(rows, input_dim)
        weights = np.resize(source[::-1], output_dim * input_dim).reshape(
            output_dim, input_dim
        )
        bias = np.resize(np.asarray([-128, 127, -1, 1], dtype=np.int8), output_dim)
    else:
        rng = np.random.default_rng(case.seed)
        inputs = rng.integers(-16, 17, size=(rows, input_dim), dtype=np.int16).astype(np.int8)
        weights = rng.integers(
            -16, 17, size=(output_dim, input_dim), dtype=np.int16
        ).astype(np.int8)
        bias = rng.integers(-16, 17, size=output_dim, dtype=np.int16).astype(np.int8)
    return (
        np.ascontiguousarray(inputs),
        np.ascontiguousarray(weights),
        np.ascontiguousarray(bias) if case.with_bias else None,
    )


def _run_case(library: ctypes.CDLL, case) -> int:
    inputs, weights, bias = _case_arrays(case)
    output = np.empty((case.rows, case.dimension.output_dim), dtype=np.int8)
    pointer = ctypes.POINTER(ctypes.c_int8)
    library.certificate_dense(
        inputs.ctypes.data_as(pointer),
        case.rows,
        case.dimension.input_dim,
        weights.ctypes.data_as(pointer),
        None if bias is None else bias.ctypes.data_as(pointer),
        case.dimension.output_dim,
        output.ctypes.data_as(pointer),
        int(case.relu),
    )
    expected = dense_q7_reference_int32(inputs, weights, bias=bias, relu=case.relu)
    return int(np.max(np.abs(output.astype(np.int16) - expected.astype(np.int16))))


def test_report_certificate_binds_all_retained_resource_evidence(
    historical_source_root: Path,
) -> None:
    report = validate_frontier_reports(
        REPORT_ROOT,
        source_root=historical_source_root,
    )
    assert report.candidate_count == EXPECTED_CANDIDATE_COUNT == 48
    assert report.fit_count == EXPECTED_FIT_COUNT == 24
    assert report.unique_shape_count == EXPECTED_UNIQUE_SHAPE_COUNT == 16
    assert (
        report.unique_dense_dimension_count
        == EXPECTED_UNIQUE_DENSE_DIMENSION_COUNT
        == 76
    )
    assert report.stack_bytes_by_candidate == (EXPECTED_STACK_BYTES,)
    assert report.minimum_fit_flash_free_bytes == 33196
    assert report.minimum_fit_release_headroom_bytes == 428
    assert report.maximum_fit_static_ram_bytes == 17660
    assert report.workspace_mismatch_count == 0
    assert report.release_fit_mismatch_count == 0


def test_report_hash_or_resource_drift_fails_closed(
    tmp_path: Path,
    historical_source_root: Path,
) -> None:
    copied = tmp_path / "reports"
    shutil.copytree(REPORT_ROOT, copied)
    path = copied / "direct.json"
    path.write_bytes(path.read_bytes().replace(b'"release_budget_fit": true', b'"release_budget_fit": false', 1))
    with pytest.raises(ValueError, match="SHA-256"):
        validate_frontier_reports(copied, source_root=historical_source_root)


def test_active_source_drift_fails_closed() -> None:
    with pytest.raises(ValueError, match="firmware source SHA-256 drifted"):
        validate_frontier_reports(REPORT_ROOT)


def test_stale_retained_report_fails_closed_on_source_drift(
    historical_source_root: Path,
) -> None:
    historical = json.loads((REPORT_ROOT / "scalar.json").read_text())
    source = next(
        row
        for row in historical["build_source_snapshot"]["files"]
        if row["path"] == "firmware/nrf52840/src/int8_nn.cpp"
    )
    source["sha256"] = "90a450" + "0" * 58
    with pytest.raises(ValueError, match="compiled build source drifted"):
        _validate_build_source_snapshot(historical, historical_source_root)


def test_release_certificate_does_not_accept_caller_supplied_zero_diffs() -> None:
    assert "numeric_evidence" not in inspect.signature(certify_release_frontier).parameters
    assert validate_numeric_matrix.__name__ == "validate_numeric_matrix"


def test_pure_numeric_helper_is_not_release_qualification(
    historical_source_root: Path,
) -> None:
    report = validate_frontier_reports(
        REPORT_ROOT,
        source_root=historical_source_root,
    )
    evidence = {
        variant.key: {
            case.key: 0
            for case in expected_numeric_cases(report.dense_dimensions, variant)
        }
        for variant in kernel_matrix()
    }
    numeric = validate_numeric_matrix(report, evidence)
    assert numeric.execution_evidence["release_qualified"] is False


def test_cmsis_source_mutation_fails_before_compile(monkeypatch) -> None:
    original = host._sha
    monkeypatch.setattr(host, "_sha", lambda path: "0" * 64)
    with pytest.raises(ValueError, match="CMSIS-NN source SHA-256 drifted"):
        host._validate_cmsis_sources()
    monkeypatch.setattr(host, "_sha", original)


def test_certificate_requires_real_cmsis_claims(
    historical_source_root: Path,
) -> None:
    report = validate_frontier_reports(
        REPORT_ROOT,
        source_root=historical_source_root,
    )
    assert len(kernel_matrix()) == 8
    assert sum(variant.kernel == "cmsis" for variant in kernel_matrix()) == 6
    assert report.fit_count == EXPECTED_FIT_COUNT
    final = certify_release_frontier(
        REPORT_ROOT,
        source_root=historical_source_root,
    )
    claims = final.numeric.execution_evidence["variant_claims"]
    assert all(claims[key] == "cmsis_nn_real_primitive_host_path" for key in claims if key.startswith("cmsis_"))


def test_patched_zero_executor_cannot_qualify(
    monkeypatch,
    historical_source_root: Path,
) -> None:
    report = validate_frontier_reports(
        REPORT_ROOT,
        source_root=historical_source_root,
    )
    variants = {}
    evidence = {}
    for variant in kernel_matrix():
        evidence[variant.key] = {case.key: 0 for case in expected_numeric_cases(report.dense_dimensions, variant)}
        variants[variant.key] = {
            "compile_exit_code": 0, "run_exit_code": 0, "library_sha256": "fake", "result_sha256": "fake",
            "variant_claim": "cmsis_nn_real_primitive_host_path" if variant.kernel == "cmsis" else "firmware_dense_kernel_host_compile",
            "cmsis_primitive_sha256": host.CMSIS_SOURCE_SHA256["Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8_s32.c"] if variant.kernel == "cmsis" else None,
        }
    case_set = hashlib.sha256("\n".join(sorted(f"{variant.key}:{case.key}" for variant in kernel_matrix() for case in expected_numeric_cases(report.dense_dimensions, variant))).encode()).hexdigest()
    compiler = Path(shutil.which("g++")).resolve()
    fake_execution = {"compiler": {"invocation": shutil.which("g++"), "path": str(compiler), "sha256": hashlib.sha256(compiler.read_bytes()).hexdigest(), "version": "fake", "flags": ["-std=c++17", "-O2", "-shared", "-fPIC"]}, "source_sha256": FIRMWARE_SOURCE_SHA256, "host_shim_sha256": hashlib.sha256(host.HOST_SHIM.encode()).hexdigest(), "case_set_sha256": case_set, "cmsis_source_sha256": host.CMSIS_SOURCE_SHA256, "cmsis_module_head": host.CMSIS_MODULE_HEAD, "variant_claims": {k: v["variant_claim"] for k, v in variants.items()}, "variants": variants}
    monkeypatch.setattr(
        host,
        "execute_numeric_matrix",
        lambda _report, _tmp, *, source_root=None: (evidence, fake_execution),
    )
    with pytest.raises(ValueError, match="compiler version drifted|compiled artifact"):
        certify_release_frontier(
            REPORT_ROOT,
            source_root=historical_source_root,
        )


def test_loaded_library_cannot_replace_canonical_compile_artifact(
    monkeypatch,
    historical_source_root: Path,
) -> None:
    original = host.execute_numeric_matrix

    def poisoned(report, temporary, *, source_root=None):
        evidence, execution = original(
            report,
            temporary,
            source_root=source_root,
        )
        row = execution["variants"]["scalar"]
        library = Path(row["library_path"])
        source = library.parent / "poison.cpp"
        source.write_text('extern "C" int certificate_scratch(){return 0;} extern "C" void certificate_dense(const signed char*,int rows,int,const signed char*,const signed char*,int out,signed char* y,int){for(int i=0;i<rows*out;++i)y[i]=0;}\n', encoding="utf-8")
        subprocess.run(
            ["g++", "-std=c++17", "-O2", "-shared", "-fPIC", str(source), "-o", str(library)],
            check=True,
        )
        row["library_sha256"] = hashlib.sha256(library.read_bytes()).hexdigest()
        return evidence, execution

    monkeypatch.setattr(host, "execute_numeric_matrix", poisoned)
    with pytest.raises(ValueError, match="independent artifact mismatch"):
        certify_release_frontier(
            REPORT_ROOT,
            source_root=historical_source_root,
        )


def test_wrapper_source_cannot_be_substituted_behind_claimed_hash(
    monkeypatch,
    historical_source_root: Path,
) -> None:
    original = host.execute_numeric_matrix

    def poisoned(report, temporary, *, source_root=None):
        evidence, execution = original(
            report,
            temporary,
            source_root=source_root,
        )
        row = execution["variants"]["scalar"]
        wrapper = Path(row["library_path"]).parent / "wrapper.cpp"
        wrapper.write_text("// substituted source\n" + host.WRAPPER, encoding="utf-8")
        subprocess.run(row["command"], check=True, capture_output=True, text=True)
        library = Path(row["library_path"])
        row["library_sha256"] = hashlib.sha256(library.read_bytes()).hexdigest()
        return evidence, execution

    monkeypatch.setattr(host, "execute_numeric_matrix", poisoned)
    with pytest.raises(ValueError, match="wrapper source drifted"):
        certify_release_frontier(
            REPORT_ROOT,
            source_root=historical_source_root,
        )


def test_ram_section_overlap_and_symbol_gap_fail_closed() -> None:
    payload = json.loads((REPORT_ROOT / "scalar.json").read_text())
    candidate = payload["candidates"][0]
    resources = candidate["resources"]
    estimates = candidate["estimates"]
    sections = [row for row in resources["allocated_sections"] if 0x20000000 <= row["address"] < 0x20000000 + 256 * 1024]
    original = sections[1]["address"]
    sections[1]["address"] = sections[0]["address"] + 1
    with pytest.raises(ValueError, match="overlap"):
        _validate_static_ram(candidate, resources, estimates)
    sections[1]["address"] = original
    symbol = resources["largest_ram_symbols"][0]
    original_symbol = symbol["address"]
    symbol["address"] = sections[0]["address"] + sections[0]["bytes"] + 1
    with pytest.raises(ValueError, match="section|outside"):
        _validate_static_ram(candidate, resources, estimates)
    symbol["address"] = original_symbol


def test_full_kernel_tile_batch_matrix_is_zero_lsb_and_release_qualified(
    tmp_path: Path,
    historical_source_root: Path,
) -> None:
    report = validate_frontier_reports(
        REPORT_ROOT,
        source_root=historical_source_root,
    )
    evidence: dict[str, dict[str, int]] = {}
    for variant in kernel_matrix():
        library = _compile_kernel(tmp_path, variant, historical_source_root)
        evidence[variant.key] = {
            case.key: _run_case(library, case)
            for case in expected_numeric_cases(report.dense_dimensions, variant)
        }
    numeric = validate_numeric_matrix(report, evidence)
    final = certify_release_frontier(
        REPORT_ROOT,
        source_root=historical_source_root,
    )
    assert numeric.max_abs_diff_lsb == 0
    assert numeric.variant_count == 8
    assert numeric.case_count == 1976
    assert final.release_qualified is True
    assert final.report.fit_count == 24
