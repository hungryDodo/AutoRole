"""Internal host compilation/execution matrix for release certification."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Mapping, Sequence

import numpy as np

from autorole.hardware.release_frontier_certificate import (
    FIRMWARE_SOURCE_SHA256,
    KernelVariant,
    NumericCase,
    dense_q7_reference_int32,
    expected_numeric_cases,
)


ROOT = Path(__file__).resolve().parents[3]


def _cmsis_root() -> Path:
    configured = os.environ.get("AUTOROLE_CMSIS_NN_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    zephyr_base = os.environ.get("ZEPHYR_BASE")
    if zephyr_base:
        return (Path(zephyr_base).expanduser().resolve().parent / "modules/lib/cmsis-nn")
    return Path.home() / ".cache/autorole/zephyrproject-3.7/modules/lib/cmsis-nn"


CMSIS_ROOT = _cmsis_root()
CMSIS_SOURCE_SHA256 = {
    "Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8_s32.c": "14f6437b97222a7f6f500f915d900748d1a697965b521e87d820ee4557890a00",
    "Include/arm_nnsupportfunctions.h": "e7b19544226149ade3dd96a85f5a11c3980504fd7c273254f01a9a372f2ca6d8",
    "Include/Internal/arm_nn_compiler.h": "a027ed06adff37a27401485f39fd6a6fbc013716739e56be240b014b0bc8a38b",
    "Include/arm_nn_math_types.h": "6752576d4a274c4954ef17a376206895fdf8b3a3a68d5dc49747d41df087979a",
    "Include/arm_nn_types.h": "5f8214effa10ed940d4041f64035cfe9dbf53b377b6c637c4c77e1f3ce085884",
}
CMSIS_MODULE_HEAD = "ea987c1ca661be723de83bd159aed815d6cbd430"
HOST_SHIM = r"""
#pragma once
#include <stdint.h>
static inline int32_t pack_s16(int16_t a, int16_t b) { return (int32_t)((uint16_t)a | ((uint32_t)(uint16_t)b << 16)); }
static inline void read_and_pad(const int8_t* s, int32_t* a, int32_t* b) { *a=pack_s16(s[0],s[1]); *b=pack_s16(s[2],s[3]); }
static inline int32_t SMLAD(int32_t a,int32_t b,int32_t c) { return c+(int16_t)(a&0xffff)*(int16_t)(b&0xffff)+(int16_t)((uint32_t)a>>16)*(int16_t)((uint32_t)b>>16); }
static inline int arm_nn_mat_mult_nt_t_s8_s32(const int8_t* lhs,const int8_t* rhs,int32_t* dst,int32_t rows,int32_t inner,int32_t cols,int32_t lhs_offset,int32_t stride) {
  for (int r=0;r<rows;++r) for (int c=0;c<cols;++c) { int32_t acc=0; for (int k=0;k<inner;++k) acc+=((int32_t)lhs[r*inner+k]+lhs_offset)*(int32_t)rhs[c*inner+k]; dst[r*cols*stride+c*stride]+=acc; } return 0;
}
"""
WRAPPER = r"""
#include <stdint.h>
#include "dense_q7.h"
extern "C" void certificate_dense(const int8_t* x,int rows,int in,const int8_t* w,const int8_t* b,int out,int8_t* y,int relu) { autorole_dense_q7_rows(x,rows,in,w,b,out,y,relu!=0); }
extern "C" int certificate_scratch() { return autorole_kernel_scratch_bytes(); }
"""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compiler_evidence(compiler: str, flags: Sequence[str]) -> dict:
    path = Path(compiler).resolve()
    version = subprocess.run([compiler, "--version"], check=True, capture_output=True, text=True)
    return {
        "invocation": compiler,
        "path": str(path),
        "sha256": _sha(path),
        "version": version.stdout,
        "flags": list(flags),
    }


def _validate_cmsis_sources() -> None:
    if not CMSIS_ROOT.is_dir():
        raise ValueError("CMSIS-NN source tree is unavailable")
    for relative, expected in CMSIS_SOURCE_SHA256.items():
        path = CMSIS_ROOT / relative
        if not path.is_file() or _sha(path) != expected:
            raise ValueError(f"CMSIS-NN source SHA-256 drifted: {relative}")
    head = subprocess.run(
        ["git", "-C", str(CMSIS_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
    if head.returncode != 0 or head.stdout.strip() != CMSIS_MODULE_HEAD:
        raise ValueError("CMSIS-NN module HEAD drifted")


def _arrays(case: NumericCase) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    n = case.rows * case.dimension.input_dim
    m = case.dimension.output_dim * case.dimension.input_dim
    if case.pattern == "boundary":
        source = np.asarray([-128, 127, -1, 1, 0, 64, -64], dtype=np.int8)
        x = np.resize(source, n).reshape(case.rows, case.dimension.input_dim)
        w = np.resize(source[::-1], m).reshape(case.dimension.output_dim, case.dimension.input_dim)
        b = np.resize(np.asarray([-128, 127, -1, 1], dtype=np.int8), case.dimension.output_dim)
    else:
        rng = np.random.default_rng(case.seed)
        x = rng.integers(
            -16, 17, size=(case.rows, case.dimension.input_dim), dtype=np.int16
        ).astype(np.int8)
        w = rng.integers(
            -16,
            17,
            size=(case.dimension.output_dim, case.dimension.input_dim),
            dtype=np.int16,
        ).astype(np.int8)
        b = rng.integers(
            -16, 17, size=case.dimension.output_dim, dtype=np.int16
        ).astype(np.int8)
    return (
        np.ascontiguousarray(x),
        np.ascontiguousarray(w),
        np.ascontiguousarray(b) if case.with_bias else None,
    )

def _case_record(
    case: NumericCase,
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray | None,
    y: np.ndarray,
    expected: np.ndarray,
    diff: int,
) -> dict:
    def digest(value: np.ndarray | None) -> str:
        return hashlib.sha256(b"<none>" if value is None else value.tobytes()).hexdigest()
    payload = {
        "seed": case.seed,
        "x": digest(x),
        "w": digest(w),
        "b": digest(b),
        "rows": case.rows,
        "input": case.dimension.input_dim,
        "output": case.dimension.output_dim,
        "relu": case.relu,
        "with_bias": case.with_bias,
        "pattern": case.pattern,
    }
    return {
        "seed": case.seed,
        "payload_sha256": hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "input_sha256": digest(x),
        "weight_sha256": digest(w),
        "bias_sha256": digest(b),
        "reference_output_sha256": digest(expected),
        "cpp_output_sha256": digest(y),
        "max_abs_diff_lsb": diff,
    }


def _compile_variant(
    tmp: Path,
    variant: KernelVariant,
    compiler: str,
    flags: Sequence[str],
    source_root: Path,
) -> tuple[ctypes.CDLL, dict]:
    build = tmp / variant.key
    build.mkdir(parents=True, exist_ok=True)
    shim = build / "arm_nnsupportfunctions.h"
    wrapper = build / "wrapper.cpp"
    if variant.kernel != "cmsis":
        shim.write_text(HOST_SHIM, encoding="utf-8")
    wrapper.write_text(WRAPPER, encoding="utf-8")
    library = build / "libdense.so"
    command = [
        compiler,
        *flags,
        f"-I{build}",
        f"-I{source_root / 'firmware/nrf52840/include'}",
        f"-DAUTOROLE_USE_CMSIS_NN={int(variant.kernel == 'cmsis')}",
        f"-DAUTOROLE_USE_DIRECT_DSP={int(variant.kernel == 'direct')}",
        f"-DAUTOROLE_CMSIS_OUTPUT_TILE={variant.tile}",
        f"-DAUTOROLE_CMSIS_MESSAGE_BATCH={variant.batch}",
    ]
    if variant.kernel == "cmsis":
        if not CMSIS_ROOT.is_dir():
            raise ValueError("CMSIS-NN source tree is unavailable")
        command.extend(
            [
                f"-I{CMSIS_ROOT / 'Include'}",
                f"-I{CMSIS_ROOT / 'Include/Internal'}",
                str(
                    CMSIS_ROOT
                    / "Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8_s32.c"
                ),
            ]
        )
    command.extend(
        [
            str(wrapper),
            str(source_root / "firmware/nrf52840/src/dense_q7.cpp"),
            "-o",
            str(library),
        ]
    )
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise ValueError(f"release host compile failed for {variant.key}: {completed.stderr[-500:]}")
    loaded = ctypes.CDLL(str(library))
    pointer = ctypes.POINTER(ctypes.c_int8)
    loaded.certificate_dense.argtypes = [
        pointer,
        ctypes.c_int,
        ctypes.c_int,
        pointer,
        pointer,
        ctypes.c_int,
        pointer,
        ctypes.c_int,
    ]
    loaded.certificate_dense.restype = None
    loaded.certificate_scratch.restype = ctypes.c_int
    if loaded.certificate_scratch() != variant.scratch_bytes:
        raise ValueError(f"release host scratch mismatch for {variant.key}")
    return loaded, {
        "library_path": str(library),
        "library_sha256": _sha(library),
        "compile_exit_code": completed.returncode,
        "shim_sha256": _sha(shim) if shim.exists() else None,
        "wrapper_sha256": _sha(wrapper),
        "cmsis_primitive_sha256": (
            _sha(
                CMSIS_ROOT
                / "Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8_s32.c"
            )
            if variant.kernel == "cmsis"
            else None
        ),
        "command": command,
    }


def execute_numeric_matrix(
    report,
    tmp_root: str | Path,
    *,
    source_root: str | Path | None = None,
) -> tuple[dict[str, dict[str, int]], dict]:
    compiler = shutil.which("g++")
    if not compiler:
        raise ValueError("release certificate requires an available g++ compiler")
    flags = ("-std=c++17", "-O2", "-shared", "-fPIC")
    evidence: dict[str, dict[str, int]] = {}
    artifacts: dict[str, dict] = {}
    all_case_keys = []
    root = Path(tmp_root)
    firmware_root = ROOT if source_root is None else Path(source_root).resolve()
    certificate = __import__(
        "autorole.hardware.release_frontier_certificate", fromlist=["kernel_matrix"]
    )
    for variant in certificate.kernel_matrix():
        if variant.kernel == "cmsis":
            _validate_cmsis_sources()
        library, artifact = _compile_variant(
            root,
            variant,
            compiler,
            flags,
            firmware_root,
        )
        rows: dict[str, int] = {}
        cases_evidence: dict[str, dict] = {}
        for case in expected_numeric_cases(report.dense_dimensions, variant):
            all_case_keys.append(f"{variant.key}:{case.key}")
            if case.rows > variant.batch and variant.kernel == "cmsis":
                raise ValueError("CMSIS row_count exceeds the bound message batch")
            x, w, b = _arrays(case)
            y = np.empty((case.rows, case.dimension.output_dim), dtype=np.int8)
            pointer = ctypes.POINTER(ctypes.c_int8)
            library.certificate_dense(
                x.ctypes.data_as(pointer),
                case.rows,
                case.dimension.input_dim,
                w.ctypes.data_as(pointer),
                None if b is None else b.ctypes.data_as(pointer),
                case.dimension.output_dim,
                y.ctypes.data_as(pointer),
                int(case.relu),
            )
            expected = dense_q7_reference_int32(x, w, bias=b, relu=case.relu)
            diff = int(np.max(np.abs(y.astype(np.int16) - expected.astype(np.int16))))
            rows[case.key] = diff
            cases_evidence[case.key] = _case_record(case, x, w, b, y, expected, diff)
        evidence[variant.key] = rows
        artifact["run_exit_code"] = 0
        artifact["result_sha256"] = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        artifact["cases"] = cases_evidence
        artifact["case_payload_sha256"] = hashlib.sha256(
            json.dumps(cases_evidence, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        artifact["variant_claim"] = (
            "cmsis_nn_real_primitive_host_path"
            if variant.kernel == "cmsis"
            else "firmware_dense_kernel_host_compile"
        )
        artifacts[variant.key] = artifact
    case_set_sha256 = hashlib.sha256("\n".join(sorted(all_case_keys)).encode()).hexdigest()
    return evidence, {
        "compiler": _compiler_evidence(compiler, flags),
        "source_sha256": dict(FIRMWARE_SOURCE_SHA256),
        "host_shim_sha256": hashlib.sha256(HOST_SHIM.encode()).hexdigest(),
        "cmsis_source_sha256": (
            {key: _sha(CMSIS_ROOT / key) for key in CMSIS_SOURCE_SHA256}
            if CMSIS_ROOT.is_dir()
            else {}
        ),
        "cmsis_module_head": CMSIS_MODULE_HEAD,
        "case_set_sha256": case_set_sha256,
        "variant_claims": {
            variant.key: (
                "cmsis_nn_real_primitive_host_path"
                if variant.kernel == "cmsis"
                else "firmware_dense_kernel_host_compile"
            )
            for variant in certificate.kernel_matrix()
        },
        "variants": artifacts,
    }


__all__ = ["execute_numeric_matrix"]
