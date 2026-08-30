"""Independent consumer checks for host numeric execution evidence."""

from __future__ import annotations

import hashlib
import json
import ctypes
from pathlib import Path
import subprocess
from typing import Mapping

import numpy as np

from autorole.hardware.release_frontier_certificate import (
    FrontierReportCertificate,
    NumericCase,
    dense_q7_reference_int32,
    expected_numeric_cases,
    kernel_matrix,
)


def _record(case: NumericCase) -> Mapping[str, str | int]:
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
    if not case.with_bias:
        b = None
    digest = lambda value: hashlib.sha256(
        b"<none>" if value is None else value.tobytes()
    ).hexdigest()
    expected = dense_q7_reference_int32(x, w, bias=b, relu=case.relu)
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
    }

def _arrays(case: NumericCase):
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


def verify_case_evidence(execution: Mapping, report: FrontierReportCertificate) -> None:
    variants = execution.get("variants")
    if not isinstance(variants, Mapping):
        raise ValueError("not_release_qualified: host variant evidence is malformed")
    for variant in kernel_matrix():
        row = variants.get(variant.key)
        if not isinstance(row, Mapping) or not isinstance(row.get("cases"), Mapping):
            raise ValueError("not_release_qualified: case evidence is missing")
        records = row["cases"]
        cases = expected_numeric_cases(report.dense_dimensions, variant)
        if set(records) != {case.key for case in cases}:
            raise ValueError("not_release_qualified: case evidence coverage drifted")
        rebuilt = {}
        for case in cases:
            expected = _record(case)
            actual = records[case.key]
            if not isinstance(actual, Mapping) or any(
                actual.get(key) != value for key, value in expected.items()
            ):
                raise ValueError(
                    f"not_release_qualified: case evidence drifted for "
                    f"{variant.key}:{case.key}"
                )
            if (
                actual.get("cpp_output_sha256")
                != expected["reference_output_sha256"]
                or actual.get("max_abs_diff_lsb") != 0
            ):
                raise ValueError(
                    f"not_release_qualified: C++ output evidence failed for "
                    f"{variant.key}:{case.key}"
                )
            rebuilt[case.key] = dict(actual)
        library_path = row.get("library_path")
        if not isinstance(library_path, str):
            raise ValueError("not_release_qualified: compiled library path is missing")
        library = ctypes.CDLL(library_path)
        pointer = ctypes.POINTER(ctypes.c_int8)
        library.certificate_dense.argtypes = [
            pointer,
            ctypes.c_int,
            ctypes.c_int,
            pointer,
            pointer,
            ctypes.c_int,
            pointer,
            ctypes.c_int,
        ]
        if library.certificate_scratch() != variant.scratch_bytes:
            raise ValueError(f"not_release_qualified: scratch contract failed for {variant.key}")
        for case in cases:
            x, w, b = _arrays(case)
            y = np.empty((case.rows, case.dimension.output_dim), dtype=np.int8)
            library.certificate_dense(x.ctypes.data_as(pointer), case.rows, case.dimension.input_dim, w.ctypes.data_as(pointer), None if b is None else b.ctypes.data_as(pointer), case.dimension.output_dim, y.ctypes.data_as(pointer), int(case.relu))
            expected = dense_q7_reference_int32(x, w, bias=b, relu=case.relu)
            if not np.array_equal(y, expected):
                raise ValueError(f"not_release_qualified: output failed for {variant.key}:{case.key}")
        symbols = subprocess.run(["nm", "-D", "--defined-only", library_path], check=True, capture_output=True, text=True).stdout
        if variant.kernel == "cmsis" and " arm_nn_mat_mult_nt_t_s8_s32" not in symbols:
            raise ValueError(f"not_release_qualified: CMSIS primitive symbol missing for {variant.key}")
        if variant.kernel != "cmsis" and " arm_nn_mat_mult_nt_t_s8_s32" in symbols:
            raise ValueError(f"not_release_qualified: non-CMSIS variant exports CMSIS primitive {variant.key}")
        aggregate = hashlib.sha256(
            json.dumps(rebuilt, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if row.get("case_payload_sha256") != aggregate:
            raise ValueError(f"not_release_qualified: case payload contract drifted for {variant.key}")

def validate_execution_contract(
    execution: Mapping,
    evidence: Mapping,
    report: FrontierReportCertificate,
    temporary_root: str | Path,
    *,
    source_root: str | Path | None = None,
) -> Mapping:
    from autorole.hardware.release_frontier_certificate import (
        FIRMWARE_SOURCE_SHA256,
        NumericMatrixCertificate,
        _mapping,
        validate_numeric_matrix,
    )
    from autorole.hardware.release_frontier_host import (
        CMSIS_MODULE_HEAD,
        CMSIS_SOURCE_SHA256,
        HOST_SHIM,
        WRAPPER,
        CMSIS_ROOT,
        ROOT,
    )
    firmware_root = ROOT if source_root is None else Path(source_root).resolve()

    def validate_pinned_sources() -> None:
        for relative, expected_sha in FIRMWARE_SOURCE_SHA256.items():
            source = firmware_root / relative
            if (
                not source.is_file()
                or hashlib.sha256(source.read_bytes()).hexdigest() != expected_sha
            ):
                raise ValueError(
                    f"not_release_qualified: firmware source drifted: {relative}"
                )
        for relative, expected_sha in CMSIS_SOURCE_SHA256.items():
            source = CMSIS_ROOT / relative
            if (
                not source.is_file()
                or hashlib.sha256(source.read_bytes()).hexdigest() != expected_sha
            ):
                raise ValueError(
                    f"not_release_qualified: CMSIS source drifted: {relative}"
                )

    validate_pinned_sources()
    compiler = _mapping(execution.get("compiler"), "host compiler evidence")
    if (
        not compiler.get("path")
        or not compiler.get("invocation")
        or not compiler.get("sha256")
        or not compiler.get("version")
        or compiler.get("flags") != ["-std=c++17", "-O2", "-shared", "-fPIC"]
    ):
        raise ValueError("not_release_qualified: incomplete compiler evidence")
    expected_keys = (
        f"{variant.key}:{case.key}"
        for variant in kernel_matrix()
        for case in expected_numeric_cases(report.dense_dimensions, variant)
    )
    expected_case_set = hashlib.sha256(
        "\n".join(sorted(expected_keys)).encode()
    ).hexdigest()
    if (
        execution.get("source_sha256") != FIRMWARE_SOURCE_SHA256
        or execution.get("host_shim_sha256")
        != hashlib.sha256(HOST_SHIM.encode()).hexdigest()
        or execution.get("case_set_sha256") != expected_case_set
    ):
        raise ValueError("not_release_qualified: incomplete host source evidence")
    if (
        execution.get("cmsis_source_sha256") != CMSIS_SOURCE_SHA256
        or execution.get("cmsis_module_head") != CMSIS_MODULE_HEAD
    ):
        raise ValueError("not_release_qualified: CMSIS-NN source drifted")
    compiler_path = Path(str(compiler["path"]))
    if (
        not compiler_path.is_file()
        or hashlib.sha256(compiler_path.read_bytes()).hexdigest()
        != compiler["sha256"]
    ):
        raise ValueError("not_release_qualified: compiler executable drifted")
    compiler_invocation = str(compiler["invocation"])
    if Path(compiler_invocation).resolve() != compiler_path.resolve():
        raise ValueError("not_release_qualified: compiler invocation drifted")
    compiler_version = subprocess.run(
        [compiler_invocation, "--version"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if compiler_version != compiler["version"]:
        raise ValueError("not_release_qualified: compiler version drifted")
    variants = _mapping(execution.get("variants"), "host variant evidence")
    if set(variants) != {variant.key for variant in kernel_matrix()}:
        raise ValueError("not_release_qualified: incomplete host variant evidence")
    root = Path(temporary_root).resolve()
    observed_libraries: set[Path] = set()
    for key, variant in variants.items():
        row = _mapping(variant, "host variant")
        kernel_variant = next(item for item in kernel_matrix() if item.key == key)
        library = Path(str(row.get("library_path", ""))).resolve()
        if not library.is_relative_to(root) or library in observed_libraries:
            raise ValueError(
                f"not_release_qualified: compiled artifact path drifted for {key}"
            )
        observed_libraries.add(library)
        if (
            row.get("compile_exit_code") != 0
            or row.get("run_exit_code") != 0
            or not library.is_file()
            or hashlib.sha256(library.read_bytes()).hexdigest()
            != row.get("library_sha256")
        ):
            raise ValueError(f"not_release_qualified: compiled artifact failed for {key}")
        expected_result = hashlib.sha256(
            json.dumps(evidence[key], sort_keys=True).encode()
        ).hexdigest()
        if (
            row.get("wrapper_sha256")
            != hashlib.sha256(WRAPPER.encode()).hexdigest()
            or row.get("result_sha256") != expected_result
        ):
            raise ValueError(f"not_release_qualified: artifact evidence drifted for {key}")
        command = row.get("command")
        build = library.parent
        wrapper_path = build / "wrapper.cpp"
        wrapper_bytes = WRAPPER.encode()
        if (
            not wrapper_path.is_file()
            or wrapper_path.read_bytes() != wrapper_bytes
            or row.get("wrapper_sha256")
            != hashlib.sha256(wrapper_bytes).hexdigest()
        ):
            raise ValueError(f"not_release_qualified: wrapper source drifted for {key}")
        shim_path = build / "arm_nnsupportfunctions.h"
        if kernel_variant.kernel == "cmsis":
            if shim_path.exists() or row.get("shim_sha256") is not None:
                raise ValueError(
                    f"not_release_qualified: CMSIS include shadowing detected for {key}"
                )
        else:
            shim_bytes = HOST_SHIM.encode()
            if (
                not shim_path.is_file()
                or shim_path.read_bytes() != shim_bytes
                or row.get("shim_sha256")
                != hashlib.sha256(shim_bytes).hexdigest()
            ):
                raise ValueError(f"not_release_qualified: host shim drifted for {key}")
        if (
            not isinstance(command, list)
            or not command
            or not isinstance(command[0], str)
            or command[0] != compiler_invocation
        ):
            raise ValueError(f"not_release_qualified: compiler command drifted for {key}")
        expected_command = [
            command[0],
            "-std=c++17",
            "-O2",
            "-shared",
            "-fPIC",
            f"-I{build}",
            f"-I{firmware_root / 'firmware/nrf52840/include'}",
            f"-DAUTOROLE_USE_CMSIS_NN={int(kernel_variant.kernel == 'cmsis')}",
            f"-DAUTOROLE_USE_DIRECT_DSP={int(kernel_variant.kernel == 'direct')}",
            f"-DAUTOROLE_CMSIS_OUTPUT_TILE={kernel_variant.tile}",
            f"-DAUTOROLE_CMSIS_MESSAGE_BATCH={kernel_variant.batch}",
        ]
        if kernel_variant.kernel == "cmsis":
            expected_command.extend(
                [
                    f"-I{CMSIS_ROOT / 'Include'}",
                    f"-I{CMSIS_ROOT / 'Include/Internal'}",
                    str(
                        CMSIS_ROOT
                        / "Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8_s32.c"
                    ),
                ]
            )
        expected_command.extend(
            [
                str(build / "wrapper.cpp"),
                str(firmware_root / "firmware/nrf52840/src/dense_q7.cpp"),
                "-o",
                str(build / "libdense.so"),
            ]
        )
        if command != expected_command:
            raise ValueError(f"not_release_qualified: compile command drifted for {key}")
        verification_library = build / "libdense.verify.so"
        verification_command = [*expected_command[:-1], str(verification_library)]
        rebuilt = subprocess.run(
            verification_command,
            capture_output=True,
            text=True,
        )
        if rebuilt.returncode != 0 or not verification_library.is_file():
            raise ValueError(f"not_release_qualified: independent compile failed for {key}")
        if wrapper_path.read_bytes() != wrapper_bytes:
            raise ValueError(
                f"not_release_qualified: wrapper changed during compile for {key}"
            )
        if kernel_variant.kernel == "cmsis":
            if shim_path.exists():
                raise ValueError(
                    f"not_release_qualified: CMSIS shim appeared during compile for {key}"
                )
        elif shim_path.read_bytes() != shim_bytes:
            raise ValueError(
                f"not_release_qualified: host shim changed during compile for {key}"
            )
        if (
            hashlib.sha256(verification_library.read_bytes()).hexdigest()
            != row.get("library_sha256")
        ):
            raise ValueError(
                f"not_release_qualified: independent artifact mismatch for {key}"
            )
    cmsis_keys = {variant.key for variant in kernel_matrix() if variant.kernel == "cmsis"}
    primitive_sha = CMSIS_SOURCE_SHA256[
        "Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8_s32.c"
    ]
    if any(
        variants[key].get("variant_claim") != "cmsis_nn_real_primitive_host_path"
        or variants[key].get("cmsis_primitive_sha256") != primitive_sha
        for key in cmsis_keys
    ):
        raise ValueError("not_release_qualified: CMSIS wrapper stub cannot qualify")
    verify_case_evidence(execution, report)
    validate_pinned_sources()
    try:
        numeric = validate_numeric_matrix(report, evidence)
    except ValueError as error:
        raise ValueError(f"not_release_qualified: {error}") from error
    return NumericMatrixCertificate(
        numeric.variant_count,
        numeric.case_count,
        numeric.max_abs_diff_lsb,
        execution,
    )
