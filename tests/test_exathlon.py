from __future__ import annotations

import copy
import csv
import hashlib
import io
from pathlib import Path
import zipfile

import numpy as np
import pytest
import yaml

from autorole.data.exathlon import load_exathlon_process_failure_cases
from autorole.data.exathlon_robust_quantile_config import (
    CONFIG_SHA256,
    load_exathlon_robust_config,
    load_exathlon_robust_config_text,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/exathlon_robust_quantile_exploratory.yaml"
TRACES = (
    "1_5_1000000_86",
    "2_5_1000000_88",
    "3_5_1000000_89",
    "4_5_1000000_90",
    "5_5_1000000_92",
    "6_5_1000000_93",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_blob_sha(path: Path) -> str:
    raw = path.read_bytes()
    return hashlib.sha1(
        f"blob {len(raw)}\0".encode("ascii") + raw,
        usedforsecurity=False,
    ).hexdigest()


def _zip(path: Path, member: str, raw: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member, raw)


def _trace_csv(*, leading_missing: bool = False, timestamp_fault: str | None = None) -> str:
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["t", *[f"node{i}_CPU_ALL_Idle%" for i in range(5, 9)]])
    timestamps = [step for step in range(700) if step != 100]
    for row_index, step in enumerate(timestamps):
        values = [80.0 + node + 0.01 * (step % 10) for node in range(4)]
        if row_index == 10:
            values[1] = -1.0
        if leading_missing and row_index == 0:
            values[0] = -1.0
        if 500 <= step <= 520:
            values[0] = 20.0
        writer.writerow([step, *values])
        if step == 500 and timestamp_fault is not None:
            duplicate_values = list(values)
            duplicate_step = step
            if timestamp_fault == "conflicting_duplicate":
                duplicate_values[0] += 1.0
            elif timestamp_fault == "backwards":
                duplicate_step -= 2
            elif timestamp_fault != "exact_duplicate":
                raise ValueError("unknown fixture timestamp fault")
            writer.writerow([duplicate_step, *duplicate_values])
    return stream.getvalue()


def _ground_truth(*, unknown_start: int = 350) -> str:
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [
            "trace_name",
            "trace_type",
            "anomaly_type",
            "anomaly_details",
            "root_cause_start",
            "root_cause_end",
            "extended_effect_end",
        ]
    )
    for trace in TRACES:
        writer.writerow([trace, "process_failure", "unknown", "", unknown_start, 360, ""])
        writer.writerow([trace, "process_failure", "executor_failure", "", 500, 500, 520])
    return stream.getvalue()


def _synthetic_source(
    tmp_path: Path,
    *,
    leading_missing: bool = False,
    unknown_start: int = 350,
    timestamp_fault: str | None = None,
) -> tuple[dict, Path, dict[str, Path]]:
    data_root = tmp_path / "datasets"
    dataset_root = data_root / "exathlon"
    rows = []
    paths: dict[str, Path] = {}
    for index, trace in enumerate(TRACES):
        path = dataset_root / "_downloads" / f"{trace}.zip"
        _zip(
            path,
            f"nested/{trace}.csv",
            _trace_csv(
                leading_missing=leading_missing,
                timestamp_fault=timestamp_fault,
            ),
        )
        paths[trace] = path
        rows.append(
            {
                "name": f"case_{index}",
                "url": f"https://example.invalid/{trace}.zip",
                "sha256": _sha(path),
                "bytes": path.stat().st_size,
                "destination": f"_downloads/{trace}.zip",
            }
        )
    truth = dataset_root / "_downloads/ground_truth.zip"
    _zip(truth, "data/raw/ground_truth.csv", _ground_truth(unknown_start=unknown_start))
    rows.append(
        {
            "name": "ground_truth",
            "url": "https://example.invalid/ground_truth.zip",
            "sha256": _sha(truth),
            "bytes": truth.stat().st_size,
            "destination": "_downloads/ground_truth.zip",
        }
    )
    sources = tmp_path / "sources.yaml"
    sources.write_text(
        yaml.safe_dump(
            {
                "datasets": {
                    "exathlon": {
                        "title": "synthetic Exathlon fixture",
                        "root_dir": "exathlon",
                        "access": "automatic",
                        "source_page": "https://example.invalid",
                        "rights_note": "test fixture",
                        "files": rows,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    config = copy.deepcopy(load_exathlon_robust_config(CONFIG))
    config["source"]["source_catalog"] = str(sources)
    for case, trace in zip(config["cases"], TRACES, strict=True):
        case["archive_sha256"] = _sha(paths[trace])
    return config, data_root, paths


def test_config_is_exact_and_discloses_semantic_repair() -> None:
    config = load_exathlon_robust_config(CONFIG)

    assert _sha(CONFIG) == CONFIG_SHA256
    assert config["data_semantics"]["commissioning_duration_seconds"] == 300
    assert config["data_semantics"]["minus_one_missing_policy"].startswith(
        "causal_forward_fill"
    )
    assert config["boundaries"][
        "exploratory_because_task_boundaries_were_repaired_after_label_inspection"
    ]


def test_config_rejects_any_byte_mutation() -> None:
    text = CONFIG.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="config bytes changed"):
        load_exathlon_robust_config_text(text.replace("300", "301", 1))


def test_loader_preserves_gaps_and_uses_only_causal_forward_fill(tmp_path: Path) -> None:
    config, data_root, _ = _synthetic_source(tmp_path)
    data = load_exathlon_process_failure_cases(data_root, config)

    assert len(data.cases) == 6
    for case in data.cases:
        assert case.timestamp_gap_count == 1
        assert case.missing_sentinel_count == 1
        assert case.cpu_idle_percent[10, 1] == case.cpu_idle_percent[9, 1]
        assert int(np.sum(case.commissioning_mask)) == 299
        assert int(np.sum(case.target_mask)) == 21
        assert int(np.sum(case.unknown_mask)) == 11
        assert not case.timestamps_s.flags.writeable
        assert not case.cpu_idle_percent.flags.writeable


def test_loader_rejects_leading_missing_value_without_future_fill(tmp_path: Path) -> None:
    config, data_root, _ = _synthetic_source(tmp_path, leading_missing=True)

    with pytest.raises(ValueError, match="remain missing or invalid"):
        load_exathlon_process_failure_cases(data_root, config)


def test_loader_collapses_only_exact_adjacent_duplicate_timestamps(tmp_path: Path) -> None:
    config, data_root, _ = _synthetic_source(
        tmp_path,
        timestamp_fault="exact_duplicate",
    )

    data = load_exathlon_process_failure_cases(data_root, config)

    assert all(case.exact_duplicate_timestamp_count == 1 for case in data.cases)
    assert all(len(case.timestamps_s) == 699 for case in data.cases)
    assert all(np.all(np.diff(case.timestamps_s) > 0) for case in data.cases)


@pytest.mark.parametrize("timestamp_fault", ["conflicting_duplicate", "backwards"])
def test_loader_rejects_conflicting_or_backward_timestamp_rows(
    tmp_path: Path,
    timestamp_fault: str,
) -> None:
    config, data_root, _ = _synthetic_source(tmp_path, timestamp_fault=timestamp_fault)

    with pytest.raises(ValueError, match="duplicate timestamp payloads conflict|move backwards"):
        load_exathlon_process_failure_cases(data_root, config)


def test_loader_rejects_commissioning_overlap(tmp_path: Path) -> None:
    config, data_root, _ = _synthetic_source(tmp_path, unknown_start=200)

    with pytest.raises(ValueError, match="commissioning boundary is not clean"):
        load_exathlon_process_failure_cases(data_root, config)


def test_loader_rejects_archive_identity_change(tmp_path: Path) -> None:
    config, data_root, paths = _synthetic_source(tmp_path)
    path = paths[TRACES[0]]
    path.write_bytes(path.read_bytes() + b"tamper")

    with pytest.raises(ValueError, match="archive identity changed"):
        load_exathlon_process_failure_cases(data_root, config)


def test_loader_accepts_prefrozen_git_blob_identity_before_sha256_cataloging(
    tmp_path: Path,
) -> None:
    config, data_root, paths = _synthetic_source(tmp_path)
    for case, trace in zip(config["cases"], TRACES, strict=True):
        del case["archive_sha256"]
        case["archive_git_blob_sha1"] = _git_blob_sha(paths[trace])

    data = load_exathlon_process_failure_cases(data_root, config)

    assert len(data.cases) == 6
