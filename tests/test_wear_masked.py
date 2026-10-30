"""Contract tests for the source-validity-masked WEAR export path."""
from __future__ import annotations

import hashlib
import json
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from autorole.data.wear_logical import WEAR_DECLARED_HEADER


ROOT = Path(__file__).resolve().parents[1]
HEADER = list(WEAR_DECLARED_HEADER)


def _write(path: Path, body: bytes) -> tuple[Path, str, int]:
    path.write_bytes(body)
    return path, hashlib.sha256(body).hexdigest(), len(body)


def _csv(rows: list[list[str]]) -> bytes:
    return (",".join(HEADER) + "\n" + "\n".join(",".join(row) for row in rows) + "\n").encode()


def _row(subject: str = "17", label: str = "jogging", nodes: tuple[tuple[str, str, str], ...] | None = None) -> list[str]:
    nodes = nodes or tuple((str(node * 3 + axis),) * 3 for node, axis in enumerate(range(4)))
    return [subject, *(axis for node in nodes for axis in node), label]


def _event(tick: int, mode: str, valid: bool, payload: tuple[int, int, int] = (1, -2, 3)) -> bytes:
    attempted = mode == "FULL" or tick % 10 == 9
    flags = (4 if attempted else 0) | (1 if attempted and valid else 0) | (2 if tick % 10000 == 0 else 0)
    return bytes([flags]) + struct.pack("bbb", *payload)


def test_audit_authenticates_before_decode_and_requires_whole_node_triples(tmp_path: Path) -> None:
    from autorole.data.wear_masked import audit_masked_csv

    bad, _, size = _write(tmp_path / "undecodable.csv", b"\xff\xfe")
    with pytest.raises(ValueError, match="SHA-256"):
        audit_masked_csv(bad, 17, "0" * 64, size)

    finite = ("1", "2", "3")
    empty = ("", "", "")
    body = _csv([_row(nodes=(finite, empty, finite, empty))])
    source, sha256, size = _write(tmp_path / "sbj_17.csv", body)
    report = audit_masked_csv(source, 17, sha256, size)

    assert json.loads(json.dumps(report)) == report
    assert report["row_count"] == 1
    assert report["source_sha256"] == sha256 and report["source_bytes"] == size
    assert report["axis_finite_counts"] == {axis: (1 if i // 3 in (0, 2) else 0) for i, axis in enumerate(HEADER[1:-1])}
    assert report["axis_empty_counts"] == {axis: (1 if i // 3 in (1, 3) else 0) for i, axis in enumerate(HEADER[1:-1])}
    assert report["node_valid_counts"] == {"right_arm": 1, "right_leg": 0, "left_leg": 1, "left_arm": 0}
    assert report["node_empty_counts"] == {"right_arm": 0, "right_leg": 1, "left_leg": 0, "left_arm": 1}
    assert report["target_token_counts"] == {"jogging": 1}


@pytest.mark.parametrize("triple", [("", "", "1"), (" ", "", ""), ("nan", "nan", "nan"), ("inf", "inf", "inf"), ("nope", "0", "0")])
def test_audit_rejects_partial_empty_and_nonfinite_or_malformed_triples(tmp_path: Path, triple: tuple[str, str, str]) -> None:
    from autorole.data.wear_masked import audit_masked_csv

    source, sha256, size = _write(tmp_path / "sbj_17.csv", _csv([_row(nodes=(triple,) * 4)]))
    with pytest.raises(ValueError):
        audit_masked_csv(source, 17, sha256, size)


def test_audit_accepts_padded_finite_numeric_tokens(tmp_path: Path) -> None:
    from autorole.data.wear_masked import audit_masked_csv

    source, sha256, size = _write(tmp_path / "sbj_17.csv", _csv([_row(nodes=((" 1.0 ", "2", "3"),) * 4)]))
    assert audit_masked_csv(source, 17, sha256, size)["node_valid_counts"]["right_arm"] == 1


def test_preparer_keeps_empty_histories_targets_and_ids_out_of_actor_features(tmp_path: Path) -> None:
    from autorole.data.wear_masked import prepare_masked_file

    exe = tmp_path / "masked-readout"
    subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", str(ROOT / "src/autorole/models/wear_masked_readout.c"), "-o", str(exe)], check=True, timeout=10)
    rows = []
    for tick in range(200):
        # A long empty left-arm history remains a prediction/readout, never a dropped row.
        nodes = (("1", "2", "3"), ("4", "5", "6"), ("7", "8", "9"), ("", "", ""))
        rows.append(_row(label="jogging" if tick < 150 else "null", nodes=nodes))
    first, first_sha, first_size = _write(tmp_path / "first.csv", _csv(rows))
    out = tmp_path / "first-out"
    report = prepare_masked_file(first, 17, first_sha, first_size, out, exe)
    assert report["complete"] and report["rows"] == 200 and report["readouts"] == 3
    with np.load(out / "features.npz", allow_pickle=False) as data:
        assert data["q"].shape == (3, 2, 4, 18)
        assert data["y"].tolist() == [0, 0, 18]
        assert data["global_rows"].tolist() == [99, 149, 199]
        # Empty history has no coverage and the frozen empty-history age sentinel.
        assert np.all(data["q"][:, :, 3, 15] == 0)
        assert np.all(data["q"][:, :, 3, 16] == 127)
        first_q = data["q"].copy()

    altered = [_row(subject="17", label="burpees" if row[-1] == "jogging" else "bench-dips", nodes=(tuple(row[1:4]), tuple(row[4:7]), tuple(row[7:10]), tuple(row[10:13]))) for row in rows]
    second, second_sha, second_size = _write(tmp_path / "second.csv", _csv(altered))
    out2 = tmp_path / "second-out"
    prepare_masked_file(second, 17, second_sha, second_size, out2, exe)
    with np.load(out2 / "features.npz", allow_pickle=False) as data:
        assert np.array_equal(data["q"], first_q)
        assert data["y"].tolist() == [14, 14, 17]


def test_preparer_rejects_path_replacement_after_descriptor_bound_decode(tmp_path: Path, monkeypatch) -> None:
    import autorole.data.wear_masked as producer

    exe = tmp_path / "masked-readout"
    subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", str(ROOT / "src/autorole/models/wear_masked_readout.c"), "-o", str(exe)], check=True, timeout=10)
    rows = [_row(nodes=(("1", "2", "3"),) * 4) for _ in range(100)]
    body = _csv(rows)
    source, sha256, size = _write(tmp_path / "source.csv", body)
    replacement = tmp_path / "replacement.csv"
    replacement.write_bytes(body.replace(b"jogging", b"burpees"))
    original, replaced = producer.quantize_raw_g, False

    def replace(value):
        nonlocal replaced
        if not replaced:
            replacement.replace(source)
            replaced = True
        return original(value)

    monkeypatch.setattr(producer, "quantize_raw_g", replace)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="source path changed"):
        producer.prepare_masked_file(source, 17, sha256, size, out, exe)
    assert replaced and not (out / "features.npz").exists()


def test_masked_reference_and_c_match_long_empty_future_poison_reset_and_tail(tmp_path: Path) -> None:
    from autorole.data.wear_masked import readout_reference_masked

    exe = tmp_path / "masked-readout"
    subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", str(ROOT / "src/autorole/models/wear_masked_readout.c"), "-o", str(exe)], check=True, timeout=10)
    for mode in ("FULL", "CHEAP"):
        # Invalid attempted payloads are deliberately poison values and must never enter state.
        invalid = set(range(99, 250)) | set(range(10000, 10100))
        events = b"".join(_event(tick, mode, valid=tick not in invalid,
                                  payload=(-128, -128, -128) if tick in invalid else (127, -127, 126))
                          for tick in range(10101))
        expected, expected_tail = readout_reference_masked(events, mode)
        counts = struct.unpack("<10Q", expected_tail)
        attempts = 10101 if mode == "FULL" else 1010
        assert counts[6:] == (10101, 200, attempts, 251 if mode == "FULL" else 26)
        observed = [bool(events[4 * tick] & 1) for tick in range(10101)]
        history_counts = []
        for tick in range(99, 10101, 50):
            start = max(tick - tick % 10000, tick - 99)
            history_counts.append(sum(observed[start:tick + 1]))
        assert counts[:6] == (sum(observed), 4 * 10101, 402 * 3, 100 * 200,
                              3 * sum(history_counts), 3 * sum(max(count - 1, 0) for count in history_counts))
        # Reset clears the prior episode; the first post-reset readout cannot retain old samples.
        assert expected[-468:][:15] == bytes(15) and expected[-468:][16] == 127
        events_path = tmp_path / f"{mode}.events"
        trace_path = tmp_path / f"{mode}.trace"
        tail_path = tmp_path / f"{mode}.tail"
        events_path.write_bytes(events)
        subprocess.run([str(exe), str(events_path), str(trace_path), str(tail_path), mode], check=True, timeout=10)
        assert trace_path.read_bytes() == expected
        assert tail_path.read_bytes() == expected_tail


@pytest.mark.parametrize("corruption", ["tail_cost", "attempts", "invalid_attempts", "prefix_cost", "trailing_trace", "trailing_tail"])
def test_preparer_rejects_corrupted_c_outputs_before_marking_complete(tmp_path, monkeypatch, corruption):
    import autorole.data.wear_masked as producer
    exe = tmp_path / "masked"
    subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", str(ROOT / "src/autorole/models/wear_masked_readout.c"), "-o", str(exe)], check=True, timeout=10)
    body = _csv([_row(nodes=(("1","2","3"),)*4) for _ in range(100)])
    source, sha, size = _write(tmp_path / "source.csv", body)
    original = producer.subprocess.run
    def corrupt(command, **kwargs):
        result = original(command, **kwargs)
        trace, tail = Path(command[2]), Path(command[3])
        if corruption == "trailing_trace": trace.write_bytes(trace.read_bytes() + b"x")
        elif corruption == "trailing_tail": tail.write_bytes(tail.read_bytes() + b"x")
        elif corruption == "prefix_cost":
            raw = bytearray(trace.read_bytes()); raw[420] ^= 1; trace.write_bytes(raw)
        else:
            offset = {"tail_cost": 32, "attempts": 64, "invalid_attempts": 72}[corruption]
            raw = bytearray(tail.read_bytes()); raw[offset] ^= 1; tail.write_bytes(raw)
        return result
    monkeypatch.setattr(producer.subprocess, "run", corrupt)
    destination = tmp_path / "out"
    with pytest.raises(ValueError):
        producer.prepare_masked_file(source, 17, sha, size, destination, exe)
    assert not json.loads((destination / "result.json").read_text())["complete"]
    assert not (destination / "features.npz").exists()
