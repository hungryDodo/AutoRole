from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.hardware.profile_summary import summarize_profile_jsonl


ROOT = Path(__file__).resolve().parents[1]


def _write_fixture(path: Path) -> None:
    records = [
        {
            "time": 1.0,
            "port_node": 0,
            "line": "AR1 BOOT node=0 quant=continuous_q7_v2 task_scale_log2=0 role_mode=continuous role_action_contract=continuous_q7_role_decoder_v1 mailbox_schema=1 mailbox_slot_order=sender_id_ascending_compact_v1 mailbox_link_mode=firmware_constant_q7_127 message_dim=8 max_neighbors=6 meta_dim=4 cycle_hz=32768",
        },
        {"time": 1.1, "port_node": 0, "line": "AR1 STEP node=0 seq=1 neighbors=0 cycles=10"},
        {"time": 1.2, "port_node": 0, "line": "AR1 STEP node=0 seq=2 neighbors=2 cycles=30"},
        {
            "time": 1.3,
            "port_node": 0,
            "line": "AR1 MEM node=0 stack_free=800,500,400,300,2000 "
            "stack_size=1024,1536,1024,1024,4096",
        },
        {
            "time": 1.4,
            "port_node": 0,
            "line": "AR1 MEM node=0 stack_free=790,510,390,310,1990 "
            "stack_size=1024,1536,1024,1024,4096",
        },
        {"time": 1.5, "port_node": 0, "line": "AR1 TX node=0 seq=2 payload=1,-2"},
        {"time": 1.6, "port_node": 0, "line": "AR1 RX_OK node=0 src=1 seq=3 neighbors=1"},
        {
            "time": 1.7,
            "port_node": 1,
            "line": "AR1 BOOT node=1 quant=legacy_q7_v1 task_scale_log2=0 role_mode=legacy_discrete role_action_contract=legacy_q8_role_table_v1 mailbox_schema=1 mailbox_slot_order=sender_id_ascending_compact_v1 mailbox_link_mode=firmware_constant_q7_127 message_dim=8 max_neighbors=6 meta_dim=4 cycle_hz=32768",
        },
        {"time": 1.8, "port_node": 1, "line": "AR1 STEP node=1 seq=3 neighbors=1 cycles=20"},
        {"time": 1.9, "port_node": 1, "line": "AR1 TX node=1 seq=3 payload=3,4"},
        {"time": 2.0, "port_node": 1, "line": "AR1 RX_OK node=1 src=0 seq=2 neighbors=1"},
        {"event": "relay_drop", "src": 0, "dst": 1, "seq": 9},
        {
            "event": "relay_summary",
            "lines": 11,
            "step_nodes": [0, 1],
            "tx_nodes": [0, 1],
            "tx_packets": 2,
            "rx_acks": 2,
        },
    ]
    path.write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")


def test_profile_summary_parses_telemetry_and_summary_without_line(tmp_path):
    source = tmp_path / "board-farm.jsonl"
    _write_fixture(source)

    summary = summarize_profile_jsonl(source)

    assert summary["record_count"] == 13
    assert summary["line_record_count"] == 11
    assert summary["telemetry_line_count"] == 11
    assert summary["relay_summary_count"] == 1
    assert summary["relay_summary"]["tx_packets"] == 2
    assert summary["coverage"] == {
        "observed_nodes": [0, 1],
        "boot_nodes": [0, 1],
        "step_nodes": [0, 1],
        "tx_nodes": [0, 1],
        "rx_nodes": [0, 1],
        "mem_nodes": [0],
    }

    node = summary["nodes"]["0"]
    assert node["boot_count"] == 1
    assert node["boot_contract"] == {
        "cycle_hz": 32768,
        "quant": "continuous_q7_v2",
        "task_scale_log2": 0,
        "mailbox_schema": 1,
        "mailbox_slot_order": "sender_id_ascending_compact_v1",
        "mailbox_link_mode": "firmware_constant_q7_127",
        "message_dim": 8,
        "max_neighbors": 6,
        "meta_dim": 4,
        "role_mode": "continuous",
        "role_action_contract": "continuous_q7_role_decoder_v1",
    }
    assert node["tx_count"] == 1
    assert node["rx_count"] == 1
    assert node["step"]["cycles"] == {
        "count": 2,
        "min": 10,
        "mean": 20.0,
        "p50": 20.0,
        "p95": 29.0,
        "max": 30,
    }
    assert node["step"]["neighbors"]["histogram"] == {"0": 1, "2": 1}
    assert node["mem"] == {
        "sample_count": 2,
        "minimum_stack_free_bytes": 300,
        "minimum_stack_free_by_thread": {
            "sensor": 790,
            "inference": 500,
            "radio": 390,
            "scheduler": 300,
            "main": 1990,
        },
        "stack_size_by_thread": {
            "sensor": 1024,
            "inference": 1536,
            "radio": 1024,
            "scheduler": 1024,
            "main": 4096,
        },
    }


def test_profile_summary_cli_outputs_json(tmp_path):
    source = tmp_path / "board-farm.jsonl"
    output = tmp_path / "summary.json"
    _write_fixture(source)

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/hardware/summarize_profile.py"),
            str(source),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads(result.stdout)["schema"] == "autorole.board_profile_summary"
    assert json.loads(output.read_text(encoding="utf-8"))["nodes"]["1"]["step"]["count"] == 1


def test_profile_summary_reports_invalid_json_line(tmp_path):
    source = tmp_path / "broken.jsonl"
    source.write_text('{"line": "ok"}\nnot-json\n', encoding="utf-8")

    with pytest.raises(ValueError, match=r"broken\.jsonl:2: invalid JSON"):
        summarize_profile_jsonl(source)


@pytest.mark.parametrize(
    "boot",
    [
        "AR1 BOOT node=0 mailbox_schema=1 message_dim=8 max_neighbors=6 meta_dim=4 cycle_hz=32768",
        "AR1 BOOT node=0 role_mode=continuous_latent mailbox_schema=1 message_dim=8 max_neighbors=6 meta_dim=4 cycle_hz=32768",
    ],
)
def test_profile_summary_rejects_missing_or_noncanonical_role_mode(
    tmp_path: Path, boot: str
) -> None:
    source = tmp_path / "invalid-boot.jsonl"
    source.write_text(json.dumps({"line": boot}) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="role_mode"):
        summarize_profile_jsonl(source)


@pytest.mark.parametrize(
    "line, error",
    [
        (
            "AR1 STEP node=0 seq=1 neighbors=0 cycles=10 extra=1",
            "unknown, empty, or duplicate",
        ),
        (
            "AR1 STEP node=0 seq=1 seq=2 neighbors=0 cycles=10",
            "unknown, empty, or duplicate",
        ),
    ],
)
def test_profile_summary_rejects_unknown_or_duplicate_telemetry_fields(
    tmp_path: Path, line: str, error: str
) -> None:
    source = tmp_path / "invalid-telemetry.jsonl"
    source.write_text(json.dumps({"line": line}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        summarize_profile_jsonl(source)


def test_profile_summary_rejects_nonmonotonic_step_sequence(tmp_path: Path) -> None:
    source = tmp_path / "stale-step.jsonl"
    source.write_text(
        "\n".join(
            json.dumps({"line": line})
            for line in (
                "AR1 STEP node=0 seq=7 neighbors=0 cycles=10",
                "AR1 STEP node=0 seq=7 neighbors=0 cycles=10",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="stale or out of order"):
        summarize_profile_jsonl(source)


def test_profile_summary_rejects_quantization_drift_within_node(tmp_path: Path) -> None:
    source = tmp_path / "quant-drift.jsonl"
    common = (
        "role_mode=continuous role_action_contract=continuous_q7_role_decoder_v1 "
        "mailbox_schema=1 mailbox_slot_order=sender_id_ascending_compact_v1 "
        "mailbox_link_mode=firmware_constant_q7_127 message_dim=8 max_neighbors=6 "
        "meta_dim=4 cycle_hz=32768"
    )
    lines = [
        f"AR1 BOOT node=0 quant=continuous_q7_v2 task_scale_log2=0 {common}",
        f"AR1 BOOT node=0 quant=continuous_q7_task_scale_v3 task_scale_log2=1 {common}",
    ]
    source.write_text(
        "\n".join(json.dumps({"line": line}) for line in lines) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="contract changed"):
        summarize_profile_jsonl(source)


@pytest.mark.parametrize(
    "quant_fields",
    ["", "quant=bogus task_scale_log2=0 ", "quant=continuous_q7_v2 task_scale_log2=999 "],
)
def test_profile_summary_rejects_old_or_invalid_quantization_evidence(
    tmp_path: Path, quant_fields: str
) -> None:
    source = tmp_path / "invalid-quant.jsonl"
    line = (
        f"AR1 BOOT node=0 {quant_fields}role_mode=continuous "
        "role_action_contract=continuous_q7_role_decoder_v1 mailbox_schema=1 "
        "mailbox_slot_order=sender_id_ascending_compact_v1 "
        "mailbox_link_mode=firmware_constant_q7_127 message_dim=8 max_neighbors=6 "
        "meta_dim=4 cycle_hz=32768"
    )
    source.write_text(json.dumps({"line": line}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="quant|task"):
        summarize_profile_jsonl(source)
