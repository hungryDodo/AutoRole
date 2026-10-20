import importlib.util
import base64
import binascii
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "validate_experiment_index", ROOT / "scripts/evidence/validate_experiment_index.py"
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
validate_index = MODULE.validate_index
git_history_has_config = MODULE._git_history_has_config


def test_experiment_index_is_the_single_compact_hash_bound_ledger() -> None:
    summary = validate_index(
        ROOT / "EXPERIMENT_INDEX.jsonl", expect_rows=505, require_local=True
    )
    assert summary["unique_ids"] == 505
    assert summary["unique_contract_ids"] == 438
    assert summary["unique_artifacts"] == 898
    assert summary["verified_local_artifacts"] == 898
    assert summary["missing_local_artifacts"] == 0


def test_sensor_affine_host_boundary_is_not_physical_role_or_export_evidence() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-sensor-affine-q7-host-boundary-v1-20261020")
    path = ROOT / row["raw_result"]
    assert MODULE._sha256(path) == row["raw_result_sha256"]
    result = json.loads(path.read_bytes())
    assert result["schema"] == "autorole.sensor_affine_q7_host_boundary.v1"
    assert result["validation"]["returncode"] == 0
    assert result["numeric_goldens"]["total_compared_int8_values"] == 15516
    assert result["numeric_goldens"]["mismatch_count"] == 0
    assert result["numeric_goldens"]["discovered_pre_fix_failure"]["mismatches"] == 4
    assert result["driver_cases"]["affine_temp_without_channel_unit_mapping"] == "compile_rejected"
    boundary = result["measurement_boundary"]
    assert boundary["host_cpp_and_numpy_only"]
    assert not any(value for key, value in boundary.items() if key != "host_cpp_and_numpy_only")


def test_spatial_metadata_audit_does_not_certify_native_clock_or_invalidate_paper() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-spatial-audio-reference-metadata-audit-v1-20261020")
    path = ROOT / row["raw_result"]
    assert MODULE._sha256(path) == row["raw_result_sha256"]
    result = json.loads(path.read_bytes())
    assert result["schema"] == "autorole.spatial_audio_reference_metadata_audit.v1"
    assert not any(result["measurement_boundary"].values())
    assert not result["observations"]["native_three_integer_csv_mapping_verified"]
    assert len(result["retained_author_material"]) == 2
    for source in result["retained_author_material"]:
        raw = source["original_utf8_body"].encode()
        assert source["returncode"] == 0 and source["http_status"] == "200"
        assert len(raw) == source["size_bytes"]
        assert hashlib.sha256(raw).hexdigest() == source["sha256"]
        assert hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() == source["expected_git_blob"]


def test_spatial_audio_readiness_is_not_native_performance_or_license_acceptance() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-spatial-audio-source-readiness-v1-20261020")
    path = ROOT / row["raw_result"]
    assert MODULE._sha256(path) == row["raw_result_sha256"]
    result = json.loads(path.read_bytes())
    assert result["schema"] == "autorole.spatial_audio_source_readiness.v1"
    boundary = result["measurement_boundary"]
    assert boundary["audio_body_bytes_downloaded"] == 0
    assert not any(boundary[key] for key in (
        "annotations_downloaded", "training_or_evaluation_run", "license_accepted",
        "new_role_performance_claim", "whole_goal_blocked", "reported_paper_results_are_our_reproduction",
    ))
    sins = result["source_decisions"]["original_SINS"]["rights_conflict"]
    assert sins["metadata_license"] == "cc-by-4.0"
    assert sins["decision"] == "DEFER_DATA_USE_FOR_OWNER_TERMS_DECISION_NOT_AUTOMATIC_ACCEPTANCE"
    probe = next(p for p in result["observed_access_probes"] if "requested_range" in p)
    assert probe["body_bytes_read"] == 0
    assert probe["decision"] == "ACCESS_UNRESOLVED_NOT_DATA_OR_SCIENTIFIC_FAILURE"
    table = result["published_libriwasn_table2_not_our_results"]
    assert table["columns"] == ["0L", "0S", "OV10", "OV20", "OV30", "OV40", "Avg"]
    for room in ("T60_200ms", "T60_800ms"):
        assert len(table[room]) == 3
        assert all(len(values) == 7 for values in table[room].values())
    assert table["T60_800ms"]["Sys3_one_array_masks_all_devices_beamforming"][-1] == 4.47
    assert not row["boundaries"]["native_experiment"]
    assert not row["boundaries"]["all_critical_paths_hard_blocked"]


def test_libriwasn_bounded_access_retains_annotation_not_role_or_clock_proof() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-libriwasn-v2-bounded-access-v1-20261020")
    path = ROOT / row["raw_result"]
    assert MODULE._sha256(path) == row["raw_result_sha256"]
    result = json.loads(path.read_bytes())
    assert result["schema"] == "autorole.libriwasn_v2_bounded_access.v1"
    boundary = result["measurement_boundary"]
    assert boundary["audio_body_bytes_downloaded"] == 0
    assert boundary["annotations_downloaded"]
    assert not any(boundary[key] for key in (
        "whole_archive_downloaded", "training_or_evaluation_run",
        "cross_device_clock_alignment_verified", "new_role_performance_claim",
    ))
    archive = result["archive"]
    assert (archive["archive_total_bytes"], archive["members"], archive["wav_files"]) == (4375877496, 131, 90)
    annotation = result["annotation"]
    original = base64.b64decode(annotation["original_body_base64"], validate=True)
    assert len(original) == annotation["size_bytes"] == 976
    assert hashlib.sha256(original).hexdigest() == annotation["sha256"]
    assert f"{binascii.crc32(original):08x}" == annotation["crc32"] == "fa3f23f4"
    assert "_session0_" in annotation["path"]
    assert result["task_review"]["binary_vad_is_control"]
    assert not result["task_review"]["zero_overlap_proves_overlap_headroom"]


def test_libriwasn_short_prefix_is_retained_but_not_scored_as_clock_evidence() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-libriwasn-dev-reference-clock-probe-v1-20261020")
    path = ROOT / row["raw_result"]
    assert MODULE._sha256(path) == row["raw_result_sha256"]
    result = json.loads(path.read_bytes())
    prefix_path = ROOT / result["prefix_artifact"]["path"]
    assert MODULE._sha256(prefix_path) == result["prefix_artifact"]["sha256"]
    prefix = json.loads(prefix_path.read_bytes())
    assert len(base64.b64decode(prefix["body_base64"], validate=True)) == 133040
    assert prefix["curl_returncode"] == 28
    assert result["fixed_protocol"]["seconds"] == 10
    assert result["observed_WAV_header"]["available_seconds"] == 1.0223125
    assert not result["hypothesis_assessed"] and not result["clock_or_quality_verified"]
    assert result["overall_decision"] == "NOT_ASSESSED_INCOMPLETE_TRANSFER_NOT_A_SCIENTIFIC_NEGATIVE"
    assert result["analysis"]["decision"] == "INCONCLUSIVE_INSUFFICIENT_COMPLETE_AUDIO"
    assert "controls" not in result["analysis"] and "log_rms" not in result["analysis"]


def test_libriwasn_resume_preserves_contiguous_bytes_and_frozen_clock_boundary() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-libriwasn-dev-reference-clock-resume-v1-20261020")
    path = ROOT / row["raw_result"]
    assert MODULE._sha256(path) == row["raw_result_sha256"]
    result = json.loads(path.read_bytes())
    parent = json.loads((ROOT / "outputs/p1r_spatial/libriwasn_dev_reference_clock_probe_v1.json").read_bytes())
    assert result["frozen_protocol"] == parent["fixed_protocol"]
    assert result["instrument_source"] == parent["instrument_source"]
    assert not result["clock_verified"] and not result["role_gain"]
    assert 1 <= result["attempt_count"] <= 30
    assert result["combined_compressed_bytes"] <= 2 * 1024 * 1024
    next_start, body_bytes = 1779769702, 0
    for binding in result["chunks"]:
        chunk_path = ROOT / binding["path"]
        assert MODULE._sha256(chunk_path) == binding["sha256"]
        chunk = json.loads(chunk_path.read_bytes())
        body = base64.b64decode(chunk["body_base64"], validate=True)
        assert hashlib.sha256(body).hexdigest() == chunk["body_sha256"]
        assert len(body) == chunk["body_bytes"] == binding["body_bytes"]
        assert chunk["start"] == next_start
        assert chunk["end"] == min(next_start + 65535, 1781733937)
        if chunk["decision"] == "COMPLETE_ADVANCE_CONTIGUOUS_ONLY":
            assert chunk["headers_verified_before_read"] and chunk["curl_returncode"] == 0
            assert len(body) == chunk["end"] - chunk["start"] + 1
            final = chunk["response_history"][-1]
            assert final["status"] == 206
            assert final["headers"]["content-range"] == f"bytes {next_start}-{chunk['end']}/4375877496"
            next_start = chunk["end"] + 1
            body_bytes += len(body)
        else:
            assert binding is result["chunks"][-1]
    assert result["combined_compressed_bytes"] == 132916 + body_bytes
    analysis = result["analysis"]
    assert result["hypothesis_assessed"] == (analysis["decision"] in {"ZERO_OFFSET_SUPPORT", "ZERO_OFFSET_NOT_SUPPORTED"})
    if analysis["decision"] != "INCONCLUSIVE_INSUFFICIENT_COMPLETE_AUDIO":
        assert analysis["decision"] in {"ZERO_OFFSET_SUPPORT", "ZERO_OFFSET_NOT_SUPPORTED", "INCONCLUSIVE_MISSING_LABEL_CLASS"}
        assert len(analysis["log_rms"]) == 250 and all(len(frame) == 8 for frame in analysis["log_rms"])
        assert [c["offset_seconds"] for c in analysis["controls"]] == [-2, 0, 2]
        for control in analysis["controls"]:
            assert control["positive_frames"] + control["negative_frames"] == 250
            assert len(control["labels"]) == 250 and len(control["channels"]) == 8
            for channel in control["channels"]:
                values = [frame[channel["channel"]] for frame in analysis["log_rms"]]
                on = [v for v, active in zip(values, control["labels"]) if active]
                off = [v for v, active in zip(values, control["labels"]) if not active]
                if on and off:
                    expected = sum(on) / len(on) - sum(off) / len(off)
                    assert abs(channel["log_rms_contrast"] - expected) < 1e-10
                else:
                    assert channel["log_rms_contrast"] is None and channel["point_biserial"] is None
    else:
        assert analysis["decision"].startswith("INCONCLUSIVE")
        assert "log_rms" not in analysis and "controls" not in analysis


def test_shared_input_review_is_not_a_physical_or_whole_actor_causality_claim() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-shared-input-causal-cut-audit-v1-20261020")
    path = ROOT / row["raw_result"]
    assert MODULE._sha256(path) == row["raw_result_sha256"]
    result = json.loads(path.read_bytes())
    assert result["tests"]["passed"] == 17
    assert result["tests"]["new_parameterized_multinode_cases"] == 3
    assert not any(result["boundaries"].values())
    assert len(result["observations"]) == 3
    source = next(s for s in result["provenance"]["source_files"] if s["path"] == "tests/test_data_types.py")
    assert MODULE._sha256(ROOT / source["path"]) == source["sha256"] or git_history_has_config(source["path"], source["sha256"])


def test_paid_rendezvous_retains_all_controls_and_full_radio_costs() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-epa-aqs-pm25-rendezvous-v1-20261020")
    raw = ROOT / row["raw_result"]
    assert raw.stat().st_size == 59429728
    assert MODULE._sha256(raw) == row["raw_result_sha256"]
    result = json.loads(raw.read_bytes())
    assert result["error"] is None and result["source_free_gate"]["rows"] == 48
    assert result["result"]["source_reuse"]["native_source_reread"] is False
    assert result["config_sha256"] == row["config_sha256"]
    assert row["boundaries"]["full_radio_mode_and_control_costs"]
    assert not row["boundaries"]["role_gain"] and not row["boundaries"]["measured_energy"]
    policies = {"fixed_dense", "fixed_sparse2", "fixed_sparse3", "paid_watch"}
    for phase in result["result"]["phases"].values():
        assert len(phase["rows"]) == 24 and {r["policy"] for r in phase["rows"]} == policies
        assert all(r["cost"]["local_sensing_attempts"] == 11664 for r in phase["rows"])
        assert all(r["rendezvous"]["cost"]["beacon_tx_bytes"] == (3159 if r["policy"] == "paid_watch" else 0)
                   for r in phase["rows"])
    probe = {r["policy"]: r for r in result["result"]["phases"]["probe"]["rows"]
             if r["seed"] == 2026101904 and r["erasure_probability"] == 0}
    assert (probe["paid_watch"]["fn"], probe["paid_watch"]["fp"]) == (7, 1)
    assert (probe["fixed_sparse2"]["fn"], probe["fixed_sparse2"]["fp"]) == (6, 4)


def test_ack_leased_clearing_retains_all60_rows_and_quality_harms() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-epa-aqs-pm25-ack-leased-clearing-v1-20261020")
    raw = ROOT / row["raw_result"]
    assert raw.stat().st_size == 74036706 and MODULE._sha256(raw) == row["raw_result_sha256"]
    record = json.loads(raw.read_bytes())
    assert record["error"] is None and record["source_free_gate"]["rows"] == 60
    assert record["result"]["parity"]["retained_rendezvous_exact_rows"] == 48
    assert not row["boundaries"]["role_gain"] and not row["boundaries"]["unannounced_sink_reset_guarantee"]
    for phase in record["result"]["phases"].values():
        assert len(phase["rows"]) == 30
        for r in phase["rows"]:
            if r["policy"] == "ack_clear2":
                assert r["rendezvous"]["cost"]["beacon_tx_bytes"] == 0
                assert r["rendezvous"]["cost"]["receiver_plan_updates"] == 1458
    probe = {(r["policy"], r["erasure_probability"]): r for r in record["result"]["phases"]["probe"]["rows"]
             if r["seed"] == 2026101904}
    assert (probe["ack_clear2", 0.]["fn"], probe["ack_clear2", 0.]["fp"]) == (6, 1)
    assert probe["ack_clear2", .2]["fn"] == 8 > probe["fixed_sparse2", .2]["fn"] == 6


def test_shared_ACK_promise_retains72rows_costs_tail_and_absent_newPOS_gain() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    entry = next(r for r in rows if r["id"] == "autorole-p1r-epa-aqs-pm25-ack-shared-promise-v1-20261020")
    raw = ROOT / entry["raw_result"]
    assert raw.stat().st_size == 92559727 and MODULE._sha256(raw) == entry["raw_result_sha256"]
    record = json.loads(raw.read_bytes())
    assert record["error"] is None and record["source_free_gate"]["rows"] == 72
    assert record["result"]["parity"]["retained_rendezvous_exact_rows"] == 60
    exact = 0
    for group in record["result"]["phases"].values():
        assert len(group["rows"]) == 36
        base = {(r["seed"], r["erasure_probability"]): r for r in group["rows"] if r["policy"] == "ack_clear2"}
        for r in group["rows"]:
            if r["policy"] != "ack_promise2": continue
            b = base[r["seed"], r["erasure_probability"]]
            assert r["rendezvous"]["boundary"]["unpaid_tail_hours"] == 0
            assert r["wire"]["ack_frame_bytes"] == 15
            assert r["cost"]["ack_tx_bytes"] == 15 * r["cost"]["ack_tx_attempts"]
            assert r["fn"] == b["fn"]
            exact += r["alarm"] == b["alarm"]
            for h, (new, old) in enumerate(zip(r["send_node_bitmasks"], b["send_node_bitmasks"])):
                positive = sum(1 << j for j, flag in enumerate(group["local_flags"][h]) if flag == 2)
                assert not (new & ~old & positive)
    assert exact == 11


def test_experiment_index_does_not_embed_retired_governance_payloads() -> None:
    rows = [
        json.loads(line)
        for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert rows
    assert all("legacy" not in row and "original_config" not in row for row in rows)
    assert all(
        artifact["path"].split("/", 1)[0]
        in {".researchops", "artifacts", "data", "outputs", "runs"}
        for row in rows
        for artifact in row["artifacts"]
    )


def test_changed_source_register_preserves_historical_config_identity() -> None:
    assert git_history_has_config(
        "configs/datasets/sources.yaml",
        "987675cbb756f3c8f8f40478392febc83dd573a43cf17186d53619f1e5e080e1",
    )


def test_retired_uwa_preserves_result_bytes_and_recoverable_config_identity() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    retired = [row for row in rows if row["id"].startswith("autorole-p1r-uwa-")]
    assert len(retired) == 2
    for row in retired:
        assert git_history_has_config(row["config"], row["config_sha256"])
        raw = ROOT / row["raw_result"]
        assert raw.is_file()
        assert MODULE._sha256(raw) == row["raw_result_sha256"]


def test_retired_chirpbox_rework_preserves_shared_code_and_historical_evidence() -> None:
    for relative in (
        "src/autorole/data/chirpbox_active_rework.py",
        "src/autorole/data/chirpbox_active_rework_experiment.py",
        "scripts/data/run_chirpbox_active_rework.py",
        "tests/test_chirpbox_active_rework.py",
    ):
        assert not (ROOT / relative).exists()
    from autorole.data.chirpbox_active_experiment import load_experiment_config

    config = load_experiment_config(ROOT / "configs/tasks/chirpbox_active_link_monitoring.yaml")
    assert "bounded_rework" not in config
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    retained = [row for row in rows if row["id"].startswith("autorole-p1r-chirpbox-")]
    assert len(retained) == 2
    assert retained[-1]["status"] == "CLOSE_CHIRPBOX_K4_CURRENT_MATRIX_REWORK_AND_PIVOT"
    for row in retained:
        assert git_history_has_config(row["config"], row["config_sha256"])
        raw = ROOT / row["raw_result"]
        assert raw.stat().st_size == next(
            item["size_bytes"] for item in row["artifacts"] if item["path"] == row["raw_result"]
        )
        assert MODULE._sha256(raw) == row["raw_result_sha256"]
