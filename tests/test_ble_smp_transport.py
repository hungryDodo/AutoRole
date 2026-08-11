from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from autorole.hardware.ble_smp_transport import BleSmpFleetTransport
from autorole.hardware.fleet_executor import execute_fleet_rollout
from autorole.hardware.fleet_update import build_rollout_plan
from ble_smp_test_support import FakeSmpClient, authorization, loaded


def _execute(tmp_path: Path, count: int = 5):
    fleet, update, paths = loaded(tmp_path, count)
    client = FakeSmpClient(paths[4], paths[5])
    report = execute_fleet_rollout(
        fleet, update, BleSmpFleetTransport(client),
        authorization=authorization(fleet, update),
    )
    return report, client


def test_injected_adapter_completes_five_node_rollout_without_hardware_claim(tmp_path: Path):
    report, _ = _execute(tmp_path)
    assert report["succeeded"] is True
    assert report["state_counts"] == {"confirmed": 5}
    assert report["hardware_mutation_capable"] is True
    assert report["hardware_mutated"] is False
    assert report["hardware_io_executed"] is False
    assert report["hardware_mutation_observed"] is False
    assert report["claim_scope"] == "non_hardware_transport_execution"
    assert report["transport_evidence_class"] == "deterministic_fake_smp_no_io"
    assert all(
        row["observation"]["current_image_sha256"] is None
        and row["observation"]["rollback_artifact_sha256"] is None
        for row in report["attestations"]
    )


def test_hex_source_is_decoded_to_exact_mcuboot_binary_for_upload(tmp_path: Path):
    fleet, update, paths = loaded(tmp_path, 1)
    client = FakeSmpClient(paths[4], paths[5])

    execute_fleet_rollout(
        fleet, update, BleSmpFleetTransport(client),
        authorization=authorization(fleet, update),
    )

    assert client.upload_prefix == bytes.fromhex("3db8f396")
    assert client.upload_prefix != b":"
    assert client.upload_total_bytes is not None
    source = Path(paths[1]).parent.joinpath("target.hex").read_bytes()
    assert client.upload_total_bytes < len(source)
    assert client.upload_host_sha256 == hashlib.sha256(source).hexdigest()


def test_hardware_io_without_observed_mutation_has_distinct_claim_scope(tmp_path: Path):
    fleet, update, paths = loaded(tmp_path, 1)
    client = FakeSmpClient(paths[4], paths[5])
    client.hardware_io = True
    client.evidence_class = "declared_hardware_smp_test_double"

    report = execute_fleet_rollout(
        fleet, update, BleSmpFleetTransport(client),
        authorization=authorization(fleet, update),
    )

    assert report["hardware_io_executed"] is True
    assert report["hardware_mutation_observed"] is False
    assert report["claim_scope"] == "hardware_io_transport_execution"


@pytest.mark.parametrize("field", ["current", "target", "rollback", "probe"])
def test_adapter_rejects_missing_conflated_or_jlink_identity_before_client(
    tmp_path: Path, field: str
):
    fleet, update, paths = loaded(tmp_path, 1)
    node = build_rollout_plan(fleet, update)["batches"][0]["nodes"][0]
    if field == "current":
        node.pop("current_mcuboot_image_sha256")
    elif field == "target":
        node["target_mcuboot_image_sha256"] = node["target_image_sha256"]
    elif field == "rollback":
        node["rollback"].pop("mcuboot_image_sha256")
    else:
        node["probe_serial"] = "DK-JLINK"
    client = FakeSmpClient(paths[4], paths[5])
    with pytest.raises(ValueError, match="explicit|conflated|J-Link"):
        BleSmpFleetTransport(client).attest(node)
    assert client.calls == []


@pytest.mark.parametrize("mode", ["unauthenticated", "connect", "uid"])
def test_identity_authentication_and_connection_fail_preflight(
    tmp_path: Path, mode: str
):
    fleet, update, paths = loaded(tmp_path, 1)
    client = FakeSmpClient(paths[4], paths[5])
    if mode == "unauthenticated":
        client.unauthenticated = True
    elif mode == "connect":
        client.fail = ("0", "connect")
    else:
        client.spoof_uid_after_status = 0
    with pytest.raises(ValueError, match="authenticated|injected"):
        execute_fleet_rollout(
            fleet, update, BleSmpFleetTransport(client),
            authorization=authorization(fleet, update),
        )


@pytest.mark.parametrize(
    ("fault", "expected"),
    [
        ("upload", "rolled_back"),
        ("drop_stage", "rolled_back"),
        ("request_test_boot", "rolled_back"),
        ("self_test", "rolled_back"),
        ("corrupt_after_test", "manual_recovery_required"),
        ("corrupt_after_confirm", "manual_recovery_required"),
    ],
)
def test_failures_rollback_only_when_confirmed_old_image_is_observed(
    tmp_path: Path, fault: str, expected: str
):
    fleet, update, paths = loaded(tmp_path, 1)
    client = FakeSmpClient(paths[4], paths[5])
    if fault in {"upload", "request_test_boot"}:
        client.fail = ("0", fault)
    elif fault == "drop_stage":
        client.drop_stage.add("0")
    elif fault == "self_test":
        client.self_test_fails.add("0")
    elif fault == "corrupt_after_test":
        client.corrupt_after_test.add("0")
    else:
        client.corrupt_after_confirm.add("0")
    report = execute_fleet_rollout(
        fleet, update, BleSmpFleetTransport(client),
        authorization=authorization(fleet, update),
    )
    assert report["final_states"]["0"] == expected


def test_batch_failure_rolls_back_peer_and_partial_confirmation_quarantines(tmp_path: Path):
    fleet, update, paths = loaded(tmp_path, 3)
    client = FakeSmpClient(paths[4], paths[5])
    client.fail = ("2", "upload")
    report = execute_fleet_rollout(
        fleet, update, BleSmpFleetTransport(client), authorization=authorization(fleet, update)
    )
    assert report["final_states"] == {
        "0": "confirmed", "1": "rolled_back", "2": "rolled_back"
    }

    fleet, update, paths = loaded(tmp_path / "partial", 3)
    client = FakeSmpClient(paths[4], paths[5])
    client.fail = ("2", "confirm")
    report = execute_fleet_rollout(
        fleet, update, BleSmpFleetTransport(client), authorization=authorization(fleet, update)
    )
    assert report["final_states"] == {
        "0": "confirmed", "1": "manual_recovery_required", "2": "rolled_back"
    }


def test_mutating_adapter_requires_hash_bound_authorization(tmp_path: Path):
    fleet, update, paths = loaded(tmp_path, 1)
    with pytest.raises(ValueError, match="authorization"):
        execute_fleet_rollout(
            fleet, update, BleSmpFleetTransport(FakeSmpClient(paths[4], paths[5]))
        )
