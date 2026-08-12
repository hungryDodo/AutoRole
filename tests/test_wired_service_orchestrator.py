from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.hardware.wired_service_orchestrator import (
    ExactServiceBinding,
    ServiceObservation,
    WiredServiceNode,
    WiredServicePlan,
    execute_wired_service,
    wired_service_dry_plan,
)
from autorole.hardware.inventory import BoardRecord


ROOT = Path(__file__).resolve().parents[1]


def _boot(node_id: int) -> str:
    return (
        f"AR1 BOOT node={node_id} quant=continuous_q7_v2 task_scale_log2=0 "
        "role_mode=continuous role_action_contract=continuous_q7_role_decoder_v1 "
        "mailbox_schema=1 mailbox_slot_order=sender_id_ascending_compact_v1 "
        "mailbox_link_mode=firmware_constant_q7_127 message_dim=8 max_neighbors=6 "
        "meta_dim=4 cycle_hz=32768 profile_hz=64000000 base_ms=20 "
        "inference_stride=1 state_depth=2 identify_leds=0 identify_pattern=0 "
        "identify_period_ms=0 identify_on_ms=0 kernel=scalar_q7 kernel_scratch=0 "
        "activation_workspace=180 inference_scratch=0 cmsis_nn=0 cmsis_tile=0 "
        "cmsis_message_batch=1"
    )


def _plan() -> WiredServicePlan:
    nodes = tuple(
        WiredServiceNode(
            node_id=node_id,
            probe_serial=f"probe-{node_id}",
            hex_sha256=f"{node_id + 1:064x}",
            expected_boot=_boot(node_id),
        )
        for node_id in range(5)
    )
    return WiredServicePlan(
        nodes=nodes,
        exact_service=ExactServiceBinding(
            node_id=3,
            probe_serial="probe-3",
            hex_sha256=f"{4:064x}",
            ppk2_serial="ppk-3",
        ),
    )


class FakeExecutor:
    def __init__(
        self,
        plan: WiredServicePlan,
        *,
        fail: str | None = None,
        boot_tamper: tuple[str, str] | None = None,
    ):
        self.plan = plan
        self.fail = fail
        self.boot_tamper = boot_tamper
        self.calls: list[str] = []
        self.off_calls = 0

    @staticmethod
    def _observation(node, success: bool = True) -> ServiceObservation:
        return ServiceObservation(
            success=success,
            node_id=node.node_id,
            probe_serial=node.probe_serial,
            hex_sha256=node.hex_sha256,
            detail="injected failure" if not success else "",
        )

    def program_verify(self, node: WiredServiceNode) -> ServiceObservation:
        self.calls.append(f"program:{node.node_id}")
        return self._observation(node, self.fail != f"program:{node.node_id}")

    def run_exact_session(self, exact: ExactServiceBinding) -> ServiceObservation:
        self.calls.append("exact:3")
        return self._observation(exact, self.fail != "exact:3")

    def await_boot(self, node: WiredServiceNode) -> str:
        self.calls.append(f"boot:{node.node_id}")
        line = _boot(4 if self.fail == f"boot:{node.node_id}" else node.node_id)
        if self.boot_tamper is not None and node.node_id == 2:
            line = line.replace(*self.boot_tamper)
        return line

    def force_node3_off(self, exact: ExactServiceBinding) -> None:
        assert exact == self.plan.exact_service
        self.calls.append("off:3")
        self.off_calls += 1


def test_orchestrator_has_a_hardware_free_dry_plan() -> None:
    payload = wired_service_dry_plan(_plan())

    assert payload["dry_run"] is True
    assert payload["hardware_mutated"] is False
    assert payload["not_physical_acceptance"] is True
    assert payload["calibrated"] is False
    assert payload["one_ppk_one_dut"] is True
    assert [row["action"] for row in payload["operations"]] == [
        "program_verify", "program_verify", "program_verify", "exact_ppk_service", "program_verify"
    ]


def test_injected_execution_binds_every_node_and_requires_every_boot() -> None:
    plan = _plan()
    fake = FakeExecutor(plan)

    report = execute_wired_service(plan, fake)

    assert report["status"] == "complete"
    assert report["not_physical_acceptance"] is True
    assert report["calibrated"] is False
    assert report["hardware_mutated"] is None
    assert report["observed_hardware_mutation"] is None
    assert report["hardware_mutation_attestation"] == "not_attested"
    assert fake.calls == [
        "program:0", "program:1", "program:2", "exact:3", "program:4",
        "boot:0", "boot:1", "boot:2", "boot:3", "boot:4", "off:3",
    ]


@pytest.mark.parametrize("failure, expected_calls", [
    ("program:1", ["program:0", "program:1", "off:3"]),
    ("exact:3", ["program:0", "program:1", "program:2", "exact:3", "off:3"]),
    ("boot:2", [
        "program:0", "program:1", "program:2", "exact:3", "program:4",
        "boot:0", "boot:1", "boot:2", "off:3",
    ]),
])
def test_any_failure_halts_later_work_and_always_forces_node3_off(failure, expected_calls) -> None:
    plan = _plan()
    fake = FakeExecutor(plan, fail=failure)

    report = execute_wired_service(plan, fake)

    assert report["status"] == "failed"
    assert fake.calls == expected_calls
    assert fake.off_calls == 1


def test_plan_rejects_node3_probe_or_hex_relabelling() -> None:
    plan = _plan()
    with pytest.raises(ValueError, match="node-3 exact service"):
        WiredServicePlan(
            nodes=plan.nodes,
            exact_service=ExactServiceBinding(
                node_id=3,
                probe_serial="wrong-probe",
                hex_sha256=f"{4:064x}",
                ppk2_serial="ppk-3",
            ),
        )


def test_node_reuses_board_farm_identity_record() -> None:
    record = BoardRecord(
        node_id=1,
        probe_serial="probe-1",
        serial_port="/dev/fake",
        auxiliary_port=None,
        serial_read_write=False,
        mass_storage_mount=None,
        mass_storage_writable=False,
    )

    node = WiredServiceNode.from_board_farm_record(
        record, hex_sha256=f"{2:064x}", expected_boot=_boot(1)
    )

    assert node.node_id == 1
    assert node.probe_serial == "probe-1"


def test_injected_exception_stops_later_nodes_and_still_attempts_shutdown() -> None:
    plan = _plan()
    fake = FakeExecutor(plan)

    def fail_exact(exact: ExactServiceBinding) -> ServiceObservation:
        fake.calls.append("exact:3")
        raise RuntimeError("injected PPK session failure")

    fake.run_exact_session = fail_exact  # type: ignore[method-assign]
    report = execute_wired_service(plan, fake)

    assert report["status"] == "failed"
    assert "exact_ppk_service raised RuntimeError" in str(report["error"])
    assert fake.calls == ["program:0", "program:1", "program:2", "exact:3", "off:3"]


def test_shutdown_failure_remains_a_failed_non_physical_report() -> None:
    plan = _plan()
    fake = FakeExecutor(plan)

    def fail_off(exact: ExactServiceBinding) -> None:
        fake.calls.append("off:3")
        raise RuntimeError("injected off failure")

    fake.force_node3_off = fail_off  # type: ignore[method-assign]
    report = execute_wired_service(plan, fake)

    assert report["status"] == "failed"
    assert "force_node3_off raised RuntimeError" in str(report["error"])
    assert report["not_physical_acceptance"] is True


@pytest.mark.parametrize(
    "before, after",
    [
        ("base_ms=20", "base_ms=21"),
        ("state_depth=2", "state_depth=3"),
        ("identify_leds=0", "identify_leds=1"),
        ("identify_pattern=0", "identify_pattern=1"),
        ("identify_period_ms=0", "identify_period_ms=1"),
        ("identify_on_ms=0", "identify_on_ms=1"),
        ("kernel_scratch=0", "kernel_scratch=1"),
        ("activation_workspace=180", "activation_workspace=181"),
        ("inference_scratch=0", "inference_scratch=1"),
    ],
)
def test_complete_boot_join_rejects_every_previously_unchecked_runtime_field(
    before: str, after: str
) -> None:
    plan = _plan()
    fake = FakeExecutor(plan, boot_tamper=(before, after))

    report = execute_wired_service(plan, fake)

    assert report["status"] == "failed"
    assert report["error"] == "BOOT identity mismatch for node 2"
    assert fake.calls[-2:] == ["boot:2", "off:3"]


def test_cli_is_plan_only_and_has_no_execution_flag(tmp_path: Path) -> None:
    plan = _plan()
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"nodes": [node.as_dict() for node in plan.nodes], "exact_service": plan.exact_service.as_dict()}), encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/hardware/plan_five_node_wired_service.py"), "--plan", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads(result.stdout)["execution_available"] is False
    forbidden = subprocess.run(
        [sys.executable, str(ROOT / "scripts/hardware/plan_five_node_wired_service.py"), "--execute", "--plan", str(path)],
        capture_output=True,
        text=True,
    )
    assert forbidden.returncode != 0
