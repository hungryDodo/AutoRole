from __future__ import annotations

from pathlib import Path

import pytest

from autorole.train.energy_cost import load_energy_cost_profile
from autorole.train.replay_evaluation import RealizedResourceCost


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "configs/hardware/energy_node0_provisional.yaml"
NODE3_PROFILE = ROOT / "configs/hardware/energy_node3_marker_provisional.yaml"
NODE3_G_PROFILE = ROOT / "configs/hardware/energy_node3_g_qat_provisional.yaml"


def test_provisional_energy_profile_fails_closed_by_default():
    with pytest.raises(ValueError, match="provisional"):
        load_energy_cost_profile(PROFILE)


def test_schema_v1_profile_retains_legacy_zero_event_compatibility(tmp_path):
    legacy = tmp_path / "legacy.yaml"
    legacy.write_text(
        """schema: autorole.energy-cost-profile
schema_version: 1
paper_eligible: true
components_uj:
  sensing: {value: 1, source: legacy}
  communication: {value: 2, source: legacy}
  compute: {value: 3, source: legacy}
  message: {value: 4, source: legacy}
  task: {value: 5, source: legacy}
""",
        encoding="utf-8",
    )

    profile = load_energy_cost_profile(legacy)

    assert profile.schema_version == 1
    assert profile.weights_uj == (1, 2, 3, 4, 5)
    assert profile.event_weights_uj == (0.0,) * 5
    assert profile.normalization_reference_uj == 15


def test_provisional_energy_profile_preserves_measured_and_proxy_sources():
    profile = load_energy_cost_profile(PROFILE, allow_provisional=True)

    assert profile.schema_version == 2
    assert profile.paper_eligible is False
    assert profile.weights_uj[2] == pytest.approx(6.484587503629001)
    assert "ppk2" in profile.sources[2]
    assert "not_measured" in profile.sources[0]
    assert profile.provenance["independent_power_cycles"] == 5
    assert len(profile.provenance["raw_sha256"]) == 5
    assert profile.event_weights_uj == (0.0,) * 5
    assert profile.event_evidence_classes == ("unmeasured_disabled",) * 5
    assert profile.normalization_reference_uj == pytest.approx(sum(profile.weights_uj))
    assert profile.sha256


def test_node3_marker_profile_binds_provisional_operator_energy_without_events():
    with pytest.raises(ValueError, match="provisional"):
        load_energy_cost_profile(NODE3_PROFILE)

    profile = load_energy_cost_profile(NODE3_PROFILE, allow_provisional=True)

    assert profile.profile_id == "node3_ppk2_marker_batch_v1_provisional"
    assert profile.paper_eligible is False
    assert profile.weights_uj == pytest.approx(
        (
            0.0069510322302586865,
            1.7300369755416325,
            9.759000812169054,
            0.01789192916136696,
            0.0,
        )
    )
    assert profile.normalization_reference_uj == pytest.approx(sum(profile.weights_uj))
    assert profile.evidence_classes == (
        "measured",
        "measured",
        "measured",
        "measured",
        "zero_by_contract",
    )
    assert profile.event_weights_uj == (0.0,) * 5
    assert profile.provenance["factory_calibrated_flag"] is False
    assert profile.provenance["independent_power_cycles"] == 1
    assert profile.provenance["raw_sha256"] == [
        "862416e8d3ed0b7951edb8a5c8c7914035b53844a0852354c62857e5169bfc91"
    ]
    assert profile.provenance["firmware_sha256"] == (
        "d4ad96286c10e85277339c1781408302a1e78c31b7736ca4c5dbfaf72553c5c0"
    )


def test_node3_exact_g_profile_uses_only_complete_operator_batches():
    with pytest.raises(ValueError, match="provisional"):
        load_energy_cost_profile(NODE3_G_PROFILE)

    profile = load_energy_cost_profile(NODE3_G_PROFILE, allow_provisional=True)

    assert profile.profile_id == "node3_ppk2_g_qat_cmsis_t16_mb2_provisional"
    assert profile.weights_uj == pytest.approx(
        (
            0.00436226746625615,
            0.766614958167573,
            292.3312648419729,
            0.04261255542364543,
            0.0,
        )
    )
    assert profile.normalization_reference_uj == pytest.approx(sum(profile.weights_uj))
    assert profile.provenance["all_role_operators_complete"] is False
    assert profile.provenance["rejected_operator_rows"] == [
        "reporter.inference_boundary_clipped"
    ]
    assert profile.provenance["checkpoint_sha256"] == (
        "8b762c4016ab9eb0471e8eb8627347eb44b2ca3f69f970367385c7f527bf4de5"
    )
    assert profile.event_weights_uj == (0.0,) * 5


def test_realized_resource_cost_reports_energy_and_normalized_penalty():
    profile = load_energy_cost_profile(PROFILE, allow_provisional=True)
    cost = RealizedResourceCost(0.2, message_dim=4, weights=profile.weights_uj)
    action = {"role_active": [0, 0, 1, 1, 0], "payload_elements": 2}

    assert cost.energy_uj(action) == pytest.approx(profile.weights_uj[2] + 0.025)
    assert cost(action) == pytest.approx(0.2 * cost.utilization(action))

    three_hops = {**action, "attempted_hops": 3}
    assert cost.energy_uj(three_hops) == pytest.approx(
        profile.weights_uj[2] + 3 * 0.025
    )


def test_realized_resource_cost_breaks_down_received_role_and_recovery_events():
    cost = RealizedResourceCost(
        0.5,
        message_dim=4,
        weights=(0, 0, 1, 2, 0),
        event_weights=(3, 0.25, 4, 0.5, 7),
        normalization_reference_uj=10,
    )
    action = {
        "role_active": [0, 0, 1, 1, 0],
        "payload_elements": 2,
        "attempted_hops": 3,
        "received_messages": 2,
        "received_payload_elements": 5,
        "role_update_event": 1,
        "role_switch_l1": 1.5,
        "fault_recovery_event": 1,
    }

    breakdown = cost.breakdown_uj(action)

    assert breakdown["action"]["compute"] == pytest.approx(1)
    assert breakdown["action"]["message"] == pytest.approx(3)
    assert breakdown["event"] == pytest.approx(
        {
            "received_message": 6,
            "received_payload_element": 1.25,
            "role_update": 4,
            "role_switch_l1": 0.75,
            "fault_recovery": 7,
        }
    )
    assert breakdown["total_uj"] == pytest.approx(23)
    assert cost.energy_uj(action) == pytest.approx(23)
    assert cost.utilization(action) == pytest.approx(2.3)
    assert cost(action) == pytest.approx(1.15)
