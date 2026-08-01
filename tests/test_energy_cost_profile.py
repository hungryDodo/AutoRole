from __future__ import annotations

from pathlib import Path

import pytest

from autorole.train.energy_cost import load_energy_cost_profile
from autorole.train.replay_evaluation import RealizedResourceCost


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "configs/hardware/energy_node0_provisional.yaml"


def test_provisional_energy_profile_fails_closed_by_default():
    with pytest.raises(ValueError, match="provisional"):
        load_energy_cost_profile(PROFILE)


def test_provisional_energy_profile_preserves_measured_and_proxy_sources():
    profile = load_energy_cost_profile(PROFILE, allow_provisional=True)

    assert profile.paper_eligible is False
    assert profile.weights_uj[2] == pytest.approx(6.484587503629001)
    assert "ppk2" in profile.sources[2]
    assert "not_measured" in profile.sources[0]
    assert profile.provenance["independent_power_cycles"] == 5
    assert len(profile.provenance["raw_sha256"]) == 5
    assert profile.sha256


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
