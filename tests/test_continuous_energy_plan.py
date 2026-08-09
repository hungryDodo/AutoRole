from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from autorole.hardware.continuous_energy_plan import load_continuous_energy_plan


CONFIG = Path("configs/experiments/continuous_role_energy_v1.yaml")


def test_repository_plan_separates_capture_blockers_from_evidence_gates():
    plan = load_continuous_energy_plan(CONFIG)

    assert plan["ready_for_capture"] is False
    assert plan["initial_power_cycles"] == 3
    assert plan["maximum_power_cycles"] == 5
    assert plan["agent_actions"] == []
    assert plan["human_actions"] == ["replacement_known_good_dk_pending"]
    assert plan["firmware_load_policy"] == "auto_once_then_semiautomated"
    assert plan["repeatable_automatic_load_verified"] is False
    assert plan["manual_flash_fallback_allowed"] is True
    assert plan["current_dk_readonly_attach_exhausted"] is True
    assert set(plan["evidence_gates"]) == {
        "ppk2_conversion_validation_pending",
        "known_load_control_pending",
        "quality_noninferiority_margin_pending",
    }
    assert len(plan["conditions"]) == 10
    assert len(plan["events"]) == 5


def test_plan_can_capture_before_optional_paper_evidence_is_complete(tmp_path: Path):
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    trajectory = tmp_path / "trajectory.json"
    trajectory.write_text("{}\n", encoding="utf-8")
    data["dut"]["measurement_image_loaded_and_verified"] = True
    data["trajectory"]["integer_reference_artifact"] = str(trajectory)
    ready = tmp_path / "ready.yaml"
    ready.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    plan = load_continuous_energy_plan(ready)

    assert plan["ready_for_capture"] is True
    assert plan["blockers"] == []
    assert plan["ready_for_paper_evidence"] is False
    assert plan["human_actions"] == []


def test_plan_accepts_known_load_instead_of_official_app_export(tmp_path: Path):
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    trajectory = tmp_path / "trajectory.json"
    conversion = tmp_path / "known-load.json"
    trajectory.write_text("{}\n", encoding="utf-8")
    conversion.write_text("{}\n", encoding="utf-8")
    data["dut"]["measurement_image_loaded_and_verified"] = True
    data["trajectory"]["integer_reference_artifact"] = str(trajectory)
    data["calibration"]["selected_validation_method"] = "known_load"
    data["calibration"]["validation_evidence"] = str(conversion)
    data["calibration"]["known_load_control_passed"] = True
    data["quality"]["noninferiority_delta"] = 0.02
    ready = tmp_path / "paper-ready.yaml"
    ready.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    plan = load_continuous_energy_plan(ready)

    assert plan["ready_for_capture"] is True
    assert plan["ready_for_paper_evidence"] is True
    assert plan["evidence_gates"] == []


def test_continuous_energy_plan_rejects_premature_event_coefficients(tmp_path: Path):
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    changed = deepcopy(data)
    changed["events"]["role_update"] = "measured"
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(changed, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="remain disabled"):
        load_continuous_energy_plan(path)
