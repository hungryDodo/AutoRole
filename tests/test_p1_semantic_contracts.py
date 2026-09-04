from __future__ import annotations

from pathlib import Path

import pytest

from autorole.data.registry import load_dataset_registry, resolve_adapter
from autorole.data.task_spec import load_budget_specs, load_information_sets, load_task_spec


def test_registry_has_exact_selected_portfolio_and_graph_boundaries() -> None:
    registry = load_dataset_registry()
    assert registry.portfolio == {
        "spatial": ("intel_lab", "freiburg_weather", "orebro_3dsen", "battledim"),
        "representation": ("opportunity", "pamap2", "mhealth"),
        "process_controls": ("uci_hydraulic", "metropt3", "exathlon"),
        "link": ("flocklab_link_quality",),
        "fallbacks": ("sensorscope", "wesad"),
    }
    assert len(registry.records) == 13
    for record in registry.records:
        assert set(record.semantic["structure"]) == {
            "g_sense", "g_radio", "g_interact", "coordinates"
        }
        assert record.semantic["normalization"]["fit_on"] == "train_only"
    assert registry.by_id("freiburg_weather").semantic["structure"]["g_radio"] is None
    assert registry.by_id("battledim").semantic["structure"]["g_radio"] is None
    assert registry.by_id("exathlon").semantic["structure"]["g_radio"] is None
    assert registry.by_id("exathlon").semantic["rights"]["status"] == "restricted"
    assert "nominal_hydraulic" in registry.by_id("battledim").semantic["structure"]["g_sense"]["type"]
    assert registry.by_id("flocklab_link_quality").semantic["structure"]["g_radio"]
    assert registry.by_id("flocklab_link_quality").semantic["structure"]["g_sense"] is None
    intel = registry.by_id("intel_lab")
    assert intel.adapter == "autorole.data.intel_wall_clock.load_intel_wall_clock_dataset"
    assert "per-mote sequence" in intel.semantic["clock"]["timestamp_semantics"]
    assert "never join" in intel.semantic["clock"]["synchronization"]
    assert intel.semantic["split"]["raw_unit"].startswith("contiguous wall-clock")


def test_every_admitted_adapter_resolves() -> None:
    registry = load_dataset_registry()
    for record in registry.records:
        if record.semantic["admission"]["status"] == "admitted":
            assert callable(resolve_adapter(record))


def test_task_specs_bind_information_budget_and_leakage_rules() -> None:
    info = load_information_sets("configs/tasks/information_sets.yaml")
    budgets = load_budget_specs("configs/tasks/budgets.yaml")
    assert set(info) == {"O0", "O1", "O2_LITE"}
    assert info["O0"].admission_eligible and not info["O0"].privileged
    assert info["O1"].privileged and not info["O1"].admission_eligible
    assert info["O2_LITE"].privileged and not info["O2_LITE"].admission_eligible
    assert budgets["fixed_k_4"].reporters(41) == 4
    assert budgets["fixed_fraction_20pct"].reporters(41) == 8
    for path in (
        "configs/tasks/task_a_field_reconstruction.yaml",
        "configs/tasks/task_b_fault_monitoring.yaml",
    ):
        spec = load_task_spec(path)
        assert spec.info_sets == ("O0", "O1", "O2_LITE")
        assert spec.graphs["g_radio"] is None
        assert "current_unselected_values" in spec.forbidden_inputs
        assert "test_fit_statistics" in spec.forbidden_inputs


def test_task_loader_rejects_dataset_or_information_drift(tmp_path: Path) -> None:
    source = Path("configs/tasks/task_a_field_reconstruction.yaml").read_text(encoding="utf-8")
    unknown = tmp_path / "unknown.yaml"
    unknown.write_text(source.replace("intel_lab", "invented_source"), encoding="utf-8")
    with pytest.raises(KeyError):
        load_task_spec(unknown)
    missing = tmp_path / "missing.yaml"
    missing.write_text(source.replace("[O0, O1, O2_LITE]", "[O0, O1]"), encoding="utf-8")
    with pytest.raises(ValueError, match="complete P1 information-set"):
        load_task_spec(missing)
