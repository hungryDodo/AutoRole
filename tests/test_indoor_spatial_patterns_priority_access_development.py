from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from autorole.data.indoor_spatial_patterns_priority_access_development import (
    ACCESS_ARMS,
    DEFAULT_CONFIG,
    load_priority_access_config,
)


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/data/run_indoor_spatial_priority_access_development.py"


def _script_module():
    spec = importlib.util.spec_from_file_location("priority_access_runner", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_config_freezes_parallel_access_matrix_and_consumed_boundary() -> None:
    config = load_priority_access_config()
    assert config["access"]["candidate_bits"] == [2, 4, 8]
    assert config["access"]["minislot_duration"] == "abstract_unmeasured_work_unit"
    assert config["source"]["held_opened"] is False
    assert config["selection"]["expected_selected_bits"] == 4
    assert config["selection"]["Sample01_is_consumed_replication_not_fresh_validation"]
    assert [tuple(row.values()) for row in config["matrix"]["arms"]] == list(ACCESS_ARMS)
    assert config["access"]["selected_node_may_sleep_after_own_grant"]
    assert config["access"]["losers_listen_until_report_quota_closes"]
    assert config["work"]["candidate_extra_axes"] == [
        "priority_evaluations",
        "priority_timer_elapsed_minislots",
        "priority_timer_listening_node_minislots",
        "priority_grant_frame_bytes",
        "priority_grant_rx_frame_bytes",
        "q7_state_sync_payload_bytes",
    ]
    assert config["work"]["no_energy_or_physical_latency_conversion"]


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("source", "held_opened", True, "source"),
        ("access", "candidate_bits", [4], "mechanism"),
        ("access", "radio_delivery", "measured", "mechanism"),
        ("access", "selected_node_may_sleep_after_own_grant", False, "mechanism"),
        ("access", "losers_listen_until_report_quota_closes", False, "mechanism"),
        ("work", "candidate_extra_axes", [], "work boundary"),
        ("selection", "expected_selected_bits", 8, "selection"),
        ("decision", "minimum_full_gain", 0.1, "decision"),
        ("claim_boundary", "supports_if_positive", "too_broad", "claim boundary"),
    ],
)
def test_config_mutations_fail_closed(
    tmp_path: Path, section: str, key: str, value: object, message: str
) -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    raw[section][key] = value
    target = tmp_path / "config.yaml"
    target.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_priority_access_config(target)


def test_parent_result_is_not_required_to_parse_or_dry_run(monkeypatch, capsys) -> None:
    module = _script_module()

    def forbidden(*_args, **_kwargs):
        pytest.fail("dry runner reached scientific computation")

    monkeypatch.setitem(module.main.__globals__, "_repository_state", lambda: ("a" * 40, "dirty"))
    import autorole.data.indoor_spatial_patterns_priority_access_development as development

    monkeypatch.setattr(development, "run_priority_access_development_matrix", forbidden)
    assert module.main([]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "actual": False,
        "arms_per_phase_and_view": 9,
        "candidate_bits": [2, 4, 8],
        "consumed_replication": "Sample01",
        "fit_campaign": "Sample00",
        "held_opened": False,
        "opens_source": False,
        "ready": True,
        "writes_output": False,
    }
