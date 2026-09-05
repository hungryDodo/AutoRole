from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from autorole.data.indoor_spatial_patterns_active_role_development import (
    DEFAULT_CONFIG,
    EXPECTED_ARMS,
    load_active_role_config,
    run_active_role_development_view,
)


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/data/run_indoor_spatial_active_role_development.py"


def _native(rows: int, *, shift: float = 0.0) -> np.ndarray:
    time = np.arange(rows, dtype=np.float64)
    common = 22.0 + shift + np.sin(time / 900.0) + 0.25 * np.sin(time / 117.0)
    values = np.empty((rows, 13), dtype=np.float64)
    for node in range(13):
        values[:, node] = (
            common
            + node * 0.06
            + 0.18 * np.sin(time / (80.0 + node) + node * 0.4)
        )
    return values


def _script_module():
    spec = importlib.util.spec_from_file_location("active_role_runner", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_canonical_config_freezes_consumed_development_and_unopened_lab2() -> None:
    config = load_active_role_config()
    assert config["source"]["model_and_codec_fit"] == "Sample00_first_half"
    assert config["source"]["mechanism_selection"] == "Sample00_final_quarter"
    assert config["source"]["consumed_replication"] == "Sample01_complete"
    assert config["source"]["held_opened"] is False
    assert [tuple(row.values()) for row in config["arms"]["rows"]] == list(EXPECTED_ARMS)
    assert config["mechanism"]["access_model"].endswith("contention_ceiling")
    assert config["selection"]["evidence_class"] == "consumed_development_mechanism_screen"
    assert config["selection"][
        "mechanism_was_designed_after_inspecting_consumed_LAB1_diagnostics"
    ]
    assert config["selection"]["Sample01_is_consumed_replication_not_fresh_validation"]


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("source", "held_opened"), True, "source boundary"),
        (("mechanism", "active_count"), 9, "mechanism"),
        (("mechanism", "q7_scale_margin"), 2.0, "mechanism"),
        (("decision", "minimum_task_gain"), 0.10, "decision"),
        (
            ("decision", "minimum_common_unreported_gain_for_spatial_claim"),
            0.10,
            "decision",
        ),
    ],
)
def test_config_mutations_fail_closed(
    tmp_path: Path, path: tuple[str, str], value: object, message: str
) -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    raw[path[0]][path[1]] = value
    target = tmp_path / "config.yaml"
    target.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_active_role_config(target)


def test_synthetic_view_has_exact_whole_arm_roster_and_full_denominators() -> None:
    config = load_active_role_config()
    fit = _native(30 * 440)
    replication = _native(30 * 300, shift=0.4)
    result = run_active_role_development_view(
        fit, replication, config, "five_minute"
    )
    assert result["model_segment"] == [0, 220]
    assert result["selection_segment"] == [330, 440]
    for phase in ("selection", "consumed_replication"):
        rows = result[phase]["rows"]
        assert tuple(rows) == tuple(row[0] for row in EXPECTED_ARMS)
        expected_steps = (110 if phase == "selection" else 300) - 1
        assert all(row["full_n"] == expected_steps * 13 for row in rows.values())
        assert all(row["active_sensing_node_bins"] == expected_steps * 8 for row in rows.values())
        assert len({row["steady_reports"] for row in rows.values()}) == 1
        comparison = result[phase]["comparison"]
        assert all(comparison["minimum_required_work"]["exact_parity"].values())
        assert comparison["minimum_required_work"]["system_work_nonincrease"] is False


def test_dry_runner_never_opens_source_or_writes(monkeypatch, capsys) -> None:
    module = _script_module()

    def forbidden(*_args, **_kwargs):
        pytest.fail("dry runner reached scientific computation")

    monkeypatch.setitem(
        module.main.__globals__, "_repository_state", lambda: ("a" * 40, " dirty")
    )
    import autorole.data.indoor_spatial_patterns_active_role_development as development

    monkeypatch.setattr(development, "run_active_role_development_matrix", forbidden)
    assert module.main([]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "actual": False,
        "arms_per_phase_and_view": 6,
        "consumed_replication": "Sample01",
        "fit_campaign": "Sample00",
        "held_opened": False,
        "opens_source": False,
        "ready": True,
        "views": ["five_minute", "fifteen_minute"],
        "writes_output": False,
    }
