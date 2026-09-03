from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from autorole.data.orebro_release_contention_completion import (
    _first_contender_count,
    _summaries,
    priority_sift_block,
)
from autorole.data.orebro_release_contention_completion_config import (
    EXPECTED_MAPPING_SHA256,
    load_contention_completion_config,
    load_contention_completion_config_text,
)
from autorole.data.orebro_release_contention_diagnostic_config import (
    load_orebro_contention_diagnostic_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/orebro_release_contention_root_cause_completion.yaml"
BASE_CONFIG = ROOT / "configs/tasks/orebro_release_contention_prior_art_diagnostic.yaml"
RUNNER = ROOT / "scripts/data/run_orebro_release_contention_completion.py"


def _priority_spec() -> dict[str, object]:
    return {
        "identity": "train_priority_prefix4_sift_w8",
        "tail_window_slots": 8,
        "tail_alpha": 0.8,
        "maximum_tail_rounds_per_block": 8,
    }


def _block(nodes: tuple[int, ...], *, prefix: int = 4):
    return priority_sift_block(
        nodes,
        tuple(range(27)),
        prefix,
        _priority_spec(),
        load_orebro_contention_diagnostic_config(BASE_CONFIG),
        seed=1301,
        experiment_id=4,
        monitoring_start=10,
        absolute_block=20,
    )


def test_config_freezes_nearest_controls_and_consumed_boundary() -> None:
    config = load_contention_completion_config(CONFIG)
    assert config["new_controls"]["train_first_crossing_coloring"][
        "mapping_sha256"
    ] == EXPECTED_MAPPING_SHA256
    assert [
        item["value"]
        for item in config["new_controls"]["train_priority_sift"]["prefix_sizes"]
    ] == [4, 7]
    assert config["split"]["all_source_experiments_are_consumed"] is True
    assert config["decision"]["do_not_claim_all_mac_research_is_exhausted"] is True
    changed = CONFIG.read_text(encoding="utf-8").replace(
        "maximum_tail_rounds_per_block: 8", "maximum_tail_rounds_per_block: 9"
    )
    with pytest.raises(ValueError, match="priority-Sift controls changed"):
        load_contention_completion_config_text(changed)


def test_priority_prefix_returns_first_active_unique_node_and_suppresses_tail() -> None:
    result = _block((0, 8))
    assert result.attempted_reports == 1
    assert result.delivered_reports == 1
    assert result.suppressed_reports == 1
    assert result.collision_slots == 0
    assert result.completion_slots == 1


def test_priority_tail_is_literal_keyed_sift_and_iteration_order_invariant() -> None:
    forward = _block((8, 9, 10))
    reverse = _block((10, 9, 8))
    assert forward == reverse
    assert forward.sink_listen_slots >= 5
    assert forward.contention_rounds <= 8
    assert forward.delivered is True


def test_priority_idle_window_and_invalid_rank_fail_closed() -> None:
    empty = _block(())
    assert empty.sink_listen_slots == 12
    assert empty.attempted_reports == 0
    with pytest.raises(ValueError, match="not a node permutation"):
        priority_sift_block(
            (8,),
            (0,) * 27,
            4,
            _priority_spec(),
            load_orebro_contention_diagnostic_config(BASE_CONFIG),
            seed=1,
            experiment_id=1,
            monitoring_start=10,
            absolute_block=20,
        )


def test_maximum_contender_basis_uses_first_crossing_not_later_values() -> None:
    scores = np.zeros((3, 27), dtype=np.float64)
    scores[1, :7] = 2.0
    scores[2, :] = 2.0
    assert _first_contender_count({"scores": scores}, 1.0) == 7


def test_combined_summary_records_parent_rows_by_reference() -> None:
    arm = {
        "identity": "arm",
        "spec": {},
        "aggregate": {},
        "by_experiment": [],
        "case_rows": [{}],
    }
    rows = _summaries([arm], [{**arm, "identity": "new"}])
    assert [row["case_rows_retained_in"] for row in rows] == [
        "parent_result",
        "this_result",
    ]


def test_runner_default_is_nonwriting_and_does_not_open_source(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = importlib.util.spec_from_file_location("orebro_contention_completion_runner", RUNNER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        module,
        "load_orebro_3dsen",
        lambda *_args, **_kwargs: pytest.fail("dry run opened Örebro source data"),
    )
    monkeypatch.setattr(
        module,
        "_exclusive_json",
        lambda *_args, **_kwargs: pytest.fail("dry run attempted publication"),
    )
    assert module.main([]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["scientific_run"] is False
    assert payload["opens_source_data"] is False
    assert payload["total_paired_controls_if_actual"] == 15


def test_runner_captures_repository_state_before_project_imports() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert source.index("LAUNCH_STATE = _repository_state()") < source.index(
        "from autorole.data.orebro_3dsen import"
    )
