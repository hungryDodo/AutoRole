from __future__ import annotations

import importlib.util
from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.batadal import BatadalAttackInterval
from autorole.data.batadal_tail_calibrated_fusion import (
    add_one_upper_tail_pvalues,
    evaluate_rootcause_gate,
    fusion_statistic,
    ideal_current_topk_mask,
    verify_parent_reproduction,
)
from autorole.data.batadal_tail_calibrated_fusion_config import (
    FUSION_NAMES,
    load,
    load_text,
)
from autorole.data.batadal_tail_calibrated_fusion_null import (
    circular_oracle_gap_diagnostic,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/batadal_tail_calibrated_fusion_rootcause_v1.yaml"


def test_config_freezes_disjoint_calibration_primary_fusion_and_shift_scope() -> None:
    config = load(CONFIG)

    assert config["split"]["normal_fit_rows"] == [0, 7008]
    assert config["split"]["tail_reference_rows"] == [7008, 7884]
    assert config["split"]["aggregate_threshold_rows"] == [7884, 8761]
    assert config["split"]["tail_reference_count"] == 876
    assert config["split"]["aggregate_threshold_count"] == 877
    assert config["fusions"]["ordered"] == list(FUSION_NAMES)
    assert config["fusions"]["primary"] == "equal_weight_cauchy"
    assert config["gate"]["sensitivity_cannot_advance_alone"]
    assert config["shift_null"]["offsets_inclusive"] == [1, 4176]
    assert config["shift_null"]["offset_count"] == 4176
    assert config["shift_null"]["interpretation"].endswith("not_confirmatory")
    assert all(config["boundaries"].values())


def test_config_rejects_route_selection_or_split_mutation() -> None:
    text = CONFIG.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="config changed"):
        load_text(text.replace("primary: equal_weight_cauchy", "primary: minp_maxlog"))
    with pytest.raises(ValueError, match="config changed"):
        load_text(text.replace("tail_reference_count: 876", "tail_reference_count: 875"))


def test_add_one_tail_mapping_handles_ties_extremes_and_nodes_independently() -> None:
    reference = np.asarray([[0, 10], [1, 20], [1, 30], [2, 40]], dtype=float)
    values = np.asarray([[-1, 25], [1, 100], [3, 0]], dtype=float)

    mapped = add_one_upper_tail_pvalues(reference, values)

    np.testing.assert_allclose(
        mapped,
        np.asarray([[1.0, 3 / 5], [4 / 5, 1 / 5], [1 / 5, 1.0]]),
    )
    changed = reference.copy()
    changed[:, 1] += 10_000
    np.testing.assert_array_equal(
        add_one_upper_tail_pvalues(changed, values)[:, 0], mapped[:, 0]
    )


def test_fusions_are_finite_permutation_invariant_and_maxlog_matches_minp() -> None:
    pvalues = np.asarray([[1 / 5, 2 / 5, 1.0], [4 / 5, 3 / 5, 1 / 5]])
    mask = np.ones_like(pvalues, dtype=bool)
    clip = (1 / 5, 4 / 5)

    maxlog = fusion_statistic(
        pvalues, mask, "minp_maxlog", cauchy_clip=clip
    )
    cauchy = fusion_statistic(
        pvalues, mask, "equal_weight_cauchy", cauchy_clip=clip
    )

    np.testing.assert_allclose(maxlog, -np.log10(np.min(pvalues, axis=1)))
    assert np.all(np.isfinite(cauchy))
    permutation = [2, 0, 1]
    np.testing.assert_allclose(
        cauchy,
        fusion_statistic(
            pvalues[:, permutation],
            mask[:, permutation],
            "equal_weight_cauchy",
            cauchy_clip=clip,
        ),
    )


def test_ideal_topk_is_stable_and_maxlog_equivalent_to_all12() -> None:
    pvalues = np.asarray([[0.4, 0.1, 0.1, 0.8], [0.7, 0.6, 0.5, 0.4]])
    top2 = ideal_current_topk_mask(pvalues, 2)
    all4 = np.ones_like(top2)
    clip = (0.01, 0.99)

    assert np.flatnonzero(top2[0]).tolist() == [1, 2]
    assert np.flatnonzero(top2[1]).tolist() == [2, 3]
    np.testing.assert_array_equal(
        fusion_statistic(pvalues, top2, "minp_maxlog", cauchy_clip=clip),
        fusion_statistic(pvalues, all4, "minp_maxlog", cauchy_clip=clip),
    )


def _intervals(starts: list[int], durations: list[int]) -> tuple[BatadalAttackInterval, ...]:
    base = np.datetime64("2020-01-01T00:00:00", "s")
    return tuple(
        BatadalAttackInterval(
            attack_id=f"a{index + 1}",
            start_time=base + np.timedelta64(start, "h"),
            end_time_inclusive=base + np.timedelta64(start + duration - 1, "h"),
            start_step=start,
            end_step_exclusive=start + duration,
        )
        for index, (start, duration) in enumerate(
            zip(starts, durations, strict=True)
        )
    )


def test_circular_oracle_uses_every_offset_without_refitting_candidate_traces() -> None:
    length = 35
    starts = [0, 5, 10, 15, 20, 25, 30]
    intervals = _intervals(starts, [1] * 7)
    active = np.zeros((7, length), dtype=bool)
    emitted = np.zeros_like(active)
    for candidate, start in enumerate(starts):
        active[candidate, start] = True
        emitted[candidate, start] = True

    result = circular_oracle_gap_diagnostic(
        active,
        emitted,
        tuple((candidate,) for candidate in range(7)),
        np.arange(7, dtype=float),
        intervals,
    )

    assert result["operational_episode_hits"] == [True] * 7
    assert result["best_global_fixed"]["detection_failures"] == 6
    assert result["observed_normalized_delay_advantage"] == pytest.approx(6 / 7)
    shift = result["shift_diagnostic"]
    assert shift["nonzero_common_offsets_evaluated"] == length - 1
    assert len(shift["gap_by_common_offset"]) == length
    assert 1 / length <= shift["add_one_p_value"] <= 1.0
    json.dumps(result, allow_nan=False)


def test_circular_oracle_counts_emission_after_wrapped_window_start() -> None:
    length = 35
    intervals = _intervals([34, 4, 9, 14, 19, 24, 29], [2, 1, 1, 1, 1, 1, 1])
    active = np.zeros((1, length), dtype=bool)
    emitted = np.zeros_like(active)
    active[0, 0] = True
    emitted[0, 0] = True

    result = circular_oracle_gap_diagnostic(
        active, emitted, ((0, 1, 2, 3),), np.asarray([1.0]), intervals
    )

    first = result["selected_per_attack"][0]
    assert first["hit"] is True
    assert first["operational_censored_delay_hours"] == 1
    assert result["best_global_fixed"]["global_nonattack_emitted_alarms"] == 0


def _parent_core(tag: str) -> dict[str, object]:
    return {
        "schema": tag,
        "source_scope": tag,
        "detector": {"tag": tag},
        "truth_reconciliation": {"tag": tag},
        "graph_kcenter_subset": [0, 1, 2, 3],
        "graph_kcenter_node_ids": ["a", "b", "c", "d"],
        "arms": {
            "all12_pressure_ceiling": {
                "threshold": 25.846808015572364,
                "metrics": {"operational_episode_hits": [False] * 7},
            }
        },
        "oracle": {"tag": tag},
        "gate": {"decision": "REJECT_FROZEN_SEASONAL_DETECTOR_RULE"},
        "boundaries": {"tag": tag},
    }


def test_parent_reproduction_is_exact_and_fails_closed() -> None:
    config = load(CONFIG)
    retained = {
        **_parent_core("same"),
        "provenance": {"commit": config["parents"]["execution_commit"]},
    }

    assert verify_parent_reproduction(_parent_core("same"), retained, config)["exact"]
    changed = _parent_core("changed")
    with pytest.raises(ValueError, match="parent reproduction failed"):
        verify_parent_reproduction(changed, retained, config)


def _arm(delays: list[int], *, false_rate: float = 0.0) -> dict[str, object]:
    return {
        "metrics": {
            "operational_episode_hits": [value < 20 for value in delays],
            "operational_censored_delay_hours": delays,
            "emitted_false_alarms_per_1000_nonattack_hours": false_rate,
        }
    }


def test_primary_gate_requires_task_comparators_and_shift_not_sensitivity() -> None:
    config = load(CONFIG)
    primary = {
        "arms": {
            "all12_calibrated_fusion_ceiling": _arm([1] * 7),
            "graph_kcenter_fixed_k4": _arm([10] * 7),
            "deterministic_round_robin_k4": _arm([10] * 7),
        },
        "oracle": {
            "operational_censored_delay_hours": [5] * 7,
            "operational_episode_hits": [True] * 7,
            "observed_normalized_delay_advantage": 0.25,
            "shift_diagnostic": {"add_one_p_value": 0.01},
            "best_global_fixed": {
                "operational_censored_delay_hours": [8] * 7,
                "operational_episode_hits": [True] * 7,
            },
        },
    }

    passed = evaluate_rootcause_gate(primary, config)
    failed = evaluate_rootcause_gate(
        {
            **primary,
            "arms": {
                **primary["arms"],
                "all12_calibrated_fusion_ceiling": _arm(
                    [1, 1, 1, 1, 1, 1, 20], false_rate=11.0
                ),
            },
        },
        config,
    )

    assert passed["decision"] == "ADVANCE_CAUSAL_PAID_K4_REPORTER_PILOT"
    assert passed["sensitivity_can_advance_alone"] is False
    assert failed["decision"] == "REJECT_CALIBRATED_PRESSURE_TASK_SIGNAL"


def test_runner_dry_run_opens_no_source_parent_or_sealed_test() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/data/run_batadal_tail_calibrated_fusion_rootcause.py"],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    payload = json.loads(result.stdout)

    assert payload["ready"] is True
    assert payload["opens_source"] is False
    assert payload["opens_parent_result"] is False
    assert payload["opens_sealed_test"] is False
    assert payload["writes_output"] is False
    assert payload["primary_fusion"] == "equal_weight_cauchy"
    assert payload["nonzero_shift_offsets"] == 4176


def _load_runner_module():
    path = ROOT / "scripts/data/run_batadal_tail_calibrated_fusion_rootcause.py"
    spec = importlib.util.spec_from_file_location("batadal_tail_fusion_runner_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("state", "message"),
    [
        (("head", (" M tracked.py",), ()), "requires no tracked changes"),
        (("head", (), ("scratch/unknown.txt",)), "unsafe untracked paths"),
    ],
)
def test_actual_runner_rejects_dirty_state_before_opening_parent_or_source(
    monkeypatch: pytest.MonkeyPatch,
    state: tuple[str, tuple[str, ...], tuple[str, ...]],
    message: str,
) -> None:
    runner = _load_runner_module()
    monkeypatch.setattr(runner, "_repository_state", lambda: state)
    monkeypatch.setattr(
        runner,
        "_bound_file",
        lambda *_args, **_kwargs: pytest.fail("dirty run opened a parent file"),
    )

    with pytest.raises(RuntimeError, match=message):
        runner.main(["--actual"])


def test_exclusive_output_never_overwrites_existing_file(tmp_path: Path) -> None:
    runner = _load_runner_module()
    output = tmp_path / "result.json"
    output.write_text("human work\n", encoding="utf-8")

    with pytest.raises(FileExistsError):
        runner._exclusive_json(output, {"replacement": True})

    assert output.read_text(encoding="utf-8") == "human work\n"
