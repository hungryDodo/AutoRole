from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.spatial_event_spatial_likelihood import (
    estimate_topk_center,
    simulate_spatial_likelihood_actions,
)
from autorole.data.spatial_event_spatial_likelihood_config import (
    ARMS,
    CELLS,
    PHASES,
    TUNE_SEEDS,
    load_spatial_likelihood_config,
    validate_spatial_likelihood_config,
)
from autorole.data.spatial_event_spatial_likelihood_evaluation import (
    evaluate_spatial_likelihood_matrix,
)
from autorole.data.spatial_rank_likelihood import RankLikelihoodSpec, fit_rank_likelihood


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/spatial_event_spatial_likelihood_train.yaml"
COORDS = np.asarray([(x, y) for x in range(3) for y in range(3)], dtype=np.float64)


def _radial(target: int) -> np.ndarray:
    distance = np.linalg.norm(COORDS - COORDS[target], axis=1)
    return np.rint(20.0 + 200.0 * np.exp(-0.5 * distance**2)).astype(np.uint8)


def test_config_freezes_parallel_root_cause_roster_and_train_boundary() -> None:
    config = load_spatial_likelihood_config(CONFIG)
    assert tuple(config["mechanisms"]["arms"]) == ARMS
    assert config["data_semantics"]["validation_rows_used"] == 0
    assert config["data_semantics"]["test_rows_used"] == 0
    poisoned = deepcopy(config)
    poisoned["data_semantics"]["tune_event_seeds"][0] += 1
    with pytest.raises(ValueError, match="data boundary"):
        validate_spatial_likelihood_config(poisoned)


def test_parallel_estimators_use_only_the_same_topk_payload() -> None:
    targets = np.asarray([0, 2, 6, 8])
    rows = np.asarray([_radial(int(target)).astype(np.float64) for target in targets])
    model = fit_rank_likelihood(rows, targets, COORDS, RankLikelihoodSpec(2))
    row = _radial(4)
    nodes = np.asarray([4, 1, 3, 5], dtype=np.int64)
    for arm in ("topk_weighted_centroid", "topk_weighted_medoid", "topk_gaussian_template"):
        center = estimate_topk_center(
            arm, row, nodes, COORDS, trigger=10, sigma_m=1.0, model=None
        )
        assert center is not None
        assert np.linalg.norm(center - COORDS[4]) <= 1.0
    center = estimate_topk_center(
        "topk_rank_pure_d2", row, nodes, COORDS,
        trigger=10, sigma_m=1.0, model=model,
    )
    assert center is not None
    assert np.array_equal(center, COORDS[4])


def test_future_codes_cannot_change_actions_before_their_cadence_cut() -> None:
    codes = np.vstack([_radial(4), _radial(4), _radial(8), _radial(8)]).astype(np.uint8)
    left, _ = simulate_spatial_likelihood_actions(
        "topk_weighted_centroid", codes, COORDS,
        k=4, fallback=(0, 2, 6, 8), cadence=2, trigger=10, sigma_m=1.0,
    )
    poisoned = codes.copy()
    poisoned[2:] = _radial(0)
    right, _ = simulate_spatial_likelihood_actions(
        "topk_weighted_centroid", poisoned, COORDS,
        k=4, fallback=(0, 2, 6, 8), cadence=2, trigger=10, sigma_m=1.0,
    )
    assert left[:2] == right[:2]
    assert left[2:] != right[2:]


def _matrix_rows(candidate_gain: float = 0.2) -> list[dict[str, object]]:
    rows = []
    for density, budget, _ in CELLS:
        for phase in PHASES:
            for seed in TUNE_SEEDS:
                for arm in ARMS:
                    loss = 1.0
                    if arm != ARMS[0]:
                        loss = 1.0 - candidate_gain
                    if arm == "privileged_current_center":
                        loss = 0.1
                    rows.append({
                        "density": density,
                        "budget_id": budget,
                        "phase_offset": phase,
                        "event_seed": seed,
                        "arm": arm,
                        "mean_loss": loss,
                        "active_target_steps": 32,
                        "environment_sha256": f"{density}:{budget}:{phase}:{seed}",
                        "mean_current_center_error_over_sigma": 0.5,
                        "action_change_rate": 0.1,
                        "compute_proxy_ops": 100,
                    })
    return rows


def test_evaluator_requires_whole_paired_matrix_and_fixed_reference() -> None:
    config = load_spatial_likelihood_config(CONFIG)
    result = evaluate_spatial_likelihood_matrix(_matrix_rows(), config["gate"])
    assert result["gate"]["decision"] == "PASS"
    assert result["selected_mechanism"] == min(ARMS[1:7])
    broken = _matrix_rows()
    broken[1]["environment_sha256"] = "different"
    with pytest.raises(ValueError, match="exactly paired"):
        evaluate_spatial_likelihood_matrix(broken, config["gate"])


def test_cli_default_is_nonwriting_parallel_dry_run() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_spatial_event_spatial_likelihood_train.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(completed.stdout)
    assert result["ready"] is True
    assert result["scientific_run"] is False
    assert result["writes_output"] is False
    assert tuple(result["parallel_mechanisms"]) == ARMS
