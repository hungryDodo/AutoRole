from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from autorole.data.fog_star import FIT_SUBJECTS, FogStarData, TUNE_SUBJECTS
from autorole.train.fogstar_event_features import (
    FEATURE_NAMES, ROUTER_FEATURE_NAMES, FogStarWindows, build_fog_star_windows,
)
from autorole.train.fogstar_event_opportunity import (
    fit_ridge_logistic, run_fogstar_opportunity,
)


ROOT = Path(__file__).resolve().parents[1]


def _source(rows: int = 300) -> FogStarData:
    time = np.arange(rows, dtype=np.float64) / 60.0
    values = np.empty((rows, 4, 6), dtype=np.float32)
    for node in range(4):
        for channel in range(6):
            values[:, node, channel] = np.sin(time * (node + 1) + channel)
    fog = np.zeros(rows, dtype=np.int8)
    fog[119] = 1
    severity = np.zeros(rows, dtype=np.int8)
    severity[119] = 2
    return FogStarData(
        values=values, timestamps=np.concatenate((time[:150], time[:150])),
        activities=np.ones(rows, dtype=np.int8), fog=fog, severity=severity,
        subjects=np.concatenate((np.full(150, 3), np.full(150, 7))).astype(np.int16),
        sessions=np.ones(rows, dtype=np.int16), tasks=np.ones(rows, dtype=np.int8),
        splits=np.concatenate((np.zeros(150), np.ones(150))).astype(np.int8),
        segment_ids=np.concatenate((np.zeros(150), np.ones(150))).astype(np.int32),
        segment_steps=np.concatenate((np.arange(150), np.arange(150))).astype(np.int32),
        source_rows=rows, skipped_test_rows=0, seen_subjects=(3, 7),
    )


def test_windows_respect_resets_target_cut_and_missingness() -> None:
    source = _source()
    source.values[90:120, 1] = np.nan
    windows = build_fog_star_windows(source)

    assert windows.features.shape == (4, 4, len(FEATURE_NAMES))
    assert windows.router_features.shape == (4, 4, len(ROUTER_FEATURE_NAMES))
    assert windows.labels.tolist() == [1, 0, 0, 0]
    assert windows.subjects.tolist() == [3, 3, 7, 7]
    assert windows.segment_ids.tolist() == [0, 0, 1, 1]
    assert windows.window_in_segment.tolist() == [0, 1, 0, 1]
    assert not windows.available[0, 1]
    assert windows.available[1, 1]
    assert np.all(np.isfinite(windows.features))
    poisoned = source.fog.copy()
    poisoned[:] = 1 - poisoned
    rebuilt = build_fog_star_windows(replace(source, fog=poisoned))
    np.testing.assert_array_equal(windows.features, rebuilt.features)
    np.testing.assert_array_equal(windows.router_features, rebuilt.router_features)
    assert not np.array_equal(windows.labels, rebuilt.labels)


def test_ridge_logistic_learns_a_finite_binary_rule() -> None:
    values = np.linspace(-2.0, 2.0, 80)[:, None]
    labels = (values[:, 0] > 0).astype(np.int8)
    subjects = np.repeat(np.arange(8), 10)
    model = fit_ridge_logistic(
        values, labels, subjects, ridge=1.0, maximum_iterations=40, tolerance=1e-8,
    )
    probabilities = model.predict(values, (1e-6, 0.999999))

    assert model.converged
    assert probabilities[0] < 0.1
    assert probabilities[-1] > 0.9
    assert np.all(np.diff(probabilities) > 0)


def _opportunity_windows() -> FogStarWindows:
    subjects = []
    labels = []
    features = []
    router_features = []
    segments = []
    for subject in (*FIT_SUBJECTS, *TUNE_SUBJECTS):
        is_tune = subject in TUNE_SUBJECTS
        for row, label in enumerate((0, 1, 0, 1)):
            signs = np.full(4, 1.0 if label else -1.0)
            if is_tune:
                if row < 2:
                    signs[1:] *= -1
                else:
                    signs[0] *= -1
            node_features = np.zeros((4, len(FEATURE_NAMES)), dtype=np.float32)
            node_features[:, 0] = signs
            features.append(node_features)
            router = np.zeros((4, len(ROUTER_FEATURE_NAMES)), dtype=np.float32)
            router[:, 0] = signs
            router_features.append(router)
            subjects.append(subject)
            labels.append(label)
            segments.append(subject)
    count = len(labels)
    return FogStarWindows(
        features=np.stack(features), router_features=np.stack(router_features),
        labels=np.asarray(labels, dtype=np.int8),
        subjects=np.asarray(subjects, dtype=np.int16),
        sessions=np.ones(count, dtype=np.int16), tasks=np.ones(count, dtype=np.int8),
        segment_ids=np.asarray(segments, dtype=np.int32),
        window_in_segment=np.tile(np.arange(4), len(FIT_SUBJECTS) + len(TUNE_SUBJECTS)),
        end_timestamps=np.tile(np.arange(4) * 0.5, len(FIT_SUBJECTS) + len(TUNE_SUBJECTS)),
        activities=np.ones(count, dtype=np.int8), severity=np.asarray(labels, dtype=np.int8),
        available=np.ones((count, 4), dtype=bool),
        history_complete_fraction=np.ones((count, 4), dtype=np.float32),
        target_complete_fraction=np.ones((count, 4), dtype=np.float32),
        discarded_short_segments=0,
    )


def test_outcome_oracle_gate_uses_whole_tune_subjects_and_exact_one_node() -> None:
    import yaml

    config = yaml.safe_load(
        (ROOT / "configs/tasks/fogstar_event_opportunity_pilot.yaml").read_text()
    )
    result = run_fogstar_opportunity(_opportunity_windows(), config)

    assert result["decision"] == "GO_PAID_CAUSAL_SELECTOR"
    assert result["gate"]["subject_wins"] == 5
    assert result["gate"]["resamples"] == 3125
    assert result["boundaries"]["outcome_oracle_admission_eligible"] is False
    assert result["model"]["shared_weights_across_nodes"] is True
    assert result["model"]["model_artifact_count"] == 1
    assert all(arm["windows"] == 20 for arm in result["arms"])
    assert all(sum(arm["selected_node_counts"].values()) == 20 for arm in result["arms"])


def test_opportunity_cli_is_nonwriting_by_default() -> None:
    output = ROOT / "outputs/p1r_fogstar/fogstar_shared_weight_opportunity_pilot_v2.json"
    before = output.read_bytes() if output.exists() else None
    process = subprocess.run(
        [sys.executable, "scripts/data/run_fogstar_event_opportunity.py"],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )

    assert process.returncode == 0, process.stderr
    payload = json.loads(process.stdout)
    assert payload["ready"] is True
    assert payload["scientific_run"] is False
    assert payload["writes_output"] is False
    assert payload["test_outcomes_opened"] is False
    assert (output.read_bytes() if output.exists() else None) == before


def test_opportunity_cli_rejects_changed_scientific_gate(tmp_path: Path) -> None:
    import yaml

    config = yaml.safe_load(
        (ROOT / "configs/tasks/fogstar_event_opportunity_pilot.yaml").read_text()
    )
    config["gate"]["minimum_oracle_relative_brier_gain"] = 0.01
    changed = tmp_path / "changed.yaml"
    changed.write_text(yaml.safe_dump(config), encoding="utf-8")
    process = subprocess.run(
        [sys.executable, "scripts/data/run_fogstar_event_opportunity.py", "--config", str(changed)],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )

    assert process.returncode == 2
    assert "scientific gate changed" in process.stderr
