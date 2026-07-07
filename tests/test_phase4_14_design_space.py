#!/usr/bin/env python3
"""
Test suite for Phase 4.14 Design Space
"""

import csv
import os

DESIGN_SPACE_DIR = "/home/appuser/projects/AutoRole/docs/planning/phase4_14_workstreams/design_space"
RAW_CSV = f"{DESIGN_SPACE_DIR}/phase4_14_candidates_raw.csv"
FEASIBLE_CSV = f"{DESIGN_SPACE_DIR}/phase4_14_candidates_feasible.csv"
PROXY_CSV = f"{DESIGN_SPACE_DIR}/phase4_14_proxy_train_candidates.csv"


def read_csv(path):
    with open(path, 'r') as f:
        return list(csv.DictReader(f))


def test_candidates_raw_exists():
    """File exists with >= 300 rows"""
    assert os.path.exists(RAW_CSV), f"Raw CSV not found at {RAW_CSV}"
    rows = read_csv(RAW_CSV)
    assert len(rows) >= 300, f"Expected >= 300 rows, got {len(rows)}"


def test_candidates_feasible_exists():
    """File exists with >= 200 rows"""
    assert os.path.exists(FEASIBLE_CSV), f"Feasible CSV not found at {FEASIBLE_CSV}"
    rows = read_csv(FEASIBLE_CSV)
    assert len(rows) >= 200, f"Expected >= 200 rows, got {len(rows)}"


def test_proxy_train_exists():
    """File exists with >= 80 rows"""
    assert os.path.exists(PROXY_CSV), f"Proxy CSV not found at {PROXY_CSV}"
    rows = read_csv(PROXY_CSV)
    assert len(rows) >= 80, f"Expected >= 80 rows, got {len(rows)}"


def test_baselines_in_proxy():
    """CNN1D_SMALL and dscnn_memsafe_tiny_stride4 in proxy set"""
    rows = read_csv(PROXY_CSV)
    ids = {row['candidate_id'] for row in rows}
    assert 'CNN1D_SMALL' in ids, "CNN1D_SMALL not in proxy set"
    assert 'dscnn_memsafe_tiny_stride4' in ids, "dscnn_memsafe_tiny_stride4 not in proxy set"


def test_family_distribution():
    """At least 3 families represented"""
    rows = read_csv(RAW_CSV)
    families = {row['family'] for row in rows}
    assert len(families) >= 3, f"Expected >= 3 families, got {families}"


def test_arena_limit():
    """All feasible candidates <= 128KB"""
    rows = read_csv(FEASIBLE_CSV)
    for row in rows:
        arena_kb = float(row['arena_kb_est'])
        assert arena_kb <= 128, f"Candidate {row['candidate_id']} exceeds 128KB: {arena_kb}KB"


def test_proxy_score_ranking():
    """Top candidate has higher proxy score than bottom"""
    rows = read_csv(PROXY_CSV)
    scores = [float(row['proxy_score']) for row in rows]
    assert scores[0] >= scores[-1], f"Top score ({scores[0]}) should be >= bottom score ({scores[-1]})"