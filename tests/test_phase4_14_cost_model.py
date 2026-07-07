"""Tests for Phase 4.14 cost model."""

import sys, os, csv
sys.path.insert(0, '/home/appuser/projects/AutoRole')

from swarm_sense.analysis.cost_model import CostModel

def test_cost_model_imports():
    from swarm_sense.analysis.cost_model import CostModel
    cm = CostModel()
    assert len(cm.training_data) == 0

def test_pareto_csv_exists():
    path = 'docs/planning/phase4_14_workstreams/cost_model/phase4_14_pareto_frontier.csv'
    assert os.path.exists(path), f"{path} not found"

def test_pareto_has_candidates():
    path = 'docs/planning/phase4_14_workstreams/cost_model/phase4_14_pareto_frontier.csv'
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 3, f"Expected >=3 candidates, got {len(rows)}"

def test_top_pareto_has_score():
    path = 'docs/planning/phase4_14_workstreams/cost_model/phase4_14_pareto_frontier.csv'
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert 'pareto_score' in rows[0], "pareto_score field missing"
    assert float(rows[0]['pareto_score']) > 0, "pareto_score should be positive"

def test_cnn1d_small_in_pareto():
    path = 'docs/planning/phase4_14_workstreams/cost_model/phase4_14_pareto_frontier.csv'
    with open(path) as f:
        rows = list(csv.DictReader(f))
    ids = [r['candidate_id'] for r in rows]
    assert 'CNN1D_SMALL' in ids, "CNN1D_SMALL baseline not in Pareto frontier"