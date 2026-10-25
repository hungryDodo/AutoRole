import importlib.util
from itertools import product
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("oracle", ROOT / "scripts/data/locata_k1_oracle.py")
oracle = importlib.util.module_from_spec(spec); spec.loader.exec_module(oracle)

def _exhaustive(q, y, h):
    best = None
    for nodes in product(range(q.shape[1]), repeat=len(q)):
        for emits in product((False, True), repeat=len(q)):
            if not emits[0]: continue
            try: value = oracle.simulate(q, y, nodes, emits, h)["objective"]
            except ValueError: continue
            if best is None or tuple(value.values()) < tuple(best.values()): best = value
    return best

@pytest.mark.parametrize("n,t,h", [(1, 5, 2), (2, 5, 2), (3, 4, 3)])
def test_exact_dp_matches_tiny_exhaustive(n, t, h):
    rng = np.random.default_rng(n * 100 + t); q = rng.integers(0, 3, (t, n), dtype=np.uint8); y = rng.integers(0, 3, t, dtype=np.uint8)
    answer = oracle.solve(q, y, h)
    assert answer["objective"] == _exhaustive(q, y, h)
    assert oracle.simulate(q, y, answer["nodes"], answer["emits"], h)["objective"] == answer["objective"]

def test_age_hold_switch_and_n1():
    q = np.array([[0, 2], [1, 2], [1, 0], [2, 0]], np.uint8); y = np.zeros(4, np.uint8)
    row = oracle.simulate(q, y, [0, 1, 1, 1], [True, False, False, True], 3)
    assert row["ages"].tolist() == [3, 1, 2, 3] and row["outputs"].tolist() == [0, 0, 0, 0]
    with pytest.raises(ValueError, match="cold"): oracle.simulate(q, y, [0, 1, 1, 1], [True, True, False, True], 3)
    assert oracle.solve(q[:, :1], y, 2)["objective"]["switches"] == 0

def test_deterministic_ties_and_invalid_inputs():
    q = np.zeros((4, 2), np.uint8); y = np.zeros(4, np.uint8)
    one, two = oracle.solve(q, y, 2), oracle.solve(q, y, 2)
    np.testing.assert_array_equal(one["nodes"], two["nodes"]); assert one["emits"][0] and one["objective"] == {"errors": 0, "tx_bytes": 16, "switches": 0}
    with pytest.raises(ValueError): oracle.solve(q.astype(float), y, 2)
    with pytest.raises(ValueError): oracle.solve(np.array([[0, 0], [0, 1]], np.uint8), np.array([0, 1], np.uint8), 1)
