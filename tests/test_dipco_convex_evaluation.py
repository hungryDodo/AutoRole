from pathlib import Path
import sys

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/data"))
import evaluate_dipco_convex_check as evaluator


def test_fixed_three_class_quality_assigns_zero_f1_to_absent_class():
    quality = evaluator.quality_parent.quality(np.array([0, 1]), np.array([0, 1]))
    assert quality["macroF1"] == pytest.approx(2 / 3)
    assert quality["confusion"] == [[1, 0, 0], [0, 1, 0], [0, 0, 0]]


def test_corrupt_last_source_is_rejected_before_any_np_load(tmp_path, monkeypatch):
    first, last = tmp_path / "first", tmp_path / "last"
    first.write_bytes(b"first"); last.write_bytes(b"last")
    evidence = [{"path": str(first), "size_bytes": 5, "sha256": evaluator.collector.headers.metadata.sha(b"first")},
                {"path": str(last), "size_bytes": 4, "sha256": evaluator.collector.headers.metadata.sha(b"expected")}]
    monkeypatch.setattr(np, "load", lambda *args, **kwargs: pytest.fail("np.load ran before authentication"))
    with pytest.raises(ValueError, match="digest"):
        evaluator._verify_all(evidence, "synthetic source")
