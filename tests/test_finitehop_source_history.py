import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts/data'
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location('audit_history', SCRIPTS / 'audit_finitehop_source_history.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_age_is_pre_receipt_and_empty_rows_advance_clock():
    result = MODULE.summarize_history(np.array([[0], [1], [0]]), np.array([[True], [False], [True]]), 2)
    assert result['per_origin_counts'] == [2, 0]
    assert result['distinct_origins'] == 1
    assert result['delivered_origin_pre_receipt_age_steps']['mean'] == 1.5
    assert result['all_origin_pre_receipt_age_steps']['maximum'] == 3
    assert result['mean_adjacent_receipt_set_symmetric_difference'] == 1


def test_reject_bad_masks_and_duplicate_origins():
    with pytest.raises(ValueError):
        MODULE.summarize_history(np.array([[0]]), np.array([[1]]), 2)
    with pytest.raises(ValueError):
        MODULE.summarize_history(np.array([[0, 0]]), np.array([[True, True]]), 2)


def test_readiness_is_read_only(capsys):
    assert MODULE.main([]) == 0
    assert '"writes_output": false' in capsys.readouterr().out
