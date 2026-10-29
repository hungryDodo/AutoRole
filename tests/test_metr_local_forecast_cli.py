"""Source-free checks for the prospective forecasting runner's cohort semantics."""
import importlib.util
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/data"))
spec = importlib.util.spec_from_file_location("metr_local_forecast_driver", ROOT / "scripts/data/fit_metr_local_forecast.py")
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def test_partition_windows_have_no_shared_history_or_target_ticks():
    fit, dev = driver.anchors(0, 8064), driver.anchors(8064, 12096)
    assert len(fit) == 8050 and len(dev) == 4018
    assert fit[0] - 11 == 0 and fit[-1] + 3 == 8063
    assert dev[0] - 11 == 8064 and dev[-1] + 3 == 12095
    assert fit[-1] + 3 < dev[0] - 11


def test_target_index_cohorts_and_same_mask_for_all_forecasters():
    target_rows = np.array([8078, 10079, 10080, 12095])
    target = np.full((4, 207), 7.)
    eligible = np.ones((4, 207), dtype=bool)
    eligible[:, 0] = False
    eligible[0, 1] = False
    target[0, 1] = 9999.
    scores = driver.metrics({"a": np.full((4, 207), 6), "b": np.full((4, 207), 9)}, target, eligible, target_rows)
    assert scores["a"]["pooled"]["eligible_cells"] == 823
    assert [w["eligible_cells"] for w in scores["a"]["weeks"]] == [411, 412]
    assert scores["a"]["pooled"]["mae_rawunits"] == 1.
    assert scores["b"]["pooled"]["mae_rawunits"] == 2.
    assert scores["a"]["nodes"][0]["eligible_cells"] == 0
    assert scores["a"]["nodes"][0]["mae_rawunits"] is None
    assert scores["a"]["days"][0]["eligible_cells"] == 205
    assert scores["a"]["days"][1]["eligible_cells"] == 0
    assert scores["a"]["days"][1]["mae_rawunits"] is None
