from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/data"))
import replay_widar_projection_quality as replay


def test_score_is_equal_node_trial_nll_and_six_class_macro_f1():
    y = np.arange(6, dtype=np.int64); trials = np.asarray([f"g{i:02d}_r1" for i in range(6)])
    p = np.full((6, 6), .08)
    for i in range(5): p[i, i] = .60
    p[5] = .05; p[5, 5] = .20; p[5, 0] = .60
    # Seven correlated readouts of one node must not give that node seven votes.
    y=np.concatenate((y,np.repeat(y[-1],6)));trials=np.concatenate((trials,np.repeat(trials[-1],6)));p=np.vstack((p,np.repeat(p[-1:],6,axis=0)))
    got = replay.score(y, p, trials)
    assert got["node_trials"] == 6
    assert got["trial_NLL_nats"] == pytest.approx((5 * -np.log(.60) - np.log(.20)) / 6)
    assert got["macroF1"] == pytest.approx(7 / 9)
    assert got["per_node_trial"]["g05_r1"]["NLL_nats"] == pytest.approx(-np.log(.20))


def test_objective_gradient_agrees_with_independent_directional_difference():
    phi = np.asarray([[.2, -.4], [-.3, .1], [.6, .5]], float)
    y = np.asarray([0, 3, 5]); weights = np.asarray([1., .7, 1.2, .9, 1.1, .8])
    theta = np.arange(18, dtype=float).reshape(3, 6) / 50 - .13
    direction = np.flip(theta, 0) / 7 + .03; eps = 1e-6
    loss, grad = replay.objective(theta, phi, y, weights, .001)
    plus = replay.objective(theta + eps * direction, phi, y, weights, .001)[0]
    minus = replay.objective(theta - eps * direction, phi, y, weights, .001)[0]
    assert loss > 0
    assert (plus - minus) / (2 * eps) == pytest.approx(float(np.sum(grad * direction)), abs=1e-7)


def test_quantizer_rejects_out_of_range_bias_before_int32_cast():
    theta = np.zeros((3, 6)); theta[-1] = 2 ** 31
    with pytest.raises(ValueError, match="bias before cast"):
        replay.quantize(theta, np.zeros((1, 2)))


def test_score_rejects_invalid_probability_rows():
    with pytest.raises(ValueError, match="metric probabilities"):
        replay.score(np.asarray([0]), np.full((1, 6), .2), np.asarray(["unit"]))


def _metric(nll, f1):
    per = {f"g{i:02d}_r{r}": {"NLL_nats": nll, "rows": 1, "label": i}
           for i in range(6) for r in (1, 2)}
    return {"trial_NLL_nats": nll, "macroF1": f1, "confusion": [[0.] * 6 for _ in range(6)],
            "node_trials": 12, "per_node_trial": per}


def _write_case(base, case, guard=True):
    fold, arm = case.split("_"); metric = _metric(.10 if arm == "pca" else .20, .50)
    path = base / "replay" / case; path.mkdir(parents=True)
    (path / "result.json").write_text(json.dumps({"complete": True, "all_required_proofs_complete":True,"flags":{"math":True}, "case": case,
        "int8_guard": {"passed": guard}, "metrics": {"ASSESS": {"int8": metric}}}))


def test_review_rejects_forged_producer_and_requires_all_case_proofs(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "BASE", tmp_path)
    for case in replay.CASES: _write_case(tmp_path, case)
    producer = tmp_path / "review"; producer.mkdir()
    (producer / "result.json").write_text(json.dumps({"complete": True, "folds": {}}))
    with pytest.raises(ValueError, match="producer review.folds"):
        replay.review([])
    missing = tmp_path / "fits" / "f12_cheap"; missing.mkdir(parents=True)
    config_sha = replay.file_evidence(replay.CONFIG, purpose="test")["sha256"]
    (missing / "result.json").write_text(json.dumps({"complete": True, "case": "f12_cheap",
        "config": {"sha256": config_sha}, "optimization_gate": True, "C_accumulator_parity": True,
        "static_endpoint_parity": True, "artifacts": []}))
    with pytest.raises(ValueError, match="required artifacts"):
        replay.fit_artifacts("f12_cheap", [])


def test_review_cannot_claim_support_when_one_of_eight_guards_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "BASE", tmp_path)
    for case in replay.CASES: _write_case(tmp_path, case, guard=case != "f21_uniform")
    producer = tmp_path / "review"; producer.mkdir()
    (producer / "result.json").write_text(json.dumps(dict(complete=True,folds={},all8_int8_guard=False,primary_support=False,
        assessment_node_trials_per_fold=12,assessment_whole_trials_per_fold=6,independent_population_confirmation=False,
        decision="CLOSE_THIS_COHERENT_PROJECTION_QUALITY_OPPORTUNITY_NO_RESCUE")))
    monkeypatch.setattr(replay, "close", lambda *_: None)  # Isolate the all-eight decision gate.
    got = replay.review([])
    assert not got["all8_int8_guard"]
    assert not got["primary_support"]
