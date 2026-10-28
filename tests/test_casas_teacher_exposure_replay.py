import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
import replay_casas_teacher_exposure_learning as learning
import replay_casas_teacher_exposure as replay
from casas_teacher_roster import select_rosters
from summarize_casas_teacher_exposure import component_fold


def test_independent_hash_roster_matches_public_ID_selection():
    ticks=np.asarray([d*8640+j for d in range(5) for j in range(d+1)],np.int64)
    actual=learning.roster_ids(ticks,np.arange(5),4);expected=select_rosters(ticks,np.arange(5),4)
    for k,v in expected.items():
        if isinstance(v,np.ndarray):np.testing.assert_array_equal(actual[k],v)
        else:assert actual[k]==v


def test_nontruth_zero_probability_is_allowed_and_truth_zero_rejected():
    head={'theta':np.zeros((807,11)),'mean':np.zeros(806),'std':np.ones(806)}
    head['theta'][-1,1]=-1000
    _,p,nll=learning.task(head,np.zeros((1,806)),np.array([0]))
    assert p[0,1]==0 and nll[0]==pytest.approx(np.log(10))
    with pytest.raises(ValueError):learning.task(head,np.zeros((1,806)),np.array([1]))


def test_manual_weighted_full11_gradient_keeps_absent_classes():
    design=np.zeros((3,807));design[:,-1]=1
    loss,g=learning.lossgrad(np.zeros((807,11)),design,np.zeros(3,np.int64),np.ones(3))
    assert loss==pytest.approx(np.log(11))
    np.testing.assert_allclose(g[:-1],0)
    np.testing.assert_allclose(g[-1],np.r_[-10/11,np.full(10,1/11)])


def test_control_score_is_own_saved_one_row_context_and_jobs_are_exact():
    model={'theta':np.r_[0.,1.,np.zeros(805)],'mean':np.zeros(806),'std':np.ones(806)}
    x=np.zeros((1,806));assert replay.score(model,x)[0]==0
    x[0,0]=1;assert replay.score(model,x)[0]==1
    row=(2,43,0,0,30,30,0,0,0,b'',0,0,0)
    replay.same_jobs([row],[list(row[:9])+['']+list(row[10:])])
    bad=list(row);bad[10]=1
    with pytest.raises(ValueError):replay.same_jobs([tuple(bad)],[list(row[:9])+['']+list(row[10:])])


@pytest.mark.parametrize('name,fold',[('replay_fit_f0_excluded',0),('replay_fit_f1_included',1),('replay_roster_f0',0),('replay_teacher_f1_d4_excluded',1)])
def test_summary_fold_parser_does_not_parse_fit_prefix(name,fold):
    assert component_fold(name)==fold
