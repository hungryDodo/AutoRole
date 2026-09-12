import numpy as np
import pytest


def test_risk_features_are_origin_order_invariant_and_empty_safe():
    from autorole.data.local_risk import risk_features
    from autorole.data.local_receipt_history import LocalReceiptHistory
    h = LocalReceiptHistory(2, 2)
    empty = risk_features(h.decision_view(0))
    assert empty.shape == (11,) and np.isfinite(empty).all()
    h.advance(0, [1., 2.], [('x', [3., 4.]), ('y', [5., 6.])])
    a = h.decision_view(3)
    b = h.decision_view(3)
    b.peer_tokens[:] = b.peer_tokens[::-1]
    np.testing.assert_array_equal(risk_features(a), risk_features(b))


def test_summary_loses_payload_age_pairing_not_just_origin_order():
    """A source-free information-loss witness, not native utility attribution.

    Independent zero-mean AR(1) peers with known coefficient 1/2 have conditional
    mean payload * (1/2)**age. Swapping which value is old changes this forecast,
    although the existing aggregate features are identical. No current truth is
    needed to distinguish the original legal local receipt states.
    """
    from autorole.data.local_risk import risk_features
    from autorole.data.local_receipt_history import LocalReceiptHistory
    views=[]
    for sign in (-1.,1.):
        h=LocalReceiptHistory(2,2)
        h.advance(0,[0.,0.],[('old',[sign,sign])])
        h.advance(9,[0.,0.],[('recent',[-sign,-sign])])
        views.append(h.decision_view(10))
    np.testing.assert_array_equal(risk_features(views[0]),risk_features(views[1]))
    predicted=[]
    for view in views:
        tokens=view.peer_tokens
        predicted.append((tokens[:,:2] * (0.5**tokens[:,-1,None])).mean(0))
    np.testing.assert_array_equal(predicted[0],-predicted[1])
    np.testing.assert_array_equal(predicted[0],[0.24951171875,0.24951171875])
    assert not np.array_equal(views[0].peer_tokens,views[1].peer_tokens)


def test_pair_moments_distinguish_collision_with_matched_marginal_control():
    from autorole.data.local_window_utility import age_pair_features
    row=dict(features=[0.]*11,width=3,peer_tokens=[[-1.,-1.,10.],[1.,1.,1.]])
    swapped={**row,'peer_tokens':[[-1.,-1.,1.],[1.,1.,10.]]}
    assert age_pair_features(row).shape==(18,)
    assert not np.array_equal(age_pair_features(row),age_pair_features(swapped))
    np.testing.assert_array_equal(age_pair_features(row,paired=False),age_pair_features(swapped,paired=False))
    np.testing.assert_array_equal(age_pair_features(row),age_pair_features({**row,'peer_tokens':row['peer_tokens'][::-1]}))
    assert np.isfinite(age_pair_features({**row,'peer_tokens':[]})).all()
    with pytest.raises(ValueError):age_pair_features({**row,'peer_tokens':[[1.,2.,-1.]]})


def test_ridge_fit_is_training_only_and_scores_are_finite():
    from autorole.data.local_risk import fit_risk
    x = np.random.default_rng(3).normal(size=(100, 11))
    y = np.square(x[:, 0]) + 2
    model = fit_risk(x, y, alpha=.001)
    assert model.predict(x).shape == (100,)
    assert np.isfinite(model.predict(x)).all() and (model.predict(x) >= 0).all()
    np.testing.assert_array_equal(model.mean, x.mean(0))
    with pytest.raises(ValueError):
        fit_risk(x, y[:-1], alpha=.001)
    with pytest.raises(ValueError):
        fit_risk(x, y * np.nan, alpha=.001)


def test_signed_utility_fit_retains_harm_without_changing_old_risk():
    from autorole.data.local_risk import fit_risk, fit_signed_utility
    x = np.arange(-4., 5.)[:, None]
    y = 2 * x[:, 0] - 1
    model = fit_signed_utility(x, y, alpha=.001)
    assert model.predict(x)[0] < 0 < model.predict(x)[-1]
    np.testing.assert_allclose(model.predict(x), y, atol=.01)
    assert model.to_dict()['nonnegative'] is False
    with pytest.raises(ValueError): fit_risk(x, y, alpha=.001)
    old = fit_risk(x, y + 10, alpha=.001)
    assert set(old.to_dict()) == {'mean', 'scale', 'weights'}
    assert old.predict([[-100.]])[0] == 0


def test_quadratic_capacity_manual_terms_and_fit_only_transform(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/data'))
    from run_indoor_local_utility_capacity import quadratic, evaluate
    x=np.random.default_rng(1).normal(size=(160,11)); y=x[:,0]**2 - 2*x[:,1]*x[:,2]
    q=quadratic(x)
    assert q.shape==(160,77)
    np.testing.assert_array_equal(q[:,:11],x)
    np.testing.assert_array_equal(q[:,11],x[:,0]**2)
    np.testing.assert_array_equal(q[:,12],x[:,0]*x[:,1])
    first=evaluate(x,y,120,.001)
    assert first['calibration_mse']<.01 and first['coefficients']==78
    changed=y.copy();changed[120:]+=100
    second=evaluate(x,changed,120,.001)
    assert first['model']==second['model']
    with pytest.raises(ValueError):quadratic(np.full((2,11),1e200))
