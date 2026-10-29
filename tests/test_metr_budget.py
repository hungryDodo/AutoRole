import numpy as np

from autorole.data.metr_budget import activity, build_context, build_packets, feature_batch, groups_for_seed, observe, rule_predictions


def test_groups_and_activity_are_deterministic_and_balanced():
    groups = groups_for_seed(["3", "1", "2", "4", "5"], 1729)
    assert np.count_nonzero(groups == 0) == 3
    np.testing.assert_array_equal(groups, groups_for_seed(["3", "1", "2", "4", "5"], 1729))
    half = activity(48, 5, 0, groups); assert np.all(half.sum(axis=0) == 24)
    assert activity(2, 5, 0, full=True).all()


def test_observation_poison_cannot_reach_ema_packets_or_features():
    truth = np.full((14, 2), 9, dtype=np.int8); valid = np.ones_like(truth, dtype=bool)
    active = np.ones_like(valid); active[:, 1] = False
    q, v = observe(truth, valid, active); poisoned = truth.copy(); poisoned[:, 1] = 127
    poisoned_valid=valid.copy();poisoned_valid[:,1]=False
    qp, vp = observe(poisoned, poisoned_valid, active)
    assert np.array_equal(q, qp) and np.array_equal(v, vp)
    context = build_context(q, v, 0); context_p = build_context(qp, vp, 0)
    packets = build_packets(q, v, active, np.array([1, 0]), 0)
    np.testing.assert_array_equal(packets,build_packets(qp,vp,active,np.array([1,0]),0))
    assert len(packets) == 14 and np.array_equal(context["ema"], context_p["ema"])
    packets_p=build_packets(qp,vp,active,np.array([1,0]),0)
    for mode in ['simple','stateful','age','peer']:
        np.testing.assert_array_equal(feature_batch(q,v,np.array([12]),np.array([1,0]),0,mode,context,packets),feature_batch(qp,vp,np.array([12]),np.array([1,0]),0,mode,context_p,packets_p))
    for key in ['last_q','last_valid','last_tick','ema']:
        np.testing.assert_array_equal(context[key],context_p[key])
    primary=rule_predictions(context,np.array([12]),np.array([1,0]),0,packets)
    poisoned_rules=rule_predictions(context_p,np.array([12]),np.array([1,0]),0,packets_p)
    for key in primary:np.testing.assert_array_equal(primary[key],poisoned_rules[key])


def test_last_valid_outlives_history_invalid_does_not_refresh_and_direct_is_causal():
    q = np.zeros((30, 2), dtype=np.int8); q[0, 0] = 7; q[:, 1] = np.arange(30)
    valid = np.zeros_like(q, dtype=bool); valid[0, 0] = True; valid[:, 1] = True
    active = np.ones_like(valid); context = build_context(q, valid, 0); packets = build_packets(q, valid, active, np.array([1, 0]), 0)
    simple = feature_batch(q, valid, np.array([20]), np.array([1, 0]), 0, "simple", context)
    assert tuple(simple[0, 0, -3:]) == (7, 127, 20)
    rules = rule_predictions(context, np.array([12]), np.array([1, 0]), 0, packets)
    assert rules["hold"][0, 0] == 7 and rules["direct"][0, 0] == 11


def test_wire_active_only_end_drop_and_feature_dimensions():
    q = np.ones((14, 2), dtype=np.int8); v = np.ones_like(q, dtype=bool); active = np.ones_like(v); active[-1, 0] = False
    packets = build_packets(q, v, active, np.array([1, 0]), 10)
    assert packets.dtype.itemsize == 12 and not np.any((packets["tick"] == 23) & (packets["sender"] == 0))
    context = build_context(q, v, 10)
    assert feature_batch(q, v, np.array([12]), np.array([1, 0]), 10, "simple", context).shape[-1] == 27
    assert feature_batch(q, v, np.array([12]), np.array([1, 0]), 10, "peer", context, packets).shape[-1] == 87


def test_current_peer_value_is_not_available_until_next_tick():
    q = np.zeros((14, 2), dtype=np.int8); q[:, 1] = np.arange(14)
    v = np.ones_like(q, dtype=bool); active = np.ones_like(v); peers = np.array([1, 0])
    before = feature_batch(q, v, np.array([12]), peers, 0, "peer", build_context(q, v, 0), build_packets(q, v, active, peers, 0))
    poisoned = q.copy(); poisoned[12, 1] = 127
    after = feature_batch(poisoned, v, np.array([12]), peers, 0, "peer", build_context(poisoned, v, 0), build_packets(poisoned, v, active, peers, 0))
    assert before[0, 0, -3] == after[0, 0, -3] == 11


def test_direct_uses_full_timestamps_after_both_feature_ages_clip():
    q = np.zeros((260, 2), dtype=np.int8); q[0, 0] = 3; q[100, 1] = 9
    v = np.zeros_like(q, dtype=bool); v[0, 0] = True; v[100, 1] = True
    active = np.ones_like(v); active[101:, 1] = False
    context = build_context(q, v, 0); packets = build_packets(q, v, active, np.array([1, 0]), 0)
    rules = rule_predictions(context, np.array([250]), np.array([1, 0]), 0, packets)
    # Both displayed ages are 127, but the peer acquisition at 100 is newer than own at 0.
    assert rules["direct"][0, 0] == 9


def test_all_state_resets_and_empty_own_cache_uses_valid_peer():
    q=np.zeros((140,2),dtype=np.int8);v=np.zeros_like(q,dtype=bool)
    q[0,1]=9;v[0,1]=True;active=np.zeros_like(v);active[0,1]=True
    ctx=build_context(q,v,100);wire=build_packets(q,v,active,np.array([1,0]),100)
    prediction=rule_predictions(ctx,np.array([139]),np.array([1,0]),100,wire)
    assert prediction['hold'][0,0]==59 and prediction['direct'][0,0]==9
    clean=build_context(np.zeros((14,2),np.int8),np.zeros((14,2),bool),8064)
    assert np.all(clean['last_valid']==0) and np.all(clean['last_tick']==-1) and np.all(clean['ema']==59)


def test_cost_frontier_keeps_cheap_controls_and_half_budget_counts():
    import importlib.util,sys
    from pathlib import Path
    root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'scripts/data'))
    spec=importlib.util.spec_from_file_location('metr_budget_driver',root/'scripts/data/evaluate_metr_sensing_budget.py');driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)
    data={'peers':np.roll(np.arange(207),1)};group=np.r_[np.zeros(104,dtype=np.int8),np.ones(103,dtype=np.int8)]
    active=activity(4032,207,8064,group);valid=np.zeros_like(active)
    half=driver.costs(data,active,valid,'hold');full=driver.costs(data,np.ones_like(active),valid,'simple');peer=driver.costs(data,active,valid,'peer')
    assert half['DEV_sensing_attempts']==417312 and half['DEV_switch_commands']==34776
    assert full['DEV_sensing_attempts']==834624 and full['DEV_switch_commands']==414
    assert half['history_bytes_each_node']==half['EMA_bytes_each_node']==half['DEV_prediction_MAC']==0
    assert peer['sent_packets']==417312 and peer['RX_listen_tick_opportunities']==834624
    assert peer['model_bytes_each_node']==93 and peer['DEV_prediction_MAC']==831726*87


def test_independent_budget_state_cache_wire_and_all_features(monkeypatch):
    import importlib.util,sys
    from pathlib import Path
    root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'scripts/data'))
    spec=importlib.util.spec_from_file_location('budget_replay',root/'scripts/data/replay_metr_sensing_budget.py');replay=importlib.util.module_from_spec(spec);spec.loader.exec_module(replay);monkeypatch.setattr(replay,'N',2)
    from autorole.data.metr_peer import packet_audit
    q=np.arange(120,dtype=np.int8).reshape(60,2);v=np.ones_like(q,dtype=bool);q[26,0]=0;v[26,0]=False
    group=np.array([0,1],dtype=np.int8);peers=np.array([1,0]);a=activity(60,2,8064,group);oq,ov=observe(q,v,a);ctx=build_context(oq,ov,8064);wire=build_packets(oq,ov,a,peers,8064);rwire=replay.packets(oq,ov,a,peers,8064)
    np.testing.assert_array_equal(wire,rwire);assert packet_audit(wire,partition_stop=8124)==replay.audit(rwire,8124)
    em,lq,lv,lt=replay.state(oq,ov,8064);remote=replay.cache(oq,ov,a,peers,8064);rows=np.array([11,24,48,59])
    for name,expected in [('ema',em),('last_q',lq),('last_valid',lv),('last_tick',lt)]:np.testing.assert_array_equal(ctx[name],expected)
    for arm in ['simple','stateful','age','peer']:
        np.testing.assert_array_equal(feature_batch(oq,ov,rows,peers,8064,arm,ctx,wire),replay.feats(oq,ov,rows,8064,arm,em,lq,lv,lt,remote))
