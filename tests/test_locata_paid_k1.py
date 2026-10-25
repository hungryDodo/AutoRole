import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("paid_k1", ROOT / "scripts/data/run_locata_paid_k1.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def posterior(total=12):
    values = np.zeros((total, 15, 3), np.float32)
    values[..., 0] = .9
    values[..., 1] = .05
    values[..., 2] = .05
    return values


def test_simulate_initial_warmth_switch_cold_hold_and_paid_costs():
    values = posterior(12)
    values[0, 0] = (.1, .8, .1)
    actions = np.array([0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], np.uint8)
    run = runner.simulate(values, actions, np.ones(12, bool), np.ones(12, np.uint8))
    assert run["ready"].tolist() == [True] + [False] * 9 + [True, True]
    assert run["emits"].tolist() == [True] + [False] * 9 + [True, True]
    assert run["output_prediction"].tolist()[:10] == [1] * 10
    assert {key: run["costs"][key] for key in ("sample_values", "frontend_calls", "classifier_calls",
            "posterior_bytes", "activation_events", "switches", "control_bytes")} == {
                "sample_values": 12000 + 11 * 960, "frontend_calls": 3, "classifier_calls": 3,
                "posterior_bytes": 36, "activation_events": 2, "switches": 1, "control_bytes": 8}


def test_report10_and_periodic_are_frozen_and_compute_only_on_emit():
    values = posterior(60); labels = np.zeros(60, np.uint8)
    report10 = runner.simulate(values, runner.static_actions(4, 60),
                               np.arange(60) % 10 == 0, labels, compiled=True)
    assert report10["emits"].sum() == 6
    assert report10["costs"]["control_bytes"] == 4
    assert runner.periodic_actions(55, 10).tolist()[9:12] == [0, 1, 1]
    periodic = runner.simulate(values, runner.periodic_actions(60, 10), np.ones(60, bool), labels, compiled=True)
    assert periodic["ready"].sum() == 15  # initial ten plus one at each later 10-step run end
    assert periodic["costs"]["frontend_calls"] == 15


def test_direct_controller_never_reads_label_or_inactive_current_posterior():
    base = posterior(30); changed = base.copy()
    # The active node is 0 until three newly paid low reports request node 1;
    # poison all inactive current streams and labels, which cannot affect actions.
    changed[:, 1:] = np.nan
    base[:10, 0] = (.5, .3, .2); changed[:10, 0] = (.5, .3, .2)
    a0, e0 = runner.direct_actions(base)
    a1, e1 = runner.direct_actions(changed)
    np.testing.assert_array_equal(a0, a1); np.testing.assert_array_equal(e0, e1)
    assert a0[:11].tolist() == [0] * 10 + [1]


def test_direct_controller_accesses_only_selected_ready_scalar():
    base = posterior(30); base[:10, 0] = (.5, .3, .2)
    chosen, _ = runner.direct_actions(base)
    ready = runner.simulate(base, chosen, np.ones(len(base), bool))["ready"]

    class GuardedPosteriors:
        shape = base.shape
        def __len__(self): return len(base)
        def __getitem__(self, key):
            assert isinstance(key, tuple) and len(key) == 2
            tick, node = key
            assert int(node) == int(chosen[tick]) and ready[tick]
            return base[key]

    observed, emits = runner.direct_actions(GuardedPosteriors())
    np.testing.assert_array_equal(observed, chosen)
    assert emits.all()


def test_direct_counter_updates_only_on_new_paid_reports_not_stale_holds():
    values = posterior(30); values[:10, 0] = (.5, .3, .2)
    actions, emits = runner.direct_actions(values)
    # First three reports trigger one switch. During the subsequent cold steps
    # no repeated held posterior is counted, so the node remains 1 until ready.
    assert actions[10:19].tolist() == [1] * 9
    assert emits.all()


def test_direct_actions_are_invariant_to_future_active_posteriors():
    base = posterior(40); changed = base.copy()
    base[18:20, 0] = (.5, .3, .2)
    changed = base.copy()
    first, _ = runner.direct_actions(base)
    assert first[20] == 0
    changed[20, 0] = (.5, .3, .2)  # Current observation can affect only action 21.
    second, _ = runner.direct_actions(changed)
    np.testing.assert_array_equal(first[:21], second[:21])
    assert first[21] == 0 and second[21] == 1


def test_missing_first_emit_fails_before_posterior_access_or_costs():
    class Forbidden:
        shape = (1, 15, 3)
        def __array__(self, *args): return np.zeros(self.shape, np.float32)
        def __getitem__(self, key): pytest.fail("posterior accessed")
    with pytest.raises(ValueError, match="first report"):
        runner.simulate(Forbidden(), np.array([0], np.uint8), np.array([False]))


def test_oracle_objective_is_checked_against_common_replay(monkeypatch):
    class Oracle:
        @staticmethod
        def solve(predictions, labels, history=10):
            total = len(labels); nodes = np.zeros(total, np.uint8); emits = np.ones(total, bool)
            errors = int(np.count_nonzero(predictions[:, 0] != labels))
            return {"nodes": nodes, "emits": emits,
                    "objective": {"errors": errors, "tx_bytes": 12 * total + 4, "switches": 0}}
    monkeypatch.setattr(runner, "locata_k1_oracle", Oracle)
    labels = np.zeros(12, np.uint8); values = posterior(12); pred = values.argmax(-1).astype(np.uint8)
    trace = {"labels": labels, "energy_posterior": values, "mlp_posterior": values,
             "energy_predictions": pred, "mlp_predictions": pred}
    saved, rows = runner.evaluate(trace)
    assert len(rows) == 98 and saved["energy__joint_report_oracle__emit"].all()


def _row(policy, family, *, f1=.5, accuracy=.8, class1=.7, calls=20, payload=244):
    return {"policy": policy, "family": family, "macro_f1": f1, "accuracy": accuracy,
            "per_class_f1": [.6, class1, .7], "frontend_calls": calls,
            "total_declared_payload_bytes": payload}


def test_legal_gate_accepts_only_strict_nondominated_direct_or_periodic():
    baseline = _row("static_everyready_n0", "static_everyready")
    report10 = _row("static_report10_n0", "static_report10", f1=.49, calls=2, payload=28)
    accepted = _row("periodic_L10", "periodic", f1=.511)
    threshold = _row("periodic_L50", "periodic", f1=.51)
    acc_drop = _row("causal_confidence", "causal_confidence", f1=.52, accuracy=.79)
    class_drop = _row("periodic_Lx", "periodic", f1=.52, class1=.69)
    oracle = _row("joint_report_oracle", "joint_report_oracle", f1=.9)
    arm = [baseline, report10, accepted, threshold, acc_drop, class_drop, oracle]
    runner._mark_legal_flags(arm)
    assert accepted["legal_utility_flag"]
    assert not threshold["legal_utility_flag"]
    assert not acc_drop["legal_utility_flag"] and not class_drop["legal_utility_flag"]
    assert not oracle["legal_utility_flag"]


def test_legal_gate_rejects_report10_quality_cost_domination_and_static_tie_order():
    static1 = _row("static_everyready_n1", "static_everyready", f1=.5, accuracy=.8)
    static0 = _row("static_everyready_n0", "static_everyready", f1=.5, accuracy=.8)
    candidate = _row("causal_confidence", "causal_confidence", f1=.52, calls=20, payload=244)
    dominating = _row("static_report10_n0", "static_report10", f1=.52, calls=2, payload=28)
    arm = [static1, static0, candidate, dominating]
    assert runner._best_static(arm)["policy"] == "static_everyready_n0"
    runner._mark_legal_flags(arm)
    assert not candidate["legal_utility_flag"]


def test_k1_cap_and_error_decomposition_guards():
    row = {"head": "energy", "sample_values": 12000 + 2 * 960, "frontend_calls": 3,
           "classifier_calls": 3, "classifier_macs": 36, "total_declared_payload_bytes": 40}
    runner._assert_k1_caps([row], 3)
    row["total_declared_payload_bytes"] = 41
    with pytest.raises(ValueError, match="cap"):
        runner._assert_k1_caps([row], 3)
    base = {"head": "energy", "errors": 5, "family": "static_everyready"}
    fixed = {"head": "energy", "errors": 3, "family": "fixed_report_oracle"}
    joint = {"head": "energy", "errors": 1, "family": "joint_report_oracle"}
    mlp = [{**row, "head": "mlp", "errors": value, "family": family}
           for value, family in ((5, "static_everyready"), (3, "fixed_report_oracle"), (1, "joint_report_oracle"))]
    detail = runner.analysis_per_head([base, fixed, joint, *mlp])
    assert detail["energy"]["reporting_only_error_gain"] == 2
    assert detail["energy"]["incremental_node_error_gain"] == 2


def test_dry_run_opens_no_inputs(monkeypatch, capsys):
    monkeypatch.setattr(runner, "load_full_trace", lambda *a: pytest.fail("input opened"))
    assert runner.main([]) == 0
    assert json.loads(capsys.readouterr().out)["writes_output"] is False


def test_loader_rejects_feature_access_and_bad_chain(tmp_path, monkeypatch):
    # Exercise a complete valid 47-part path; feature access raises immediately.
    chunks = []
    for index in range(47):
        count = 31 if index == 46 else 64
        chunks.append({'start_index': index*64, 'count': count,
                       'report': {'path': f'report_{index}.json', 'sha256': f'{index:064x}', 'size_bytes': 1},
                       'npz_artifact': {'path': f'chunk_{index}.npz', 'sha256': f'{index:064x}', 'size_bytes': 1}})
    flags = {'source_pcm_opened': True, 'recording2_opened': False,
             'recording3_opened': False, 'model_training': False}
    manifest = {'schema': 'autorole.locata_continuous_trace_full.v1', 'complete': True, 'chunks': chunks, **flags}
    accessed = []
    class Archive:
        files = list(runner.REQUIRED_MEMBERS) + ["features"]
        def __init__(self, index): self.chunk = chunks[index]
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def __getitem__(self, name):
            assert name in runner.REQUIRED_MEMBERS
            accessed.append(name); count, start = self.chunk['count'], self.chunk['start_index']
            if name == "cuts": return 12000+960*np.arange(start, start+count, dtype=np.int64)
            if name == "labels": return np.zeros(count, np.uint8)
            if name.endswith("posterior"):
                return np.broadcast_to(np.array([.9, .05, .05], np.float32), (count, 15, 3)).copy()
            return np.zeros((count, 15), np.uint8)
    def read(path, *args):
        if Path(path).name == 'manifest.json': return manifest
        index = int(Path(path).stem.split('_')[1]); chunk = chunks[index]
        return {'schema': 'autorole.locata_continuous_trace.v1', 'complete': True, **flags,
                'cohort': {'start_index': chunk['start_index'], 'count': chunk['count'], 'total': 2975},
                'provenance_before': {'fixed': True}, 'provenance_after': {'fixed': True},
                'input': {}, 'source_verification': {}, 'model_bindings': {}, 'semantic_bindings': {},
                'previous_binding': {} if not index else {'sha256': chunks[index-1]['report']['sha256'], 'npz_artifact': chunks[index-1]['npz_artifact']},
                'npz_artifact': chunk['npz_artifact']}
    monkeypatch.setattr(runner.np, 'load', lambda path, **kwargs: Archive(int(Path(path).stem.split('_')[1])))
    monkeypatch.setattr(runner, "_inside", lambda path: Path(path))
    monkeypatch.setattr(runner, '_artifact', lambda path, binding: Path(binding['path']))
    monkeypatch.setattr(runner, '_read_json', read)
    trace, _ = runner.load_full_trace('manifest.json')
    assert trace['mlp_posterior'].shape == (2975, 15, 3) and len(accessed) == 47*6
    manifest['complete'] = False
    with pytest.raises(ValueError, match="manifest identity"):
        runner.load_full_trace('manifest.json')


def test_artifact_sha_guard_rejects_modified_bytes(tmp_path, monkeypatch):
    import hashlib
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    path = tmp_path/'pinned'; path.write_bytes(b'good')
    binding = {'size_bytes': 4, 'sha256': hashlib.sha256(b'good').hexdigest()}
    assert runner._artifact(path, binding) == path
    path.write_bytes(b'evil')
    with pytest.raises(ValueError, match='SHA-256'):
        runner._artifact(path, binding)


@pytest.mark.parametrize("failure", ("resource", "provenance", "output_alias"))
def test_actual_failure_retains_exclusive_report(tmp_path, monkeypatch, failure):
    output = tmp_path / "result.json"; npz = tmp_path / "result.npz"; csv = tmp_path / "result.csv"
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    if failure == "resource":
        monkeypatch.setattr(runner.source, "_resources", lambda *a: (_ for _ in ()).throw(ValueError("gate")))
    else:
        monkeypatch.setattr(runner.source, "_resources", lambda *a: {"ok": True})
        monkeypatch.setattr(runner, "load_full_trace", lambda *a: ({"cuts": np.array([12000], np.int64),
                                                                       "labels": np.array([0], np.uint8)}, {}))
        monkeypatch.setattr(runner, "evaluate", lambda *a: ({"fixture": np.array([1], np.uint8)}, []))
        monkeypatch.setattr(runner, "analysis_per_head", lambda *a: {})
        vals = iter(({"x": 1}, {"x": 2}) if failure == "provenance" else ({"x": 1}, {"x": 1}))
        monkeypatch.setattr(runner.pilot, "provenance", lambda: next(vals))
    args = ["--actual", "--manifest", str(tmp_path / "manifest"), "--manifest-sha256", runner.MANIFEST_SHA,
            "--output-json", str(output), "--output-npz", str(output if failure == "output_alias" else npz),
            "--output-csv", str(csv)]
    if failure == "output_alias":
        with pytest.raises(ValueError, match="distinct"):
            runner.main(args)
    else:
        assert runner.main(args) == 1
        body = json.loads(output.read_text())
        assert body["complete"] is False and "terminal_error" in body
        if failure == 'provenance':
            assert 'provenance or instrument changed' in body['terminal_error']
