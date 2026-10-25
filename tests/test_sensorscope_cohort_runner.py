import importlib.util
from datetime import date, timedelta
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("cohort_runner", ROOT / "scripts/data/select_sensorscope_cohort.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def provenance(command):
    return {"commit": "c", "command": command, "cohort_config": "cohort", "cohort_config_sha256": "h",
            "clock_config": "clock", "clock_config_sha256": "q", "module_sha256": {"x": "y"},
            "collector_provenance": {"commit": "c", "config": "clock", "config_sha256": "q", "module_sha256": {"z": "w"}, "argv": command}}


def test_candidate_dates_are_global_and_honor_93_day_span():
    coverage = {"station_date_masks": {"2": {"2007-09-01": "0x1"}, "3": {"2007-09-15": "0x1"}}}
    assert runner.candidates(coverage) == ["2007-09-01", "2007-09-02"]
    coverage["station_date_masks"]["3"] = {"2007-12-03": "0x1"}
    with pytest.raises(runner.CohortError, match="93"):
        runner.candidates(coverage)


def test_provenance_fence_ignores_command_but_not_frozen_code_or_collector_identity():
    left, right = provenance(["coverage"]), provenance(["window"])
    assert runner.same_provenance(left, right)
    right["module_sha256"] = {"x": "changed"}
    assert not runner.same_provenance(left, right)


def test_window_search_budget_is_retained_as_incomplete_not_source_ineligible(monkeypatch):
    fixed = {"candidate_starts": ["2007-09-01"], "coverage": {}}
    monkeypatch.setattr(runner, "load_coverage", lambda _: (fixed, ROOT / "outputs"))
    monkeypatch.setattr(runner, "sha256_path", lambda _: "coverage-sha")
    monkeypatch.setattr(runner, "best_cohort_for_window", lambda *_, **__: (_ for _ in ()).throw(runner.SearchBudgetExceeded("budget")))
    report = runner.window_report("2007-09-01", provenance(["window"]))
    assert report["complete"] is False
    assert report["source_opportunity"] == "undetermined_no_maximum_claim"
    assert "SearchBudgetExceeded" in report["terminal_error"]
    assert report["coverage_binding"]["candidate_start"] == "2007-09-01"


def test_select_requires_every_exact_complete_window(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "BASE", tmp_path)
    p = provenance(["select"])
    coverage = {"complete": True, "mode": "coverage", "provenance": provenance(["coverage"]), "candidate_starts": ["2007-09-01", "2007-09-02"]}
    (tmp_path / "coverage").mkdir(); (tmp_path / "coverage" / "result.json").write_text(json.dumps(coverage))
    coverage_path = tmp_path / 'coverage/result.json'
    def window(start, qualifies):
        directory = tmp_path / f'window_{start}'; directory.mkdir()
        search = {'complete': True, 'maximum_cardinality_verified': True, 'qualifies': qualifies,
                  'start': start, 'minimum_nodes': 16, 'required_joint_bins_per_day': 116,
                  'cohort_ids': list(runner.collector.IDS[:16]) if qualifies else [],
                  'dates': [(date.fromisoformat(start) + timedelta(days=i)).isoformat() for i in range(14)]}
        report = {'complete': True, 'mode': 'window', 'start': start, 'provenance': provenance(['window']),
                  'coverage_binding': {'path': runner.binding_path(coverage_path), 'sha256': runner.sha256_path(coverage_path), 'candidate_start': start}, 'search': search}
        path = directory / 'result.json'; path.write_text(json.dumps(report))
        return path, report
    window('2007-09-01', False)
    with pytest.raises(runner.CohortError, match="exact completed window_2007-09-02"):
        runner.select_report(p)
    path, report = window('2007-09-02', True)
    selected = runner.select_report(p)
    assert selected['selected']['window_start'] == '2007-09-02' and len(selected['window_inputs']) == 2
    assert selected['selected']['fit_dates'][-1] == '2007-09-08' and selected['selected']['development_dates'][0] == '2007-09-09'
    report['search']['start'] = '2007-09-01'; path.write_text(json.dumps(report))
    with pytest.raises(runner.CohortError, match='search identity'):
        runner.select_report(p)
    report['search']['start'] = '2007-09-02'; report['coverage_binding']['sha256'] = 'wrong'; path.write_text(json.dumps(report))
    with pytest.raises(runner.CohortError, match='exact completed window required'):
        runner.select_report(p)


def test_fixed_success_accepts_recovery_and_rejects_ambiguous_primary(tmp_path):
    recovery = tmp_path / "coverage_recovery1"; recovery.mkdir()
    (recovery / "result.json").write_text(json.dumps({"complete": True}))
    report, directory = runner.fixed_success(tmp_path, "coverage")
    assert report["complete"] and directory == recovery
    primary = tmp_path / "coverage"; primary.mkdir()
    (primary / "result.json").write_text(json.dumps({"complete": True}))
    with pytest.raises(runner.CohortError, match="exact completed coverage"):
        runner.fixed_success(tmp_path, "coverage")


def test_rows_count_boundary_rejects_nonempty_mismatch(tmp_path):
    path = tmp_path / "clock_rows.json.gz"
    import gzip
    payload = json.dumps([{"station_id": 2}]).encode()
    path.write_bytes(gzip.compress(payload, mtime=0))
    report = {"clock_summary": {"valid_row_count": 2, "invalid_row_count": 0}, "artifacts": [{"path": str(path), "size_bytes": path.stat().st_size, "sha256": runner.sha256_path(path)}]}
    with pytest.raises(runner.CohortError, match="clock rows/count"):
        runner.rows_from_report(report, tmp_path)


def test_calendar_v2_copies_masks_and_only_relaxes_offset_ambiguity(monkeypatch):
    old = {"coverage": {"station_date_masks": {"2": {"2007-09-01": "0x1"}}, "ambiguous_station_dates": {"2": ["2007-09-01"]}, "diagnostics": {"2": {}}, "bin_seconds": 600}, "candidate_starts": ["2007-09-01"]}
    values = [old, {"selected": None}, {"coverage_sha256": "cov", "stations": {"2": {"summary": {"valid_row_count": 1}}}}, {"all_windows_no_qualifying_cohort": True}, {"v2_replay_sha256": "clock", "metadata_rows_tested": 1, "non_offset_ambiguity_by_station": {"2": []}}, {"v2_replay_sha256": "clock", "metadata_rows_tested": 1, "actual_epoch_changed_rows": 1, "calendar_label_changed_rows": 0}]
    keys = ('coverage', 'prior_selection', 'independent_clock_replay', 'independent_v1_windows', 'offset_audit', 'counterfactual_audit')
    inputs = dict(zip(keys, values, strict=True))
    monkeypatch.setattr(runner, "pinned_v2_inputs", lambda _: inputs)
    cfg = {"inputs": {k: {"path": k, "sha256": v} for k, v in (("coverage","cov"),("prior_selection","s"),("independent_clock_replay","clock"),("independent_v1_windows","w"),("offset_audit","o"),("counterfactual_audit","c"))}}
    out = runner.v2_coverage(cfg, {"commit": "new"})
    assert out["coverage"]["station_date_masks"] == old["coverage"]["station_date_masks"]
    assert out["coverage"]["ambiguous_station_dates"] == {"2": []} and out["v1_negative_preserved"]
    assert out['candidate_starts'] == old['candidate_starts'] and old['coverage']['ambiguous_station_dates']['2'] == ['2007-09-01']
    inputs['offset_audit']['non_offset_ambiguity_by_station']['2'] = ['2007-09-02']
    with pytest.raises(runner.CohortError, match='ambiguity subset'):
        runner.v2_coverage(cfg, {})
    inputs['offset_audit']['non_offset_ambiguity_by_station']['2'] = []
    inputs['prior_selection']['selected'] = {'cohort_ids': [2]}
    with pytest.raises(runner.CohortError, match='v1 negative'):
        runner.v2_coverage(cfg, {})
    inputs['prior_selection']['selected'] = None
    inputs['counterfactual_audit']['actual_epoch_changed_rows'] = 0
    with pytest.raises(runner.CohortError, match='executed counterfactual'):
        runner.v2_coverage(cfg, {})


def test_v2_launch_never_loads_current_collector_and_preserves_frozen_requirements(monkeypatch):
    parent = (ROOT / runner.COHORT_CONFIG).read_bytes()
    raw = (ROOT / runner.V2_CONFIG).read_bytes()
    monkeypatch.setattr(runner, 'repository_state', lambda _: ('new-head', ''))
    monkeypatch.setattr(runner, 'committed_bytes', lambda path, *_: parent if Path(path).name == runner.COHORT_CONFIG.name else raw if Path(path).name == runner.V2_CONFIG.name else b'module')
    monkeypatch.setattr(runner, 'pinned_v2_inputs', lambda _: {})
    monkeypatch.setattr(runner.collector, 'load', lambda *_: pytest.fail('v2 opened the current collector'))
    cfg, prov = runner.v2_launch(['coverage', '--protocol', 'calendar_v2'])
    assert prov['commit'] == 'new-head' and cfg['unchanged_requirements']['minimum_nodes'] == 16
    import yaml
    changed = yaml.safe_load(raw); changed['unchanged_requirements']['minimum_nodes'] = 15
    changed_raw = yaml.safe_dump(changed).encode()
    actual_digest = runner.digest
    monkeypatch.setattr(runner, 'digest', lambda value: actual_digest(raw) if value == changed_raw else actual_digest(value))
    monkeypatch.setattr(runner, 'committed_bytes', lambda path, *_: parent if Path(path).name == runner.COHORT_CONFIG.name else changed_raw if Path(path).name == runner.V2_CONFIG.name else b'module')
    with pytest.raises(runner.CohortError, match='requirements loosen/change'):
        runner.v2_launch([])
