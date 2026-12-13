/* Source and derived-view checks; no browser, dataset or experiment access. */
'use strict';
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const assert = require('assert');
const root = path.resolve(__dirname, '../..');
const context = {window: {}, console};
vm.createContext(context);
for (const name of ['evidence-data.js', 'review-content.js', 'app.js']) {
  vm.runInContext(fs.readFileSync(path.join(root, 'dashboard', name), 'utf8'), context, {filename: name});
}
const model = context.window.AutoRoleDashboardModel;
const data = context.window.AUTOROLE_EVIDENCE;
const content = context.window.AUTOROLE_REVIEW;
const ids = new Set(data.ledger.map(row => row.id));
const historyId = 'autorole-p1r-epa-aqs-pm25-history-observability-v1-20261019';
const actionValueId = 'autorole-p1r-epa-aqs-pm25-action-value-v1-20261019';
const chronologicalActionValueId = 'autorole-p1r-epa-aqs-pm25-chronological-action-value-v1-20261019';
const chronologicalDwellId = 'autorole-p1r-epa-aqs-pm25-chronological-dwell-value-v1-20261019';
const dwellCeilingId = 'autorole-p1r-epa-aqs-pm25-dwell-ceiling-v1-20261019';
const dwellFixedId = 'autorole-p1r-epa-aqs-pm25-dwell-fixed-control-v1-20261019';
const continuousId = 'autorole-p1r-epa-aqs-pm25-continuous-control-v1-20261019';
const tiedStaticId = 'autorole-p1r-epa-aqs-pm25-tied-static-v1-20261019';
const taskReportingId = 'autorole-p1r-epa-aqs-pm25-task-reporting-v1-20261019';
const refreshId = 'autorole-p1r-epa-aqs-pm25-reporting-refresh-control-v1-20261019';
const positiveId = 'autorole-p1r-epa-aqs-pm25-positive-refresh-control-v1-20261019';
const rendezvousId = 'autorole-p1r-epa-aqs-pm25-rendezvous-v1-20261020';
const ackClearingId = 'autorole-p1r-epa-aqs-pm25-ack-leased-clearing-v1-20261020';
const ackPromiseId = 'autorole-p1r-epa-aqs-pm25-ack-shared-promise-v1-20261020';
let rendered = 0;
for (const group of content.navigation) {
  for (const [item] of group.items) {
    const key = `${group.id}/${item}`;
    const html = model.renderers[key]();
    assert(html.includes('<h1>'), key);
    assert(!html.includes('undefined') && !html.includes('NaN') && !html.includes('[object Object]'), key);
    assert.deepStrictEqual(Array.from(model.parseRoute(`#${key}`)), [group.id, item]);
    rendered++;
  }
}
assert.deepStrictEqual(Array.from(model.parseRoute('#unknown/unknown')), ['overview', 'verdict']);
assert(model.filterRecords(data.ledger, 'threshold-audit').some(row => row.id === data.featured_ids.threshold));
assert(model.filterRecords(data.ledger, '', 'EPA AQS').every(row => row.family === 'EPA AQS'));
assert(!model.filterRecords(data.ledger, '', '', true).some(row => row.id === data.featured_ids.threshold));
for (const metric of ['detection', 'FPR', 'MSE']) {
  assert(!model.groupedChart(data.tables.frontier, metric).includes('NaN'));
}
assert.strictEqual(data.tables.frontier.length, 12);
const estimator = data.tables.estimator;
assert.strictEqual(estimator.rows.length, 32);
const estimatorArms = ['bracketed_linear', 'causal_hold', 'gaussian_mean', 'gaussian_probability'];
const estimatorFields = ['chicago_cross_geometry_replication_2023', 'minneapolis_cross_geometry_replication_2023',
  'philadelphia_selection_2022', 'philadelphia_temporal_replication_2023'];
assert.deepStrictEqual(Array.from(new Set(estimator.rows.map(row => row.arm))).sort(), estimatorArms);
assert.deepStrictEqual(Array.from(new Set(estimator.rows.map(row => row.budget))).sort((a, b) => a - b), [2, 4]);
assert.deepStrictEqual(Array.from(new Set(estimator.rows.map(row => row.field))).sort(), estimatorFields);
for (const field of estimatorFields) {
  for (const budget of [2, 4]) {
    const rows = estimator.rows.filter(row => row.field === field && row.budget === budget);
    assert.strictEqual(rows.length, 4, `estimator arms ${field} K${budget}`);
    assert.deepStrictEqual(Array.from(rows, row => row.arm).sort(), estimatorArms, `estimator arm set ${field} K${budget}`);
    assert.strictEqual(new Set(rows.map(row => row.attempts)).size, 1, `estimator attempts ${field} K${budget}`);
  }
}
const covariance = data.tables.covariance;
assert.strictEqual(covariance.contrasts.filter(row => row.observed_primary_preservation).length, 2);
assert.strictEqual(covariance.contrasts.filter(row => row.strict_superiority_pass).length, 0);
const risk = data.tables.risk;
assert.strictEqual(risk.rows.length, 12);
assert.strictEqual(risk.identity_pass_count, 84);
assert.strictEqual(risk.dominance_pass_count, 84);
assert(risk.max_parity_error <= 2.753353101070388e-13);
assert.strictEqual(covariance.rows.length, 16);
assert.strictEqual(covariance.contrasts.length, 8);
const prequential = data.tables.prequential;
assert.strictEqual(prequential.rows.length, 40);
assert.strictEqual(prequential.contrasts.length, 32);
assert.strictEqual(prequential.adaptation.length, 8);
assert.strictEqual(prequential.static_weights.length, 6);
assert.strictEqual(prequential.strict_superiority_count_of32, 0);
assert.strictEqual(prequential.strict_allcontrol_cells, 0);
const history = data.tables.history;
assert.strictEqual(history.rows.length, 12);
assert.strictEqual(history.controls.length, 8);
assert.strictEqual(history.cost_bounds.length, 6);
assert(history.rows.every(row => row.FPR === 0 && row.attempts === row.budget * 8760));
assert(history.rows.filter(row => row.budget === 2).every(row => row.exact_origin_hours === 0));
assert.deepStrictEqual(Array.from(new Set(history.rows.map(row => row.policy))).sort(),
  ['fit_static_certificate_K4', 'public_periodic_certificate_K2', 'public_periodic_certificate_K4']);
assert.deepStrictEqual(Array.from(history.cost_bounds, row => row.available_attempt_slots).sort((a, b) => a - b),
  [48, 48, 48, 96, 96, 96]);
assert.deepStrictEqual(Array.from(history.cost_bounds, row => row.exact_all_nodes_window_attempts).sort((a, b) => a - b),
  [168, 168, 192, 192, 264, 264]);
assert(Math.abs(history.resources.wall_time_seconds - 28.6273608) < 1e-6);
assert.strictEqual(history.resources.peak_rss_bytes, 91803648);
assert.strictEqual(history.boundaries.ideal_truthful_delivery_only, true);
assert.strictEqual(history.boundaries.nonalarm_is_observed_negative, false);
assert.strictEqual(history.boundaries.sensor_origin_handover, false);
assert.strictEqual(history.boundaries.compute_handover_tested, false);
const frontierRoute = content.routes.find(route => route.key === 'frontier');
assert(frontierRoute.ids.includes(historyId));
assert(content.experimentPlan.some(row => row.step === 'E2c' && row.state.includes('已完成')));
const actionvalue = data.tables.actionvalue;
assert.strictEqual(actionvalue.rows.length, 18);
assert.strictEqual(Object.keys(actionvalue.unique_improving_windows).length, 6);
assert.deepStrictEqual(Object.values(actionvalue.unique_improving_windows).sort((a, b) => a - b), [0, 0, 0, 0, 1, 1]);
assert(actionvalue.rows.every(row => row.invalid_endpoints >= 0 && row.unique_improving_windows < 2));
assert.strictEqual(actionvalue.rows.filter(row => row.fit_id === 'minneapolis_2022').length, 6);
assert(actionvalue.rows.filter(row => row.fit_id === 'minneapolis_2022').every(row => row.invalid_endpoints === 696));
assert.deepStrictEqual(Array.from(new Set(actionvalue.rows.map(row => row.arm))).sort(),
  ['public_periodic', 'threshold_brier', 'variance']);
assert(Math.abs(actionvalue.resources.wall_time_seconds - 34.4009143) < 1e-6);
assert.strictEqual(actionvalue.resources.peak_rss_bytes, 274337792);
assert.deepStrictEqual(Array.from(actionvalue.scope_warnings).sort(),
  ['not_energy_measurement', 'not_local_execution', 'training_hindsight_not_causal_policy']);
assert.strictEqual(actionvalue.parent.artifact, 'outputs/p1r_epa_aqs/epa_aqs_pm25_prequential_control_v1.json');
assert(frontierRoute.ids.includes(actionValueId));
assert(content.experimentPlan.some(row => row.step === 'E2d' && row.state.includes('已完成')));
assert(frontierRoute.insight.includes('报警判定零次翻转'));
assert(!frontierRoute.insight.includes('零 alarms'));
const actionRecord = data.ledger.find(row => row.id === actionValueId);
assert(actionRecord.summary.includes('zero valid alarm flips, not zero alarms'));
const resultsPage = model.renderers['evidence/results']();
assert(resultsPage.includes('1152 个评分端点'));
assert(resultsPage.includes('并非没有报警'));
assert(!resultsPage.includes('1152 个 action'));
const chronologicalActionvalue = data.tables.chronological_actionvalue;
assert.strictEqual(chronologicalActionvalue.statuses.length, 6);
assert.strictEqual(chronologicalActionvalue.rows.length, 6);
assert.strictEqual(chronologicalActionvalue.statuses.filter(row => row.status === 'complete').length, 2);
assert.strictEqual(chronologicalActionvalue.statuses.filter(row => row.status === 'unsupported').length, 4);
assert(chronologicalActionvalue.statuses.filter(row => row.status === 'unsupported').every(
  row => row.support && row.reason && !Object.prototype.hasOwnProperty.call(row, 'unique_improving_windows')));
assert.deepStrictEqual(Array.from(new Set(chronologicalActionvalue.rows.map(row => row.fit_id))), ['chicago_2022']);
assert(chronologicalActionvalue.rows.every(row => row.positive_valid === 40 && row.negative_valid === 1112 &&
  row.invalid_endpoints === 0 && row.pareto_wins === 0 && row.unique_improving_windows === 0));
assert(Math.abs(chronologicalActionvalue.resources.wall_time_seconds - 36.51169653981924) < 1e-9);
assert(Math.abs(chronologicalActionvalue.resources.gate_wall_time_seconds - 6.098795047029853) < 1e-9);
assert.strictEqual(chronologicalActionvalue.resources.peak_rss_bytes, 274845696);
assert.strictEqual(chronologicalActionvalue.decision, 'DIAGNOSE_ACTION_FAMILY_OR_SATURATION');
assert(frontierRoute.ids.includes(chronologicalActionValueId));
assert(content.experimentPlan.some(row => row.step === 'E2e' && row.state.includes('已完成')));
assert(resultsPage.includes('时间顺序 cold-probe'));
const dwell = data.tables.chronological_dwell;
assert.strictEqual(dwell.hold_hours, 24);
assert.strictEqual(dwell.rows.length, 8);
assert(dwell.rows.every(row => row.fit_id === 'chicago_2022' && row.positive_valid === 40 &&
  row.negative_valid === 1112 && row.invalid_endpoints === 0 && row.unique_improving_windows === 1));
const expectedDwell = {
  '2:public_periodic': [0, 16, 0], '2:compiled_periodic_hold': [2, 17, 0],
  '2:variance': [1, 17, 0], '2:threshold_brier': [0, 18, 1],
  '4:public_periodic': [0, 14, 0], '4:compiled_periodic_hold': [0, 19, 0],
  '4:variance': [0, 18, 1], '4:threshold_brier': [0, 18, 0],
};
for (const row of dwell.rows) {
  assert.deepStrictEqual([row.FN, row.FP, row.pareto_wins_both_controls], expectedDwell[`${row.budget}:${row.arm}`]);
}
assert(Math.abs(dwell.resources.wall_time_seconds - 28.328048798255622) < 1e-9);
assert(Math.abs(dwell.resources.gate_wall_time_seconds - 6.780916859395802) < 1e-9);
assert(Math.abs(dwell.resources.max_stage_seconds - 11.395199440419674) < 1e-9);
assert.strictEqual(dwell.resources.peak_rss_bytes, 275206144);
assert.strictEqual(dwell.decision, 'DIAGNOSE_ACTION_FAMILY_OR_SATURATION');
assert(frontierRoute.ids.includes(chronologicalDwellId));
assert(content.experimentPlan.some(row => row.step === 'E2f' && row.state.includes('已完成')));
assert(resultsPage.includes('不是重新校准的闭环持有策略'));
const ceiling = data.tables.dwell_ceiling;
assert.strictEqual(ceiling.cells.length, 2);
assert.strictEqual(ceiling.windows.length, 8);
assert(ceiling.cells.every(row => row.enumerated === 4 && row.pruned === 44 &&
  row.improving_windows === 3 && row.subsets === (row.budget === 2 ? 28 : 70)));
const expectedCeiling = {
  '2:0': [11, 3, 4], '2:1': [1, 0, 12], '2:14': [2, 0, 13], '2:15': [2, 2, 0],
  '4:0': [8, 2, 4], '4:1': [1, 0, 34], '4:14': [3, 0, 35], '4:15': [2, 2, 0],
};
for (const row of ceiling.windows) {
  assert.strictEqual(row.public.fn, 0);
  assert.strictEqual(row.best_fn, 0);
  assert.deepStrictEqual([row.public.fp, row.best_fp, row.winning_subsets], expectedCeiling[`${row.budget}:${row.index}`]);
}
assert(Math.abs(ceiling.resources.wall_time_seconds - 24.035680102184415) < 1e-9);
assert(Math.abs(ceiling.resources.gate_wall_time_seconds - 4.414273304864764) < 1e-9);
assert(Math.abs(ceiling.resources.max_stage_seconds - 11.491706141270697) < 1e-9);
assert.strictEqual(ceiling.resources.peak_rss_bytes, 93454336);
assert(frontierRoute.ids.includes(dwellCeilingId));
assert(content.experimentPlan.some(row => row.step === 'E2g' && row.state.includes('已完成')));
assert(content.experimentPlan.some(row => row.step === 'E2h' && row.state.includes('已完成')));
assert(content.experimentPlan.some(row => row.step === 'E2i' && row.state.includes('已完成')));
assert(content.experimentPlan.some(row => row.step === 'E2j' && row.state.includes('已完成评分交叉')));
assert(resultsPage.includes('不是完整固定子集前沿'));
const fixed = data.tables.dwell_fixed;
assert.strictEqual(fixed.cells.length, 2);
assert.strictEqual(fixed.rows.length, 8);
assert(fixed.cells.every(row => row.candidates === 4 && row.any_dominates_public &&
  row.pruned === (row.budget === 2 ? 24 : 66)));
for (const row of fixed.cells) {
  assert.deepStrictEqual([row.controls.public_periodic.fn, row.controls.public_periodic.fp,
    row.controls.compiled_periodic_hold.fn, row.controls.compiled_periodic_hold.fp],
    row.budget === 2 ? [0, 16, 2, 17] : [0, 14, 0, 19]);
}
const expectedFixed = {
  '2:1,2': [7, '0,1,14', '15'], '2:2,3': [6, '0,1,14', '15'],
  '2:2,4': [9, '0,1,14', ''], '2:2,6': [6, '0,1,14', ''],
  '4:1,2,4,5': [7, '0,14', ''], '4:2,3,4,5': [8, '0', ''],
  '4:2,4,5,6': [7, '0,14', ''], '4:2,4,5,7': [7, '0,14', ''],
};
for (const row of fixed.rows) {
  assert.strictEqual(row.fn, 0);
  assert(row.dominates_public);
  assert.deepStrictEqual([row.fp, row.wins_both_indices.join(','), row.public_harm_indices.join(',')],
    expectedFixed[`${row.budget}:${row.subset.join(',')}`]);
}
assert(Math.abs(fixed.resources.wall_time_seconds - 21.140349390916526) < 1e-9);
assert(Math.abs(fixed.resources.gate_wall_time_seconds - 4.893422701396048) < 1e-9);
assert(Math.abs(fixed.resources.max_stage_seconds - 11.496289128437638) < 1e-9);
assert.strictEqual(fixed.resources.peak_rss_bytes, 96321536);
assert(frontierRoute.ids.includes(dwellFixedId));
assert(resultsPage.includes('重置 paid history，非连续持有策略'));
const continuous = data.tables.continuous;
assert.strictEqual(continuous.rows.length, 16);
assert.strictEqual(continuous.selections.length, 2);
assert.strictEqual(continuous.contrasts.length, 8);
assert(continuous.selections.every(row => row.candidates === (row.budget === 2 ? 28 : 70) &&
  row.best_ties === (row.budget === 2 ? 4 : 16)));
const expectedContinuous = {
  '2:calibration:fit_static': [3, 13], '2:calibration:public_periodic': [0, 13],
  '2:calibration:threshold_brier': [2, 13], '2:calibration:variance': [0, 13],
  '4:calibration:fit_static': [0, 13], '4:calibration:public_periodic': [0, 13],
  '4:calibration:threshold_brier': [0, 13], '4:calibration:variance': [0, 13],
  '2:probe:fit_static': [1, 3], '2:probe:public_periodic': [0, 16],
  '2:probe:threshold_brier': [0, 22], '2:probe:variance': [0, 21],
  '4:probe:fit_static': [0, 22], '4:probe:public_periodic': [0, 14],
  '4:probe:threshold_brier': [0, 7], '4:probe:variance': [0, 15],
};
for (const row of continuous.rows) {
  assert.deepStrictEqual([row.fn, row.fp], expectedContinuous[`${row.budget}:${row.phase}:${row.policy}`]);
  assert.strictEqual(row.attempts, row.budget * 1458);
  assert.strictEqual(row.invalid, 24);
  assert.deepStrictEqual([row.positive_valid, row.negative_valid],
    row.phase === 'calibration' ? [118, 1316] : [52, 1382]);
}
const brierContrasts = continuous.contrasts.filter(row => row.budget === 4 && row.candidate === 'threshold_brier');
assert.strictEqual(brierContrasts.length, 2);
assert(brierContrasts.every(row => row.fp_rate_difference_ci.interval[0] < 0 &&
  row.fp_rate_difference_ci.interval[1] >= 0 &&
  row.fn_rate_difference_ci.status === 'unsupported_fewer_than_5_positive_blocks'));
assert(Math.abs(continuous.resources.wall_time_seconds - 75.65812495071441) < 1e-9);
assert(Math.abs(continuous.resources.gate_select_seconds - 16.100663173943758) < 1e-9);
assert(Math.abs(continuous.resources.gate_rollout_seconds - 10.890106418170035) < 1e-9);
assert.strictEqual(continuous.resources.peak_rss_bytes, 92184576);
assert(frontierRoute.ids.includes(continuousId));
assert(resultsPage.includes('连续运行不同于 E2h 重置分支'));
const scoreAudit = continuous.score_audit;
assert.strictEqual(scoreAudit.crossings.length, 64);
assert.strictEqual(scoreAudit.native_replay, false);
assert.strictEqual(scoreAudit.threshold_refit, false);
assert(scoreAudit.static_ties.every(row => row.tied_subsets.length === (row.budget === 2 ? 4 : 16)));
const crossing = (phase, score, threshold) => scoreAudit.crossings.find(row =>
  row.budget === 4 && row.phase === phase && row.score_policy === score && row.threshold_policy === threshold);
for (const [phase, score, threshold, fn, fp] of [
  ['calibration', 'public_periodic', 'public_periodic', 0, 13],
  ['calibration', 'public_periodic', 'threshold_brier', 0, 13],
  ['calibration', 'threshold_brier', 'public_periodic', 0, 17],
  ['calibration', 'threshold_brier', 'threshold_brier', 0, 13],
  ['probe', 'public_periodic', 'public_periodic', 0, 14],
  ['probe', 'public_periodic', 'threshold_brier', 0, 7],
  ['probe', 'threshold_brier', 'public_periodic', 0, 11],
  ['probe', 'threshold_brier', 'threshold_brier', 0, 7],
]) {
  const row = crossing(phase, score, threshold);
  assert(row);
  assert.deepStrictEqual([row.fn, row.fp], [fn, fp]);
}
assert(resultsPage.includes('不能归因于采样动作'));
const tiedStatic = data.tables.tied_static;
assert.strictEqual(tiedStatic.rows.length, 20);
assert.strictEqual(tiedStatic.cells.length, 2);
assert(tiedStatic.cells.every(row => row.original_member_parity &&
  row.members === (row.budget === 2 ? 4 : 16)));
for (const budget of [2, 4]) {
  const rows = tiedStatic.rows.filter(row => row.budget === budget);
  assert(rows.every(row => row.probe.evaluable_onsets === 2 &&
    row.probe.evaluable_detected_within6h === 2 && row.probe.attempts === 1458 * budget &&
    row.calibration.attempts === 1458 * budget));
  assert.strictEqual(Math.min(...rows.map(row => row.probe.fn)), 0);
  assert.strictEqual(Math.max(...rows.map(row => row.probe.fn)), budget === 2 ? 3 : 2);
  assert.strictEqual(Math.min(...rows.map(row => row.probe.fp)), budget === 2 ? 3 : 7);
  assert.strictEqual(Math.max(...rows.map(row => row.probe.fp)), budget === 2 ? 14 : 26);
}
for (const [budget, subset, fp] of [[2, '1,4', 14], [4, '2,3,4,5', 7]]) {
  const row = tiedStatic.rows.find(row => row.budget === budget && row.subset.join(',') === subset);
  assert(row);
  assert.deepStrictEqual([row.probe.fn, row.probe.fp], [0, fp]);
}
assert(Math.abs(tiedStatic.resources.wall_time_seconds - 43.543012098409235) < 1e-9);
assert(Math.abs(tiedStatic.resources.gate_wall_time_seconds - 5.6151381162926555) < 1e-9);
assert(Math.abs(tiedStatic.resources.max_stage_seconds - 11.490707887336612) < 1e-9);
assert.strictEqual(tiedStatic.resources.peak_rss_bytes, 116654080);
assert(frontierRoute.ids.includes(tiedStaticId));
const reporting = data.tables.task_reporting;
assert.strictEqual(reporting.rows.length, 36);
assert(reporting.rows.every(r => r.local_sensing_attempts === 11664 && r.sink_data_listen_slots === 5832));
for (const phase of ['calibration', 'probe']) {
  for (const seed of [2026101904, 2026101905, 2026101906]) {
    for (const probability of [0, .2]) {
      for (const policy of ['periodic', 'transition', 'transition_heartbeat']) {
        assert.strictEqual(reporting.rows.filter(r => r.phase === phase && r.seed === seed &&
          r.erasure_probability === probability && r.policy === policy).length, 1);
      }
    }
  }
}
const reportingRow = (phase, policy, seed, probability) => reporting.rows.find(r =>
  r.phase === phase && r.policy === policy && r.seed === seed && r.erasure_probability === probability);
const p0 = reportingRow('probe', 'periodic', 2026101904, 0);
const h0 = reportingRow('probe', 'transition_heartbeat', 2026101904, 0);
assert.deepStrictEqual([p0.fn, p0.fp, p0.data_tx_bytes + p0.ack_tx_bytes], [2, 2, 157464]);
assert.deepStrictEqual([h0.fn, h0.fp, h0.data_tx_bytes + h0.ack_tx_bytes], [2, 2, 52839]);
assert.strictEqual(reportingRow('probe', 'transition', 2026101904, 0).fn, 38);
for (const [seed, periodicFn, heartbeatFn] of [[2026101904, 0, 0], [2026101905, 2, 4], [2026101906, 4, 6]]) {
  assert.strictEqual(reportingRow('calibration', 'periodic', seed, .2).fn, periodicFn);
  assert.strictEqual(reportingRow('calibration', 'transition_heartbeat', seed, .2).fn, heartbeatFn);
}
assert(Math.abs(reporting.resources.wall_time_seconds - 13.298455096781254) < 1e-9);
assert(data.tables.checked_artifacts.some(item => item.id === taskReportingId && item.verified));
const refresh = data.tables.reporting_refresh;
assert.strictEqual(refresh.rows.length, 36);
assert.deepStrictEqual(JSON.parse(JSON.stringify(refresh.parity)),
  {retained_heartbeat_exact_rows: 12, zero_loss_age_public_exact_pairs: 6});
assert(refresh.rows.every(r => r.local_sensing_attempts === 11664 && r.sink_data_listen_slots === 5832));
for (const phase of ['calibration', 'probe']) for (const seed of [2026101904, 2026101905, 2026101906])
  for (const probability of [0, .2]) for (const policy of ['age_refresh', 'public_refresh', 'transition_heartbeat'])
    assert.strictEqual(refresh.rows.filter(r => r.phase === phase && r.seed === seed &&
      r.erasure_probability === probability && r.policy === policy).length, 1);
const refreshProbe = refresh.rows.find(r => r.phase === 'probe' && r.seed === 2026101904 &&
  r.erasure_probability === 0 && r.policy === 'age_refresh');
assert.deepStrictEqual([refreshProbe.fn, refreshProbe.fp, refreshProbe.data_tx_bytes + refreshProbe.ack_tx_bytes], [6, 9, 52488]);
assert(Math.abs(refresh.resources.wall_time_seconds - 13.365042880177498) < 1e-9);
assert(data.tables.checked_artifacts.some(item => item.id === refreshId && item.verified));
assert(frontierRoute.ids.includes(refreshId));
assert(content.experimentPlan.some(row => row.step === 'E2l' && row.state.includes('已完成')));
const positive = data.tables.positive_refresh;
assert.strictEqual(positive.rows.length, 36);
assert.deepStrictEqual(JSON.parse(JSON.stringify(positive.parity)),
  {positive_path_exact_pairs: 12, retained_control_exact_rows: 24, strict_tx_savings_pairs: 12});
for (const phase of ['calibration', 'probe']) for (const seed of [2026101904, 2026101905, 2026101906])
  for (const probability of [0, .2]) for (const policy of ['transition', 'transition_heartbeat', 'positive_heartbeat'])
    assert.strictEqual(positive.rows.filter(r => r.phase === phase && r.seed === seed &&
      r.erasure_probability === probability && r.policy === policy).length, 1);
assert(positive.rows.every(r => r.local_sensing_attempts === 11664 && r.sink_data_listen_slots === 5832));
const positiveProbe = positive.rows.find(r => r.phase === 'probe' && r.seed === 2026101904 &&
  r.erasure_probability === 0 && r.policy === 'positive_heartbeat');
assert.deepStrictEqual([positiveProbe.fn, positiveProbe.fp, positiveProbe.data_tx_bytes + positiveProbe.ack_tx_bytes], [2, 2, 2133]);
assert(Math.abs(positive.resources.wall_time_seconds - 1.8274539019912481) < 1e-9);
assert(data.tables.checked_artifacts.some(item => item.id === positiveId && item.verified));
assert(frontierRoute.ids.includes(positiveId));
assert(content.experimentPlan.some(row => row.step === 'E2m' && row.state.includes('已完成')));
const rendezvous = data.tables.rendezvous;
assert.strictEqual(rendezvous.rows.length, 48);
for (const phase of ['calibration', 'probe']) for (const seed of [2026101904, 2026101905, 2026101906])
  for (const probability of [0, .2]) for (const policy of ['fixed_dense', 'fixed_sparse2', 'fixed_sparse3', 'paid_watch'])
    assert.strictEqual(rendezvous.rows.filter(r => r.phase === phase && r.seed === seed &&
      r.erasure_probability === probability && r.policy === policy).length, 1);
for (const [policy, fn, fp, tx, rx, wake] of [
  ['fixed_dense', 1, 1, 2052, 11664, 1534], ['fixed_sparse2', 6, 4, 1944, 3888, 558],
  ['fixed_sparse3', 6, 4, 1998, 5832, 803], ['paid_watch', 7, 1, 5157, 5871, 896]]) {
  const row = rendezvous.rows.find(r => r.phase === 'probe' && r.seed === 2026101904 &&
    r.erasure_probability === 0 && r.policy === policy);
  assert.deepStrictEqual([row.fn, row.fp, row.data_tx_bytes + row.ack_tx_bytes + row.beacon_tx_bytes,
    row.radio_rx_subslots, row.radio_wake_events], [fn, fp, tx, rx, wake]);
  assert(Array.isArray(row.onset_delays));
}
assert.strictEqual(rendezvous.rows.find(r => r.phase === 'probe' && r.seed === 2026101904 &&
  r.erasure_probability === 0 && r.policy === 'paid_watch').beacon_tx_bytes, 3159);
assert(data.tables.checked_artifacts.some(item => item.id === rendezvousId && item.verified));
assert(frontierRoute.ids.includes(rendezvousId));
assert(content.experimentPlan.some(row => row.step === 'E2n' && row.state.includes('已完成')));
const ackClearing = data.tables.ack_clearing;
assert.strictEqual(ackClearing.rows.length, 60);
assert.strictEqual(ackClearing.parity.retained_rendezvous_exact_rows, 48);
for (const phase of ['calibration', 'probe']) for (const seed of [2026101904, 2026101905, 2026101906])
  for (const probability of [0, .2]) for (const policy of ['fixed_dense', 'fixed_sparse2', 'fixed_sparse3', 'paid_watch', 'ack_clear2'])
    assert.strictEqual(ackClearing.rows.filter(r => r.phase === phase && r.seed === seed &&
      r.erasure_probability === probability && r.policy === policy).length, 1);
for (const [phase, fn, fp, tx, rx, wake] of [['probe', 6, 1, 1944, 4248, 603],
  ['calibration', 7, 0, 4077, 4616, 728]]) {
  const row = ackClearing.rows.find(r => r.phase === phase && r.seed === 2026101904 &&
    r.erasure_probability === 0 && r.policy === 'ack_clear2');
  assert.deepStrictEqual([row.fn, row.fp, row.data_tx_bytes + row.ack_tx_bytes + row.beacon_tx_bytes,
    row.radio_rx_subslots, row.radio_wake_events], [fn, fp, tx, rx, wake]);
}
assert(data.tables.checked_artifacts.some(item => item.id === ackClearingId && item.verified));
assert(frontierRoute.ids.includes(ackClearingId));
assert(content.experimentPlan.some(row => row.step === 'E2o' && row.state.includes('已完成')));
const ackPromise = data.tables.ack_promise;
assert.strictEqual(ackPromise.rows.length, 72);
assert.strictEqual(ackPromise.parity.retained_rendezvous_exact_rows, 60);
assert.deepStrictEqual(JSON.parse(JSON.stringify(ackPromise.posthoc_attribution)),
  {paired_rows: 12, extra_positive_reports: 0, exact_alarm_paths: 11});
for (const phase of ['calibration', 'probe']) for (const seed of [2026101904, 2026101905, 2026101906])
  for (const probability of [0, .2]) for (const policy of ['fixed_dense', 'fixed_sparse2', 'fixed_sparse3', 'paid_watch', 'ack_clear2', 'ack_promise2'])
    assert.strictEqual(ackPromise.rows.filter(r => r.phase === phase && r.seed === seed &&
      r.erasure_probability === probability && r.policy === policy).length, 1);
const promiseProbe = ackPromise.rows.find(r => r.phase === 'probe' && r.seed === 2026101904 &&
  r.erasure_probability === 0 && r.policy === 'ack_promise2');
assert.deepStrictEqual([promiseProbe.fn, promiseProbe.fp, promiseProbe.data_tx_bytes + promiseProbe.ack_tx_bytes +
  promiseProbe.beacon_tx_bytes, promiseProbe.radio_rx_subslots], [6, 1, 2232, 4288]);
assert(ackPromise.rows.filter(r => r.policy === 'ack_promise2').every(r =>
  r.boundary.unpaid_tail_hours === 0 && !r.boundary.costs_horizon_censored));
assert(data.tables.checked_artifacts.some(item => item.id === ackPromiseId && item.verified));
assert(frontierRoute.ids.includes(ackPromiseId));
assert(content.experimentPlan.some(row => row.step === 'E2p' && row.state.includes('已完成')));
assert(resultsPage.includes('不能按 probe 反选合法基线'));
assert.deepStrictEqual(Array.from(new Set(prequential.rows.map(row => row.arm))).sort(),
  ['diagonal_covariance', 'full_covariance', 'no_feedback_half', 'paid_feedback', 'static_mixture']);
for (const field of estimatorFields) {
  for (const budget of [2, 4]) {
    const rows = prequential.rows.filter(row => row.field === field && row.budget === budget);
    assert.strictEqual(rows.length, 5, `prequential arms ${field} K${budget}`);
    assert.strictEqual(new Set(rows.map(row => row.attempts)).size, 1, `prequential attempts ${field} K${budget}`);
  }
}
assert.deepStrictEqual(Array.from(new Set(covariance.rows.map(row => row.arm))).sort(),
  ['diagonal_covariance', 'full_covariance']);
assert.deepStrictEqual(Array.from(new Set(covariance.rows.map(row => row.budget))).sort((a, b) => a - b), [2, 4]);
for (const field of estimatorFields) {
  for (const budget of [2, 4]) {
    const rows = covariance.rows.filter(row => row.field === field && row.budget === budget);
    assert.strictEqual(rows.length, 2, `covariance arms ${field} K${budget}`);
    assert.strictEqual(new Set(rows.map(row => row.attempts)).size, 1, `covariance attempts ${field} K${budget}`);
  }
}
assert.strictEqual(data.tables.beijing.length, 64);
const semantic = data.tables.semantic_curve;
assert.strictEqual(semantic.rows.length, 9);
assert.deepStrictEqual(Array.from(semantic.rows, r => [r.fit_clips, r.model, r.fit_groups, r.dev_clips]),
  [64, 128, 256].flatMap((n, i) => ['cheap_linear', 'spectral_linear', 'spectral_mlp'].map(m => [n, m, [21, 51, 88][i], 32])));
assert.deepStrictEqual(Array.from(semantic.rows, r => r.dev_accuracy), [0.28125, 0.28125, 0.375, 0.3125, 0.34375, 0.375, 0.28125, 0.40625, 0.40625]);
assert.strictEqual(semantic.dev_groups, 10);
assert.strictEqual(semantic.boundaries.same_consumed_dev, true);
assert.strictEqual(semantic.boundaries.fresh_confirmation, false);
assert.strictEqual(semantic.boundaries.feasibility_gate_passed, false);
assert(data.tables.checked_artifacts.some(item => item.id === semantic.source_id && item.sha256 === semantic.source_sha256 && item.verified));
const invariant = data.tables.semantic_invariance;
assert.deepStrictEqual(Array.from(invariant.rows, r => [r.model, r.dev_accuracy, r.dev_clips]), [
  ['baseline_linear', 0.40625, 32], ['baseline_mlp', 0.40625, 32],
  ['A_linear', 0.375, 32], ['A_mlp', 0.53125, 32], ['B_linear', 0.40625, 32],
  ['B_mlp', 0.46875, 32], ['AB_linear', 0.375, 32], ['AB_mlp', 0.6875, 32], ['AB_shuffle', 0.15625, 32]]);
assert.strictEqual(invariant.optimizer_budget.mlp_example_presentations, 76800);
assert(data.tables.checked_artifacts.some(item => item.id === invariant.source_id && item.sha256 === invariant.source_sha256 && item.verified));
const fresh = data.tables.semantic_fresh;
assert.deepStrictEqual(Array.from(fresh.rows, r => [r.model, r.accuracy, r.clips]), [
  ['cheap_linear', 13/64, 64], ['baseline_linear', 36/64, 64], ['baseline_mlp', 31/64, 64],
  ['A_linear', 31/64, 64], ['A_mlp', 40/64, 64], ['B_linear', 33/64, 64],
  ['B_mlp', 39/64, 64], ['AB_linear', 31/64, 64], ['AB_mlp', 42/64, 64], ['AB_shuffle', 11/64, 64]]);
assert.strictEqual(fresh.speaker_groups, 25);
assert.strictEqual(fresh.primary.preselected_model, 'AB_mlp');
assert.strictEqual(fresh.boundaries.official_validation64_consumed, true);
assert.strictEqual(fresh.boundaries.official_testing_unopened, true);
assert.strictEqual(fresh.boundaries.persistent_role_necessary, false);
assert(data.tables.checked_artifacts.some(item => item.id === fresh.source_id && item.sha256 === fresh.source_sha256 && item.verified));
const transfer = data.tables.semantic_transfer;
assert.strictEqual(transfer.rows.length, 14);
assert.strictEqual(transfer.raw_row_count, 56);
for (const view of ['stored_scale', 'unit_filter_l2']) {
  assert.deepStrictEqual(Array.from(transfer.rows.filter(r => r.view === view), r => r.policy).sort(),
    ['global_K1', 'global_K2', 'illegal_oracle_K1', 'illegal_oracle_K2', 'mean_K10', 'source_aware_K1', 'source_aware_K2']);
}
for (const [view, policy, correct] of [['unit_filter_l2', 'mean_K10', 27], ['unit_filter_l2', 'global_K2', 29],
  ['unit_filter_l2', 'illegal_oracle_K2', 34], ['unit_filter_l2', 'source_aware_K2', 30], ['stored_scale', 'global_K2', 35]]) {
  assert.strictEqual(transfer.rows.find(r => r.view === view && r.policy === policy).dev_accuracy, correct / 64);
}
assert.strictEqual(transfer.primary.interest_not_novelty, false);
assert(data.tables.checked_artifacts.some(item => item.id === transfer.source_id && item.sha256 === transfer.source_sha256 && item.verified));
const alignment = data.tables.semantic_alignment;
assert.strictEqual(alignment.rows.length, 9);
for (const [correction, values] of [['parent', [29, 27, 34]], ['scalar', [32, 28, 34]], ['band40', [40, 39, 46]]]) {
  for (const [i, policy] of ['global_K2', 'mean_K10', 'illegal_oracle_K2'].entries()) {
    assert.strictEqual(alignment.rows.find(r => r.correction === correction && r.policy === policy).dev_accuracy, values[i] / 64);
  }
}
assert.strictEqual(alignment.primary.interest_not_novelty, true);
for (const key of ['fit_only_shared_offsets', 'same_consumeddev', 'no_new_classifier_fit', 'known_alignment_not_novelty', 'no_role_or_energy_claim']) assert.strictEqual(alignment.boundaries[key], true);
assert.strictEqual(alignment.boundaries.fresh_confirmation, false);
assert(data.tables.checked_artifacts.some(item => item.id === alignment.source_id && item.sha256 === alignment.source_sha256 && item.verified));
const paid = data.tables.semantic_paid;
assert.strictEqual(paid.rows.length, 10);
assert.strictEqual(paid.audit_rows, 40);
assert.strictEqual(paid.interval_count, 14);
assert.strictEqual(paid.packet_counts.score_packets_verified, 10368);
assert.strictEqual(paid.packet_counts.posterior_packets_verified, 23040);
assert.strictEqual(paid.packet_counts.grant_packets_verified, 6912);
for (const [policy, correct, tx] of [['pair_ridge_K2', 37, 294.625], ['static_K3', 38, 120]]) {
  const r = paid.rows.find(row => row.policy === policy);
  assert.strictEqual(r.dev_correct, correct); assert.strictEqual(r.adc, 48000); assert.strictEqual(r.tx, tx);
}
assert.strictEqual(paid.primary.interest_not_novelty, false);
assert(data.tables.checked_artifacts.some(item => item.id === paid.source_id && item.sha256 === paid.source_sha256 && item.verified));
const subset = data.tables.semantic_subset;
assert.strictEqual(subset.rows.length, 16);
const primarySubset = subset.rows.find(r => r.view === 'stored_scale' && r.model === 'AB_mlp' && r.budget === 2);
assert.deepStrictEqual(Array.from([primarySubset.fit_fixed, primarySubset.posthoc_fixed, primarySubset.source_fixed, primarySubset.exact]), [39, 39, 40, 43]);
assert.strictEqual(subset.primary.remaining_instancewise_gap_correct, 3);
assert.strictEqual(subset.primary.decision, 'inconclusive');
assert(data.tables.checked_artifacts.some(item => item.id === subset.source_id && item.sha256 === subset.source_sha256 && item.verified));
const resultsHtml = model.renderers['evidence/results']();
const semanticSvg = resultsHtml.match(/<svg[^>]*aria-label="探索性语义学习曲线[^>]*>[\s\S]*?<\/svg>/);
assert(semanticSvg, 'semantic curve SVG');
assert.strictEqual((semanticSvg[0].match(/<polyline /g) || []).length, 3);
assert.strictEqual((semanticSvg[0].match(/<circle /g) || []).length, 9);
for (const id of [semantic.source_id, invariant.source_id, fresh.source_id, transfer.source_id, alignment.source_id, paid.source_id, subset.source_id]) assert(resultsHtml.includes(`data-record="${id}"`));
assert.strictEqual(data.tables.batadal_gate.count_arm_gate_pass, true);
assert.strictEqual(data.tables.batadal_gate.ewma_arm_gate_pass, true);
assert.strictEqual(data.counts.records, data.ledger.length);
assert(data.ledger.every(row => row.review && row.lifecycle && row.status));
assert(model.filterRecords(data.ledger, '整数执行', 'GAS').length > 0);
assert(model.filterRecords(data.ledger, 'failed').some(row => row.lifecycle === 'failed'));
assert(model.renderers['overview/verdict']().includes(data.state.status));
assert.strictEqual(data.counts.missing_artifacts, 0);
assert(data.tables.checked_artifacts.every(item => item.verified));
for (const [id, key] of [['li_kontar2022', 'li_kontar_negative_transfer_structure_2022'],
                        ['wang_li_yue_wu2025', 'wang_li_yue_wu_dynamic_sparse_mgp_2025'],
                        ...['kang_yun_casa_2026', 'chi_cst_2026', 'cats_ijcai_2026', 'dennler_drift_2022',
                          'ngo_durisi_popovski_information_correctness_2025',
                          'chiariotti_saggese_munari_badia_popovski_push_pull_2025',
                          'sivan_gabel_schuster_automon_2022'].map(key => [key, key])]) {
  const paper = content.papers.find(p => p.id === id);
  const source = data.references[key];
  assert.strictEqual(paper.title, source.title, `primary-source title ${id}`);
  assert([source.url, source.method].includes(paper.url), `primary-source URL ${id}`);
  assert.strictEqual(paper.verifiedOn, source.verified, `verification date ${id}`);
}
for (const route of content.routes) for (const id of route.ids) assert(ids.has(id), `missing route evidence ${id}`);
for (const row of data.tables.threshold.filter(row => row.budget !== 4)) {
  const reference = data.tables.threshold.find(other => other.field === row.field && other.budget === 4);
  assert(row.oracle_detected_within6h < reference.frozen_detected_within6h);
}
assert.strictEqual(model.escape('<script>"&'), '&lt;script&gt;&quot;&amp;');
const standalone = fs.readFileSync(path.join(root, 'AutoRole_research_dashboard.html'), 'utf8');
assert(!standalone.includes('<script src='));
assert(!standalone.includes('rel="stylesheet"'));
if (process.argv.includes('--browser-fixture')) {
  // Exercise the real DOM handlers in an isolated headless browser, no dependencies.
  function browserCheck() {
    const checks = [];
    const check = (ok, name) => {if (!ok) throw Error(name); checks.push(name);};
    const clickRoute = route => {
      const button = document.querySelector(`[data-go="${route}"]`);
      check(Boolean(button), `route button ${route}`);
      button.click();
      window.dispatchEvent(new HashChangeEvent('hashchange'));
    };
    const result = document.createElement('div');
    result.id = 'browser-check-result';
    result.style.cssText = 'position:fixed;z-index:9999;inset:0 0 auto;padding:22px;background:#e7f6ec;color:#18532d;font:16px sans-serif';
    try {
      clickRoute('evidence/routes');
      clickRoute('evidence/results');
      const chart = document.getElementById('epa-chart');
      const before = chart.innerHTML;
      document.querySelector('[data-metric="MSE"]').click();
      check(chart.innerHTML !== before && document.getElementById('chart-unit').textContent.includes('MSE'), 'metric button / chart / units');
      document.querySelector('[data-record]').click();
      const dialog = document.getElementById('record-dialog');
      check(dialog.open && document.getElementById('record-title').textContent.length > 0, 'evidence dialog');
      document.querySelector('.dialog-close').click();
      check(!dialog.open, 'dialog close');
      clickRoute('evidence/ledger');
      document.querySelector('[data-page="1"]').click();
      check(document.querySelector('.pagination').textContent.includes('第 2 /'), 'ledger pagination');
      const search = document.getElementById('record-search');
      search.value = 'threshold-audit';
      search.dispatchEvent(new Event('input', {bubbles:true}));
      check(document.querySelector('.pagination').textContent.includes('1 条') &&
        document.querySelector('#ledger-table [data-record]').dataset.record === window.AUTOROLE_EVIDENCE.featured_ids.threshold, 'ledger search');
      search.value = '';
      const filter = document.getElementById('family-filter');
      filter.value = 'EPA AQS';
      filter.dispatchEvent(new Event('change', {bubbles:true}));
      check(Array.from(document.querySelectorAll('#ledger-table [data-record]')).every(button => button.dataset.record.includes('epa')), 'ledger family filter');
      clickRoute('overview/verdict');
      clickRoute('overview/system');
      document.querySelector('[data-node="0"]').dispatchEvent(new KeyboardEvent('keydown', {key:'Enter',bubbles:true}));
      check(document.getElementById('node-inspector').textContent.includes('索引节点 0'), 'keyboard topology inspector');
      const radio = document.getElementById('radio-toggle');
      radio.checked = false;
      radio.dispatchEvent(new Event('change', {bubbles:true}));
      check(Array.from(document.querySelectorAll('.radio-edge')).every(edge => edge.style.display === 'none'), 'topology layer toggle');
      result.textContent = `BROWSER PASS · ${checks.length} real DOM checks: ${checks.join(' / ')}`;
    } catch (error) {
      result.style.background = '#ffe4e7';
      result.style.color = '#92132b';
      result.textContent = `BROWSER FAIL after ${checks.length} checks: ${error.message}`;
    }
    document.body.appendChild(result);
  }
  const output = path.join(root, 'outputs/dashboard/browser-check.html');
  fs.mkdirSync(path.dirname(output), {recursive:true});
  fs.writeFileSync(output, standalone.replace('</body>', `<script>(${browserCheck.toString()})();</script></body>`));
  console.log(JSON.stringify({browser_fixture:output, expected:'BROWSER PASS', no_experiments:true}));
}
console.log(JSON.stringify({status: 'PASS', pages: rendered, navigation_and_filters: true,
  charts: 4, source_ids_resolve: true, headline_tables_and_batadal_gates: true,
  escaping: true, standalone_assets: true, experiments_run: false}));
