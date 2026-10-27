#!/usr/bin/env python3
"""Frozen-gate analysis only; no refits or new source decoding."""
from __future__ import annotations
import csv
import hashlib
import json
import resource
import time
from pathlib import Path
import run_casas_local_history as pilot
from autorole.utils.provenance import committed_bytes, file_evidence, write_exclusive_json


def main():
    pilot.source.sources.headers.metadata.archive.establish_resources()
    gate = pilot.source.sources.headers.metadata.archive.resource_gate()
    _, _, bindings, prov = pilot.load(); started = time.monotonic()
    prov['analysis_sha256'] = hashlib.sha256(committed_bytes(Path(__file__), pilot.ROOT, prov['commit'])).hexdigest()
    out = pilot.BASE/'summary'; out.mkdir(parents=True, exist_ok=False)
    reports = {}
    for arm in pilot.ARMS:
        reports[arm], edge = pilot.prior('assess_'+arm); bindings.append(edge)
    parity = {}
    for arm in ('CUR', 'HIST'):
        parity[arm], edge = pilot.prior('parity_'+arm); bindings.append(edge)
    h = reports['HIST']; pairs = []
    for arm in pilot.ARMS:
        if arm == 'HIST': continue
        other = reports[arm]; f1 = h['metrics']['macroF1']-other['metrics']['macroF1']
        nll = h['metrics']['NLL_nats_per_onset']-other['metrics']['NLL_nats_per_onset']
        daily = [a['macroF1']-b['macroF1'] for a, b in zip(h['days'], other['days'])]
        pairs.append({'comparator': arm, 'HIST_minus_comparator_macroF1': f1, 'HIST_minus_comparator_NLL_nats_per_onset': nll,
            'positive_days_of4': sum(x > 0 for x in daily), 'daily_macroF1_differences': daily,
            'source': str(pilot.BASE/('assess_'+arm)/'result.json'), 'source_fields': 'metrics.macroF1,metrics.NLL_nats_per_onset,days[*].macroF1',
            'direction': 'macroF1 higher better; NLL lower better'})
    by_arm = {p['comparator']: p for p in pairs}
    information = all(by_arm[a]['HIST_minus_comparator_macroF1'] >= .02 and by_arm[a]['HIST_minus_comparator_NLL_nats_per_onset'] <= 0 and by_arm[a]['positive_days_of4'] >= 2 for a in ('CUR', 'coarse'))
    feasible = [a for a in ('NULL', 'fifo', 'lifo', 'history_k1') if reports[a]['costs']['B12_overflows'] == 0]
    # The current-only compiled raw twin has exactly CUR quality and its own raw cost.
    if reports['CUR']['compiled_original_raw_twin']['B12_overflows'] == 0: feasible.append('CUR')
    direct = bool(feasible) and all(by_arm[a]['HIST_minus_comparator_macroF1'] >= .02 and by_arm[a]['HIST_minus_comparator_NLL_nats_per_onset'] <= 0 for a in feasible)
    quantization = all(reports[a]['local_quantization']['loss_le_0_01'] for a in ('CUR', 'HIST'))
    runtime = all(parity[a]['jobs'] == 69120 and parity[a]['accumulators'] == 760320 for a in ('CUR', 'HIST'))
    gates = {'information_value': information, 'quality_beyond_feasible_direct_controls': direct,
        'candidate_B12_all_ticks': h['costs']['B12_overflows'] == 0, 'local_quantization': quantization, 'full_local_C_parity': runtime}
    quality_rows = []
    for arm, value in reports.items():
        quality_rows.append({'arm': arm, **{k: value['metrics'][k] for k in ('macroF1', 'NLL_nats_per_onset', 'onsets')},
            'source': str(pilot.BASE/('assess_'+arm)/'result.json'), 'source_fields': 'metrics.macroF1,metrics.NLL_nats_per_onset,metrics.onsets'})
    cost_rows = [{'arm': arm, **{k: value['costs'][k] for k in ('all_tick_count', 'all_node_counter_updates', 'local_NN_calls', 'local_NN_MACs', 'TX_bytes', 'RX_bytes', 'reports', 'B12_overflows', 'max_bytes_per_tick', 'all_tick_readout_MACs')},
        'source': str(pilot.BASE/('assess_'+arm)/'result.json'), 'source_fields': 'costs', 'units': 'ticks,node_updates,NNcalls,MACs,application_bytes,reports,overflow_ticks'} for arm, value in reports.items()]
    for name, rows in [('quality.csv', quality_rows), ('costs.csv', cost_rows), ('paired.csv', pairs)]:
        with (out/name).open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    report = {'schema': 'autorole.casas.local-history-summary.v1', 'complete': True, 'provenance': prov, 'input_bindings': bindings,
        'resources': gate, 'eligible_arms': list(pilot.ARMS), 'feasible_direct_comparators': feasible, 'gates': gates,
        'information_baseline_all_gates': all(gates.values()), 'quality': quality_rows, 'paired': pairs,
        'scope': 'One already-consumed FIT home; four correlated internal assessment days; exploratory descriptive comparison, no fresh confirmation, actor or novelty admission.',
        'next_decision': 'Evaluate fixed representation and strong controls; no threshold-only tuning. Full paper Goal remains active.',
        'elapsed_seconds': time.monotonic()-started, 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'artifacts': [file_evidence(p, purpose='derived paper-pilot table with source fields and units') for p in sorted(out.iterdir())]}
    write_exclusive_json(out/'result.json', report)
    print(json.dumps({'gates': gates, 'HIST': h['metrics'], 'CUR': reports['CUR']['metrics'], 'coarse': reports['coarse']['metrics']}))


if __name__ == '__main__': main()
