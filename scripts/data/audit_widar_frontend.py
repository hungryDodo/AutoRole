#!/usr/bin/env python3
"""Same two retained members: CRC, local timeline and causal input operators."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from autorole.data.widar_frontend import (all_windows, inflate_member, parse_stream,
                                          prefix_invariance, HEADER_KEYS, CHEAP_COLUMNS)
from autorole.utils.provenance import file_evidence, repository_state, write_exclusive_json

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/p1r_activity/widar_causal_frontend_v1'
CONFIG = ROOT / 'configs/tasks/widar_causal_frontend_v1.yaml'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receiver', choices=['r1', 'r2'])
    rx = parser.parse_args().receiver
    out = BASE / 'primary' / rx
    out.mkdir(parents=True, exist_ok=False)
    config = yaml.safe_load(CONFIG.read_text())
    catalog_path = ROOT / config['inputs']['catalog']
    catalog = json.loads(catalog_path.read_text())
    path = ROOT / config['inputs'][rx]
    commit, status = repository_state(ROOT)
    result = dict(schema='autorole.widar-local-frontend-primary.v1', complete=False, receiver=rx,
                  provenance=dict(commit=commit, git_status=status.splitlines()),
                  input_bindings=[file_evidence(CONFIG, purpose='frozen_local_operator_design'),
                                  file_evidence(path, purpose='same_full_compressed_member'),
                                  file_evidence(catalog_path, purpose='bound_size_CRC_andmemberidentity')])
    try:
        entry = catalog['selected'][rx]
        raw = inflate_member(path.read_bytes(), entry, config['inputs'][rx + '_sha256'])
        # No extended sample interpretation precedes this full-member identity gate.
        stream = parse_stream(raw)
        arrays, jobs = all_windows(stream)
        if not jobs:
            raise ValueError('no full closed window; operator preflight cannot be vacuous')
        causal = prefix_invariance(stream, arrays['window_ends_us'], jobs)
        (out / 'member.bin').write_bytes(raw)
        np.savez_compressed(out / 'arrays.npz', **arrays)
        counts = {}
        seen, seed_redecodes = set(), 0
        for job in jobs:
            for key, value in job['counts'].items():
                if key == 'FFT_length':
                    continue
                counts[key] = counts.get(key, 0) + value
            indices = job['packet_indices'].tolist()
            seed_redecodes += int(indices[0] in seen)
            seen.update(indices)
        deltas = np.diff(stream.elapsed_us)
        counter_deltas = (np.diff(stream.headers[:, 1])) % 65536
        full_end = int(arrays['window_ends_us'][-1]) if len(jobs) else 0
        window_packets = int(arrays['cheap_i32'][:, 0].sum())
        tail_count = int(np.count_nonzero(stream.elapsed_us > full_end))
        initial_count = int(np.count_nonzero(stream.elapsed_us == 0))
        if window_packets + tail_count + initial_count != len(stream.headers):
            raise ValueError('packet accounting across initial/windows/terminal')
        named = jobs[0]['named_working_array_bytes'] if jobs else {}
        result.update(complete=True, integrity=dict(full_DEFLATE_EOF=True, exact_size=True, ZIP_CRC=True,
                      uncompressed_bytes=len(raw), compressed_bytes=entry['compressed_size'], crc32=entry['crc32']),
                      records=len(stream.headers), windows=len(jobs), header_columns=HEADER_KEYS,
                      cheap_columns=CHEAP_COLUMNS, prefix_invariance=causal,
                      local_timeline=dict(nominal_elapsed_us=int(stream.elapsed_us[-1]),
                          nominal_tick_us=1, delta_min=int(deltas.min()) if len(deltas) else None,
                          delta_max=int(deltas.max()) if len(deltas) else None,
                          zero_timestamp_deltas=int(np.count_nonzero(deltas == 0)),
                          timestamp_wraps=int(np.count_nonzero(np.diff(stream.headers[:, 0]) < 0)),
                          counter_delta_min=int(counter_deltas.min()) if len(counter_deltas) else None,
                          counter_delta_max=int(counter_deltas.max()) if len(counter_deltas) else None,
                          perpacket_antenna_codes=sorted(set(int(x) for x in stream.headers[:, 9]))),
                      work=dict(observed_logged_records=len(stream.headers), logged_bytes=len(raw),
                          initial_record_count=initial_count, terminal_partialwindow_records=tail_count,
                          cheap_window_assigned_records=window_packets, cheap_numeric_header_field_reads=6 * len(stream.headers),
                          fullfile_audit_scalar_components=int(stream.canonical_i8.size),
                          heavy_jobs=len(jobs), heavy_counts=counts, seed_redecode_calls=seed_redecodes,
                          max_raw_records_perjob=max((len(j['packet_indices']) for j in jobs), default=0),
                          named_cheap_state_bytes_without_container_alignment=361,
                          fixed_Hann_and_frequency_index_table_bytes=920,
                          arithmetic_counts_are_reference_formulas_not_machine_instructions=True,
                          selected_rawbuffer_capacity_bytes=512 * 215,
                          named_working_array_bytes=named, audit_retained_array_nbytes=sum(a.nbytes for a in arrays.values())),
                      arrays=file_evidence(out / 'arrays.npz', purpose='source_arrays_and_closedwindowfeatures'),
                      no_model_or_quality=True, native_common_clock_admitted=False,
                      scope='Nominal receiver-local NIC release times only. No RF packet-loss, physical availability/deadline, radio energy, deployedpeakRAM, WIDARDFS reproduction, int8model inference or publication contribution.',
                      unimplemented_costs=['physical acquisition', 'perception model', 'selector', 'messages', 'readout', 'policy model state', 'userspace delay'])
    except Exception as error:
        result['error'] = type(error).__name__ + ': ' + str(error)
    write_exclusive_json(out / 'result.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('input_bindings', 'provenance', 'work')}))
    raise SystemExit(0 if result['complete'] else 1)


if __name__ == '__main__':
    main()
