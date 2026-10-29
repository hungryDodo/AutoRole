#!/usr/bin/env python3
"""Two fixed first-record semantics, hash-bound to retained header evidence."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import yaml
from autorole.data.widar_csi import decode_first_record
from autorole.utils.provenance import file_evidence, repository_state, write_exclusive_json

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/p1r_activity/widar_csi_semantics_v1'
CONFIG = ROOT / 'configs/tasks/widar_csi_semantics_v1.yaml'


def main():
    out = BASE / 'primary'
    out.mkdir(parents=True, exist_ok=False)
    config = yaml.safe_load(CONFIG.read_text())
    commit, dirty = repository_state(ROOT)
    result = dict(schema='autorole.widar-csi-primary.v1', complete=False,
                  provenance=dict(commit=commit, git_status=dirty.splitlines()),
                  input_bindings=[file_evidence(CONFIG, purpose='frozen_two_record_design')])
    try:
        receivers = {}
        for rx in ('r1', 'r2'):
            path = ROOT / config['inputs'][rx]
            raw = path.read_bytes()
            if len(raw) != 131072 or hashlib.sha256(raw).hexdigest() != config['inputs'][rx + '_sha256']:
                raise ValueError('retained prefix identity before numeric decode')
            decoded = decode_first_record(raw)
            directory = out / rx
            directory.mkdir()
            (directory / 'record.bin').write_bytes(raw[:decoded['record_length_bytes']])
            result['input_bindings'].append(file_evidence(path, purpose='hash_bound_parent_prefix_only_frame0_decoded'))
            receivers[rx] = decoded
        result.update(receivers=receivers, complete=True,
                      scope='Exactly one existing record per receiver; raw signed8 channel estimates and antenna scatter only. No scaling, physical units, clock calibration, sharedint8 model or taskquality.')
    except Exception as error:
        result['error'] = type(error).__name__ + ': ' + str(error)
    write_exclusive_json(out / 'result.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('provenance', 'receivers', 'input_bindings')}))
    raise SystemExit(0 if result['complete'] else 1)


if __name__ == '__main__':
    main()
