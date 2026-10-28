"""Full-u16 synthetic C/oracle parity and legacy LIFO receiver equivalence."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/data'))
import casas_pendingrecord_c as sender
from autorole.data.casas_context import receiver_features
from autorole.data.casas_direct import simulate_direct
from autorole.data.casas_pendingrecord import receive_jobs


@pytest.mark.parametrize('policy', sender.POLICIES)
def test_C_source_sets_work_final_state_and_legacy_lifo(tmp_path, policy):
    rng = np.random.default_rng(31)
    on = np.where(rng.random((77, 31)) < .12, rng.integers(1, 65536, (77, 31)), 0).astype(np.uint16)
    off = np.where(rng.random((77, 31)) < .1, rng.integers(1, 65536, (77, 31)), 0).astype(np.uint16)
    on[0, 24], off[0, 24] = 65535, 32768
    raw, layout, metadata = sender.execute(on, off, policy, 43, tmp_path)
    jobs, proof = sender.verify(on, off, 43, policy, raw)
    assert proof['all_C_jobs_exact'] and proof['all_31_final_states_and_next_clock_exact']
    assert layout['charged_payload_bytes'] == 143 and metadata['runtime_returncode'] == 0
    assert proof['actual_slot_tests'] <= 30*154 and proof['actual_content_checks'] <= 30*154
    if policy == 'lifo':
        actual = receive_jobs(jobs, len(on), 43)
        old = simulate_direct(on, off, tick_offset=43, kind='lifo')
        for key in ('observed_on', 'observed_off', 'current_known', 'context_cache', 'context_source_age',
                    'history_age_on', 'history_age_off', 'history_rolling_on', 'history_rolling_off',
                    'history_known_fraction', 'history_source_age'):
            assert actual[key].dtype == old[key].dtype and np.array_equal(actual[key], old[key]), key
        assert np.array_equal(receiver_features(actual), receiver_features(old))
    # The scratch work is evidence, so a changed cost must fail even if wire is intact.
    changed = bytearray(raw)
    first_packet_size = changed[24]
    changed[25+first_packet_size] = 0
    with pytest.raises(ValueError, match='actual work'):
        sender.verify(on, off, 43, policy, bytes(changed))
