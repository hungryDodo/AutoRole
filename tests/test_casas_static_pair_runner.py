"""Assessment ordering fences and full-u16 static sender/receiver integration."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/data'))
import run_casas_static_pair as runner
from autorole.data.casas_static_receiver import receive_jobs
from autorole.data.casas_wire import build_history


def test_uncertified_pair_models_stop_before_assessment_source_read(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, 'selected', lambda bindings: (0, 30))
    def reject(bindings):
        raise ValueError('both certificates required')
    def forbidden(*args):
        raise AssertionError('assessment source was opened')
    monkeypatch.setattr(runner, 'both_fits', reject)
    monkeypatch.setattr(runner.previous, 'counts', forbidden)
    with pytest.raises(ValueError, match='both certificates'):
        runner.stream({}, tmp_path, [], 'assessment')


def test_cyclic_old_head_requires_explicit_all_feature_parity(monkeypatch):
    monkeypatch.setattr(runner.previous, 'load_trace', lambda *args: ({}, {'lifo_compatibility': {}}))
    with pytest.raises(ValueError, match='original feature parity'):
        runner.cyclic_trace('train', [])


@pytest.mark.parametrize('offset', [43, 86400])
def test_static_C_packets_preserve_selected_H30_and_keep_escape_overflow(tmp_path, offset):
    rng = np.random.default_rng(21)
    on = np.where(rng.random((77, 31)) < .12, rng.integers(1, 65536, (77, 31)), 0).astype(np.uint16)
    off = np.where(rng.random((77, 31)) < .09, rng.integers(1, 65536, (77, 31)), 0).astype(np.uint16)
    pair = (0, 30)
    on[0, 0] = on[0, 30] = 65535
    blob, layout, _ = runner.runtime.execute(on, off, pair, offset, tmp_path)
    jobs, proof = runner.runtime.verify(on, off, offset, pair, blob)
    actual = receive_jobs(jobs, len(on), offset, pair)
    truth = build_history(on, off)
    for node in pair:
        assert actual['current_known'][:, node].all()
        assert np.array_equal(actual['observed_on'][:, node], on[:, node])
        assert np.array_equal(actual['observed_off'][:, node], off[:, node])
        for key in ('age_on', 'age_off', 'rolling_on', 'rolling_off'):
            assert np.array_equal(actual['history_'+key][:, node], truth[key][:, node])
        assert np.all(actual['history_known_fraction'][:, node] == 1)
    unselected = [n for n in range(31) if n not in pair]
    assert not actual['current_known'][:, unselected].any()
    assert not actual['history_known_fraction'][:, unselected].any()
    assert actual['tx_bytes_per_tick'][0] == 18  # Retained, never quota-truncated.
    assert layout['charged_payload_bytes'] == 145 and layout['charged_host_bytes'] <= 247
    assert proof['all_C_jobs_exact'] and proof['all_31_final_states_and_next_clock_exact']
