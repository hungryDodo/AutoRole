"""Temporary transport and boundary checks for the serial frontier runner."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from test_epa_aqs_pm25_periodic_frontier import trace

path = Path(__file__).resolve().parents[1] / 'scripts/data/run_epa_aqs_pm25_periodic_frontier.py'
spec = importlib.util.spec_from_file_location('periodic_frontier_runner', path)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_temporary_trace_roundtrip_is_lossless_readonly_and_no_overwrite(tmp_path):
    source = trace()
    path = tmp_path / 'trace.npz'
    runner.save_trace(path, source)
    restored = runner.load_trace(path)
    assert restored.timestamps_gmt == source.timestamps_gmt
    assert restored.node_ids == source.node_ids
    assert restored.deployment == source.deployment and restored.year == source.year
    assert restored.audit == source.audit
    for name in ('values', 'observed', 'qualifiers', 'coordinates_lat_lon'):
        np.testing.assert_array_equal(getattr(restored, name), getattr(source, name))
        assert not getattr(restored, name).flags.writeable
    with pytest.raises(FileExistsError):
        runner.save_trace(path, source)


def test_temporary_schema_tampering_is_rejected(tmp_path):
    path = tmp_path / 'bad.npz'
    np.savez(path, other=np.zeros(1))
    with pytest.raises(ValueError, match='schema'):
        runner.load_trace(path)


def test_default_command_is_source_free(monkeypatch, capsys):
    monkeypatch.setattr(runner, 'parent_result', lambda *a: pytest.fail('result opened on dry run'))
    assert runner.main([]) == 0
    assert '"opens_native": false' in capsys.readouterr().out


def test_dirty_implementation_prevents_native_launch(monkeypatch):
    monkeypatch.setattr(runner.guard, '_state', lambda: {'tracked_diff': 'uncommitted'})
    monkeypatch.setattr(runner.guard, '_output_path', lambda *a: pytest.fail('output touched'))
    with pytest.raises(RuntimeError, match='commit frozen'):
        runner.main(['--actual'])


def test_held_extraction_year_is_rejected_before_loader(monkeypatch, tmp_path):
    import autorole.data.epa_aqs_pm25_development as loader
    monkeypatch.setattr(runner, 'parent_result', lambda *a: {})
    monkeypatch.setattr(loader, 'load_development_fields', lambda *a, **k: pytest.fail('held loader called'))
    with pytest.raises(ValueError, match='held or unknown'):
        runner.stage_work('extract', '2024', tmp_path, tmp_path)


def test_worker_cannot_raise_tighter_remaining_campaign_cpu_cap(monkeypatch):
    calls, alarms = {}, []
    monkeypatch.setattr(runner.resource, 'getrlimit', lambda key: (2, 2))
    monkeypatch.setattr(runner.resource, 'setrlimit', lambda key, limits: calls.update({key: limits}))
    monkeypatch.setattr(runner.signal, 'alarm', alarms.append)
    runner.worker_limits()
    assert calls[runner.resource.RLIMIT_CPU] == (2, 2)
    assert calls[runner.resource.RLIMIT_AS] == (runner.BYTES, runner.BYTES)
    assert alarms == [2]
