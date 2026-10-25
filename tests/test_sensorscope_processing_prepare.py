import json
from pathlib import Path
import sys
import zlib

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/data'))
import prepare_sensorscope_processing as prep


@pytest.fixture(autouse=True)
def no_process_resource_mutation(monkeypatch):
    monkeypatch.setattr(prep, 'resources', lambda: {'synthetic': True})


def test_draft_protocol_refusal_survives_real_protocol_freeze(monkeypatch):
    cfg = yaml.safe_load(prep.CONFIG.read_bytes()); cfg['status'] = 'draft'
    raw = yaml.safe_dump(cfg).encode()
    monkeypatch.setattr(prep, 'repository_state', lambda _: ('head', ''))
    monkeypatch.setattr(prep, 'committed_bytes', lambda *_: raw)
    monkeypatch.setattr(prep, 'bound_json', lambda *_: pytest.fail('draft accessed retained inputs'))
    with pytest.raises(ValueError, match='draft'):
        prep.load_protocol()


def cache_fixture(tmp_path, monkeypatch, bad_crc=False):
    monkeypatch.setattr(prep, 'ROOT', tmp_path)
    folder = tmp_path / 'outputs/cache/station_3/finalize'; folder.mkdir(parents=True)
    raw = b'3 2007 9 29 0 0 0 1191000000 5 a b c d e f g h\n'
    (folder / 'station.raw.bin').write_bytes(raw)
    final = {'complete': True, 'all_metadata_rows_valid': True, 'parsed_columns_1based': list(range(1, 9)),
             'weather_values_parsed': False, 'station_id': 3, 'entry': {'uncompressed_size': len(raw),
             'crc32': 0 if bad_crc else zlib.crc32(raw) & 0xffffffff}, 'clock_summary': {'valid_row_count': 1}}
    path = folder / 'result.json'; path.write_text(json.dumps(final))
    replay = {'stations': {'3': {'finalize': str(path.relative_to(tmp_path)), 'finalize_sha256': prep.sha(path.read_bytes()), 'raw_sha256': prep.sha(raw)}}}
    monkeypatch.setattr(prep, 'bound_json', lambda _: replay)
    cfg = {'source': {'station_ids': [3], 'clock_cache': 'outputs/cache', 'independent_clock_replay': {},
                     'fit_dates': ['2007-09-29'], 'development_dates': []}, 'quality': {'temperature_range_celsius': [-20, 60]}}
    return cfg, replay, raw


@pytest.mark.parametrize('corruption', ['sha', 'crc'])
def test_raw_authentication_precedes_temperature_parser(tmp_path, monkeypatch, corruption):
    cfg, replay, raw = cache_fixture(tmp_path, monkeypatch, bad_crc=corruption == 'crc')
    if corruption == 'sha': replay['stations']['3']['raw_sha256'] = 'wrong'
    output = tmp_path / 'stage'
    monkeypatch.setattr(prep, 'stage_output', lambda *_args, **_kwargs: output)
    monkeypatch.setattr(prep, 'aggregate_temperature_records', lambda *_: pytest.fail('unauthenticated Ta parsing'))
    result = prep.prepare_station(cfg, {}, output, 3)
    assert not result['complete'] and 'SHA/size/CRC' in result['terminal_error']
    assert not (output / 'station.npz').exists()


def test_authorized_fixture_writes_only_scoped_station_arrays(tmp_path, monkeypatch):
    cfg, _, _ = cache_fixture(tmp_path, monkeypatch)
    output = tmp_path / 'stage'; monkeypatch.setattr(prep, 'stage_output', lambda *_args, **_kwargs: output)
    result = prep.prepare_station(cfg, {}, output, 3)
    assert result['complete'] and result['temperature_parsed_columns_1based'] == [9]
    arrays = prep.station_arrays(result, output, 144)
    assert arrays['means'][0] == 5 and np.isnan(arrays['means'][1:]).all()
    assert arrays['raw_counts'].sum() == arrays['valid_counts'].sum() == 1


def test_unauthorized_station_rejected_before_any_read(monkeypatch):
    monkeypatch.setattr(prep, 'bound_json', lambda *_: pytest.fail('excluded station accessed source'))
    with pytest.raises(ValueError, match='outside cohort'):
        prep.authenticated_station({'source': {'station_ids': list(prep.IDS)}}, 11)


def test_recovery_selection_and_npz_integrity(tmp_path, monkeypatch):
    monkeypatch.setattr(prep, 'BASE', tmp_path)
    path = tmp_path / 'station_3_recovery1'; path.mkdir(); (path / 'result.json').write_text('{"complete":true}')
    assert prep.fixed_success('station_3')[1] == path
    primary = tmp_path / 'station_3'; primary.mkdir(); (primary / 'result.json').write_text('{"complete":true}')
    with pytest.raises(ValueError, match='exactly one'): prep.fixed_success('station_3')
    np.savez(path / 'station.npz', **{key: np.array([1.]) for key in prep.ARRAYS})
    binding = {'path': str(path / 'station.npz'), 'sha256': 'wrong', 'size_bytes': (path / 'station.npz').stat().st_size}
    with pytest.raises(ValueError, match='SHA'): prep.station_arrays({'artifacts': [binding]}, path, 1)


@pytest.mark.parametrize('count,eligible', [(115, False), (116, True)])
def test_assemble_has_shared_mask_daily_gate_and_no_policy_scores(tmp_path, monkeypatch, count, eligible):
    dates = ['2007-09-29']; provenance = {'commit': 'h', 'config_sha256': 'c', 'module_sha256': {}}
    reports = {}
    for station in (3, 4):
        folder = tmp_path / f'station_{station}'; folder.mkdir()
        number = count if station == 4 else 144
        values = np.full(144, np.nan); values[:number] = 5
        counts = np.zeros(144, dtype=np.int64); counts[:number] = 1
        np.savez(folder / 'station.npz', means=values, raw_counts=counts, valid_counts=counts,
                 invalid_numeric_counts=np.zeros(144, dtype=np.int64), out_of_range_counts=np.zeros(144, dtype=np.int64))
        file = folder / 'station.npz'
        report = {'complete': True, 'station_id': station, 'dates': dates, 'provenance': provenance,
                  'temperature_parsed_columns_1based': [9], 'other_weather_field_text_decoded': False,
                  'artifacts': [{'path': str(file), 'size_bytes': file.stat().st_size, 'sha256': prep.sha(file.read_bytes())}]}
        (folder / 'result.json').write_text(json.dumps(report)); reports[f'station_{station}'] = report, folder
    monkeypatch.setattr(prep, 'fixed_success', lambda stage: reports[stage])
    output = tmp_path / 'prepared'; monkeypatch.setattr(prep, 'stage_output', lambda *_args, **_kwargs: output)
    cfg = {'source': {'station_ids': [3, 4], 'fit_dates': dates, 'development_dates': []}, 'quality': {'minimum_joint_bins_per_day': 116}}
    result = prep.assemble(cfg, provenance, output)
    assert result['complete'] and result['task_eligible'] is eligible
    assert result['daily_joint_admissible_bins'] == [count] and not result['policy_scores_computed']
    assert result['offline_fit_report_events'] == 288
