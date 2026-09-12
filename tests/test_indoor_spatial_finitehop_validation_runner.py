"""Source-free guards for the complete-phase finite-hop validation runner."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _runner(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts/data'))
    spec = importlib.util.spec_from_file_location('finitehop_validation_runner', ROOT / 'scripts/data/run_indoor_spatial_finitehop_validation.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_readiness_is_sourcefree_and_output_free(monkeypatch, capsys):
    runner = _runner(monkeypatch)
    def forbidden(*args, **kwargs):
        raise AssertionError('readiness must not access parents, source, or output')
    monkeypatch.setattr(runner, '_load_bound_result', forbidden)
    monkeypatch.setattr(runner, '_exclusive_json', forbidden)
    assert runner.main([]) == 0
    assert '"opens_source": false' in capsys.readouterr().out


def test_frozen_full_phase_schedule_and_parent_are_declared(monkeypatch):
    runner = _runner(monkeypatch)
    config, _, snapshots = runner.load_config()
    assert config['phase_source_steps'] == {'selection': 5911, 'replication': 15563}
    assert config['maximum_projection_seconds'] == 1800
    assert config['horizons'] == [1, 2, 'global']
    assert config['parent_result_sha256'] == 'b5e59d929d9f0ee8efc0d6e31390d53563d4745cbf13e4408404ac1660ca46c7'
    assert runner.CONFIG in snapshots


def test_phase_labels_match_both_compact_parent_rosters(monkeypatch):
    runner = _runner(monkeypatch)
    config, base, _ = runner.load_config()
    compact = json.loads((ROOT / base['compact_parent_result']).read_text())['result']
    for seed in config['roster_seeds']:
        for phase, steps in config['phase_source_steps'].items():
            assert compact['rosters']['seed_' + str(seed)]['phases'][phase]['truncation']['source_steps'] == steps


def test_paired_intervals_are_aligned_and_preserve_effect_math(monkeypatch):
    runner = _runner(monkeypatch)
    config, _, _ = runner.load_config()
    reference = np.full((576, 2, 2), 5.0)
    candidate = np.full((576, 2, 2), 3.0)
    paired = runner._paired(reference, candidate, ['temperature_c', 'humidity'], config)
    assert paired['pooled']['1']['absolute_mse_improvement'] == pytest.approx(2.0)
    assert paired['pooled']['3']['block_steps'] == 864
    assert paired['channels']['humidity']['1']['absolute_mse_improvement'] == pytest.approx(2.0)
    with pytest.raises(ValueError, match='aligned'):
        runner._paired(reference, candidate[:-1], ['temperature_c', 'humidity'], config)


def test_cost_projection_counts_two_roster_pilot_once(monkeypatch):
    runner = _runner(monkeypatch)
    # 104 sourcefree steady steps are timed for both rosters; roster multiplicity cancels.
    assert runner._projected_seconds(104.0, {'selection': 5911, 'replication': 15563}, 105) == pytest.approx(5902 + 15548)


def test_partial_block_interval_weights_actual_cells_and_preserves_failures(monkeypatch):
    runner = _runner(monkeypatch)
    config = {'day_block_steps': 3, 'block_days': [1], 'bootstrap_samples': 100,
              'bootstrap_seed': 17}
    reference = np.full((7, 2, 1), 10.)
    candidate = reference.copy()
    candidate[:, 0, 0] -= np.arange(7)
    candidate[:, 1, 0] += 1  # One node loses despite a positive pooled effect.
    paired = runner._paired(reference, candidate, ['x'], config)['pooled']['1']
    difference = (reference - candidate)[:, :, 0]
    sums = np.array([difference[:3].sum(), difference[3:6].sum(), difference[6:].sum()])
    counts = np.array([6, 6, 2])
    draws = np.random.default_rng(17).integers(3, size=(100, 3))
    expected = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    np.testing.assert_allclose(paired['absolute_95_interval'], np.quantile(expected, [.025, .975]))
    assert paired['absolute_mse_improvement'] == pytest.approx(difference.mean())
    assert paired['block_counts'] == counts.tolist()
    failures = runner._failure_rows(reference, candidate, ['x'])
    assert [row['candidate_worse'] for row in failures] == [False, True]


def test_v2_primitives_preserve_global_bank_and_fullq_references_sourcefree(monkeypatch):
    from autorole.data.indoor_spatial_finitehop import geometry_connected_radius, replay_finitehop_bank, replay_finitehop_teacher
    from autorole.data.indoor_spatial_pair_observation import _trimmed_pair_schedule
    positions = np.column_stack([np.arange(13), np.zeros(13)])
    mesh, _ = geometry_connected_radius(positions)
    trace, cut = _trimmed_pair_schedule(105, 'pair_balanced_13')
    values = (np.arange(cut['retained_steps'] * 13 * 2, dtype=float)
              .reshape(cut['retained_steps'], 13, 2) / 100.)
    actions = np.asarray([np.flatnonzero(row) for row in trace.actions[1:]])
    teacher = replay_finitehop_teacher(values[:, :, 0], actions, np.array([.2, .1]), np.eye(13), np.eye(39), np.ones(13), mesh=mesh, horizon='global')
    for step, selected in enumerate(actions):
        np.testing.assert_array_equal(teacher['base'][step, selected], values[step + 1, selected, 0])
    import autorole.data.indoor_spatial_shared_residual as residual
    def zero_bank(source, banks, delivered, **kwargs):
        assert delivered[0].all()
        return {'base': np.zeros_like(source[1:])}
    monkeypatch.setattr(residual, 'received_features', zero_bank)
    bank = replay_finitehop_bank(values, actions, [[object()] for _ in range(2)], mesh=mesh, horizon='global')
    assert teacher['received_counts'].tolist() == [[3] * 13] * (cut['retained_steps'] - 1)
    assert bank['received_counts'].tolist() == [[3] * 13] * (cut['retained_steps'] - 1)
