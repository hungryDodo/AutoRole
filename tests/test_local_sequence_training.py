import numpy as np
import pytest
import torch

from autorole.data.local_observer_sequence import observer_snapshots
from autorole.data.local_sequence_training import fit_local_windows
from autorole.data.local_set_decoder import LocalSetDecoder


@pytest.mark.parametrize('mode', ['direct', 'gru'])
def test_local_training_uses_chronological_windows_and_reproducible_tape(mode):
    torch.set_num_threads(1)
    values = np.arange(12., dtype=float).reshape(6, 2, 1) / 12
    sensed = np.array([[1, 0], [0, 1]] * 3, dtype=bool)
    histories = [observer_snapshots(values, sensed, sensed, observer=i, max_sources=1) for i in range(2)]
    options = dict(mode=mode, hidden_dim=4, updates=2, burnin=1, loss_steps=2,
                   batch_size=2, seed=17)
    first, a = fit_local_windows(histories, values, **options)
    second, b = fit_local_windows(histories, values, **options)
    assert a['curve'] == b['curve'] and a['window_starts'] == b['window_starts']
    assert len(a['curve']) == 2 and a['teacher_used'] is False
    for x, y in zip(first.parameters(), second.parameters()):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    torch.manual_seed(17)
    initial = LocalSetDecoder(1, 4, mode=mode)
    assert any(not torch.equal(x, y) for x, y in zip(first.parameters(), initial.parameters()))
    with pytest.raises(ValueError, match='axes'):
        fit_local_windows(histories, values[:-1], **options)
