"""Supervised local-window fitting; caller supplies an already isolated train phase."""
from __future__ import annotations

import time
import numpy as np
import torch

from .local_observer_sequence import sample_window_starts
from .local_set_decoder import LocalSetDecoder, snapshot_batch


def fit_local_windows(histories, targets, *, mode, hidden_dim, updates, burnin,
                      loss_steps, batch_size, seed, learning_rate=1e-3,
                      prediction_mode='absolute', zero_head=False):
    """Fit one shared model to contiguous observer windows, not iid time rows.

    histories is [observer][time]; targets is [time,observer,channel] and is used
    only for supervision. Snapshot history features can include earlier causal
    train receipts; recurrent state starts at zero for each window and is warmed
    up without gradients. Evaluation must carry state through its whole phase.
    No held-phase selection, normalization fitting, or teacher access occurs here.
    """
    response = np.asarray(targets)
    if (response.ndim != 3 or min(response.shape) < 1 or np.iscomplexobj(response)
            or not np.isfinite(response).all()):
        raise ValueError('targets must be finite real [time,observer,channel]')
    steps, observers, channels = response.shape
    if len(histories) != observers or any(len(rows) != steps for rows in histories):
        raise ValueError('history/target axes differ')
    if any(any(frame.step != step for step, frame in enumerate(rows)) for rows in histories):
        raise ValueError('one chronological phase starting at step zero is required')
    if type(updates) is not int or updates < 1 or type(batch_size) is not int or batch_size < 1:
        raise ValueError('updates and batch_size must be positive integers')
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('learning_rate must be positive and finite')
    starts = sample_window_starts(steps, burnin=burnin, loss_steps=loss_steps,
                                 count=updates * batch_size, seed=seed).reshape(updates, batch_size)
    picked = np.random.default_rng(seed + 1).integers(observers, size=starts.shape)
    torch.manual_seed(seed)
    model = LocalSetDecoder(channels, hidden_dim, mode=mode,
                            prediction_mode=prediction_mode, zero_head=zero_head)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    labels = torch.as_tensor(response, dtype=torch.float32)
    if not torch.isfinite(labels).all():
        raise ValueError('targets overflow model dtype')
    curve, started = [], time.perf_counter()
    for update in range(updates):
        state = None
        losses = []
        for offset in range(burnin + loss_steps):
            times = starts[update] + offset
            nodes = picked[update]
            frames = [histories[int(node)][int(t)] for t, node in zip(times, nodes)]
            batch = snapshot_batch(frames, channels)
            if offset < burnin:
                with torch.no_grad():
                    _, state = model(batch, state)
                continue
            prediction, state = model(batch, state)
            losses.append((prediction - labels[times, nodes]).square().mean())
        loss = torch.stack(losses).mean()
        if not torch.isfinite(loss):
            raise ValueError('nonfinite training loss')
        optimizer.zero_grad()
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise ValueError('nonfinite training gradient')
        optimizer.step()
        curve.append({'update': update + 1, 'fullfield_training_mse': float(loss.detach())})
    return model.eval(), {'curve': curve, 'parameters': model.parameter_count(),
        'elapsed_seconds': time.perf_counter() - started, 'burnin': burnin,
        'loss_steps': loss_steps, 'state_initialization': 'zero_each_window_no_grad_burnin',
        'window_starts': starts.tolist(), 'observer_indices': picked.tolist(),
        'training_only': True, 'teacher_used': False,
        'prediction_mode': prediction_mode, 'zero_head': zero_head}
