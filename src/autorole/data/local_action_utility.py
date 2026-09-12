"""Training-only immediate action effects, not a deployable teacher or Q function.

Compare sense+report on/off at one node with all other current actions and all
pre-step histories fixed. No quota feasibility, future value or communication
cost is claimed. Signed labels must not be clipped to nonnegative own risk.
"""
from copy import deepcopy
from numbers import Integral

import numpy as np

from .local_receipt_history import LocalReceiptHistory


def matched_reporter_exchanges(selected, adjacency):
    """Baseline then unique same-time, equal-fanout one-reporter swaps.

    Graph axes are [receiver, sender]. Every node listens and each selected
    sender senses and broadcasts one equal-sized packet over ideal reliable
    one-hop links. Under those assumptions the candidates match sensing,
    reports, delivered packets, TX/RX bytes and fixed-slot listening counts.
    Inputs contain no measurements or outcomes; this is an action-set helper,
    not a causal allocation policy or a complete combinatorial oracle.

    Per-node credit feasibility, switching, coordination and compute are NOT
    matched. An adaptive implementation must account for them separately;
    all-listen does not demonstrate sleep or energy savings.
    """
    mask, graph = map(np.asarray, (selected, adjacency))
    if (mask.ndim != 1 or not mask.size or mask.dtype != bool
            or graph.dtype != bool or graph.shape != (mask.size, mask.size)
            or np.diag(graph).any()):
        raise ValueError('boolean nonempty mask and loop-free receiver/sender graph required')
    fanout = graph.sum(axis=0)
    candidates = [mask.copy()]
    for donor in np.flatnonzero(mask):
        for recipient in np.flatnonzero(~mask & (fanout == fanout[donor])):
            candidate = mask.copy()
            candidate[donor], candidate[recipient] = False, True
            candidates.append(candidate)
    return np.stack(candidates)


def window_timing_losses(histories, step, values, selected, adjacency,
                         actor, window_width, predict_batch):
    """Offline unilateral timing losses [offset,time,node,channel].

    Replace exactly one actor report in the initial window by each possible
    timing. Hold every other action (including later actor actions) fixed.
    Horizon is exactly the supplied values' length; all nodes listen throughout.
    Each branch restores pre-step histories and advances them causally. Decoder
    must be frozen, stateless and row-independent, as for immediate effects.

    Future labels select an ILLEGAL outcome ceiling, never a causal teacher.
    Unilateral improvements cannot be summed as a jointly achievable schedule.
    Report count is matched, not switching cost, TDMA feasibility or energy.
    """
    raw, actions, graph = map(np.asarray, (values, selected, adjacency))
    ints = (step, actor, window_width)
    if (any(isinstance(x, (bool, np.bool_)) or not isinstance(x, Integral) for x in ints)
            or raw.ndim != 3 or not raw.size or raw.dtype.kind not in 'fiu'
            or not np.isfinite(raw).all()):
        raise ValueError('finite horizon labels and integer window coordinates required')
    horizon, n, channels = raw.shape
    if (step < 1 or not 0 <= actor < n or not 1 <= window_width <= horizon
            or actions.dtype != bool or actions.shape != (horizon, n)
            or graph.dtype != bool or graph.shape != (n, n) or np.diag(graph).any()
            or len(histories) != n or not callable(predict_batch)):
        raise ValueError('invalid timing window inputs')
    if actions[:window_width, actor].sum() != 1:
        raise ValueError('baseline must have exactly one actor report in window')
    for history in histories:
        if not isinstance(history, LocalReceiptHistory) or history.payload_dim != channels:
            raise ValueError('history channel mismatch')
        history.decision_view(step)
    labels = raw.astype(float)
    losses = np.empty((window_width, horizon, n, channels), dtype=float)
    for offset in range(window_width):
        branch_histories = deepcopy(histories)
        branch_actions = actions.copy()
        branch_actions[:window_width, actor] = False
        branch_actions[offset, actor] = True
        for t, mask in enumerate(branch_actions):
            snapshots = [history.advance(
                step + t, labels[t, receiver] if mask[receiver] else None,
                [(int(s), labels[t, s]) for s in np.flatnonzero(graph[receiver] & mask)])
                for receiver, history in enumerate(branch_histories)]
            output = np.asarray(predict_batch(snapshots))
            if (output.shape != (n, channels) or output.dtype.kind not in 'fiu'
                    or not np.isfinite(output).all()):
                raise ValueError('invalid node-local decoder prediction')
            losses[offset, t] = (output.astype(float) - labels[t]) ** 2
    if not np.isfinite(losses).all():
        raise ValueError('nonfinite timing loss')
    return losses


def immediate_action_effects(histories, step, values, selected, adjacency, predict=None, *, predict_batch=None):
    """Return [actor, affected node, channel] off-loss minus on-loss.

    ``predict(snapshot)`` must be a stateless, node-local frozen decoder. Each
    call receives only that node's branch-specific observations. Full current
    values are used by this training evaluator, never provided as policy inputs.
    All receivers listen; each selected node senses and reports one-hop. This
    is a branch diagnostic, not a budget-valid schedule or COMA implementation.
    Optional ``predict_batch(snapshots)`` must preserve node-local row independence;
    it is an execution optimization, not permission for cross-node inference.
    """
    raw = np.asarray(values)
    actions, graph = np.asarray(selected), np.asarray(adjacency)
    if (raw.dtype.kind not in 'fiu' or raw.ndim != 2 or not raw.size
            or not np.isfinite(raw).all()):
        raise ValueError('finite [node,channel] training labels required')
    values = raw.astype(float)
    n, channels = values.shape
    if (actions.dtype != bool or actions.shape != (n,) or graph.dtype != bool
            or graph.shape != (n, n) or np.diag(graph).any()
            or len(histories) != n or (not callable(predict) and not callable(predict_batch))
            or isinstance(step, bool) or not isinstance(step, Integral) or step < 1):
        raise ValueError('invalid action effect inputs')
    for history in histories:
        if not isinstance(history, LocalReceiptHistory) or history.payload_dim != channels:
            raise ValueError('history channel mismatch')
        history.decision_view(step)  # Validate the causal cut without advancing.

    def branch(mask):
        snapshots = []
        for receiver, history in enumerate(histories):
            copy = deepcopy(history)
            senders = np.flatnonzero(graph[receiver] & mask)
            snapshot = copy.advance(step, values[receiver] if mask[receiver] else None,
                                    [(int(s), values[s]) for s in senders])
            snapshots.append(snapshot)
        output = np.asarray(predict_batch(snapshots) if predict_batch is not None else
                            [predict(snapshot) for snapshot in snapshots])
        if (output.dtype.kind not in 'fiu' or output.shape != (n, channels)
                or not np.isfinite(output).all()):
            raise ValueError('invalid node-local decoder prediction')
        return (output.astype(float) - values) ** 2

    effects = []
    for actor in range(n):
        off, on = actions.copy(), actions.copy()
        off[actor], on[actor] = False, True
        effects.append(branch(off) - branch(on))
    result = np.asarray(effects)
    if not np.isfinite(result).all():
        raise ValueError('nonfinite action effect')
    return result
