"""Training-only immediate action effects, not a deployable teacher or Q function.

Compare sense+report on/off at one node with all other current actions and all
pre-step histories fixed. No quota feasibility, future value or communication
cost is claimed. Signed labels must not be clipped to nonnegative own risk.
"""
from copy import deepcopy
from numbers import Integral

import numpy as np

from .local_receipt_history import LocalReceiptHistory


def immediate_action_effects(histories, step, values, selected, adjacency, predict):
    """Return [actor, affected node, channel] off-loss minus on-loss.

    ``predict(snapshot)`` must be a stateless, node-local frozen decoder. Each
    call receives only that node's branch-specific observations. Full current
    values are used by this training evaluator, never provided as policy inputs.
    All receivers listen; each selected node senses and reports one-hop. This
    is a branch diagnostic, not a budget-valid schedule or COMA implementation.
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
            or len(histories) != n or not callable(predict)
            or isinstance(step, bool) or not isinstance(step, Integral) or step < 1):
        raise ValueError('invalid action effect inputs')
    for history in histories:
        if not isinstance(history, LocalReceiptHistory) or history.payload_dim != channels:
            raise ValueError('history channel mismatch')
        history.decision_view(step)  # Validate the causal cut without advancing.

    def branch(mask):
        predictions = []
        for receiver, history in enumerate(histories):
            copy = deepcopy(history)
            senders = np.flatnonzero(graph[receiver] & mask)
            snapshot = copy.advance(step, values[receiver] if mask[receiver] else None,
                                    [(int(s), values[s]) for s in senders])
            output = np.asarray(predict(snapshot))
            if (output.dtype.kind not in 'fiu' or output.shape != (channels,)
                    or not np.isfinite(output).all()):
                raise ValueError('invalid node-local decoder prediction')
            predictions.append(output)
        return (np.asarray(predictions, dtype=float) - values) ** 2

    effects = []
    for actor in range(n):
        off, on = actions.copy(), actions.copy()
        off[actor], on[actor] = False, True
        effects.append(branch(off) - branch(on))
    result = np.asarray(effects)
    if not np.isfinite(result).all():
        raise ValueError('nonfinite action effect')
    return result
