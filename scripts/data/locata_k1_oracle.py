"""Exact clairvoyant K=1 optional-reporting diagnostic, never a controller."""
import numpy as np


def _check(predictions, labels, history):
    q, y = np.asarray(predictions), np.asarray(labels)
    if q.ndim != 2 or not q.size or y.shape != (len(q),) or not isinstance(history, int) or history < 2:
        raise ValueError("shape or history")
    if q.dtype.kind not in "iu" or y.dtype.kind not in "iu" or np.any(q < 0) or np.any(q > 2) or np.any(y < 0) or np.any(y > 2):
        raise ValueError("three-class uint predictions and labels")
    return q.astype(np.uint8, copy=False), y.astype(np.uint8, copy=False)


def _sid(node, age, held, history): return (node * history + age - 1) * 3 + held
def _decode(state, history):
    held = state % 3; value = state // 3
    return value // history, value % history + 1, held
def _better(candidate, current, pred, old_pred):
    return current is None or candidate < current or (candidate == current and pred < old_pred)


def simulate(predictions, labels, nodes, emits, history=10):
    """Replay schedule and enforce mandatory first report and cold-report prohibition."""
    q, y = _check(predictions, labels, history); nodes, emits = np.asarray(nodes), np.asarray(emits)
    if nodes.shape != (len(q),) or emits.shape != (len(q),) or nodes.dtype.kind not in "iu" or np.any(nodes < 0) or np.any(nodes >= q.shape[1]): raise ValueError("schedule")
    if not bool(emits[0]): raise ValueError("initial report mandatory")
    ages = np.empty(len(q), np.uint8); output = np.empty(len(q), np.uint8)
    held, age, switches, reports = int(q[0, nodes[0]]), history, 0, 0
    for t in range(len(q)):
        if t:
            if nodes[t] == nodes[t - 1]: age = min(history, age + 1)
            else: age = 1; switches += 1
        if emits[t]:
            if age != history: raise ValueError("cold interval cannot emit")
            held = int(q[t, nodes[t]]); reports += 1
        ages[t], output[t] = age, held
    errors = int(np.count_nonzero(output != y)); tx = 12 * reports + 4 * (1 + switches)
    return {"nodes": nodes.astype(np.uint8), "emits": emits.astype(bool), "ages": ages, "outputs": output,
            "objective": {"errors": errors, "tx_bytes": tx, "switches": switches}}


def solve(predictions, labels, history=10):
    """Minimize (errors, 12*reports+4*(1+switches), switches) exactly."""
    q, y = _check(predictions, labels, history); steps, node_count = q.shape; states = node_count * history * 3
    values = [None] * states; predecessor = np.full((steps, states), -1, np.int16); emitted = np.zeros((steps, states), bool)
    for node in range(node_count):
        held = int(q[0, node]); state = _sid(node, history, held, history)
        values[state] = (int(held != y[0]), 16, 0); emitted[0, state] = True
    for t in range(1, steps):
        nxt = [None] * states; prior = np.full(states, -1, np.int16); sent = np.zeros(states, bool)
        def put(target, value, source, emit):
            if _better(value, nxt[target], source, int(prior[target])): nxt[target], prior[target], sent[target] = value, source, emit
        for state, value in enumerate(values):
            if value is None: continue
            node, age, held = _decode(state, history); age = min(history, age + 1)
            put(_sid(node, age, held, history), (value[0] + int(held != y[t]), value[1], value[2]), state, False)
            if age == history:
                fresh = int(q[t, node]); put(_sid(node, age, fresh, history), (value[0] + int(fresh != y[t]), value[1] + 12, value[2]), state, True)
        # Best/second source node per held label makes switches O(N*H*3), not O(N^2*H*3).
        for held in range(3):
            candidates = []
            for node in range(node_count):
                choices = [(values[_sid(node, age, held, history)], _sid(node, age, held, history)) for age in range(1, history + 1)]
                choices = [item for item in choices if item[0] is not None]
                if choices:
                    value, state = min(choices, key=lambda item: (item[0], item[1])); candidates.append((value, state, node))
            candidates.sort(key=lambda item: (item[0], item[1]))
            for target_node in range(node_count):
                source = next((item for item in candidates if item[2] != target_node), None)
                if source is not None:
                    value, state, _ = source
                    put(_sid(target_node, 1, held, history), (value[0] + int(held != y[t]), value[1] + 4, value[2] + 1), state, False)
        values = nxt; predecessor[t] = prior; emitted[t] = sent
    final = min((value, state) for state, value in enumerate(values) if value is not None)[1]
    path = np.empty(steps, np.int16); path[-1] = final
    for t in range(steps - 1, 0, -1): path[t - 1] = predecessor[t, path[t]]
    nodes = np.asarray([_decode(int(state), history)[0] for state in path], np.uint8)
    emits = np.asarray([emitted[t, state] for t, state in enumerate(path)], bool)
    result = simulate(q, y, nodes, emits, history)
    objective = values[final]
    if tuple(result["objective"].values()) != objective: raise AssertionError("recovery")
    return {"nodes": result["nodes"], "emits": result["emits"], "objective": result["objective"]}
