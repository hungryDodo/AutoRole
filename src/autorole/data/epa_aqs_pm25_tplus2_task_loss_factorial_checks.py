"""Bounded causal interventions on the production selector and decoder paths."""
from dataclasses import replace

import numpy as np

from autorole.data import epa_aqs_pm25_tplus2_task_loss_factorial_model as model
from autorole.data.epa_aqs_pm25_tplus2_predictive_utility_model import local_clock


def _probe(label, plan, item, phase, months, weekdays, hours):
    nodes = (tuple(plan["sentinels"]) if item["input"] == "sentinel"
             else tuple(range(label.severity.shape[1])))
    matrix = model.selector_matrix(label, plan["sentinels"], item["input"],
                                   months, weekdays, hours)
    decisions = np.arange(phase, len(months) - 2, 2)
    raw = model.masked.predict(item["model"], matrix[decisions, 1:], clip=False)
    base = np.argmax(np.maximum(raw, 0) if item["target"] == "pair_utility" else raw, axis=1)
    fitted = item["model"]
    for lag_index, lag in enumerate(model.LAGS):
        sources = decisions - lag
        for ordinal, node in enumerate(nodes):
            if item["input"] == "all_node" and node in plan["sentinels"]:
                continue  # diagnostic must show access to additional information
            allowed = (sources >= 0) & label.node_valid[np.maximum(sources, 0), node]
            feature = 2 * len(nodes) * lag_index + ordinal
            slope = fitted["weights"][feature] / fitted["scale"][feature]
            if not np.any(slope) or not allowed.any():
                continue
            old = matrix[decisions, feature + 1]
            amplitude = max(float(np.std(old[allowed])), 1.0)
            for delta in (amplitude, -amplitude, 10 * amplitude, -10 * amplitude):
                applied = np.maximum(old + delta, 0) - old
                changed = raw + applied[:, None] * slope
                if item["target"] == "pair_utility":
                    changed = np.maximum(changed, 0)
                hits = np.flatnonzero(allowed & (np.argmax(changed, axis=1) != base))
                if len(hits):
                    index = int(hits[0])
                    return {"decision": int(decisions[index]), "source_hour": int(sources[index]),
                            "node": int(node), "new_value": float(old[index] + applied[index])}
    return None


def selector_mechanism_check(trace, label, plan, selector, phase, offset):
    key = model.SELECTOR_KEYS[selector]
    item = plan["selector_models"][key]
    before = model.fingerprint(plan)
    base = model.replay_schedule(trace, label, plan, selector, phase)
    _, months, weekdays, hours = local_clock(trace, offset)
    probe = _probe(label, plan, item, phase, months, weekdays, hours)
    changed_actions = prefix_ok = future_ok = False
    if probe is not None:
        values = label.severity.copy()
        values[probe["source_hour"], probe["node"]] = probe["new_value"]
        values.setflags(write=False)
        altered = model.replay_schedule(trace, replace(label, severity=values), plan, selector, phase)
        differences = np.flatnonzero(np.any(altered["pairs"] != base["pairs"], axis=1))
        changed_actions = bool(len(differences))
        prefix_ok = bool(np.all(differences > probe["source_hour"]))
        probe["first_action_change_hour"] = int(differences[0]) if len(differences) else None
        t = probe["decision"]
        future = label.severity.copy()
        future[t + 1:t + 3] += 1000
        future.setflags(write=False)
        changed = model.replay_schedule(trace, replace(label, severity=future), plan, selector, phase)
        future_ok = bool(np.array_equal(base["pairs"][:t + 3], changed["pairs"][:t + 3]))

    responders = [node for node in range(label.severity.shape[1]) if node not in plan["sentinels"]]
    hidden = label.severity.copy()
    hidden[:, responders] += 1000
    hidden.setflags(write=False)
    poisoned = replace(label, severity=hidden)
    # All legal history selectors, including both targets, must remain invariant.
    legal_unchanged = True
    for legal in model.SELECTORS:
        left = model.replay_schedule(trace, label, plan, legal, phase)
        right = model.replay_schedule(trace, poisoned, plan, legal, phase)
        legal_unchanged &= np.array_equal(left["pairs"], right["pairs"])

    attempted = base["attempted"]
    acquired = np.zeros_like(attempted)
    acquired[1:] = attempted[:-1] & attempted[1:] & label.node_valid[1:]
    hidden_current = label.severity.copy()
    hidden_current[~acquired] = 1000
    hidden_current.setflags(write=False)
    left = model.decode_schedule(trace, label, plan, base, model.DECODERS[1], offset)
    right = model.decode_schedule(trace, replace(label, severity=hidden_current), plan,
                                  base, model.DECODERS[1], offset)
    decoder_ok = bool(np.array_equal(left["score"], right["score"]))
    fit_unchanged = before == model.fingerprint(plan)
    diagnostic = item["input"] == "all_node"
    extra_information = bool(diagnostic and probe and probe["node"] in responders and changed_actions)
    passed = (changed_actions and prefix_ok and future_ok and legal_unchanged and decoder_ok
              and fit_unchanged and (extra_information if diagnostic else True))
    return {
        "selector": selector, "phase": phase, "history_action_change": probe,
        "action_changing_intervention": bool(changed_actions), "prefix_invariant": prefix_ok,
        "future_intervention": {"actions_through_decision_unchanged": future_ok},
        "hidden_responder_intervention": {"all_legal_selector_actions_unchanged": bool(legal_unchanged)},
        "privileged_information_intervention": {
            "diagnostic_non_sentinel_action_change": extra_information if diagnostic else None,
            "legal_selectors_unchanged": bool(legal_unchanged),
        },
        "decoder_mask_invariance": decoder_ok, "fit_parameters_unchanged": fit_unchanged,
        "interventions_are_not_metric_rows": True, "all_node_past": diagnostic,
        "pass": bool(passed),
    }
