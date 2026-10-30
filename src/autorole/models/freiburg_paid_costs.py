"""Typed logical receipts for the frozen Freiburg paid-context protocol.

These counters describe application operations and byte movements only.  They
are intentionally not CPU instructions, radio energy, latency, or physical
link measurements.  State/provision capacity is returned separately so a
per-tick replay cannot accidentally turn retained bytes into cycle totals.
"""
from __future__ import annotations

import numpy as np

COSTS = (
    "sensing_attempts", "canonical_rounds", "ownhistory_writes",
    "source_encoder_subtractions", "source_encoder_round_divisions",
    "source_encoder_clip_comparisons", "own_feature_reads", "own_feature_writes",
    "b_inferences", "mu_inferences", "correction_inferences", "integer_MACs",
    "rescale_products", "rescale_round_divisions", "quantizations",
    "score_refreshes", "score_subscriber_reads", "score_subtractions",
    "score_squares", "score_sums", "score_comparisons", "plan_writes",
    "plan_changes", "plan_reads", "forward_listens", "reverse_listens",
    "forward_publications", "forward_edge_deliveries", "reverse_publications",
    "reverse_edge_deliveries", "packet_encodes", "forward_payload_published",
    "forward_payload_delivered", "reverse_payload_published",
    "reverse_payload_delivered", "cache_writes", "cache_age_checks",
    "validity_checks", "clock_reads", "hint_generations", "anchor_writes",
    "feature_subtractions", "feature_round_divisions", "feature_clip_comparisons",
    "quantization_clip_comparisons", "score_source_reads", "prediction_writes",
    "mode_writes", "mode_changes", "clock_state_writes", "previous_code_writes",
)
CI = {name: i for i, name in enumerate(COSTS)}


def _capacity(route, state_capacity):
    degree = np.bincount(route, minlength=len(route)).astype(np.int64)
    dynamic = np.asarray(state_capacity, dtype=np.int64)
    if dynamic.ndim == 0:
        dynamic = np.full(len(route), int(dynamic), np.int64)
    if dynamic.shape != (len(route),):
        raise ValueError("state_capacity must be scalar or one byte count per node")
    return dict(
        state_capacity=dynamic.tolist(),
        main_dynamic_state=(44 + 6 * degree).tolist(), economical_dynamic_state=[40] * len(route),
        main_bank_bytes=75, economical_bank_bytes=41,
        main_provision_bytes=(75 + 2 + 2 + 1 + 4 + 2 + 2 * degree).tolist(),
        economical_provision_bytes=[41 + 2 + 4 + 2] * len(route),
        subscriber_id_bytes=(2 * degree).tolist(), subscriber_cache_bytes=(6 * degree).tolist(),
    )


def count_costs(prepared, route, actions, reverse_publications, state_capacity,
                *, arm_names, cache_changes=None):
    """Return ``{costs, provisions}`` for the exact action receipt.

    Forward bytes are two-byte current codes; reverse wire bytes are two-byte
    code/valid frames.  A six-byte cache entry is local retained state and is
    charged only when a reverse entry changes at its source.  Score arithmetic
    is refreshed only at paid slot 1; slot 3 consumes the stored plan.
    """
    r = np.asarray(route, dtype=np.int64)
    act = np.asarray(actions, dtype=bool); rev = np.asarray(reverse_publications, dtype=bool); names=tuple(arm_names)
    if act.ndim != 3 or act.shape[1] != len(r) or act.shape[2] != len(names):
        raise ValueError("actions must be [hour,node,frozen-arm]")
    if rev.shape != act.shape or np.any(r < 0) or np.any(r >= len(r)):
        raise ValueError("reverse publications and fixed route required")
    h, n, a = act.shape; c = np.zeros((h, n, a, len(COSTS)), np.int64)
    observed = np.asarray(prepared["observed"], dtype=bool)
    ready = np.asarray(prepared["ready"], dtype=bool)
    qvalid = np.asarray(prepared["qvalid"], dtype=bool)
    if observed.shape != (h, n) or ready.shape != (h, n) or qvalid.shape != (h, n):
        raise ValueError("prepared observation/readiness/code masks disagree")
    degree = np.bincount(r, minlength=n).astype(np.int64); positive = degree > 0
    paid = np.array([x in ("ACTIVE_CONTEXT", "IGNORED_CONTEXT", "COMPILED_CONTEXT") for x in names])
    local = np.array([x in ("LOCAL_MATCHED", "LOCAL_ECONOMICAL") for x in names])
    economical = np.array([x == "LOCAL_ECONOMICAL" for x in names])
    delivered = act[:, r, :]
    changed = rev if cache_changes is None else np.asarray(cache_changes, dtype=bool)
    if changed.shape != act.shape: raise ValueError("cache_changes must match actions")
    lastplan=np.zeros((n,a),bool);lastmode=np.broadcast_to(paid,(n,a)).copy()
    for t in range(h):
        for ai in range(a):
            x = c[t, :, ai]
            x[:, CI["sensing_attempts"]] += 1
            x[:, CI["canonical_rounds"]] += observed[t]
            x[:, CI["ownhistory_writes"]] += 2
            x[:, CI["anchor_writes"]] += 2*observed[t]
            x[:, CI["clock_reads"]] += 1
            x[:, CI["clock_state_writes"]] += 2
            x[:, CI["previous_code_writes"]] += 2*(positive & paid[ai])
            # Every source forms its current report code locally, even if it
            # later has no outgoing edge; no receiver availability is read.
            x[:, CI["source_encoder_subtractions"]] += 2 * qvalid[t]
            x[:, CI["source_encoder_round_divisions"]] += qvalid[t]
            x[:, CI["source_encoder_clip_comparisons"]] += 2 * qvalid[t]
            x[:, CI["own_feature_reads"]] += 15 * ready[t]
            x[:, CI["feature_subtractions"]] += 10 * ready[t]
            x[:, CI["feature_round_divisions"]] += 5 * ready[t]
            x[:, CI["feature_clip_comparisons"]] += 10 * ready[t]
            x[:, CI["own_feature_writes"]] += 5 * ready[t]
            x[:, CI["b_inferences"]] += ready[t]
            x[:, CI["integer_MACs"]] += 5 * ready[t]
            x[:, CI["rescale_products"]] += ready[t]
            x[:, CI["rescale_round_divisions"]] += ready[t]
            if not economical[ai]:
                x[:, CI["mu_inferences"]] += ready[t]
                x[:, CI["integer_MACs"]] += 5 * ready[t]
                x[:, CI["rescale_products"]] += ready[t]
                x[:, CI["rescale_round_divisions"]] += ready[t]
                x[:, CI["quantizations"]] += ready[t]
                x[:, CI["quantization_clip_comparisons"]] += 2*ready[t]
            use = delivered[t, :, ai] & qvalid[t, r] & ready[t] & ~local[ai]
            x[:, CI["correction_inferences"]] += use
            x[:, CI["integer_MACs"]] += 5 * use
            x[:, CI["rescale_products"]] += use
            x[:, CI["rescale_round_divisions"]] += use
            if paid[ai]:
                listen=np.ones(n,bool) if t%4==1 else (lastmode[:,ai].copy() if t%4==3 else np.zeros(n,bool))
            elif names[ai]=='DENSE':listen=np.ones(n,bool)
            elif local[ai]:listen=np.zeros(n,bool)
            else:listen=delivered[t,:,ai]
            x[:, CI["forward_listens"]] += listen
            if paid[ai] and t%4==1:
                newmode=~delivered[t,:,ai];x[:,CI['mode_writes']]+=1
                x[:,CI['mode_changes']]+=(newmode!=lastmode[:,ai]);lastmode[:,ai]=newmode
            x[:, CI["prediction_writes"]]+=ready[t]
            x[:, CI["forward_publications"]] += act[t, :, ai]
            x[:, CI["forward_edge_deliveries"]] += delivered[t, :, ai]
            x[:, CI["packet_encodes"]] += act[t, :, ai]
            x[:, CI["forward_payload_published"]] += 2 * act[t, :, ai]
            x[:, CI["forward_payload_delivered"]] += 2 * delivered[t, :, ai]
            x[:, CI["reverse_publications"]] += rev[t, :, ai]
            x[:, CI["packet_encodes"]] += rev[t,:,ai]
            x[:, CI["hint_generations"]] += rev[t,:,ai]
            # Receiver n sends to source r[n]; edge receipt/cached entry is
            # therefore charged at that source rather than at n.
            np.add.at(x[:, CI["reverse_edge_deliveries"]], r, rev[t, :, ai].astype(np.int64))
            np.add.at(x[:, CI["reverse_payload_delivered"]], r, 2 * rev[t, :, ai].astype(np.int64))
            x[:, CI["reverse_payload_published"]] += 2 * rev[t, :, ai]
            # One provisioned subscriber slot per reverse edge, including invalid hints.
            x[:, CI["reverse_listens"]] += degree * (t % 16 == 0) * paid[ai]
            np.add.at(x[:, CI["cache_writes"]], r, 6 * changed[t, :, ai].astype(np.int64))
            x[:, CI["validity_checks"]] += 6 + delivered[t,:,ai]
            if paid[ai] and t % 4 == 1:
                # Per subscriber: current-hint and previous-hint reads,
                # differences, two squares, then one source sum/comparison.
                x[:, CI["score_refreshes"]] += positive
                x[:, CI["score_subscriber_reads"]] += 2 * degree
                x[:, CI["score_source_reads"]] += 2*positive
                x[:, CI["score_subtractions"]] += 3 * degree
                x[:, CI["score_squares"]] += 2 * degree
                x[:, CI["score_sums"]] += np.maximum(degree - 1, 0)
                x[:, CI["score_comparisons"]] += positive
                x[:, CI["plan_writes"]] += positive
                x[:, CI["plan_changes"]] += positive & (act[t,:,ai]!=lastplan[:,ai]);lastplan[:,ai]=act[t,:,ai]
                x[:, CI["cache_age_checks"]] += degree
                x[:, CI["validity_checks"]] += degree+2*positive
            if paid[ai] and t % 4 == 3: x[:, CI["plan_reads"]] += positive
    return dict(costs=c, provisions=_capacity(r, state_capacity), codecs=dict(context_bytes=2, explicit_bytes=8))


__all__ = ["COSTS", "count_costs"]
