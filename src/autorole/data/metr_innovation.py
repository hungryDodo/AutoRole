"""FIT-only causal sender-innovation structure, without a deployed predictor."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from autorole.data import metr_budget

BLOCKS = ((0, 4032), (4032, 8064))
CASES = ("full", "half_1729", "half_2718", "half_3141")


def aggregate_gate(half_blocks):
    """Exactly six prespecified half-case blocks, all passes and a common sign."""
    if len(half_blocks) != 6:
        raise ValueError("all six half-case blocks required")
    correlations = [x["partial_rho_innovation"] for x in half_blocks]
    common = all(x is not None for x in correlations) and (
        all(x > 0 for x in correlations) or all(x < 0 for x in correlations))
    return bool(all(x["gate"] for x in half_blocks) and common), bool(common)


def load_fit(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """NPZ is lazy: decompress exactly the two authorized FIT members."""
    with np.load(path, allow_pickle=False) as archive:
        q, valid = archive["fit_q"], archive["fit_valid"]
    if q.shape != (8064, 207) or q.dtype != np.int8 or valid.shape != q.shape or valid.dtype != bool:
        raise ValueError("unexpected FIT shape or dtype")
    if np.any(q < 0) or np.any(q[~valid] != 0):
        raise ValueError("invalid FIT quantization")
    return q, valid


def moment_update(count, sums, cross, rows):
    """Accumulate normalized joint population moments, in bounded chunks."""
    x = np.asarray(rows, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 87 or not np.isfinite(x).all():
        raise ValueError("rows must be finite [N,87]")
    return int(count) + len(x), sums + x.sum(axis=0), cross + x.T @ x


def causal_remote(obs_q, obs_valid, active, peers, context):
    """Latest active packet strictly before t, with its private pre-read change."""
    ticks, nodes = obs_q.shape
    latest = np.where(active, np.arange(ticks)[:, None], -1)
    np.maximum.accumulate(latest, axis=0, out=latest)
    arrivals = np.vstack((np.full((1, nodes), -1, dtype=np.int64), latest[:-1]))[:, peers]
    safe = np.maximum(arrivals, 0)
    prior = np.maximum(safe - 1, 0)
    packet_valid = (arrivals >= 0) & obs_valid[safe, peers[None]]
    reference_valid = (arrivals > 0) & (context["last_valid"][prior, peers[None]] == 127)
    level = obs_q[safe, peers[None]].astype(np.int16)
    innovation = level - context["last_q"][prior, peers[None]].astype(np.int16)
    return level, innovation, packet_valid, reference_valid, arrivals


def diagnose(q, valid, station_ids, peers, case):
    if case not in CASES or q.shape != (8064, 207):
        raise ValueError("case/FIT shape mismatch")
    groups = None if case == "full" else metr_budget.groups_for_seed(station_ids, int(case.split("_")[1]))
    active = metr_budget.activity(len(q), q.shape[1], 0, groups, full=case == "full")
    obs, mask = metr_budget.observe(q, valid, active)
    context = metr_budget.build_context(obs, mask, 0)
    level, delta, packet_valid, reference_valid, _ = causal_remote(obs, mask, active, peers, context)
    n = q.shape[1]
    out = {"counts": np.zeros(2, np.int64), "sums": np.zeros((2, 87)),
           "cross": np.zeros((2, 87, 87)), "attrition": np.zeros((2, 5), np.int64),
           "edge_counts": np.zeros((2, n), np.int64), "edge_sums": np.zeros((2, n, 3), np.int64),
           "edge_cross": np.zeros((2, n, 3, 3), np.int64),
           "sender_counts": np.zeros((2, n), np.int64), "sender_sums": np.zeros((2, n), np.int64),
           "sender_squares": np.zeros((2, n), np.int64)}
    for b, (lo, hi) in enumerate(BLOCKS):
        acquired = obs[lo:hi].astype(np.int64)
        out["sender_counts"][b] = mask[lo:hi].sum(axis=0)
        out["sender_sums"][b] = acquired.sum(axis=0)
        out["sender_squares"][b] = (acquired * acquired).sum(axis=0)
        rows = np.arange(lo + 11, hi - 3)
        for offset in range(0, len(rows), 144):
            t = rows[offset:offset + 144]
            z = metr_budget.feature_batch(obs, mask, t, peers, 0, "stateful", context)
            change = q[t + 3].astype(np.int16) - context["last_q"][t].astype(np.int16)
            raw = np.stack((change, level[t], delta[t]), axis=2).astype(np.int64)
            eligible = valid[t + 3].copy()
            out["attrition"][b, :2] += [eligible.size, int(eligible.sum())]
            eligible &= context["last_valid"][t] == 127
            out["attrition"][b, 2] += int(eligible.sum())
            eligible &= packet_valid[t]
            out["attrition"][b, 3] += int(eligible.sum())
            eligible &= reference_valid[t]
            out["attrition"][b, 4] += int(eligible.sum())
            x = np.concatenate((z[eligible].astype(float), raw[eligible].astype(float)), axis=1) / 127
            out["counts"][b], out["sums"][b], out["cross"][b] = moment_update(
                out["counts"][b], out["sums"][b], out["cross"][b], x)
            edge_raw = np.where(eligible[:, :, None], raw, 0)
            out["edge_counts"][b] += eligible.sum(axis=0)
            out["edge_sums"][b] += edge_raw.sum(axis=0)
            out["edge_cross"][b] += np.einsum("tnj,tnk->njk", edge_raw, edge_raw)
    return out


def validate_residual(cov):
    """Reject impossible covariance/correlations as instrument errors."""
    r = np.asarray(cov, float)
    if r.shape != (3, 3) or not np.isfinite(r).all() or not np.allclose(r, r.T, atol=1e-12, rtol=0):
        raise ValueError("invalid residual covariance")
    variance = np.diag(r)
    if np.min(variance) < -1e-10:
        raise ValueError("negative residual variance")
    bound = np.sqrt(np.outer(np.maximum(variance, 0), np.maximum(variance, 0)))
    if np.any(np.abs(r) > bound * (1 + 1e-8) + 1e-12):
        raise ValueError("residual Cauchy-Schwarz violation")
    active = variance > 1e-12
    correlations = r[np.ix_(active, active)] / bound[np.ix_(active, active)]
    if correlations.size and (np.any(np.abs(correlations) > 1 + 1e-8) or
                              np.linalg.eigvalsh(correlations).min() < -1e-8):
        raise ValueError("impossible residual correlation matrix")


def block_statistics(count, sums, cross):
    if count == 0:
        return {"count": 0, "partial_rho_level": None, "partial_rho_innovation": None,
                "partial_covariance": None, "gate": False, "failure_reasons": ["insufficient_count"]}
    mean = np.asarray(sums, float) / count
    c = np.asarray(cross, float) / count - np.outer(mean, mean)
    c = (c + c.T) / 2
    if c.shape != (87, 87) or not np.isfinite(c).all():
        raise ValueError("invalid covariance")
    vals, vec = np.linalg.eigh(c[:84, :84])
    if vals.min() < -1e-10 * max(1., float(np.max(np.diag(c)))):
        raise ValueError("negative control covariance eigenvalue")
    use = vals > max(0., float(vals.max())) * 1e-10
    inv = (vec[:, use] / vals[use]) @ vec[:, use].T
    r = c[84:, 84:] - c[84:, :84] @ inv @ c[:84, 84:]
    r = (r + r.T) / 2
    validate_residual(r)
    def rho(i):
        if r[0, 0] <= 1e-12 or r[i, i] <= 1e-12:
            return None
        return float(np.clip(r[0, i] / np.sqrt(r[0, 0] * r[i, i]), -1, 1))
    level, innovation = rho(1), rho(2)
    reasons = []
    if count < 10000: reasons.append("insufficient_count")
    if level is None or innovation is None: reasons.append("degenerate_residual_variance")
    if innovation is not None and abs(innovation) < .10: reasons.append("weak_innovation_association")
    if level is not None and innovation is not None and abs(innovation) < abs(level) + .02:
        reasons.append("no_association_margin_over_level")
    return {"count": int(count), "partial_rho_level": level, "partial_rho_innovation": innovation,
            "partial_covariance": r.tolist(), "control_rank": int(use.sum()),
            "failure_reasons": reasons, "gate": not reasons}


def offset_statistics(counts, sums, squares):
    n = int(np.sum(counts))
    if not n: return {"count": 0, "mean_qcodes": None, "total_variance_qcodes2": None,
                      "within_variance_qcodes2": None, "between_variance_qcodes2": None,
                      "between_fraction": None}
    mean = float(np.sum(sums) / n)
    total = float(np.sum(squares) / n - mean * mean)
    node_means = np.divide(sums, counts, out=np.zeros_like(sums, dtype=float), where=counts > 0)
    between = float(np.sum(counts * (node_means - mean) ** 2) / n)
    return {"count": n, "mean_qcodes": mean, "total_variance_qcodes2": total,
            "within_variance_qcodes2": total - between, "between_variance_qcodes2": between,
            "between_fraction": None if total <= 1e-12 else between / total}


def edge_rows(moments, ids, peers, case):
    out = []
    for b in range(2):
        for r in range(len(peers)):
            n = int(moments["edge_counts"][b, r])
            means = moments["edge_sums"][b, r] / max(n, 1)
            cov = moments["edge_cross"][b, r] / max(n, 1) - np.outer(means, means)
            row = {"case": case, "block": b, "receiver_column": r, "receiver_id": ids[r],
                   "sender_column": int(peers[r]), "sender_id": ids[peers[r]], "count": n}
            for j, name in enumerate(("change", "level", "innovation")):
                row[name + "_mean_qcodes"] = None if not n else float(means[j])
                row[name + "_variance_qcodes2"] = None if not n else float(cov[j, j])
            for j, name in ((1, "level"), (2, "innovation")):
                row["rho_change_" + name] = None if not n or min(cov[0, 0], cov[j, j]) <= 1e-12 else float(
                    cov[0, j] / np.sqrt(cov[0, 0] * cov[j, j]))
            out.append(row)
    return out
