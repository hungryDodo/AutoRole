#!/usr/bin/env python3
"""Independent raw-FIT replay of the frozen innovation structure diagnostic.

Does not import production acquisition/state/feature/statistics code. HDF5 format
metadata qualification is shared; values are read as a bounded contiguous prefix.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import yaml

import audit_sensorscope_metadata as caps
from autorole.data.pems_hdf import inspect_metadata
from autorole.utils.provenance import (
    committed_bytes, file_evidence, repository_state, verify_file_evidence,
    write_exclusive_json,
)

CFG = "configs/tasks/metr_innovation_structure_v1.yaml"
N, T = 207, 8064
BLOCKS = ((0, 4032), (4032, 8064))
PREP = ROOT / "outputs/p1r_activity/metr_paid_peer_opportunity_v1/prepared"
SOURCE = ROOT / "outputs/p1r_activity/pems_trace_qualification_v1/assembled/opaque_metr-la.h5"
SOURCE_SHA = "64784b76d6fb8ec9bff4b6decafb354da2bb37840468fdccee5044e511277c05"
GRAPH_SHA = "976c1ea434a74b7bbfb8a28be27ab5a2f89ff081486d90d0e3ebe17a0a37e500"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def raw_fit(source, ids, exposure):
    """Read exactly first 8064 rows; no HDF value slicing beyond this prefix."""
    assert digest(source) == SOURCE_SHA
    meta = inspect_metadata(source, ids)
    layout = meta["datasets"]["block0_values"]
    assert meta["rows"] == 34272 and meta["stations"] == N
    assert meta["expected_to_hdf_permutation"] == list(range(N))
    assert layout["chunks"] is None and layout["filters"] == [] and layout["dtype"] == "<f8"
    import h5py
    with h5py.File(source, "r") as handle:
        offset = handle["df/block0_values"].id.get_offset()
    assert isinstance(offset, int) and offset > 0
    write_exclusive_json(exposure, {
        "decoded_value_rows": [0, T], "forbidden_value_rows": [T, 34272],
        "opaque_wholefile_hash": SOURCE_SHA, "raw_byte_offset": offset,
        "raw_value_bytes": T * N * 8, "all_BAY_unopened": True,
    })
    with source.open("rb") as stream:
        stream.seek(offset)
        values = np.fromfile(stream, dtype="<f8", count=T * N)
    assert values.size == T * N
    values = values.reshape(T, N)
    valid = np.isfinite(values) & (values != 0)
    safe = np.where(valid, values, 0)
    rounded = np.copysign(np.floor(np.abs(safe) + .5), safe)
    return np.clip(rounded, 0, 127).astype(np.int8), valid


def observations(q, valid, ids, case):
    group = np.zeros(N, np.int8)
    if case != "full":
        seed = int(case.split("_")[1])
        keys = [(hashlib.sha256(f"autorole627:{seed}:{x}".encode("ascii")).digest(), i)
                for i, x in enumerate(ids)]
        group[:] = 1
        group[[i for _, i in sorted(keys)[:104]]] = 0
    active = np.ones_like(valid) if case == "full" else (
        (np.arange(T)[:, None] // 24 + group[None]) % 2 == 0)
    observed = np.zeros_like(q)
    mask = np.zeros_like(valid)
    observed[active], mask[active] = q[active], valid[active]
    return observed, mask, active


def state_and_arrivals(q, valid, active, peers):
    """Separate tick loop, pre-acquisition reference and previous active sender."""
    ema = np.empty((T, N, 2), np.int8)
    last = np.zeros((T, N), np.int8)
    stamp = np.full((T, N), -1, np.int32)
    sender_ref = np.zeros((T, N), np.int8)
    sender_ref_valid = np.zeros((T, N), bool)
    arrival = np.full((T, N), -1, np.int32)
    current = np.zeros(N, np.int8)
    seen = np.full(N, -1, np.int32)
    sent = np.full(N, -1, np.int32)
    smooth = np.full((N, 2), 59, np.int32)
    for t in range(T):
        sender_ref[t], sender_ref_valid[t] = current, seen >= 0
        arrival[t] = sent[peers]  # Deliver previous ticks before current acquire/send.
        hit = valid[t]
        current[hit], seen[hit] = q[t, hit], t
        value = q[t].astype(np.int32)
        smooth[hit, 0] = (7 * smooth[hit, 0] + value[hit] + 4) // 8
        smooth[hit, 1] = (31 * smooth[hit, 1] + value[hit] + 16) // 32
        last[t], stamp[t], ema[t] = current, seen, smooth
        sent[active[t]] = t  # Includes invalid active reads, replacing prior packet.
    return ema, last, stamp, sender_ref, sender_ref_valid, arrival


def collect(q, valid, obs, mask, active, peers):
    ema, last, stamp, ref, ref_valid, arrival = state_and_arrivals(obs, mask, active, peers)
    out = {"counts": np.zeros(2, np.int64), "sums": np.zeros((2, 87)),
           "cross": np.zeros((2, 87, 87)), "attrition": np.zeros((2, 5), np.int64),
           "edge_counts": np.zeros((2, N), np.int64), "edge_sums": np.zeros((2, N, 3), np.int64),
           "edge_cross": np.zeros((2, N, 3, 3), np.int64),
           "sender_counts": np.zeros((2, N), np.int64), "sender_sums": np.zeros((2, N), np.int64),
           "sender_squares": np.zeros((2, N), np.int64)}
    for b, (lo, hi) in enumerate(BLOCKS):
        v = mask[lo:hi]
        acquired = obs[lo:hi].astype(np.int64)
        out["sender_counts"][b] = v.sum(axis=0)
        out["sender_sums"][b] = np.where(v, acquired, 0).sum(axis=0)
        out["sender_squares"][b] = np.where(v, acquired * acquired, 0).sum(axis=0)
        rows = np.arange(lo + 11, hi - 3)
        for off in range(0, len(rows), 96):
            t = rows[off:off + 96]
            h = t[:, None] - np.arange(12)
            own = obs[h].transpose(0, 2, 1)
            history_valid = (127 * mask[h]).astype(np.int8).transpose(0, 2, 1)
            clock = np.zeros((len(t), 55), np.int8)
            clock[np.arange(len(t)), t % 288 // 6] = 127
            clock[np.arange(len(t)), 48 + t // 288 % 7] = 127
            age = np.where(stamp[t] < 0, 127, np.minimum(t[:, None] - stamp[t], 127))
            ownlast = np.stack((last[t], np.where(stamp[t] >= 0, 127, 0), age), axis=2)
            z = np.concatenate((own, history_valid, np.broadcast_to(clock[:, None],
                               (len(t), N, 55)), ema[t], ownlast), axis=2)
            s = arrival[t]
            safe = np.maximum(s, 0)
            packet_valid = (s >= 0) & mask[safe, peers[None]]
            reference_valid = (s >= 0) & ref_valid[safe, peers[None]]
            keep = valid[t + 3].copy()
            out["attrition"][b, :2] += [keep.size, int(keep.sum())]
            keep &= stamp[t] >= 0
            out["attrition"][b, 2] += int(keep.sum())
            keep &= packet_valid
            out["attrition"][b, 3] += int(keep.sum())
            keep &= reference_valid
            out["attrition"][b, 4] += int(keep.sum())
            level = obs[safe, peers[None]].astype(np.int64)
            delta = level - ref[safe, peers[None]].astype(np.int64)
            change = q[t + 3].astype(np.int64) - last[t].astype(np.int64)
            raw = np.stack((change, level, delta), axis=2)
            x = np.concatenate((z[keep].astype(float), raw[keep].astype(float)), axis=1) / 127
            out["counts"][b] += len(x)
            out["sums"][b] += x.sum(axis=0)
            out["cross"][b] += x.T @ x
            edge_raw = np.where(keep[:, :, None], raw, 0)
            out["edge_counts"][b] += keep.sum(axis=0)
            out["edge_sums"][b] += edge_raw.sum(axis=0)
            out["edge_cross"][b] += np.einsum("tnj,tnk->njk", edge_raw, edge_raw)
    return out


def partial(n, sums, cross):
    if n == 0:
        return {"count": 0, "partial_rho_level": None, "partial_rho_innovation": None,
                "partial_covariance": None, "gate": False}
    assert n > 0
    mean = sums / n
    cov = cross / n - np.outer(mean, mean)
    cov = (cov + cov.T) / 2
    vals, vectors = np.linalg.eigh(cov[:84, :84])
    assert vals.min() >= -1e-10 * max(1., float(np.max(np.diag(cov))))
    use = vals > max(0., float(vals.max())) * 1e-10
    basis = vectors[:, use]
    inv = (basis / vals[use]) @ basis.T
    residue = cov[84:, 84:] - cov[84:, :84] @ inv @ cov[:84, 84:]
    residue = (residue + residue.T) / 2
    assert np.min(np.diag(residue)) >= -1e-10
    variance = np.maximum(np.diag(residue), 0)
    bounds = np.sqrt(variance[:, None] * variance[None, :])
    assert np.all(np.abs(residue) <= bounds * (1 + 1e-8) + 1e-12)
    active = variance > 1e-12
    normalized = residue[np.ix_(active, active)] / bounds[np.ix_(active, active)]
    if normalized.size:
        assert np.max(np.abs(normalized)) <= 1 + 1e-8
        assert np.linalg.eigvalsh(normalized).min() >= -1e-8
    def corr(j):
        if residue[0, 0] <= 1e-12 or residue[j, j] <= 1e-12:
            return None
        value = float(residue[0, j] / np.sqrt(residue[0, 0] * residue[j, j]))
        assert abs(value) <= 1 + 1e-8
        return min(1., max(-1., value))
    level, innovation = corr(1), corr(2)
    gate = (n >= 10000 and level is not None and innovation is not None and
            abs(innovation) >= .10 and abs(innovation) >= abs(level) + .02)
    return {"count": int(n), "partial_rho_level": level,
            "partial_rho_innovation": innovation, "partial_covariance": residue.tolist(),
            "gate": bool(gate)}


def maxdiff(a, b):
    return float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def descriptive_checks(moments, primary, csv_path, ids, peers, case):
    """Recompute every displayed edge statistic and variance decomposition."""
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 * N
    largest = 0.
    for b in range(2):
        for r in range(N):
            row = rows[b * N + r]
            n = int(moments["edge_counts"][b, r])
            assert row["case"] == case and int(row["block"]) == b
            assert int(row["receiver_column"]) == r and row["receiver_id"] == ids[r]
            assert int(row["sender_column"]) == peers[r] and row["sender_id"] == ids[peers[r]]
            assert int(row["count"]) == n
            mean = moments["edge_sums"][b, r] / max(n, 1)
            cov = moments["edge_cross"][b, r] / max(n, 1) - np.outer(mean, mean)
            expected = {}
            for j, name in enumerate(("change", "level", "innovation")):
                expected[name + "_mean_qcodes"] = None if not n else mean[j]
                expected[name + "_variance_qcodes2"] = None if not n else cov[j, j]
            for j, name in ((1, "level"), (2, "innovation")):
                expected["rho_change_" + name] = None if not n or min(cov[0, 0], cov[j, j]) <= 1e-12 else cov[0, j] / np.sqrt(cov[0, 0] * cov[j, j])
            for key, value in expected.items():
                if value is None:
                    assert row[key] == ""
                else:
                    largest = max(largest, abs(float(row[key]) - value))
        counts, sums, squares = (moments[k][b] for k in ("sender_counts", "sender_sums", "sender_squares"))
        total_n = int(counts.sum())
        if total_n:
            total_mean = float(sums.sum() / total_n)
            total_var = float(squares.sum() / total_n - total_mean ** 2)
            good = counts > 0
            within = float(np.sum(squares[good] - sums[good] ** 2 / counts[good]) / total_n)
            between = total_var - within
            offset = {"count": total_n, "mean_qcodes": total_mean,
                      "total_variance_qcodes2": total_var, "within_variance_qcodes2": within,
                      "between_variance_qcodes2": between,
                      "between_fraction": None if total_var <= 1e-12 else between / total_var}
        else:
            offset = {"count": 0, **{k: None for k in ("mean_qcodes", "total_variance_qcodes2",
                      "within_variance_qcodes2", "between_variance_qcodes2", "between_fraction")}}
        for key, value in offset.items():
            observed = primary["blocks"][b]["offset"][key]
            if value is None:
                assert observed is None
            else:
                largest = max(largest, abs(value - observed))
        assert primary["blocks"][b]["attrition"] == moments["attrition"][b].tolist()
    assert largest <= 1e-8
    return {"all_edge_rows_and_offset_statistics": True, "largest_display_difference": largest,
            "edge_rows": len(rows)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", choices=("full", "half_1729", "half_2718", "half_3141"), required=True)
    p.add_argument("--primary", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    caps.establish_resources()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    began = time.monotonic()
    gate = caps.resource_gate()
    head, dirty = repository_state(ROOT)
    own = {x: hashlib.sha256(committed_bytes(ROOT / x, ROOT, head)).hexdigest()
           for x in (CFG, "scripts/data/replay_metr_innovation.py", "src/autorole/data/pems_hdf.py",
                     "src/autorole/utils/provenance.py", "scripts/data/audit_sensorscope_metadata.py")}
    cfg = yaml.safe_load(committed_bytes(ROOT / CFG, ROOT, head))
    assert cfg["retention"]["proof_chunk_anchors"] == 96
    assert digest(PREP / "graph.json") == GRAPH_SHA
    graph = json.loads((PREP / "graph.json").read_text())
    q, valid = raw_fit(SOURCE, graph["station_ids"], args.output_dir / "exposure.json")
    assert digest(PREP / "data.npz") == cfg["parent"]["prepared_data_sha256"]
    with np.load(PREP / "data.npz", allow_pickle=False) as archive:
        raw_exact = np.array_equal(q, archive["fit_q"]) and np.array_equal(valid, archive["fit_valid"])
    assert raw_exact
    obs, mask, active = observations(q, valid, graph["station_ids"], args.case)
    result = collect(q, valid, obs, mask, active, np.asarray(graph["incoming_peer_column"]))
    primary = json.loads((args.primary / "result.json").read_text())
    assert primary["complete"] and primary["case"] == args.case
    for artifact in primary["output_artifacts"]:
        verify_file_evidence(artifact)
    for path, sha in primary["provenance"]["module_sha256"].items():
        import subprocess
        historical = subprocess.check_output(["git", "show", f"{primary['provenance']['commit']}:{path}"], cwd=ROOT)
        assert hashlib.sha256(historical).hexdigest() == sha
    diffs, flags = {}, {}
    with np.load(args.primary / "moments.npz", allow_pickle=False) as archive:
        assert set(archive.files) == set(result)
        for key, value in result.items():
            diffs[key] = maxdiff(value, archive[key])
            tolerance = 1e-7 if key == "sums" else 1e-6 if key == "cross" else 0
            flags[key] = diffs[key] <= tolerance
    blocks = [partial(result["counts"][i], result["sums"][i], result["cross"][i]) for i in range(2)]
    displayed = descriptive_checks(result, primary, args.primary / "edges.csv", graph["station_ids"],
                                   np.asarray(graph["incoming_peer_column"]), args.case)
    flags["all_displayed_statistics"] = displayed["all_edge_rows_and_offset_statistics"]
    for i, block in enumerate(blocks):
        other = primary["blocks"][i]
        flags[f"block{i}_count_gate"] = block["count"] == other["count"] and block["gate"] == other["gate"]
        for field, tolerance in (("partial_rho_level", 1e-8), ("partial_rho_innovation", 1e-8),
                                 ("partial_covariance", 1e-10)):
            a, b = block[field], other[field]
            same = a is None and b is None
            flags[f"block{i}_{field}"] = same or (a is not None and b is not None and maxdiff(a, b) <= tolerance)
    np.savez_compressed(args.output_dir / "moments.npz", **result)
    report = {"schema": "autorole.metr-innovation-replay.v1", "complete": all(flags.values()),
              "case": args.case, "raw_FIT_matches_prepared": raw_exact,
              "proofs": flags, "moment_max_absolute_differences": diffs, "blocks": blocks,
              "displayed_statistics_proof": displayed,
              "scope": "Independent raw FIT values, state, features, eligibility, all global and edge moments; shared HDF metadata library, same source, not independent source confirmation",
              "provenance": {"commit": head, "git_status": dirty.splitlines(), "module_sha256": own},
              "input_bindings": [file_evidence(args.primary / "result.json", purpose="primary_structure"),
                                 file_evidence(PREP / "data.npz", purpose="FIT_only_decode_identity"),
                                 file_evidence(SOURCE, purpose="author_source_opaque_identity")],
              "output_artifacts": [file_evidence(args.output_dir / "moments.npz", purpose="independent_moments"),
                                   file_evidence(args.output_dir / "exposure.json", purpose="FIT_access")],
              "resources": gate, "elapsed_seconds": time.monotonic() - began}
    write_exclusive_json(args.output_dir / "result.json", report)
    print(json.dumps({"complete": report["complete"], "case": args.case, "proofs": flags}))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
