"""Window-close CASAS transport replay. The wire clock supplies the window ID."""

from collections import ChainMap
import hashlib
import io
import json
import os
from pathlib import Path
import resource
from struct import Struct
import sys
import time


WORK = Path(__file__).resolve().parent
ROOT = Path("/home/dodo/projects/AutoRole")
PRIOR = WORK.parent / "baseline-entrypoint"
FIT_KEY = "outputs/p1r_activity/casas_activity_fit_prepare_v1/fit/fit.npz"
PINS = {
    PRIOR / "baseline.py": "c5734997c0478dd2fc0170c46cf70d4e2a9df4cf49ebfc1f5086cff6e01fb24f",
    PRIOR / "baseline.json": "5202175f2ec0c20e921499f7325f47dd6bf0e4b2c1c248032a47ee8e774530ec",
}
NODES, START, STOP, HEARTBEAT = 31, 60480, 120960, 60
BOOT, KEEPALIVE, DATA, CLEAR = 1, 2, 3, 4
KINDS = {BOOT: "first_snapshot", KEEPALIVE: "heartbeat_snapshot",
         DATA: "trigger_data", CLEAR: "trigger_clear"}
PUSH_PACKET = Struct("<BBHH")
POLL_QUERY = Struct("<B")
POLL_REPORT = Struct("<BHH")
TICK_BYTES = Struct("<I")
ZERO = (0, 0)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verified(path, identity):
    payload = path.read_bytes()
    check(len(payload) == identity["bytes"] and hashlib.sha256(payload).hexdigest() == identity["sha256"],
          f"input identity mismatch: {path}")
    return payload


class ObservationView:
    def __init__(self, archive):
        self.archive = archive

    def __getitem__(self, key):
        if key not in ("on_counts", "off_counts", "dates", "PIR_ids"):
            raise PermissionError(f"private field outside scorer: {key}")
        return self.archive[key]


class Node:
    """Sender state consists of its ID and optional last emitted counts."""

    def __init__(self, node, changed):
        self.node = node
        self.changed = changed
        self.published = ZERO

    def close(self, tick, counts):
        if tick == 0:
            kind = BOOT
        elif tick % HEARTBEAT == self.node:
            kind = KEEPALIVE
        elif counts != (self.published if self.changed else ZERO):
            kind = DATA if counts != ZERO else CLEAR
        else:
            return None
        if self.changed:
            self.published = counts
        return PUSH_PACKET.pack(kind, self.node, *counts)


class Receiver:
    def __init__(self, node, changed):
        self.node = node
        self.changed = changed
        self.snapshot = None
        self.last_seen = None

    def close(self, tick, packet):
        if packet is not None:
            kind, node, on, off = PUSH_PACKET.unpack(packet)
            check(node == self.node and kind in KINDS, "unexpected packet")
            self.last_seen = tick
            self.snapshot = (on, off)
            return self.snapshot
        if self.last_seen is None or tick - self.last_seen >= HEARTBEAT:
            return None
        return self.snapshot if self.changed else ZERO


def push(on, off, changed, np):
    observed = np.zeros(on.shape, dtype=np.uint32)
    kinds = np.zeros(on.shape, dtype=np.uint8)
    lengths = np.zeros(on.shape, dtype=np.uint8)
    fresh_nonzero = np.zeros(on.shape, dtype=bool)
    # Each node's local log is visited in timestamp order. Only the receiver aggregates across nodes.
    digests = []
    for node in range(on.shape[1]):
        sender, receiver = Node(node, changed), Receiver(node, changed)
        observed_col = observed[:, node]
        kinds_col, lengths_col = kinds[:, node], lengths[:, node]
        fresh_col = fresh_nonzero[:, node]
        digest = hashlib.sha256()
        for tick, counts in enumerate(zip(on[:, node].tolist(), off[:, node].tolist(), strict=True)):
            packet = sender.close(tick, counts)
            current = receiver.close(tick, packet)
            check(current == counts, "ideal-delivery decode does not recover the source snapshot")
            observed_col[tick] = sum(current)
            if packet is not None:
                kinds_col[tick] = packet[0]
                lengths_col[tick] = len(packet)
                fresh_col[tick] = current != ZERO
                digest.update(TICK_BYTES.pack(tick))
                digest.update(packet)
        digests.append(digest.hexdigest())
    return observed, kinds, lengths, fresh_nonzero, digests


def poll(on, off, policies, prior, reference, np):
    class Wire:
        def __init__(self):
            self.source = policies.PaidReplay(on, off)
            self.bytes = 0

        def query(self, tick, nodes):
            queries = tuple(POLL_QUERY.pack(node) for node in nodes)
            queried = tuple(POLL_QUERY.unpack(packet)[0] for packet in queries)
            frames = tuple(POLL_REPORT.pack(report.node, report.on, report.off)
                           for report in self.source.query(tick, queried))
            self.bytes += sum(map(len, queries)) + sum(map(len, frames))
            return tuple(policies.Report(*POLL_REPORT.unpack(packet)) for packet in frames)

    calibration = Wire()
    calibrated = prior.MeteredSource(calibration, 0, START)
    ranking, _, _ = policies.calibrate(calibrated, START)
    check(calibrated.ledger() == reference["summary"]["common_calibration_budget"]
          and calibration.bytes == calibrated.ledger()["logical_bytes"], "calibration ledger")
    wire = Wire()
    meter = prior.MeteredSource(wire, START, STOP)
    selected, acquired = policies.run_policy(meter, policies.FixedPair(ranking), START, STOP)
    ledger = meter.ledger()
    check(ledger == reference["summary"]["per_policy_budget"] and wire.bytes == ledger["logical_bytes"],
          "poll ledger differs from prior run")
    observed = np.zeros((STOP - START, NODES), dtype=np.uint32)
    np.put_along_axis(observed, selected, acquired, axis=1)
    return ranking[:2], observed, ledger


def run_transport(view, policies, prior, reference, np):
    on, off = view["on_counts"], view["off_counts"]
    check(on.shape == off.shape == (STOP, NODES)
          and all(a.dtype == np.int32 and a.min() >= 0 and a.max() <= 65535 for a in (on, off)), "FIT counts")
    check(view["PIR_ids"].tolist() == [f"M{i:03}" for i in range(1, NODES + 1)], "PIR identities")
    dates = view["dates"].tolist()
    clock = reference["clock"]
    check(clock["bin_seconds"] == 10 and clock["calibration_ticks"] == [0, START]
          and clock["assessment_ticks"] == [START, STOP] and clock["tick_origin"] == dates[0]
          and clock["assessment_dates"] == dates[7:], "FIT clock")
    pair, polled, ledger = poll(on, off, policies, prior, reference, np)
    traces = {name: push(on[START:], off[START:], changed, np)
              for name, changed in (("nonzero_push", False), ("change_push", True))}
    return pair, polled, ledger, on[START:] + off[START:], traces


def score(archive, transport, policies, reference, np):
    pair, polled, ledger, raw, traces = transport
    mask, targets = archive["scored_mask"], archive["target_ids"]
    check(mask.dtype == np.bool_ and mask.shape == targets.shape == (STOP,)
          and np.array_equal(mask, targets >= 0), "invalid scoring mask")
    onset = mask[START:]
    active = (raw > 0).sum(axis=1)
    events = raw.sum(axis=1)
    empty = active == 0
    populations = {"all_windows": np.ones(len(raw), dtype=bool), "scored_onset_windows": onset,
                   "k2_overflow_onset_windows": onset & (active > 2)}

    def cover(observed):
        return {name: policies.coverage(active, events, (observed > 0).sum(axis=1), observed.sum(axis=1), use)
                for name, use in populations.items()}

    def push_row(observed, kinds, lengths, fresh):
        by_kind = {}
        for code, kind in KINDS.items():
            choose = kinds == code
            by_kind[kind] = {"packets": int(choose.sum()), "logical_bytes": int(lengths[choose].sum()),
                             "global_empty_window_bytes": int(lengths[empty][choose[empty]].sum())}
        windows_bytes = lengths.sum(axis=1)
        windows_packets = (kinds != 0).sum(axis=1)
        return {
            "by_kind": by_kind, "query_packets": 0, "logical_bytes": int(windows_bytes.sum()),
            "packets": int(windows_packets.sum()), "max_packets_per_window": int(windows_packets.max()),
            "max_logical_bytes_per_window": int(windows_bytes.max()),
            "max_packets_per_window_after_boot": int(windows_packets[1:].max()),
            "global_empty_window_bytes": int(windows_bytes[empty].sum()),
            "global_empty_windows_with_packets": int((windows_packets[empty] != 0).sum()),
            "fresh_onset_active_nodes": int(fresh[onset].sum()), "coverage": cover(observed),
        }

    results = {"fixed_poll": {"coverage": cover(polled), "ledger": ledger,
               "global_empty_window_bytes": int(empty.sum()) * (2 * POLL_QUERY.size + 2 * POLL_REPORT.size),
               "global_empty_windows_with_packets": int(empty.sum())}}
    for name, (observed, kinds, lengths, fresh, digests) in traces.items():
        subset = np.zeros_like(observed)
        subset[:, pair] = observed[:, pair]
        check(np.array_equal(subset, polled), "fixed-pair push did not preserve polled counts")
        results[name] = {
            "fixed_pair": push_row(subset, kinds[:, pair], lengths[:, pair], fresh[:, pair]),
            "all_31": push_row(observed, kinds, lengths, fresh),
            "all_31_per_node_timestamped_wire_sha256": digests,
        }
    if reference is not None:
        for name, expected in reference["summary"]["policies"]["fixed_pair"].items():
            if name in populations:
                row = results["fixed_poll"]["coverage"][name]
                check(all(row[k] == v for k, v in expected.items()) and
                      all(row[k] == v for k, v in reference["summary"]["denominators"][name].items()),
                      f"poll coverage differs from reference: {name}")
    return results, int(empty.sum())


def main():
    started = time.monotonic()
    affinity = sorted(os.sched_getaffinity(0))
    check(len(affinity) == len(os.listdir("/proc/self/task")) == 1, "one CPU/thread required")
    for path, digest in PINS.items():
        check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"baseline identity: {path}")
    sys.path.insert(0, str(PRIOR))
    import baseline as prior
    prior.disable_network()
    if sys.argv[1:] == ["--test"]:
        import unittest
        sys.path.insert(0, str(WORK))
        unittest.main(module="test_transport", argv=["test_transport", "-v"])
    check(not sys.argv[1:], "usage: bash replay.sh [--test]")
    reference = json.loads((PRIOR / "baseline.json").read_bytes())
    fit = verified(ROOT / FIT_KEY, reference["identities"][FIT_KEY])
    dependency_suffixes = ("stage-02/replay_policies.py", "stage-03/budget_audit.json", "replay_workload.py")
    for path, identity in reference["identities"].items():
        if path != FIT_KEY and (path.endswith(dependency_suffixes) or "casas_activity_fit_prepare_v1/" in path):
            verified(ROOT / path, identity)
    sys.path.insert(0, str(WORK.parents[1] / "stage-02"))
    import replay_policies as policies
    import numpy as np

    with np.load(io.BytesIO(fit), allow_pickle=False) as archive:
        view = ObservationView(archive)
        negatives = {field: prior.rejects(PermissionError, "private field outside scorer", lambda: view[field])
                     for field in ("target_ids", "scored_mask")}
        transport = run_transport(view, policies, prior, reference, np)
        results, empty = score(archive, transport, policies, reference, np)
        # Change only the annotation members, then repeat the whole transport.
        shifted_labels = {}
        for field in ("target_ids", "scored_mask"):
            shifted = archive[field].copy()
            shifted[START:] = np.roll(shifted[START:], 1)
            shifted_labels[field] = shifted
        placebo = ChainMap(shifted_labels, archive)
        repeated = run_transport(ObservationView(placebo), policies, prior, reference, np)
        check(transport[0] == repeated[0] and transport[2] == repeated[2]
              and np.array_equal(transport[1], repeated[1]), "shifted annotations changed polling")
        for name, original in transport[4].items():
            rerun = repeated[4][name]
            check(all(np.array_equal(a, b) for a, b in zip(original[:4], rerun[:4], strict=True))
                  and original[4] == rerun[4], "shifted annotations changed push")
        shifted_results, _ = score(placebo, repeated, policies, None, np)
        real_hits = results["fixed_poll"]["coverage"]["scored_onset_windows"]["hit_windows"]
        shifted_hits = shifted_results["fixed_poll"]["coverage"]["scored_onset_windows"]["hit_windows"]
        check(real_hits != shifted_hits, "label placebo did not change the scorer")
        negatives["one_tick_label_shift"] = {"fixed_poll_hits_original": real_hits,
                                              "fixed_poll_hits_shifted": shifted_hits, "wire_invariant": True}
    check(len(os.listdir("/proc/self/task")) == 1, "worker spawned threads")
    print(json.dumps({
        "fit": reference["identities"][FIT_KEY], "baseline_pins": {p.name: d for p, d in PINS.items()},
        "clock": reference["clock"], "heartbeat_windows": HEARTBEAT,
        "fixed_pair": [f"M{node + 1:03}" for node in transport[0]], "global_empty_windows": empty,
        "common_poll_calibration_budget": reference["summary"]["common_calibration_budget"],
        "results": results, "negative_controls": negatives, "network_socket_probe": "EPERM",
        "run": {"python": sys.executable, "numpy": np.__version__, "cpu": affinity, "threads": 1,
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "elapsed_seconds": time.monotonic() - started,
                "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
