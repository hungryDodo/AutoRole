from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/data"))
import replay_casas_local_aux as aux


def _raw(node, tick, on, off):
    escape = on > 31 or off > 31
    word = node | (tick << 5) | (int(escape) << 37) | (on << 38) | (off << (54 if escape else 43))
    return word.to_bytes(9 if escape else 6, "little")


def test_local_audit_uses_all_nodes_for_each_scored_onset(monkeypatch):
    on = np.zeros((2, 31), np.uint16); off = on.copy(); scored = np.array([True, False]); y = np.array([0, 0])
    mask = np.zeros_like(on, bool); mask[:, :2] = True
    luts = [np.zeros(size, np.int8) for size in (32, 32, 31, 31, 1024, 1024, *([2] * 31))]
    monkeypatch.setattr(aux, "runtime", lambda arm: (np.zeros((37, 11), np.int8), np.zeros(11, np.int32), luts, Path("runtime.npz")))
    monkeypatch.setattr(aux, "model", lambda arm: {"theta": np.zeros((38, 11)), "mean": np.zeros(37), "std": np.ones(37)})
    result, coords, _, _ = aux.local_audit(on, off, y, scored, mask, "CUR")
    assert len(coords) == 31 and result["loss_le_0_01"]


def test_raw_twin_accepts_wrapped_per_tick_coordinate_order():
    on = np.zeros((2, 31), np.uint16); off = on.copy(); mask = np.zeros_like(on, bool)
    mask[0, [30, 0]] = True; mask[1, [1, 2]] = True; on[0, 30] = 1; on[0, 0] = 3; off[1, 2] = 2
    coords = np.array([[0, 30], [0, 0], [1, 2]], np.int64); blobs = [_raw(30, 86400, 1, 0), _raw(0, 86400, 3, 0), _raw(2, 86401, 0, 2)]
    offsets = np.array([0, 6, 12, 18], np.uint32); wire = np.frombuffer(b"".join(blobs), np.uint8)
    known = mask.copy(); ron = np.zeros_like(on); rof = np.zeros_like(off); ron[0, 30] = 1; ron[0, 0] = 3; rof[1, 2] = 2
    cache = np.full(on.shape, 255, np.uint8); age = np.full(on.shape, 30, np.uint8); code = np.full(on.shape, 255, np.uint8)
    state = np.full(31, 255, np.uint8); clocks = np.full(31, 30, np.uint8)
    for tick in range(2):
        clocks = np.minimum(clocks + 1, 30)
        for node in np.flatnonzero(mask[tick]): state[node] = 0; clocks[node] = 0; code[tick, node] = 0
        cache[tick], age[tick] = state, clocks
    raw = {"wire": wire, "offsets": offsets, "coords": coords, "observed_on": ron, "observed_off": rof,
           "current_known": known, "tx_bytes_per_tick": np.array([12, 6], np.uint32)}
    context = {"codes": code, "context_cache": cache, "context_source_age": age, "current_known": known,
               "observed_on": ron, "observed_off": rof}
    result, diagnostic = aux.raw_twin(on, off, mask, raw, context, "NULL")
    assert result["TX_bytes"] == 18 and diagnostic["reports"] == 3
