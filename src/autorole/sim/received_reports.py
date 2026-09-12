"""Ideal synchronous report visibility using the existing causal mesh graph.

This is an information-availability control, not packet delivery simulation.
All allowed same-tick reports arrive before correction; there is no delay/loss.
Use CausalMeshSimulator.route_payload for actual modeled transport accounting.
Global bypasses disconnected components deliberately as a centralized oracle.
Bootstrap and fitted prior/model distribution are supplied separately, not free
local observations justified by this module. No payload is read here.
"""
from __future__ import annotations

from collections.abc import Iterable
import numpy as np

from autorole.sim.causal_mesh import CausalMeshSimulator


def visible_report_keys(mesh: CausalMeshSimulator, report_keys: Iterable[tuple[int, int]],
                        *, observer: int, step: int, horizon: int | str) -> tuple[tuple[int, int], ...]:
    """Deduplicate (sample step, origin) identities at the current decision cut.

    A single canonical sample per key must be maintained by the caller; this
    function does not reconcile conflicting payloads or perform delayed updates.
    Stale/future samples are rejected rather than assimilated at the wrong time.
    """
    if type(step) is not int or step < 1:
        raise ValueError('step must be a positive integer after bootstrap')
    # Validate observer even for the graph-bypassing global oracle.
    mesh.nodes_within_hops(observer, 0)
    allowed = (set(range(mesh.node_count)) if horizon == 'global'
               else set(mesh.nodes_within_hops(observer, horizon)))
    visible = set()
    for key in report_keys:
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError('report key must be (sample step, origin)')
        sample_step, origin = key
        if type(sample_step) is not int or sample_step != step:
            raise ValueError('only current-step reports may be assimilated')
        if type(origin) is not int or not 0 <= origin < mesh.node_count:
            raise ValueError('report origin is out of bounds')
        if origin in allowed:
            visible.add(key)
    return tuple(sorted(visible))


def report_receive_mask(mesh: CausalMeshSimulator, actions: np.ndarray,
                        *, observer: int, horizon: int | str) -> np.ndarray:
    """Return [steps, scheduled reporters] visibility; never expand sensing.

    Row zero is sample step one (sample zero is the separate bootstrap).
    Each scheduled origin must be unique within a row. Network duplicate paths
    may feed visible_report_keys, but are not additional sensing actions.
    """
    selected = np.asarray(actions)
    if selected.ndim != 2 or not np.issubdtype(selected.dtype, np.integer):
        raise ValueError('actions must be an integer matrix')
    if np.any(selected < 0) or np.any(selected >= mesh.node_count):
        raise ValueError('action origin is out of bounds')
    allowed = {origin for _, origin in visible_report_keys(
        mesh, [(1, i) for i in range(mesh.node_count)], observer=observer, step=1, horizon=horizon)}
    if any(len(set(row.tolist())) != len(row) for row in selected):
        raise ValueError('scheduled report origins must be unique')
    return np.isin(selected, list(allowed))


def count_matched_receive_mask(mesh: CausalMeshSimulator, actions: np.ndarray,
                              *, observer: int, horizon: int | str, seed: int) -> np.ndarray:
    """Outcome-free remote-origin control with identical per-step receipt counts.

    Preserve the observer's own scheduled report. Sample remaining identities
    uniformly without replacement from other scheduled reporters. This bypasses
    graph reachability and is NOT a radio-matched or deployable delivery policy.
    Seed by observer and time; action column order and future rows have no effect.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    reference = report_receive_mask(mesh, actions, observer=observer, horizon=horizon)
    selected = np.asarray(actions)
    control = np.zeros_like(reference)
    for step, row in enumerate(selected):
        own = row == observer
        control[step, own] = True
        remaining = int(reference[step].sum()) - int(own.sum())
        candidates = np.sort(row[~own])
        rng = np.random.default_rng(np.random.SeedSequence([seed, observer, step + 1]))
        origins = rng.permutation(candidates)[:remaining]
        control[step] |= np.isin(row, origins)
    return control
