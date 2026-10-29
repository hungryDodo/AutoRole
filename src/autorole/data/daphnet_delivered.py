"""Pure Daphnet delivered-task parsing, indexing, features, and binary scoring."""
from __future__ import annotations

import io

import numpy as np

from .daphnet import MEMBER_PREFIX, SUBJECT_RUNS, _read_recording


def _integer(value, low, high):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not low <= value <= high:
        raise ValueError('integer field out of bounds')
    return int(value)


def member(subject, run):
    """Return the sole permitted canonical member name, before any archive open."""
    subject = _integer(subject, 1, 6)
    run = _integer(run, 1, 3)
    if run not in SUBJECT_RUNS[subject]:
        raise ValueError('Daphnet subject/run is not in the opened whitelist')
    return f'{MEMBER_PREFIX}/S{subject:02d}R{run:02d}.txt'


def parse_member(raw):
    """Parse a raw Daphnet member without dropping original clock or label columns."""
    if not isinstance(raw, bytes):
        raise ValueError('Daphnet member must be raw bytes')
    try:
        rows = _read_recording(io.BytesIO(raw))
    except (OSError, UnicodeError, ValueError) as error:
        raise ValueError('invalid Daphnet recording') from error
    if rows.dtype != np.int64 or rows.ndim != 2 or rows.shape[1] != 11:
        raise ValueError('Daphnet raw rows must be int64 [R,11]')
    return _rows(rows)


def _rows(rows):
    value = np.asarray(rows)
    if value.ndim != 2 or value.shape[1] != 11 or value.dtype != np.int64:
        raise ValueError('Daphnet rows must be int64 [R,11]')
    if len(value) and (not np.all(np.isin(value[:, 10], (0, 1, 2))) or
                       (len(value) > 1 and (not np.all(value[1:,0] > value[:-1,0]) or not np.all(np.isin(np.diff(value[:, 0]), (15, 16)))))):
        raise ValueError('invalid Daphnet raw clock or labels')
    return value


def window_index(rows, subject, run):
    """Index paid 256-sample contexts within label-zero-delimited recordings."""
    rows = _rows(rows); subject = _integer(subject, 1, 6); run = _integer(run, 1, 3)
    member(subject, run)
    windows, episodes, local = [], [], 0
    labels = rows[:, 10]
    index = 0
    while index < len(rows):
        if labels[index] == 0:
            index += 1; continue
        left = index
        while index < len(rows) and labels[index] != 0:
            index += 1
        right, length = index, index - left
        count = max(0, (length - 224) // 32)
        segment = 10000 * subject + 100 * run + local
        for window in range(count):
            start = left + 32 * window
            stop = start + 256
            windows.append(dict(subject=subject, recording_id=100 * subject + run,
                                segment_id=segment, window=window, start=start, stop=stop,
                                endpoint=stop - 1, source_clock=int(rows[stop - 1, 0]),
                                train_selected=bool(window % 8 == 0)))
        episodes.append(dict(segment_id=segment, start=left, stop=right, samples=length,
                             windows=count, warmup_samples=min(224, length),
                             tail_samples=length-min(224, length)-32*count))
        local += 1
    return dict(windows=windows, episodes=episodes)


def _costs(power=None):
    common = dict(first_difference_subtractions=3*256, mean_additions=3*255,
                  mean_divisions=3, mean_restore_additions=3, centering_subtractions=3*256,
                  square_multiplications=3*256, variance_additions=3*255,
                  variance_divisions=3, square_roots=3, min_comparisons=3*255,
                  max_comparisons=3*255)
    common['reference_total'] = sum(common.values())
    extra = dict(hann_taper_multiplications=0, rfft_256_transforms=0,
                 rfft_API_invocations=0, power_multiplications=0, power_additions=0,
                 total_power_additions=0, band_sum_additions=0, normalization_divisions=0)
    buffers = dict(raw_float64_bytes=256*3*8, centered_float64_bytes=256*3*8,
                   is_peak_ram=False)
    if power is not None:
        positive = int(np.count_nonzero(power.sum(axis=0) > 0))
        extra.update(hann_taper_multiplications=3*256, rfft_256_transforms=3,
                     rfft_API_invocations=1, power_multiplications=3*128*2,
                     power_additions=3*128, total_power_additions=3*127,
                     band_sum_additions=3*(7+7+15+95), normalization_divisions=4*positive)
        buffers.update(hann_float64_bytes=256*8, complex_fft_output_bytes=129*3*16)
    return dict(common=common, extra=extra, buffers=buffers,
                reference_counts_not_physical_cycles_or_peakRAM=True)


def features(values, *, profile='full'):
    """Return frozen cheap/full axis-major Daphnet window features."""
    x = np.asarray(values)
    if profile not in ('cheap', 'full'):
        raise ValueError('profile must be cheap or full')
    if x.shape != (256, 3) or x.dtype != np.float64 or not np.isfinite(x).all():
        raise ValueError('features require finite float64 [256,3]')
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            delta = x - x[0]
            mean_delta = delta.mean(axis=0)
            centered = delta - mean_delta
            stats = np.column_stack((x[0]+mean_delta, np.sqrt((centered*centered).mean(axis=0)),
                                     x.min(axis=0), x.max(axis=0)))
    except FloatingPointError as error:
        raise ValueError('nonfinite common feature computation') from error
    if not np.isfinite(centered).all() or not np.isfinite(stats).all():
        raise ValueError('nonfinite common feature computation')
    cheap = stats.ravel().astype(np.float64, copy=False)
    if profile == 'cheap':
        return dict(cheap=cheap, full=None, costs=_costs(),
                    aux=dict(centered=centered, powers=None, hann=None))
    hann = .5-.5*np.cos(2*np.pi*np.arange(256, dtype=np.float64)/255)
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            spectrum = np.fft.rfft(centered*hann[:, None], n=256, axis=0)
            power = spectrum[1:129].real**2+spectrum[1:129].imag**2
    except FloatingPointError as error:
        raise ValueError('nonfinite spectral computation') from error
    if not np.isfinite(power).all():
        raise ValueError('nonfinite spectral computation')
    total = power.sum(axis=0)
    bands = np.empty((3, 4), dtype=np.float64)
    for column, (start, stop) in enumerate(((1, 8), (9, 16), (17, 32), (33, 128))):
        bands[:, column] = power[start-1:stop].sum(axis=0)
    if not np.isfinite(total).all() or not np.isfinite(bands).all():
        raise ValueError('nonfinite spectral bands')
    positive = total > 0
    bands[positive] /= total[positive, None]
    bands[~positive] = 0.
    full = np.concatenate((stats, bands), axis=1).ravel().astype(np.float64, copy=False)
    if not np.isfinite(full).all():
        raise ValueError('nonfinite spectral computation')
    return dict(cheap=cheap, full=full, costs=_costs(power),
                aux=dict(centered=centered, powers=power, hann=hann))


def _macro_f1(confusion):
    scores = []
    for label in range(2):
        tp = confusion[label, label]
        denominator = 2*tp+confusion[1-label, label]+confusion[label, 1-label]
        scores.append(0. if denominator == 0 else float(2*tp/denominator))
    return float(np.mean(scores))


def binary_score(y, p, node_ids):
    """Score mixed binary labels with equal-node normalized confusion weighting."""
    y = np.asarray(y); p = np.asarray(p); nodes = np.asarray(node_ids)
    if (y.ndim != 1 or p.ndim != 1 or nodes.ndim != 1 or len(y) == 0 or
            len(y) != len(p) or len(y) != len(nodes)):
        raise ValueError('one-dimensional equal-length score inputs required')
    if y.dtype.kind not in 'iu' or nodes.dtype.kind not in 'iu' or y.dtype.kind == 'b' or nodes.dtype.kind == 'b':
        raise ValueError('labels and node IDs must be integers')
    if p.dtype.kind != 'f' or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('probabilities must be finite floats in [0,1]')
    if not np.all(np.isin(y, (0, 1))) or not np.all(np.isin(nodes, (0, 1, 2))):
        raise ValueError('binary labels and node IDs 0,1,2 required')
    counts = [int(np.count_nonzero(nodes == node)) for node in range(3)]
    if not all(counts) or len(set(counts)) != 1:
        raise ValueError('all three nodes require equal row counts')
    per_node, normalized = {}, []
    for node in range(3):
        selected = nodes == node; labels, probabilities = y[selected], p[selected]
        prediction = (probabilities >= .5).astype(np.int8)
        counts_matrix = np.zeros((2, 2), dtype=np.float64)
        np.add.at(counts_matrix, (labels, prediction), 1.)
        confusion = counts_matrix / len(labels)
        nll = float(-np.mean(np.log(np.maximum(np.where(labels == 1, probabilities, 1-probabilities), 1e-12))))
        per_node[str(node)] = dict(NLL_nats=nll, macroF1=_macro_f1(confusion),
                                   confusion=confusion.tolist(), rows=int(selected.sum()))
        normalized.append(confusion)
    equal = np.mean(normalized, axis=0)
    return dict(NLL_nats=float(np.mean([row['NLL_nats'] for row in per_node.values()])),
                macroF1=_macro_f1(equal), confusion_equal_node=equal.tolist(), per_node=per_node)
