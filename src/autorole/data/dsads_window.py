"""Source-free DSADS member selection, parsing, and fixed window features."""
import csv
import io
import re

import numpy as np


_MEMBER = re.compile(r"(?:data/)?a(0[1-9]|1[0-9])/p([1-8])/s(0[1-9]|[1-5][0-9]|60)\.txt\Z")
_SUBJECTS = range(1, 6)
_ACTIVITIES = range(1, 20)
_SLICES = (1, 11, 21, 31, 41, 51)
_COLUMNS = tuple(range(9)) + tuple(range(27, 36)) + tuple(range(36, 45))


def _member(name):
    if not isinstance(name, str) or not name or name.startswith(("/", "\\")) or "\\" in name:
        raise ValueError("member path must be a relative slash-separated DSADS path")
    if any(part in ("", ".", "..") for part in name.split("/")):
        raise ValueError("member path traversal is not allowed")
    match = _MEMBER.fullmatch(name)
    if match is None:
        raise ValueError("invalid DSADS member path")
    activity, subject, slice_ = map(int, match.groups())
    return (activity, subject, slice_), f"data/a{activity:02d}/p{subject}/s{slice_:02d}.txt"


def select_members(names):
    """Return the fixed 570-member design cohort without opening any member."""
    seen = {}
    for name in names:
        key, canonical = _member(name)
        if key in seen:
            raise ValueError("duplicate canonical DSADS member")
        seen[key] = name
    selected = []
    for subject in _SUBJECTS:
        for activity in _ACTIVITIES:
            for slice_ in _SLICES:
                key = (activity, subject, slice_)
                if key not in seen:
                    raise ValueError("missing required DSADS member")
                selected.append(dict(path=seen[key], activity=activity,
                                     subject=subject, slice=slice_))
    return selected


def parse_member(raw):
    """Decode only the three selected nine-axis blocks from one member's bytes."""
    if not isinstance(raw, bytes):
        raise ValueError("member must be raw bytes")
    try:
        rows = list(csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True))
    except (UnicodeDecodeError, csv.Error) as error:
        raise ValueError("invalid UTF-8 CSV member") from error
    if len(rows) != 125 or any(len(row) != 45 for row in rows):
        raise ValueError("DSADS member requires exactly 125 rows and 45 fields")
    try:
        values = np.asarray([[row[index] for index in _COLUMNS] for row in rows], dtype=np.float64)
    except ValueError as error:
        raise ValueError("selected DSADS fields must be numeric") from error
    if not np.isfinite(values).all():
        raise ValueError("selected DSADS fields must be finite")
    return np.stack((values[:, :9], values[:, 9:18], values[:, 18:]), axis=1)


def _costs(power=None):
    common = dict(first_difference_subtractions=9 * 125, mean_additions=9 * 124,
                  mean_divisions=9, mean_restore_additions=9, centering_subtractions=9 * 125,
                  square_multiplications=9 * 125, variance_additions=9 * 124,
                  variance_divisions=9, square_roots=9, min_comparisons=9 * 124,
                  max_comparisons=9 * 124)
    common["reference_total"] = sum(common.values())
    extra = dict(hann_taper_multiplications=0, rfft_128_transforms=0,
                 rfft_API_invocations=0, zero_pad_values=0, power_multiplications=0,
                 power_additions=0, total_power_additions=0, band_sum_additions=0,
                 normalization_divisions=0)
    buffers = dict(raw_float64_bytes=125 * 9 * 8, centered_float64_bytes=125 * 9 * 8,
                   is_peak_ram=False)
    if power is not None:
        positive = np.count_nonzero(power.sum(axis=0) > 0)
        extra.update(hann_taper_multiplications=9 * 125, rfft_128_transforms=9,
                     rfft_API_invocations=1, zero_pad_values=9 * 3,
                     power_multiplications=9 * 64 * 2, power_additions=9 * 64,
                     total_power_additions=9 * 63, band_sum_additions=9 * 60,
                     normalization_divisions=int(4 * positive))
        buffers.update(hann_float64_bytes=125 * 8, complex_fft_output_bytes=65 * 9 * 16)
    return dict(common=common, extra=extra, buffers=buffers,
                common_reference_total_scope="heterogeneous operation-count sum; not cycles or MAC equivalent")


def features(values, *, profile="full"):
    """Return fixed cheap/full features plus replay auxiliaries and accounting."""
    x = np.asarray(values)
    if profile not in ("full", "cheap"):
        raise ValueError("profile must be 'full' or 'cheap'")
    if x.shape != (125, 9) or x.dtype != np.float64 or not np.isfinite(x).all():
        raise ValueError("features require finite float64 values with shape (125, 9)")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            d = x - x[0]
            mu = d.mean(axis=0)
            centered = d - mu
            stats = np.column_stack((x[0] + mu, np.sqrt((centered * centered).mean(axis=0)),
                                     x.min(axis=0), x.max(axis=0)))
    except FloatingPointError as error:
        raise ValueError("nonfinite feature computation") from error
    if not np.isfinite(centered).all() or not np.isfinite(stats).all():
        raise ValueError("nonfinite feature computation")
    cheap = stats.ravel().astype(np.float64, copy=False)
    if profile == "cheap":
        return dict(cheap=cheap, full=None, costs=_costs(),
                    aux=dict(centered=centered, powers=None, hann=None))
    hann = .5 - .5 * np.cos(2 * np.pi * np.arange(125, dtype=np.float64) / 124)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            spectrum = np.fft.rfft(centered * hann[:, None], n=128, axis=0)
            power = spectrum[1:65].real ** 2 + spectrum[1:65].imag ** 2
    except FloatingPointError as error:
        raise ValueError("nonfinite spectral computation") from error
    if not np.isfinite(power).all():
        raise ValueError("nonfinite spectral computation")
    total = power.sum(axis=0)
    if not np.isfinite(total).all():
        raise ValueError("nonfinite total spectral power")
    bands = np.empty((9, 4), dtype=np.float64)
    for column, (start, stop) in enumerate(((1, 5), (6, 15), (16, 30), (31, 64))):
        bands[:, column] = power[start - 1:stop].sum(axis=0)
    if not np.isfinite(bands).all():
        raise ValueError("nonfinite spectral band sum")
    positive = total > 0
    bands[positive] /= total[positive, None]
    bands[~positive] = 0.
    full = np.concatenate((stats, bands), axis=1).ravel().astype(np.float64, copy=False)
    if not np.isfinite(full).all():
        raise ValueError("nonfinite spectral computation")
    return dict(cheap=cheap, full=full, costs=_costs(power),
                aux=dict(centered=centered, powers=power, hann=hann))
