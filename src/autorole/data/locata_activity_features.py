"""Causal LOCATA frontend and integrity-gated, bounded WAV access.

This feasibility frontend is not a reproduction of a published model or an MCU claim.
Cuts are zero-based inclusive sample indices; channels are zero-based.
"""

import hashlib
import json
import os
import stat
import struct

import numpy as np

HISTORY = 9600
RATE = 48000
CHANNELS = 15
EXPANDED = 344054472
COMPRESSED = 328132476
CRC = "613d42c5"
DATA_OFFSET = 192
DATA_BYTES = 344054280
FRAMES = 2867119
BLOCK_ALIGN = 120
BYTE_RATE = 5760000
BUFFER = 65536


def _mel_filters():
    hz_to_mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
    mel_to_hz = lambda mel: 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
    edges = mel_to_hz(np.linspace(hz_to_mel(125.0), hz_to_mel(7500.0), 42))
    frequencies = np.fft.rfftfreq(2048, 1.0 / RATE)
    weights = np.maximum(0.0, np.minimum(
        (frequencies[None, :] - edges[:-2, None]) / (edges[1:-1, None] - edges[:-2, None]),
        (edges[2:, None] - frequencies[None, :]) / (edges[2:, None] - edges[1:-1, None]),
    ))
    return weights / weights.sum(axis=1, keepdims=True)


def activity_features(history):
    """Return four controls followed by 18 chronological 40-band log-mel frames."""
    x = np.asarray(history)
    if x.shape != (HISTORY,) or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("expected 9600 finite real floating-point mono samples")
    x = x.astype(np.float64, copy=False)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        log_rms = lambda part: np.log(max(np.sqrt(np.mean(part * part)), 1e-12))
        controls = [log_rms(x), np.log(max(np.max(np.abs(x)), 1e-12)),
                    np.mean((x[:-1] < 0) != (x[1:] < 0)),
                    log_rms(x[4800:]) - log_rms(x[:4800])]
        frames = np.stack([x[start:start + 1200] for start in range(240, 8401, 480)])
        spectrum = np.fft.rfft(frames * np.hanning(1200), n=2048, axis=1)
        power = np.abs(spectrum) ** 2 / 2048.0
        bands = np.log(np.maximum(power @ _mel_filters().T, 1e-12))
        result = np.concatenate((controls, bands.ravel())).astype(np.float32)
    if result.shape != (724,) or not np.isfinite(result).all():
        raise ValueError("frontend result is not finite float32")
    return result


def features_at_cut(samples, cut):
    """Read only the trailing 9600 samples ending at inclusive ``cut``."""
    if isinstance(cut, bool) or not isinstance(cut, (int, np.integer)):
        raise ValueError("cut must be an integer")
    if cut < HISTORY - 1 or cut >= len(samples):
        raise ValueError("cut lacks a complete trailing history")
    return activity_features(samples[cut - HISTORY + 1:cut + 1])


def _open_regular(path):
    path = os.path.abspath(os.fspath(path))
    if os.path.realpath(path) != path:
        raise ValueError("symlink paths are not permitted")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError("expected a regular file")
    return fd


def _identity(fd):
    info = os.fstat(fd)
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


class VerifiedLocataWave:
    """Open one verified selected member; samples are decoded only on request."""

    def __init__(self, wave_path, verification_json, *, expected_verification_sha256, recording=1):
        if isinstance(recording, bool) or not isinstance(recording, (int, np.integer)) or recording not in (1, 2):
            raise ValueError('unsupported recording')
        self.recording = recording
        if recording == 2:
            from autorole.data.locata_audio_source import recording2_member
            self.member = recording2_member()
            self.expanded, self.compressed, self.crc = self.member.expanded, self.member.compressed, f'{self.member.crc:08x}'
            self.frames = (self.expanded - DATA_OFFSET) // BLOCK_ALIGN
            self.data_bytes = self.frames * BLOCK_ALIGN
            if self.data_bytes + DATA_OFFSET != self.expanded: raise ValueError('invalid recording layout')
        else:
            self.member = None
            self.expanded, self.compressed, self.crc, self.frames, self.data_bytes = EXPANDED, COMPRESSED, CRC, FRAMES, DATA_BYTES
        self.wave_path = os.path.abspath(os.fspath(wave_path))
        self.report_path = os.path.abspath(os.fspath(verification_json))
        self.report_sha = expected_verification_sha256
        self._fd = None

    def __enter__(self):
        if self._fd is not None:
            raise ValueError("reader is already open")
        if (not isinstance(self.report_sha, str) or len(self.report_sha) != 64
                or any(c not in "0123456789abcdef" for c in self.report_sha)):
            raise ValueError("invalid pinned report SHA-256")
        report_fd = _open_regular(self.report_path)
        try:
            if os.fstat(report_fd).st_size > BUFFER:
                raise ValueError("verification report exceeds size cap")
            raw = os.read(report_fd, BUFFER + 1)
            if len(raw) > BUFFER or hashlib.sha256(raw).hexdigest() != self.report_sha:
                raise ValueError("verification report SHA-256 mismatch")
        finally:
            os.close(report_fd)
        def unique_object(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("duplicate verification report key")
                result[key] = value
            return result
        report = json.loads(raw, object_pairs_hook=unique_object)
        if (not isinstance(report, dict) or report.get("complete") is not True
                or report.get("whole_member_crc_verified") is not True
                or report.get("crc32") != self.crc or report.get("expanded_bytes") != self.expanded
                or report.get("compressed_bytes") != self.compressed
                or report.get("wave_path") != self.wave_path):
            raise ValueError("verification report does not identify the selected member")
        if self.member is not None and (report.get('source_recording') != 'dev/task4/recording2/dicit'
                or report.get('member') != 'dev/task4/recording2/dicit/audio_array_dicit.wav'
                or report.get('prefix_artifact_sha256') != self.member.header_sha
                or report.get('declared_payload_offset') != self.member.payload
                or report.get('declared_compressed_bytes') != self.member.compressed
                or report.get('declared_expanded_bytes') != self.member.expanded
                or report.get('declared_crc32') != self.crc
                or report.get('declared_prefix_bytes') != self.member.prefix):
            raise ValueError('verification report recording identity mismatch')
        expected_sha = report.get("sha256")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64 or any(c not in "0123456789abcdef" for c in expected_sha):
            raise ValueError("invalid verification SHA-256")
        fd = _open_regular(self.wave_path)
        try:
            before = _identity(fd)
            if before[2] != self.expanded:
                raise ValueError("WAV size mismatch")
            digest = hashlib.sha256()
            offset = 0
            while offset < self.expanded:
                chunk = os.pread(fd, min(BUFFER, self.expanded - offset), offset)
                if not chunk:
                    raise ValueError("truncated WAV")
                digest.update(chunk)
                offset += len(chunk)
            if digest.hexdigest() != expected_sha or _identity(fd) != before:
                raise ValueError("WAV SHA-256 or identity mismatch")
            self._validate_header(fd)
            self._identity = before
            self.wave_sha256 = expected_sha
            self._fd = fd
        except BaseException:
            os.close(fd)
            raise
        return self

    def _validate_header(self, fd):
        def read(offset, size):
            raw = os.pread(fd, size, offset)
            if len(raw) != size:
                raise ValueError("truncated RIFF chunk")
            return raw

        magic, size, kind = struct.unpack("<4sI4s", read(0, 12))
        if magic != b"RIFF" or kind != b"WAVE" or size + 8 != self.expanded:
            raise ValueError("invalid RIFF header")
        pos = 12
        fmt = data = False
        while pos < self.expanded:
            tag, length = struct.unpack("<4sI", read(pos, 8))
            start = pos + 8
            end = start + length
            next_pos = end + (length & 1)
            if next_pos > self.expanded:
                raise ValueError("truncated RIFF chunk")
            if tag == b"fmt ":
                if fmt or length < 16:
                    raise ValueError("invalid or duplicate fmt chunk")
                fmt = True
                values = struct.unpack("<HHIIHH", read(start, 16))
                if values != (3, CHANNELS, RATE, BYTE_RATE, BLOCK_ALIGN, 64):
                    raise ValueError("unexpected WAV format")
            elif tag == b"data":
                if data or start != DATA_OFFSET or length != self.data_bytes or length != self.frames * BLOCK_ALIGN:
                    raise ValueError("invalid or duplicate data chunk")
                data = True
            pos = next_pos
        if pos != self.expanded or not fmt or not data:
            raise ValueError("missing WAV chunks")

    def history(self, cut, channels):
        """Return finite float64 history with shape (9600, number of channels)."""
        if self._fd is None:
            raise ValueError("reader is not open")
        if isinstance(cut, bool) or not isinstance(cut, (int, np.integer)) or not HISTORY - 1 <= cut < self.frames:
            raise ValueError("invalid cut")
        channels = tuple(channels)
        if (not channels or any(isinstance(c, bool) or not isinstance(c, (int, np.integer)) or not 0 <= c < CHANNELS for c in channels)
                or len(set(channels)) != len(channels)):
            raise ValueError("invalid channel")
        if _identity(self._fd) != self._identity:
            raise ValueError("WAV changed after verification")
        raw = os.pread(self._fd, HISTORY * BLOCK_ALIGN, DATA_OFFSET + (cut - HISTORY + 1) * BLOCK_ALIGN)
        if len(raw) != HISTORY * BLOCK_ALIGN or _identity(self._fd) != self._identity:
            raise ValueError("WAV changed or truncated")
        result = np.frombuffer(raw, dtype="<f8").reshape(HISTORY, CHANNELS)[:, channels].copy()
        if not np.isfinite(result).all():
            raise ValueError("nonfinite WAV samples")
        return result

    def iter_blocks(self, block_frames=4096):
        """Yield finite sequential interleaved blocks without caching the recording."""
        if self._fd is None:
            raise ValueError("reader is not open")
        if (isinstance(block_frames, bool) or not isinstance(block_frames, int)
                or not 1 <= block_frames <= 4096):
            raise ValueError("block size must be between 1 and 4096 frames")
        for start in range(0, self.frames, block_frames):
            if self._fd is None or _identity(self._fd) != self._identity:
                raise ValueError("WAV changed after verification")
            count = min(block_frames, self.frames - start)
            raw = os.pread(self._fd, count * BLOCK_ALIGN, DATA_OFFSET + start * BLOCK_ALIGN)
            if len(raw) != count * BLOCK_ALIGN or _identity(self._fd) != self._identity:
                raise ValueError("WAV changed or truncated")
            block = np.frombuffer(raw, dtype="<f8").reshape(count, CHANNELS)
            if not np.isfinite(block).all():
                raise ValueError("nonfinite WAV samples")
            yield block

    def __exit__(self, *args):
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
