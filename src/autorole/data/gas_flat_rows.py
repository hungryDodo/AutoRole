"""Lazy generated flat-row source qualification, separate from actor inputs.

Every scanned row is fully checked once. A single validated boundary row is
retained between complete-bin requests. Synthetic byte identity and source
completion never substitute for native catalogue/FIT/DEV/ZIP admission.
"""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import re
import zlib

from .gas_catalogue import MAX_MEMBER_BYTES
from .gas_frontend import I64_MAX,provider_kohm_to_microkohm,quantize_ratio
from .gas_records import _time,resistance_columns


@dataclass(frozen=True)
class _Row:
    raw: bytes
    time: object
    second: int
    ordinal: int
    values: tuple


class ValidatedFlatGasBins:
    """Yield ``(second, tuple[bytes,...])`` for exactly the used bins0..79.

    ``expected_identity`` is an independently prepared synthetic fixture
    identity: byte_length, crc32 and sha256 over exact uncompressed bytes.
    Neither this class nor finish_member_admission opens a native source.
    """
    def __init__(self,rows,*,expected_width,expected_identity):
        if type(expected_width)is not int or expected_width not in(91,92):raise ValueError('explicit candidate width91 or92 required')
        if(type(expected_identity)is not dict or set(expected_identity)!={'byte_length','crc32','sha256'}
           or type(expected_identity['byte_length'])is not int or not 0<expected_identity['byte_length']<=MAX_MEMBER_BYTES
           or type(expected_identity['crc32'])is not int or not 0<=expected_identity['crc32']<=0xffffffff
           or type(expected_identity['sha256'])is not str or re.fullmatch('[0-9a-f]{64}',expected_identity['sha256'])is None):
            raise ValueError('bounded synthetic byte identity required')
        self._rows=iter(rows);self.expected_width=expected_width;self._identity=dict(expected_identity)
        self._pending=None;self._previous=None;self._next_second=0;self._eof=False;self._complete=False;self._error=None;self._unterminated=False
        self._sha=hashlib.sha256();self._crc=0;self._bytes=0;self._read=0;self._validated=0;self._values=0;self._source_calls=0
        self._emitted=0;self._drained=0;self._lookahead=0;self._promoted=0;self._emitted_bins=[]
        self._counts=[0]*80;self._sums=[[[0]*8 for _ in range(9)]for _ in range(80)]
        self._baseline=None;self._baseline_count=None;self._code_sha=hashlib.sha256();self._quantized_bins=0

    def __iter__(self):return self

    def _usable(self):
        if self._error is not None:raise ValueError('flat source is terminal after '+self._error)

    def _scan(self):
        if self._eof:return None
        self._source_calls+=1
        try:raw=next(self._rows)
        except StopIteration:self._eof=True;return None
        if type(raw)is not bytes or not 1<=len(raw)<=8192:raise ValueError('flat source requires bounded original ASCII row bytes')
        self._read+=1;self._bytes+=len(raw);self._sha.update(raw);self._crc=zlib.crc32(raw,self._crc)
        if self._bytes>self._identity['byte_length']:raise ValueError('source exceeds expected byte length')
        if self._unterminated or b'\n'in raw[:-1]:raise ValueError('row framing differs from a byte-line source')
        self._unterminated=not raw.endswith(b'\n')
        try:fields=raw.decode('ascii').split()
        except UnicodeDecodeError as error:raise ValueError('source row is not ASCII')from error
        channels=resistance_columns(fields,self.expected_width);time_ms=_time(fields[0])
        if self._previous is not None:
            if time_ms<=self._previous:raise ValueError('duplicate or nonincreasing timestamp')
            if self._previous<80000 and time_ms-self._previous>20:raise ValueError('used-interval adjacent timestamp gap exceeds20ms')
        values=[]
        for node in channels:
            converted=[]
            for token in node:
                converted.append(provider_kohm_to_microkohm(token));self._values+=1
            values.append(tuple(converted))
        second=time_ms.numerator//(1000*time_ms.denominator)
        if time_ms<80000:
            self._counts[second]+=1
            if self._counts[second]>110:raise ValueError('used one-second bin exceeds110samples')
            for node in range(9):
                for channel in range(8):
                    updated=self._sums[second][node][channel]+values[node][channel]
                    if updated>I64_MAX:raise OverflowError('one-second resistance sum exceeds int64')
                    self._sums[second][node][channel]=updated
        self._previous=time_ms;self._validated+=1
        return _Row(raw,time_ms,second,self._read,tuple(values))

    def _quantize(self,second):
        if second!=self._quantized_bins:raise RuntimeError('source quantization order changed')
        codes=[]
        for node in range(9):
            for channel in range(8):
                codes.append(quantize_ratio(self._sums[second][node][channel],self._counts[second],
                                            self._baseline[node][channel],self._baseline_count)&255)
        self._code_sha.update(bytes(codes));self._quantized_bins+=1

    def _close_bin(self,second):
        if not 90<=self._counts[second]<=110:raise ValueError('used one-second bin lacks90to110samples')
        if second==19:
            self._baseline_count=sum(self._counts[:20])
            self._baseline=[[sum(self._sums[s][n][c]for s in range(20))for c in range(8)]for n in range(9)]
            if any(not 0<v<=I64_MAX for node in self._baseline for v in node):raise OverflowError('causal baseline sum is not positive signed int64')
            for earlier in range(20):self._quantize(earlier)
        elif second>19:self._quantize(second)

    def _take_bin(self,emitting):
        second=self._next_second;rows=[]
        while True:
            if self._pending is not None:
                row=self._pending;self._pending=None;self._promoted+=1
            else:row=self._scan()
            if row is None:break
            if row.second<second:raise RuntimeError('retained row precedes requested bin')
            if row.second>second:
                self._pending=row;self._lookahead+=1;break
            rows.append(row.raw)
        self._close_bin(second);self._next_second+=1
        if emitting:self._emitted+=len(rows);self._emitted_bins.append(second)
        else:self._drained+=len(rows)
        return second,tuple(rows)

    def __next__(self):
        self._usable()
        if self._next_second>=80:raise StopIteration
        try:return self._take_bin(True)
        except Exception as error:
            self._error=type(error).__name__+': '+str(error);raise

    def finish_member_admission(self):
        """Drain source-only suffix and verify fixture identity; never native."""
        self._usable()
        if self._complete:return self.record()
        try:
            while self._next_second<80:self._take_bin(False)
            while True:
                if self._pending is not None:row=self._pending;self._pending=None;self._promoted+=1
                else:row=self._scan()
                if row is None:break
                if row.time<80000:raise RuntimeError('used row escaped completed bins')
                self._drained+=1
            actual=dict(byte_length=self._bytes,crc32=self._crc,sha256=self._sha.hexdigest())
            if actual!=self._identity:raise ValueError('complete source byte length/CRC32/SHA256 identity differs')
            if self._quantized_bins!=80:raise RuntimeError('incomplete source arithmetic admission')
            self._complete=True
        except Exception as error:
            self._error=type(error).__name__+': '+str(error);raise
        return self.record()

    def record(self):
        pending=None if self._pending is None else dict(ordinal=self._pending.ordinal,second=self._pending.second,
            time_ms=str(self._pending.time),bytes=len(self._pending.raw),sha256=hashlib.sha256(self._pending.raw).hexdigest())
        return deepcopy(dict(schema='autorole.gas-flat-row-bins.v1',candidate_width=self.expected_width,
            expected_synthetic_identity=self._identity,rows_read=self._read,rows_validated=self._validated,
            resistance_values_converted=self._values,source_next_calls=self._source_calls,source_bytes=self._bytes,
            source_crc32=self._crc,source_sha256=self._sha.hexdigest(),rows_emitted=self._emitted,rows_drained=self._drained,
            emitted_bins=self._emitted_bins,samples_per_bin=self._counts,pending_boundary=pending,
            lookahead_rows=self._lookahead,promoted_boundary_rows=self._promoted,
            quantized_bins=self._quantized_bins,source_code_bins_sha256=self._code_sha.hexdigest(),
            eof_observed=self._eof,row_and_fixture_identity_admitted=self._complete,error=self._error,
            native_admission=False,new_deployment_costs_admitted=False,physical_clock_bound_verified=False,
            scope='caller-supplied generated flat rows; all72 source-audit eligibility and retained boundary separate from actor bytes; complete-bin buffer/source peak unqualified'))
