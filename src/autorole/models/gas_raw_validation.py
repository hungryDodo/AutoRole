"""Bind raw-surface aggregates to consumed bins and reconstructed int8 features.

This validates internal numerical consistency, not source authentication or
opaque Decimal/bigint/string implementation traffic.
"""
from copy import deepcopy
from fractions import Fraction
import hashlib
import re

from .gas_caller_validation import _same


_I64 = (1 << 63)-1
_NORM = ('ascii_source_characters','owned_ascii_characters','nonascii_token_count','json_bytes','frame_bytes')
_SIG = ('input_type','string_codepoints','string_is_ascii','channel','sign','digit_count','exponent','coefficient_bit_length','denominator_bits_or_zero','branch')
_SCOPE = {'payload':'logical source-value parser surface: digit tuple uint8 values, joined ASCII coefficient text, result i64, and streamed result reads',
          'declared_parser_payload_per_parse':'4*digit_count + 16 bytes; known parser peak is max(8*channel + max(2*digits, digits+8), 64 final values)',
          'normalization':'ASCII source aliases/owned strings and caller-declared JSON/frame bytes; accepted non-ASCII has missing-width marker',
          'excludes':'Decimal and bigint internals, tuple object storage, interpreter/VM work, allocator overhead, and physical RAM','physical_memory_claim':False}
_TEMPLATE = ['allocate_digits_logical_u8','read_digits_logical_u8','write_coefficient_text_ascii','read_coefficient_text_ascii_into_int','release_coefficient_text','write_result_i64','release_digits','read_streamed_values_i64','release_values_list']


def _int(v, low=0, high=None):
    if type(v) is not int or v < low or high is not None and v > high: raise ValueError('raw payload integer type/range differs')
    return v


def _sha(v): return isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v) is not None


def _group(group, second, node, samples):
    if not isinstance(group,dict): raise ValueError('raw payload group must be a mapping')
    hist=group.get('parser_signature_histogram'); normhist=group.get('normalization_histogram')
    if not isinstance(hist,list) or not isinstance(normhist,list): raise ValueError('raw payload histograms missing')
    calls=digits=0; channels=[0]*8; branches=dict(nonnegative_scale=0,tiny_scale=0,fractional_scale=0); parser_peak=64; previous=None
    for row in hist:
        if not isinstance(row,dict) or set(row)!=set(_SIG)|{'count'}: raise ValueError('raw payload parser signature schema differs')
        key=tuple(row[k]for k in _SIG); count=_int(row['count'],1)
        if previous is not None and key<=previous: raise ValueError('raw payload parser histogram is not canonical')
        previous=key
        if not isinstance(row['input_type'],str) or not row['input_type'] or type(row['string_is_ascii'])is not bool: raise ValueError('raw payload input metadata differs')
        _int(row['string_codepoints']); c=_int(row['channel'],0,7); _int(row['sign'],0,0)
        d=_int(row['digit_count'],1,1024); exponent=row['exponent']
        if type(exponent)is not int: raise ValueError('raw payload exponent type differs')
        bits=_int(row['coefficient_bit_length'],1)
        if not (10**(d-1)).bit_length()<=bits<=(10**d-1).bit_length() or d-1+exponent+6>18: raise ValueError('raw payload decimal coefficient bounds differ')
        scaled=exponent+6
        branch='nonnegative_scale'if scaled>=0 else 'tiny_scale'if -scaled>d+1 else 'fractional_scale'
        denominator_bits=(10**-scaled).bit_length()if branch=='fractional_scale'else 0
        if row['branch']!=branch or _int(row['denominator_bits_or_zero'])!=denominator_bits: raise ValueError('raw payload scale branch differs')
        calls+=count;digits+=d*count;channels[c]+=count;branches[branch]+=count
        parser_peak=max(parser_peak,8*c+max(2*d,d+8))
    if channels!=[samples]*8: raise ValueError('raw payload channels differ from actual sample rows')
    normalization={k:0 for k in _NORM}; normalization.update(known_peak_bytes=0,missing_width_marker=False)
    norm_count=norm_reads=norm_writes=0;previous=None
    for row in normhist:
        if not isinstance(row,dict)or set(row)!=set(_NORM)|{'count'}: raise ValueError('raw payload normalization schema differs')
        key=tuple(_int(row[k])for k in _NORM);count=_int(row['count'],1)
        if previous is not None and key<=previous: raise ValueError('raw payload normalization histogram is not canonical')
        previous=key;s,owned,nonascii,j,f=key
        if owned>s or nonascii>8 or f!=j+1 or j<29+len(str(second))+len(str(node))+s: raise ValueError('raw payload normalized frame sizes differ')
        for k,v in zip(_NORM,key):normalization[k]+=v*count
        normalization['known_peak_bytes']=max(normalization['known_peak_bytes'],owned+j+f)
        normalization['missing_width_marker']|=nonascii>0
        norm_count+=count;norm_reads+=(s+3*j+1)*count;norm_writes+=(owned+3*j+1)*count
    if norm_count!=samples: raise ValueError('raw payload normalization sample count differs')
    sums=group.get('parsed_channel_sums_i64')
    if not isinstance(sums,list)or len(sums)!=8: raise ValueError('raw payload channel sums missing')
    sums=[_int(v,0,_I64)for v in sums]
    if not _sha(group.get('result_i64_sha256')): raise ValueError('raw payload result digest differs')
    expected=dict(second=second,node=node,samples=samples,normalization=normalization,parser_calls=calls,parse_count=calls,
                  parsed_channel_sums_i64=sums,known_parser_peak_bytes=parser_peak,normalization_histogram=normhist,parser_signature_histogram=hist,
                  declared_parser_payload_bytes=4*digits+16*calls,result_i64_writes_bytes=8*calls,streamed_values=calls,streamed_value_reads_bytes=8*calls,result_i64_sha256=group['result_i64_sha256'])
    if not _same(group,expected): raise ValueError('raw payload group totals do not replay')
    return expected,dict(digits=digits,calls=calls,branches=branches,norm_reads=norm_reads,norm_writes=norm_writes)


def _q(S,n,B,N):
    if min(n,B,N)<=0:raise ValueError('raw payload reconstructed baseline is not positive')
    a=S*N;b=n*B;delta=a-b;num=127*delta;den=2*b
    if any(not -(1<<63)<=v<=_I64 for v in (a,b,delta,num,den)):raise ValueError('raw payload ratio violates frozen int64 guards')
    return max(-127,min(127,round(Fraction(num,den))))


def _feature_digest(groups,frontend):
    by={(r['second'],r['node']):r for r in groups};nodes=frontend['selected_nodes'];pre=frontend['mode']=='PRESTIMULUS_FULL'
    baseline={n:([sum(by[s,n]['parsed_channel_sums_i64'][c]for s in range(20))for c in range(8)],sum(by[s,n]['samples']for s in range(20)))for n in nodes}
    if any(v>_I64 for b,_ in baseline.values()for v in b):raise ValueError('raw payload baseline sum overflows int64')
    digest=hashlib.sha256()
    for last in ([19]if pre else range(20,frontend['horizon_seconds'])):
        row=bytearray(288)
        for n in nodes:
            b,N=baseline[n];codes=[]
            for s in range(last-3,last+1):
                g=by[s,n];codes +=[_q(g['parsed_channel_sums_i64'][c],g['samples'],b[c],N)&255 for c in range(8)]
            row[n*32:(n+1)*32]=bytes(codes)
        digest.update(row)
    return digest.hexdigest()


def validate_raw_payloads(record,raw):
    frontend=raw.get('frontend_record')
    if not isinstance(frontend,dict)or not isinstance(record,dict)or not isinstance(record.get('groups'),list):raise ValueError('raw payload evidence requires bound streamed frontend')
    groups=record['groups'];identities=[(s,n)for s in range(frontend['horizon_seconds'])for n in frontend['selected_nodes']]
    if len(groups)!=len(identities):raise ValueError('raw payload group horizon differs from consumed bins')
    normalized=[];summaries=[];pernode={n:dict(digits=0,calls=0,branches=dict(nonnegative_scale=0,tiny_scale=0,fractional_scale=0))for n in frontend['selected_nodes']}
    for group,(s,n)in zip(groups,identities):
        g,v=_group(group,s,n,frontend['per_node_samples_per_bin'][str(n)][s]);normalized.append(g);summaries.append(v)
        pernode[n]['digits']+=v['digits'];pernode[n]['calls']+=v['calls']
        for branch,count in v['branches'].items():pernode[n]['branches'][branch]+=count
    for n,v in pernode.items():
        c=frontend['per_node_counters'][str(n)]
        if v['calls']!=c['decimal_parse_calls']or v['digits']!=c['decimal_digits']or any(v['branches'][branch]!=c['decimal_scale_'+branch.removesuffix('_scale')+'_branches']for branch in v['branches']):raise ValueError('raw payload parser signatures differ from frontend counters')
    if _feature_digest(normalized,frontend)!=frontend['features_sha256']:raise ValueError('raw payload parsed sums do not reproduce actor feature digest')
    totals={key:sum(g[key]for g in normalized)for key in ('samples','parser_calls','declared_parser_payload_bytes','result_i64_writes_bytes','streamed_value_reads_bytes')}
    totals['known_parser_peak_bytes']=max((g['known_parser_peak_bytes']for g in normalized),default=0)
    expected=dict(schema='autorole.gas-raw-payloads.v1',mode=raw['mode'],input_sha256=frontend['consumed_input_sha256'],features_sha256=raw['input_feature_sha256'],groups=normalized,totals=totals,ownership_template=_TEMPLATE,scope=_SCOPE)
    if not _same(record,expected):raise ValueError('raw payload binding/units/totals differ')
    norm_reads=sum(s['norm_reads']for s in summaries);norm_writes=sum(s['norm_writes']for s in summaries)
    return deepcopy(record),dict(additional_raw_traffic_bytes=totals['declared_parser_payload_bytes']+norm_reads+norm_writes,
        surfaced_parser_traffic_bytes=totals['declared_parser_payload_bytes'],normalization_read_bytes=norm_reads,normalization_write_bytes=norm_writes,
        known_raw_phase_peak_bytes=max(totals['known_parser_peak_bytes'],max((g['normalization']['known_peak_bytes']for g in normalized),default=0)),
        parsed_channel_values=totals['parser_calls'],sample_rows=totals['samples'],groups=len(groups),feature_digest_reconstructed=True,
        nonascii_storage_width_missing=any(g['normalization']['missing_width_marker']for g in normalized),
        scope='surface logical digit/i64 values and explicit ASCII/JSON/frame payloads only; opaque Decimal/bigint/string/JSON internals and physical RAM remain unmeasured')
